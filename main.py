import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import os
if os.environ.get("DISPLAY"):
    import pyautogui
else:
    print("Running in headless mode, pyautogui disabled")
import time
import pandas as pd
import requests
import json
import re
from plotly.subplots import make_subplots
import plotly.graph_objs as go
from datetime import datetime
import pytz
from timezonefinder import TimezoneFinder
import folium
from streamlit_folium import folium_static
import streamlit.components.v1 as components
import geocoder
import pyttsx3
import multiprocessing
from tensorflow.keras.models import load_model

# Optional: a default key can still be set via env or st.secrets.
# Remove/replace any hardcoded API keys. We'll support multiple keys and rotate on failure.
os.environ.setdefault('API_KEY', os.environ.get('API_KEY', ''))

import google.generativeai as genai
from google.api_core import exceptions

# Multiple API keys support with automatic fallback/rotation
# Reads keys from (in order of precedence):
# - st.secrets['API_KEYS'] as a comma-separated list
# - st.secrets['API_KEY1'..'API_KEY4']
# - st.secrets['API_KEY'] (single)
# - environment variables: API_KEYS (comma-separated) or API_KEY1..API_KEY4 or API_KEY

API_KEYS = []
CURRENT_KEY_INDEX = 0
model_generative = None
chat = None

def _sanitize_keys(keys):
    return [k.strip() for k in keys if isinstance(k, str) and k.strip()]

def load_api_keys():
    keys = []
    # 1) st.secrets comma-separated
    try:
        # 1) st.secrets comma-separated
        if 'API_KEYS' in st.secrets and isinstance(st.secrets['API_KEYS'], str):
            keys.extend([x for x in st.secrets['API_KEYS'].split(',') if x])
            keys.extend([x for x in st.secrets['API_KEYS'].split(',')])
        # Back-compat: accept 'google_api_key' as CSV too
        elif 'google_api_key' in st.secrets and isinstance(st.secrets['google_api_key'], str):
            keys.extend([x for x in st.secrets['google_api_key'].split(',') if x])
    except Exception as e:
        print(f"Error loading API keys from st.secrets: {e}")
        keys.extend([x for x in st.secrets['google_api_key'].split(',')])
    except Exception:
        pass
    # 2) st.secrets numbered keys
    try:
        # 2) st.secrets numbered keys
        for i in range(1, 5):
            k = st.secrets.get(f'API_KEY{i}', '')
            if k:
                keys.append(k)
    except Exception as e:
        print(f"Error loading API keys from st.secrets (numbered): {e}")
    except Exception:
        pass
    # 3) st.secrets single key
    try:
        # 3) st.secrets single key
        if not keys and 'API_KEY' in st.secrets:
            keys.append(st.secrets['API_KEY'])
    except Exception as e:
        print(f"Error loading API key from st.secrets: {e}")
    except Exception:
        pass
    try:
        # 4) ENV comma-separated
        env_keys = os.environ.get('API_KEYS', '')
        if env_keys:
            keys.extend([x for x in env_keys.split(',') if x])
    except Exception as e:
        print(f"Error loading API keys from ENV (comma-separated): {e}")
        pass
    try:
        # 5) ENV numbered keys
        for i in range(1, 5):
            k = os.environ.get(f'API_KEY{i}', '')
            if k:
                keys.append(k)
    except Exception as e:
        print(f"Error loading API keys from ENV (numbered): {e}")
        pass
    try:
        # 6) ENV single key
        if not keys and os.environ.get('API_KEY'):
            keys.append(os.environ.get('API_KEY'))
    except Exception as e:
        print(f"Error loading API key from ENV: {e}")
        pass
    # 4) ENV comma-separated
    env_keys = os.environ.get('API_KEYS', '')
    if env_keys:
        keys.extend(env_keys.split(','))
    # 5) ENV numbered keys
    for i in range(1, 5):
        k = os.environ.get(f'API_KEY{i}', '')
        if k:
            keys.append(k)
    # 6) ENV single key
    if not keys and os.environ.get('API_KEY'):
        keys.append(os.environ.get('API_KEY'))
    # finalize
    return _sanitize_keys(keys)


def configure_genai_with_key(key: str):
    global model_generative, chat
    genai.configure(api_key=key)
    model_generative = genai.GenerativeModel('gemini-2.5-flash')
    chat = model_generative.start_chat(history=[])

def init_keys_and_model():
    global API_KEYS, CURRENT_KEY_INDEX
    API_KEYS = load_api_keys()
    if not API_KEYS:
        raise RuntimeError("No Gemini API key configured. Provide keys via st.secrets or environment variables. Supported: API_KEYS (CSV), API_KEY1..API_KEY4, or API_KEY.")
    # Try to configure with the first working key
    last_exc = None
    for idx, key in enumerate(API_KEYS):
        try:
            configure_genai_with_key(key)
            CURRENT_KEY_INDEX = idx
            break
        except Exception as e:
            last_exc = e
            continue
    else:
        raise RuntimeError(f"Failed to initialize Gemini with provided keys ({len(API_KEYS)} keys). Last error: {last_exc}")

def rotate_key_and_reconfigure():
    global CURRENT_KEY_INDEX
    if not API_KEYS:
        raise RuntimeError("No API keys loaded to rotate.")
    start = CURRENT_KEY_INDEX
    for _ in range(len(API_KEYS)):
        CURRENT_KEY_INDEX = (CURRENT_KEY_INDEX + 1) % len(API_KEYS)
        try:
            configure_genai_with_key(API_KEYS[CURRENT_KEY_INDEX])
            return True
        except Exception:
            continue
    # If we reach here, rotation failed for all keys; restore start index
    CURRENT_KEY_INDEX = start
    return False

# Initialize on import, but don't crash the app if secrets are missing (e.g., on Streamlit Cloud before Secrets are set)
try:
    init_keys_and_model()
except Exception as e:
    st.warning(f"Gemini is not configured yet. Set API keys in Streamlit Secrets to enable AI features. Details: {e}")
    # Keep AI features disabled; rest of the app can still run
    model_generative = None
    chat = None
    API_KEYS = []
    CURRENT_KEY_INDEX = 0

def try_generate_content(parts):
    """Attempt to generate content, rotating API keys on failure up to N keys."""
    last_error = None
    for attempt in range(len(API_KEYS)):
        try:
            return model_generative.generate_content(parts)
        except (exceptions.PermissionDenied, exceptions.ResourceExhausted, exceptions.DeadlineExceeded,
                exceptions.ServiceUnavailable, exceptions.InternalServerError, exceptions.GoogleAPICallError,
                Exception) as e:
            last_error = e
            # Try next key unless this was the last attempt
            if attempt < len(API_KEYS) - 1:
                rotated = rotate_key_and_reconfigure()
                if not rotated:
                    break
                continue
            else:
                break
    # If all keys failed, re-raise the last error to be handled by caller
    raise last_error if last_error else RuntimeError("Unknown error during content generation.")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "bot", "content": "Hello! I'm Flora 🌿, your AI plant health assistant. How can I help you today?"}
    ]

if "temp_input" not in st.session_state:  # Ensure temp_input exists
    st.session_state.temp_input = ""
    

# Define Flora's personality in a system prompt
FLORA_PROMPT = (
    "You are Flora, an AI plant health assistant. "
    "You specialize in plant disease diagnosis, gardening advice, weather insights and preventive care. "
    "You are friendly, knowledgeable, and engaging. Keep responses clear and concise. "
    "If a user asks an unrelated question, politely redirect them to plant-related topics."
    "If someone inquires about your developer, respond with: 'I was developed by DeveloperYash aka Yashh Sudhir Lawankar and Team.'"
)

def validate_image_with_llm(image_data, selected_plant):
    """
    Uses the Gemini model to validate if the uploaded image matches the selected plant type.
    """
    if not model_generative:
        st.error("Generative model is not initialized. Cannot validate image.")
        return False
    try:
        img = Image.open(image_data)
        prompt = f"Is this an image of a '{selected_plant}' plant leaf? Please look carefully at the leaf shape, texture, and color. Answer with only 'Yes' or 'Take a valid image of selected plant type'."
        with st.spinner(f"Analyzing image for {selected_plant}..."):
            response = try_generate_content([prompt, img])
        response_text = response.text.strip().lower()
        ## st.info(f"🕵️**{response.text.strip()}**")
        return "yes" in response_text
    except exceptions.ResourceExhausted:
        st.warning(" Please wait a moment and try again.")
        return False
    except Exception as e:
        st.error(f"An error occurred during image validation: {e}")
        return False

def validate_disease_with_llm(image_data, plant_type, disease_name):
    """
    Uses the Gemini model to confirm if the image shows signs of a specific disease.
    """
    if not model_generative:
        st.error("Generative model is not initialized. Cannot validate disease.")
        return False
    try:
        img = Image.open(image_data)
        # More detailed prompt for disease confirmation
        prompt = f"This is an image of a '{plant_type}' leaf. Does it show clear visual signs of the disease '{disease_name.replace('_', ' ')}'? Please analyze the visual symptoms like spots, discoloration, or mold. Answer with only 'Yes' or 'No'."
        with st.spinner(f" double-checking for signs of {disease_name.replace('_', ' ')}..."):
            response = try_generate_content([prompt, img])
        response_text = response.text.strip().lower()

        ##for showing the response in the ap
        ## st.info(f"🧠 AI Assistant's final confirmation: **{response.text.strip()}**")
        return "yes" in response_text
    except Exception as e:
        st.error(f"An error occurred during disease confirmation: {e}")
        return False

def analyze_unknown_plant_with_llm(image_data):
    """
    Uses the Gemini model to analyze any plant image and provide comprehensive insights.
    Returns plant identification, disease analysis, and confidence score.
    """
    if not model_generative:
        st.error("Generative model is not initialized. Cannot analyze image.")
        return None, None, "", 0
        
    try:
        img = Image.open(image_data)
        
        prompt = (
            "You are a plant expert. Identify the plant and disease strictly in JSON.\n"
            "Return ONLY a single-line JSON object with these keys: \n"
            "plant_name (string), disease (string or 'healthy'), confidence (integer 0-100), notes (string).\n"
            "Never reply with 'unknown' or 'not sure'; provide your best guess with an honest confidence.\n"
            "Example: {\"plant_name\": \"Tomato\", \"disease\": \"Early blight\", \"confidence\": 87, \"notes\": \"brown spots\"}"
        )
        
        with st.spinner("🔍 Analyzing plant with AI..."):
            response = try_generate_content([prompt, img])

        raw_text = response.text.strip()

        # Defaults
        plant_name = "Unknown Plant"
        disease_name = "Unknown"
        confidence = 85
        analysis_text = raw_text

        # Helper to coerce and extract JSON from LLM output
        def _extract_json(txt):
            t = txt.strip()
            # Strip code fences if present
            if t.startswith("```"):
                t = t.strip('`')  # remove backticks first
                # Remove possible language hint like json\n
                t = t.split("\n", 1)[-1]
            # Find first JSON object substring
            import re as _re
            m = _re.search(r"\{[\s\S]*\}", t)
            if m:
                cand = m.group(0)
            else:
                cand = t
            # Try as-is
            try:
                return json.loads(cand)
            except Exception:
                # Try replacing single quotes with double quotes cautiously
                try:
                    cand2 = cand.replace("'", '"')
                    return json.loads(cand2)
                except Exception:
                    return None

        data = _extract_json(raw_text)
        if isinstance(data, dict):
            plant_name = data.get("plant_name") or plant_name
            disease_name = data.get("disease") or disease_name
            conf = data.get("confidence")
            if isinstance(conf, (int, float)):
                confidence = max(0, min(100, int(conf)))
            notes = data.get("notes") or ""
        else:
            # Fallback: try to extract from free text (old format)
            try:
                low = raw_text.lower()
                import re as _re
                m = _re.search(r'confidence:\s*(\d+)', low)
                if m:
                    confidence = int(m.group(1))
                m = _re.search(r'plant name:\s*([^\n]+)', raw_text, _re.IGNORECASE)
                if m:
                    plant_name = m.group(1).strip()
                for pat in [r"Disease/Issue\s*:\s*([^\n]+)", r"Disease\s*:\s*([^\n]+)", r"Issue\s*:\s*([^\n]+)"]:
                    m = _re.search(pat, raw_text, _re.IGNORECASE)
                    if m:
                        disease_name = m.group(1).strip()
                        break
            except Exception:
                pass

        # If key values are still unknown, try a stricter retry once
        if (plant_name == "Unknown Plant" or disease_name == "Unknown"):
            try:
                retry_prompt = (
                    "Return ONLY valid JSON without markdown or extra text. "
                    "Keys: plant_name (string), disease (string or 'healthy'), confidence (0-100 int), notes (string). "
                    "Example: {\"plant_name\": \"Tomato\", \"disease\": \"Early blight\", \"confidence\": 87, \"notes\": \"brown spots\"}"
                )
                retry_resp = try_generate_content([retry_prompt, img])
                retry_text = retry_resp.text.strip()
                retry_data = _extract_json(retry_text)
                if isinstance(retry_data, dict):
                    plant_name = retry_data.get("plant_name") or plant_name
                    disease_name = retry_data.get("disease") or disease_name
                    conf = retry_data.get("confidence")
                    if isinstance(conf, (int, float)):
                        confidence = max(0, min(100, int(conf)))
                    notes = retry_data.get("notes") or locals().get('notes', '')
            except Exception:
                pass

        # Build a consistent analysis_text so downstream UI can always extract
        notes = locals().get('notes', '')
        analysis_text = (
            f"PLANT IDENTIFICATION\n- Plant Name: {plant_name}\n- Confidence: {confidence}%\n\n"
            f"HEALTH ANALYSIS\n- Disease/Issue: {disease_name}\n\n"
            f"ADDITIONAL NOTES\n- {notes}"
        )

        # Pack both structured and readable analysis
        return plant_name, disease_name, analysis_text, (confidence if isinstance(confidence, int) else 85)
        
    except exceptions.ResourceExhausted:
        st.warning("Please wait 1 minute and try again.")
        return None, None, "", 0
    except Exception as e:
        st.error(f"An error occurred during plant analysis: {e}")
        return None, None, "", 0


# Identify general image type using LLM (succinct one-liner)
def identify_image_type(image_data):
    """
    Uses the Gemini model to briefly identify what the image depicts.
    Returns a short noun phrase (e.g., 'human face', 'building', 'animal', 'non-plant object').
    """
    if not model_generative:
        return None
    try:
        img = Image.open(image_data)
        prompt = (
            "What does this image primarily depict?\n"
            "Reply with ONLY a short noun phrase (e.g., 'human face', 'animal', 'document', 'building')."
        )
        response = try_generate_content([prompt, img])
        return (response.text or "").strip().split("\n")[0]
    except Exception:
        return None

# Function to reset and initialize the text-to-speech engine
def reset_tts_engine():
    engine = pyttsx3.init()  # Reinitialize the engine
    engine.setProperty('rate', 150)  # Speed of speech
    engine.setProperty('volume', 1)  # Volume level (0.0 to 1.0)
    return engine

# Function to read aloud in a separate process
def read_aloud_process(text, stop_event):
    engine = reset_tts_engine()  # Initialize the engine
    text_without_asterisks = text.replace('*', '')  # Remove asterisks from the text
    engine.say(text_without_asterisks)  # Read the modified text
    while not stop_event.is_set():  # Check for stop signal
        engine.runAndWait()
    engine.stop()  # Stop reading if the event is set

# Using session_state to store insights_text and prevent reload issues
if 'insights_text' not in st.session_state:
    st.session_state.insights_text = ""

# Store the stop event in session_state
if 'stop_event' not in st.session_state:
    st.session_state.stop_event = multiprocessing.Event()

def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Load custom CSS
load_css("static/css/style.css")

logo_html = """

<div style="display: flex; align-items: center; justify-content: center; gap: 10px; padding: 10px; background: linear-gradient(135deg, #2F8B4F, #81C784); border-radius: 15px; box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1); max-width: 100%; width: 100%; overflow: hidden;">
    <!-- Eco Vision -->
    <div class="flora-vision" style="background: linear-gradient(45deg, #4CAF50, #1B5E20); padding: 10px 15px; border-radius: 30px; color: #fff; font-size: 2rem; font-weight: 600; font-family: 'Poppins', sans-serif; text-transform: uppercase; letter-spacing: 2px; position: relative; box-shadow: 0 3px 10px rgba(0, 0, 0, 0.2); border: 1px solid #fff; overflow: visible;">
        Eco Vision
        <!-- Leaf Animation -->
        <div style="position: absolute; top: -15px; left: -15px; width: 40px; height: 40px; background-color: #388E3C; border-radius: 50%; opacity: 0.3; animation: swayLeaf1 3s ease-in-out infinite;"></div>
        <div style="position: absolute; bottom: -15px; right: -15px; width: 40px; height: 40px; background-color: #388E3C; border-radius: 50%; opacity: 0.3; animation: swayLeaf2 3s ease-in-out infinite;"></div>
    </div>
    <!-- AI -->
    <div class="ai" style="background: linear-gradient(45deg, #64B5F6, #1565C0); padding: 10px 15px; border-radius: 30px; color: #fff; font-size: 2rem; font-weight: 600; font-family: 'Poppins', sans-serif; text-transform: uppercase; letter-spacing: 2px; position: relative; box-shadow: 0 3px 10px rgba(0, 0, 0, 0.2); border: 1px solid #fff; overflow: visible;">
        AI
        <!-- Circuitry Effect & Glow -->
        <div style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); width: 60px; height: 60px; background-color: rgba(255, 255, 255, 0.1); border-radius: 50%; box-shadow: 0 0 10px rgba(0, 204, 255, 0.5); animation: pulseGlow 1.5s infinite;"></div>
    </div>
</div>
"""

st.markdown(logo_html, unsafe_allow_html=True)






    # Function to get real-time location coordinates
def get_location():
    g = geocoder.ip('me')
    return g.latlng  
location = get_location()

if location:
        latitude, longitude = location
else:
        st.write("Unable to get location.")

def model_prediction(test_image, selected_plant):
    """
    Predicts the disease from the image using a trained TensorFlow model.
    """
    try:
        model = tf.keras.models.load_model("trained_plant_disease_model.keras")
        image = Image.open(test_image).resize((128, 128))
        input_arr = tf.keras.preprocessing.image.img_to_array(image)
        input_arr = np.array([input_arr])
        predictions = model.predict(input_arr)
        class_name = {
            "Apple": ["Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy"],
            "Blueberry": ["Blueberry___healthy"],
            "Cherry": ["Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy"],
            "Corn (maize)": ["Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy"],
            "Grape": ["Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy"],
            "Orange": ["Orange___Haunglongbing_(Citrus_greening)"],
            "Peach": ["Peach___Bacterial_spot", "Peach___healthy"],
            "Pepper (bell)": ["Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy"],
            "Potato": ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"],
            "Raspberry": ["Raspberry___healthy"],
            "Soybean": ["Soybean___healthy"],
            "Squash": ["Squash___Powdery_mildew"],
            "Strawberry": ["Strawberry___Leaf_scorch", "Strawberry___healthy"],
            "Tomato": ["Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy"]
        }
        if selected_plant not in class_name:
            st.error(f"Invalid plant type in model dictionary: {selected_plant}")
            return None, None
        
        all_classes = sum(class_name.values(), [])
        result_index_global = np.argmax(predictions[0])
        predicted_class_global = all_classes[result_index_global]
        
        predicted_plant_name = predicted_class_global.split('___')[0].replace('_', ' ')

        if selected_plant.lower() == predicted_plant_name.lower():
            selected_plant_classes = class_name[selected_plant]
            if predicted_class_global in selected_plant_classes:
                # Return both the index and the predicted plant name for logging
                return selected_plant_classes.index(predicted_class_global), predicted_plant_name
        
        # Return None and the mismatched prediction for a better error message
        return None, predicted_plant_name
        
    except FileNotFoundError:
        st.error("Disease prediction model 'trained_plant_disease_model.keras' not found. Please ensure the model file is in the correct directory.")
        return None, None
    except Exception as e:
        st.error(f"Error during disease prediction: {e}")
        return None, None



# # Function to validate plant image
# from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
# from tensorflow.keras.preprocessing import image

# # Load the pre-trained model (MobileNetV2 trained on ImageNet)
# model = tf.keras.applications.MobileNetV2(weights="imagenet")

# def is_plant_image(img_path):
#     img = image.load_img(img_path, target_size=(224, 224))
#     img_array = image.img_to_array(img)
#     img_array = np.expand_dims(img_array, axis=0)
#     img_array = preprocess_input(img_array)  # Normalize the image
    
#     # Get predictions
#     preds = model.predict(img_array)
#     decoded_preds = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=5)[0]
    
#     # Check if "leaf" or "plant" is in the top predictions
#     for _, label, confidence in decoded_preds:
#         if "leaf" in label.lower() or "plant" in label.lower():
#             return True  # It's a leaf image
    
#     return False

def is_plant_image(image_path):
    image = Image.open(image_path)
    image_np = np.array(image)
    # Check if the image has 3 channels (RGB)
    if len(image_np.shape) == 3 and image_np.shape[2] == 3:
        green_pixels = np.sum((image_np[:, :, 1] > image_np[:, :, 0]) & (image_np[:, :, 1] > image_np[:, :, 2]))
        total_pixels = image_np.shape[0] * image_np.shape[1]
        green_ratio = green_pixels / total_pixels
        return green_ratio > 0.2
    return False


# Main page structure
app_mode = st.sidebar.selectbox(
    "Select Page", ["HOME", "UPLOAD IMAGE", "INPUT SYMPTOMS", "WEATHER","CROP RECOMMENDATION","SOIL TYPE", "CHAT WITH FLORA","TUTORIAL VIDEO", "ABOUT"]
)



# Custom CSS
st.markdown("""
    <style>
    /* Sidebar Container */
    .st-emotion-cache-vmpjyt.e1dbuyne0 {
        background: linear-gradient(135deg, #66bb6a, #2e7d32);
        color: #ffffff;
        font-family: 'Poppins', sans-serif;
        font-size: 1.1rem;
        border-radius: 15px;
        padding: 25px;
        box-shadow: 0px 8px 15px rgba(0, 0, 0, 0.3);
        animation: fadeIn 1s ease-in-out;
    }

    /* Heading */
    .st-emotion-cache-vmpjyt.e1dbuyne0 h2 {
        font-size: 1.8rem;
        color: #ffffff;
        text-align: center;
        margin-bottom: 20px;
        text-shadow: 2px 2px 5px rgba(0, 0, 0, 0.5);
        animation: bounce 2s infinite;
    }

    /* Paragraph Text */
    .st-emotion-cache-vmpjyt.e1dbuyne0 p {
        color: #e0f7fa;
        font-size: 1rem;
        line-height: 1.6;
        margin-bottom: 15px;
        animation: slideIn 1s ease-in-out;
    }

    /* Button */
    .st-emotion-cache-vmpjyt.e1dbuyne0 .stButton>button {
        background: #1de9b6;
        color: white;
        border: none;
        padding: 12px 18px;
        border-radius: 10px;
        cursor: pointer;
        font-size: 1rem;
        margin: 10px 0;
        transition: background 0.3s ease, transform 0.3s ease;
    }

    /* Button Hover Effect */
    .st-emotion-cache-vmpjyt.e1dbuyne0 .stButton>button:hover {
        background: #4CAF50;
        transform: scale(1.1);
    }

    /* Links */
    .st-emotion-cache-vmpjyt.e1dbuyne0 a {
        color: #ffcc80;
        text-decoration: none;
        font-weight: bold;
        transition: color 0.3s ease;
    }
    .st-emotion-cache-vmpjyt.e1dbuyne0 a:hover {
        color: #ffe0b2;
        text-decoration: underline;
    }

    /* Keyframe Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes bounce {
        0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
        40% { transform: translateY(-10px); }
        60% { transform: translateY(-5px); }
    }

    @keyframes slideIn {
        from { opacity: 0; transform: translateX(-50px); }
        to { opacity: 1; transform: translateX(0); }
    }

    /* Main Application Interface */
    .stMain.st-emotion-cache-bm2z3a.ekr3hml1 {
        background: linear-gradient(120deg, #e8f5e9, #a5d6a7);
        padding: 30px;
        border-radius: 20px;
        box-shadow: 0px 10px 20px rgba(0, 0, 0, 0.1);
        font-family: 'Poppins', sans-serif;
        animation: slideIn 1.5s ease-in-out;
    }

    /* Headings */
    .stMain.st-emotion-cache-bm2z3a.ekr3hml1 h1, 
    .stMain.st-emotion-cache-bm2z3a.ekr3hml1 h2, 
    .stMain.st-emotion-cache-bm2z3a.ekr3hml1 h3 {
        color: #388e3c;
        text-shadow: 1px 1px 3px rgba(0, 0, 0, 0.2);
        font-weight: bold;
        margin-bottom: 20px;
        animation: fadeInDown 1s ease-in-out;
    }

    /* Paragraph Text */
    .stMain.st-emotion-cache-bm2z3a.ekr3hml1 p {
        color: #2e7d32;
        font-size: 1.1rem;
        line-height: 1.6;
        margin-bottom: 15px;
        animation: fadeIn 1.5s ease-in-out;
    }

    /* Buttons */
    .stMain.st-emotion-cache-bm2z3a.ekr3hml1 .stButton>button {
        background: #43a047;
        color: White;
        padding: 12px 20px;
        border: none;
        border-radius: 12px;
        font-size: 1rem;
        cursor: pointer;
        transition: background 0.3s ease, transform 0.3s ease;
        animation: zoomIn 1.2s ease-in-out;
    }

    /* Button Hover Effect */
    .stMain.st-emotion-cache-bm2z3a.ekr3hml1 .stButton>button:hover {
        background: #4CAF50;
        transform: scale(1.05);
    }

    /* Cards/Boxes */
    .stMain.st-emotion-cache-bm2z3a.ekr3hml1 .custom-card {
        background: #ffffff;
        border-radius: 15px;
        box-shadow: 0px 6px 15px rgba(0, 0, 0, 0.2);
        padding: 20px;
        margin-bottom: 20px;
        animation: fadeInUp 1s ease-in-out;
    }

    /* Animations */
    @keyframes slideIn {
        from { opacity: 0; transform: translateX(-50px); }
        to { opacity: 1; transform: translateX(0); }
    }
    @keyframes fadeInDown {
        from { opacity: 0; transform: translateY(-30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes zoomIn {
        from { transform: scale(0.9); opacity: 0; }
        to { transform: scale(1); opacity: 1; }
    }
    </style>
""", unsafe_allow_html=True)

# Custom CSS for the Streamlit Header
st.markdown("""
    <style>
    /* Main Header Styling */
    .stAppHeader.st-emotion-cache-12fmjuu.e10jh26i0 {
        background: linear-gradient(90deg, #4caf50, #81c784);
        color: white;
        padding: 15px 30px;
        font-family: 'Poppins', sans-serif;
        font-size: 1.5rem;
        font-weight: bold;
        border-radius: 0 0 20px 20px;
        box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.2);
        animation: slideInDown 1s ease-in-out;
        position: relative;
        z-index: 100;
    }

    /* Header Title */
    .stAppHeader.st-emotion-cache-12fmjuu.e10jh26i0 h1 {
        margin: 0;
        font-size: 2rem;
        text-shadow: 1px 1px 3px rgba(0, 0, 0, 0.3);
    }

    /* Header Icons */
    .stAppHeader.st-emotion-cache-12fmjuu.e10jh26i0 .header-icons {
        display: flex;
        align-items: center;
        gap: 15px;
        position: absolute;
        top: 50%;
        right: 30px;
        transform: translateY(-50%);
    }
    .stAppHeader.st-emotion-cache-12fmjuu.e10jh26i0 .header-icons a {
        text-decoration: none;
        color: white;
        font-size: 1.2rem;
        transition: transform 0.3s ease, color 0.3s ease;
    }
    .stAppHeader.st-emotion-cache-12fmjuu.e10jh26i0 .header-icons a:hover {
        color: #c8e6c9;
        transform: scale(1.1);
    }

    /* Header Animation */
    @keyframes slideInDown {
        from { opacity: 0; transform: translateY(-30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
""", unsafe_allow_html=True)



# Streamlit Sidebar Content
st.sidebar.markdown("""
<div class="st-emotion-cache-vmpjyt e1dbuyne0">
    <h2>🌾Eco Vision-AI</h2>
    <p>Welcome to Eco Vision AI! This application helps you detect plant diseases and generates actionable insights to enhance plant health.</p>
    <p>🌟 Navigate through the options to start scanning, view reports, and gain valuable insights into plant care.</p>
    <a href="https://your-link-here.com" target="_blank">🌱 Learn More</a>
</div>
""", unsafe_allow_html=True)




if app_mode == "HOME":


    # Custom HTML and CSS for styling and animations
    st.markdown("""
        <style>
            /* General Body Styling */
            body {
                font-family: 'Arial', sans-serif;
                background-color: #f4f7f6;
                color: #333;
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }

            /* Header Styling */
            .header {
                background: linear-gradient(135deg, #4CAF50, #81C784); /* Green gradient */
                color: white;
                text-align: center;
                padding: 50px 20px;
                border-radius: 0 0 30px 30px;
                box-shadow: 0px 10px 30px rgba(0, 0, 0, 0.1);
                animation: fadeIn 2s ease-in-out;
                width: 100%;
            }

            /* Fade-in animation */
            @keyframes fadeIn {
                0% { opacity: 0; }
                100% { opacity: 1; }
            }

            /* Styling for the Steps Container */
            .steps-container {
                padding: 40px;
                margin-top: 30px;
                background-color: #ffffff;
                border-radius: 20px;
                box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
                animation: slideIn 1.5s ease-in-out;
                width: 100%;
                max-width: 800px;
                margin-left: auto;
                margin-right: auto;
            }

            /* Slide-in animation for the Steps container */
            @keyframes slideIn {
                0% { transform: translateX(-100%); }
                100% { transform: translateX(0); }
            }

            /* Styling for each step */
            .step {
                margin: 20px 0;
                padding: 20px;
                background-color: #e8f5e9; /* Light green */
                border-radius: 10px;
                box-shadow: 0px 5px 10px rgba(0, 0, 0, 0.1);
                transition: transform 0.3s, box-shadow 0.3s;
            }

            .step:hover {
                transform: scale(1.05);
                box-shadow: 0 8px 15px rgba(0, 0, 0, 0.2);
            }

            /* Styling for Icons */
            .icon {
                font-size: 30px;
                color: #388E3C; /* Dark green */
                margin-right: 15px;
                vertical-align: middle;
            }

            /* Title Styling */
            .title {
                font-size: 2.5em;
                font-weight: bold;
                letter-spacing: 2px;
                text-transform: uppercase;
            }

            /* Subtitle Styling */
            .subtitle {
                font-size: 1.3em;
                font-weight: lighter;
                margin-top: 10px;
            }

            /* Responsive Design */
            @media (max-width: 768px) {
                .header {
                    padding: 30px 10px;
                }

                .title {
                    font-size: 2em;
                }

                .subtitle {
                    font-size: 1.1em;
                }

                .steps-container {
                    padding: 20px;
                }

                .step {
                    font-size: 0.9em;
                }

                .icon {
                    font-size: 25px;
                }
            }

            @media (max-width: 480px) {
                .header {
                    padding: 20px 5px;
                }

                .title {
                    font-size: 1.8em;
                }

                .subtitle {
                    font-size: 1em;
                }

                .steps-container {
                    padding: 15px;
                }

                .step {
                    font-size: 0.85em;
                    padding: 15px;
                }

                .icon {
                    font-size: 20px;
                }
            }

        </style>
    """, unsafe_allow_html=True)

    # Title and Welcome Message with Animation
    st.markdown('<div class="header"><img src="https://img.icons8.com/?size=100&id=nIhgRAQM33UW&format=png&color=000000" alt="UPLOAD" class="feature-icon"><br><h1 class="title">Welcome to Eco Vision AI</h1><p class="subtitle">Your Smart Plant Disease Detection Assistant</p></div>', unsafe_allow_html=True)



    # Interactive Buttons for Disease Detection and Features
    st.markdown("""
        <div style="text-align: center; margin-top: 40px; animation: fadeIn 2s ease-in-out;">
            <h2 style="color: #008080; font-size: 2.5rem; font-weight: bold;">What would you like to do?</h2>
            <div style="margin-top: 30px;">
                <a href="#" 
                   style="font-size: 1.5rem; padding: 15px 30px; text-decoration: none; background-color: #66cc66; color: white; border-radius: 8px; margin: 10px; display: inline-block; box-shadow: 0 4px 10px rgba(0,0,0,0.1); transition: background-color 0.3s ease;">
                    Detect Plant Disease
                </a>
                <a href="#recommendations" 
                   style="font-size: 1.5rem; padding: 15px 30px; text-decoration: none; background-color: #f2a900; color: white; border-radius: 8px; margin: 10px; display: inline-block; box-shadow: 0 4px 10px rgba(0,0,0,0.1); transition: background-color 0.3s ease;">
                    Get Recommendations
                </a>
                <a href="#prevention" 
                   style="font-size: 1.5rem; padding: 15px 30px; text-decoration: none; background-color: #ff5733; color: white; border-radius: 8px; margin: 10px; display: inline-block; box-shadow: 0 4px 10px rgba(0,0,0,0.1); transition: background-color 0.3s ease;">
                    Learn Prevention Measures
                </a>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Responsive Card-Style Description
    st.markdown("""
        <style>
            /* Animation for smooth entry */
            @keyframes slideUp {
                from {transform: translateY(50px); opacity: 0;}
                to {transform: translateY(0); opacity: 1;}
            }

            /* Grid container for responsiveness */
            .feature-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                gap: 20px;
                justify-content: center;
                margin-top: 30px;
                animation: slideUp 2s ease-in-out;
            }

            /* Individual feature cards */
            .feature-card {
                background-color: #fff;
                border-radius: 10px;
                padding: 20px;
                box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
                text-align: center;
                transition: transform 0.3s ease, box-shadow 0.3s ease;
            }

            .feature-card:hover {
                transform: translateY(-10px);
                box-shadow: 0 6px 15px rgba(0, 0, 0, 0.2);
            }

            /* Feature icons */
            .feature-icon {
                width: 60px;
                height: 60px;
                margin-bottom: 20px;
            }

            /* Responsive text styling */
            .feature-card h3 {
                color: #2e8b57;
                font-size: 1.2rem;
                margin-bottom: 10px;
            }

            .feature-card p {
                color: #555;
                font-size: 1rem;
                line-height: 1.5;
            }

            /* Different colors for each feature */
            .recommendations h3 { color: #f2a900; }
            .prevention h3 { color: #ff5733; }

            /* For smaller screens (like Jio phones) */
            @media (max-width: 480px) {
                .feature-card {
                    padding: 15px;
                }

                .feature-card h3 {
                    font-size: 1rem;
                }

                .feature-card p {
                    font-size: 0.9rem;
                }

                .feature-icon {
                    width: 50px;
                    height: 50px;
                }
            }
        </style>

        <!-- Grid container for the features -->
        <div class="feature-grid">
            <!-- Disease Detection Section -->
            <div class="feature-card">
                <img src="https://img.icons8.com/ios/100/natural-food.png" alt="UPLOAD" class="feature-icon">
                <h3>Disease Detection</h3>
                <p>Quickly identify plant diseases with AI-driven technology and get actionable insights to protect your crops.</p>
            </div>
        </div>
        
        <div class="feature-grid">
            <div class="feature-card recommendations">
                <img src="https://img.icons8.com/fluency/96/idea.png" alt="Recommendations" class="feature-icon">
                <h3>Recommendations</h3>
                <p>Receive expert-curated recommendations to cure and prevent plant diseases, boosting your crop health.</p>
            </div>
        </div>
            
        <div class="feature-grid">
            <div class="feature-card prevention">
                <img src="https://img.icons8.com/color/96/security-checked.png" alt="Prevention" class="feature-icon">
                <h3>Prevention Measures</h3>
                <p>Learn proactive measures to protect your crops from future diseases and ensure better yields.</p>
            </div>
        </div>
    """, unsafe_allow_html=True)



    # Add Footer with Developer Information
    st.markdown("""
        <div style="text-align: center; margin-top: 50px; font-size: 1.2rem; color: #888;">
            <p>Crafted with innovation & powered by passion</p>
        </div
    """, unsafe_allow_html=True)




elif app_mode == "UPLOAD IMAGE":
    st.markdown('<h1 class="floravision-title">🌾 Eco Vision AI </h1>', unsafe_allow_html=True)
    st.markdown('<h3 > Note : Please select the valid plant type as the uploaded image </h3>', unsafe_allow_html=True)
    
    st.markdown("""
        <style>
                .floravision-title {
                font-size: 48px;
                color: #28a745; /* Fresh Green */
                font-weight: bold;
                text-align: center;
                text-transform: uppercase;
                letter-spacing: 2px;
                font-family: 'Arial', sans-serif;
                animation: glow 2s ease-in-out infinite alternate, move 1s ease-in-out infinite alternate;
            }

          

            @keyframes move {
                0% {
                    transform: translateY(0);
                }
                50% {
                    transform: translateY(-10px);
                }
                100% {
                    transform: translateY(0);
                }
            }
            .stButton>button {
                background-color: #4CAF50;
                color: white;
                font-size: 18px;
                padding: 15px 32px;
                border-radius: 5px;
                border: none;
                cursor: pointer;
            }
            .stButton>button:hover {
                background-color: #4CAF50;
            }
            .stSelectbox>div, .stRadio>div {
                background-color: #f0f8ff;
                border-radius: 8px;
                padding: 12px;
                font-size: 16px;
            }
            .stText {
                font-size: 18px;
                color: #2c3e50;
                font-weight: 600;
            }
            .stMarkdown {
                font-size: 16px;
                color: #34495e;
            }

            .insight-box {
                background-color: #ecf0f1;
                border: 2px solid #bdc3c7;
                padding: 20px;
                border-radius: 8px;
                margin-top: 20px;
                box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);
            }
            .insight-box h3 {
                color: #16a085;
                font-size: 24px;
                margin-bottom: 10px;
            }
            .insight-box p {
                font-size: 16px;
                color: #34495e;
            }
                
        /* Container for the Nearby Fertilizer Shops section */
        .fertilizer-shops-container {
            background-color: #f4f9f7;  /* Light green background for the section */
            border-radius: 10px;        /* Rounded corners for the container */
            padding: 20px;
            margin-top: 20px;
            box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.1);  /* Soft shadow */
        }

        /* Title styling */
        .fertilizer-shops-container h3 {
            color: #2c3e50;    /* Dark color for the title */
            font-size: 24px;
            font-weight: bold;
            margin-bottom: 15px;
        }

        /* Styling for each shop entry */
        .fertilizer-shop {
            background-color: #ffffff;  /* White background for each shop card */
            border-radius: 8px;         /* Rounded corners for individual cards */
            padding: 15px;
            margin-bottom: 15px;        /* Space between shop entries */
            box-shadow: 0px 2px 5px rgba(0, 0, 0, 0.1);  /* Light shadow */
        }

        /* Shop Name Styling */
        .fertilizer-shop h4 {
            color: #2980b9;    /* Blue color for the shop name */
            font-size: 18px;
            font-weight: bold;
            margin-bottom: 5px;
        }

        /* Shop Details Styling */
        .fertilizer-shop p {
            color: #7f8c8d;    /* Light gray for the text */
            font-size: 16px;
            margin: 5px 0;
        }

        /* Styling for the links */
        .fertilizer-shop a {
            color: #27ae60;    /* Green color for the links */
            text-decoration: none;
            font-weight: bold;
        }

        .fertilizer-shop a:hover {
            text-decoration: underline;   /* Underline the link on hover */
        }

        /* Media query for smaller screens (for better responsiveness) */
        @media (max-width: 600px) {
            .fertilizer-shops-container {
                padding: 15px;
            }

            .fertilizer-shop {
                padding: 12px;
            }

            .fertilizer-shops-container h3 {
                font-size: 20px;
            }
        }
            .st-emotion-cache-18fhhcd.e19i1xpo1 {
        background: linear-gradient(135deg, #42a5f5, #7b1fa2);
        border-radius: 12px;
        box-shadow: 0px 8px 15px rgba(0, 0, 0, 0.2);
        padding: 20px;
        margin: 10px 0;
        color: #ffffff;
        font-family: 'Roboto', sans-serif;
        font-size: 1.2rem;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .st-emotion-cache-18fhhcd.e19i1xpo1:hover {
        transform: scale(1.05);
        box-shadow: 0px 12px 25px rgba(0, 0, 0, 0.3);
    }
    .st-emotion-cache-18fhhcd.e19i1xpo1 .button {
        background: #1de9b6;
        color: #ffffff;
        border: none;
        padding: 10px 20px;
        font-size: 1rem;
        border-radius: 8px;
        cursor: pointer;
        transition: background 0.3s ease, transform 0.3s ease;
    }
    .st-emotion-cache-18fhhcd.e19i1xpo1 .button:hover {
        background: #00bfa5;
        transform: translateY(-3px);
    }
    .st-emotion-cache-18fhhcd.e19i1xpo1 .label {
        font-size: 1rem;
        color: #ffffff;
        font-weight: 500;
    }
            /* Base styling for camera container */
        .st-emotion-cache-uv03jj.e19i1xpo1 {
            position: relative;
            display: flex;
            justify-content: center;
            align-items: center;
            width: 100%;
            height: 100vh;
            background-color: #1c1c1c;
            border-radius: 20px;
            overflow: hidden;
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.5);
            transition: all 0.5s ease-in-out;
            padding: 10px;
        }

        /* Hover effect for camera container */
        .st-emotion-cache-uv03jj.e19i1xpo1:hover {
            transform: scale(1.03);
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.7);
        }

        /* Styling for the capture button */
        .st-emotion-cache-uv03jj.e19i1xpo1 button {
            position: absolute;
            bottom: 25px;
            background-color: #ff5722;  /* Orange color */
            color: white;
            font-size: 30px;
            width: 75px;
            height: 75px;
            border-radius: 50%;
            border: none;
            cursor: pointer;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
            transition: transform 0.3s ease, background-color 0.3s ease, box-shadow 0.3s ease;
        }

        /* Hover effect on capture button */
        .st-emotion-cache-uv03jj.e19i1xpo1 button:hover {
            background-color: #e64a19; /* Darker orange */
            transform: scale(1.15);
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.5);
        }

        /* Active effect when button is clicked */
        .st-emotion-cache-uv03jj.e19i1xpo1 button:active {
            transform: scale(0.95);
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.2);
        }

        /* Animation for the captured image */
        .stImage {
            margin-top: 20px;
            border-radius: 15px;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
            transition: all 0.4s ease-in-out;
            transform: scale(0.9);
            opacity: 0;
            animation: zoomIn 0.6s ease-out forwards;
            max-width: 100%;
            height: auto;
        }

        /* Keyframes for zoom-in effect */
        @keyframes zoomIn {
            0% {
                transform: scale(0.9);
                opacity: 0;
            }
            100% {
                transform: scale(1);
                opacity: 1;
            }
        }

        /* Fade-in animation for text instructions */
        .stTitle {
            font-size: 32px;
            font-weight: bold;
            color: white;
            position: absolute;
            top: 10%;
            width: 100%;
            text-align: center;
            opacity: 0;
            animation: fadeIn 1s ease-in forwards;
        }

        @keyframes fadeIn {
            0% {
                opacity: 0;
            }
            100% {
                opacity: 1;
            }
        }

        .stText {
            font-size: 18px;
            color: white;
            position: absolute;
            top: 80%;
            width: 100%;
            text-align: center;
            opacity: 0;
            animation: fadeInText 1.2s ease-in forwards;
        }

        /* Fade-in animation for instructions text */
        @keyframes fadeInText {
            0% {
                opacity: 0;
            }
            100% {
                opacity: 1;
            }
        }

        /* Responsive design for mobile screens */
        @media screen and (max-width: 768px) {
            /* Increase camera size for mobile screens */
            .st-emotion-cache-uv03jj.e19i1xpo1 {
                height: 70vh; /* Reduce height to give more space to the camera */
            }

            /* Adjust button size for smaller screens */
            .st-emotion-cache-uv03jj.e19i1xpo1 button {
                width: 80px;
                height: 80px;
                font-size: 32px;
            }

            .stImage {
                margin-top: 15px;
                width: 90%;
            }

            .stTitle {
                font-size: 24px;
            }

            .stText {
                font-size: 16px;
                top: 75%;
            }
        }

        /* Additional responsive adjustments for feature phones (Jio Phone, etc.) */
        @media screen and (max-width: 480px) {
            /* Increase camera size further for feature phones */
            .st-emotion-cache-uv03jj.e19i1xpo1 {
                height: 60vh; /* Further reduce height for better camera view */
            }

            /* Adjust button size for feature phones */
            .st-emotion-cache-uv03jj.e19i1xpo1 button {
                width: 70px;
                height: 70px;
                font-size: 28px;
            }

            .stImage {
                margin-top: 10px;
                width: 90%;
            }

            .stTitle {
                font-size: 20px;
            }

            .stText {
                font-size: 14px;
                top: 65%;
            }
        }

    

        </style>
    """, unsafe_allow_html=True)

    st.markdown(
    """
    <style>
    
    .progress-container {
        width: 100%;
        background-color: #e0e0e0;
        border-radius: 5px;
        overflow: hidden;
        position: relative;
    }
    .progress-bar {
        height: 30px;
        background-color: #4CAF50;
        width: 0;
        border-radius: 5px;
        animation: progress-animation 2s ease-in-out forwards;
    }
    @keyframes progress-animation {
        0% { width: 0; }
        100% { width: 100%; }
    }
    .progress-text {
        position: absolute;
        width: 100%;
        text-align: center;
        color: white;
        font-weight: bold;
        line-height: 30px; /* Center text vertically */
    }
    </style>
    """,
    unsafe_allow_html=True
)

    # Custom CSS for ring the background

    # Options for scanning or uploading
    image_input_method = st.radio(
        "Choose an option to provide the image:", ("Upload Image", "Scan Image")
    )

    test_image = None

    if image_input_method == "Upload Image":
        test_image = st.file_uploader("Choose an Image:", type=["jpg", "png", "jpeg"])

    elif image_input_method == "Scan Image":
        st.info("Use your webcam to capture an image.")
        camera_image = st.camera_input("Take a picture")
        if camera_image:
            test_image = camera_image


    # Plant selection dropdown
    plant_type = st.selectbox(
        "Select the plant type:",
        ["Apple", "Blueberry", "Cherry", "Corn (maize)", "Grape", "Orange", "Peach", "Pepper (bell)", "Potato", "Raspberry", "Soybean", "Squash", "Strawberry", "Tomato", "Other"]
    )

    if test_image:
        st.image(test_image, use_container_width=True, caption="Uploaded Plant Image")

        if st.button("Analyze Plant"):
            if plant_type == "Other":
                # First, verify the uploaded image appears to be a plant leaf.
                if not is_plant_image(test_image):
                    img_type = identify_image_type(test_image)
                    msg = f"This image appears to be: {img_type}" if img_type else "This image does not appear to be a plant leaf."
                    st.warning(msg)
                    st.stop()

                # Direct LLM analysis for unknown plants (returns plant_name, disease_name, analysis_text, confidence)
                plant_name, disease_name, analysis_text, confidence = analyze_unknown_plant_with_llm(test_image)
                
                if plant_name and analysis_text:
                    st.success(f"🔍 Plant Analysis Complete!")
                    st.snow()

                    # Show concise summary card for Plant and Disease
                    st.markdown(
                        f'<div class="insight-box"><h3>📝 Summary</h3>'
                        f'<p><b>Plant:</b> {plant_name}</p>'
                        f'<p><b>Disease/Issue:</b> {disease_name}</p>'
                        f'<p><b>Confidence:</b> {confidence}%</p>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    # Display confidence and caution if needed
                    if confidence < 90:
                        st.warning(f"""
                        ⚠️ **Caution: Low Confidence Analysis (Confidence: {confidence}%)**
                        
                        The AI analysis has a confidence level below 90%. For a more accurate diagnosis, we strongly recommend:
                        - Consulting with a local agricultural expert.
                        - Taking the plant sample to a nearby agricultural lab for testing.
                        - Providing clearer, well-lit images for a better analysis.
                        """)
                    else:
                        st.info(f"✅ High Confidence Analysis (Confidence: {confidence}%)")
                    
                    # Display the comprehensive analysis from the LLM
                    st.markdown(f'<div class="insight-box"><h3>🌿 AI Plant Analysis</h3><div style="white-space: pre-line;">{analysis_text}</div></div>', unsafe_allow_html=True)

                    # If a disease is detected, generate actionable insights (Cause, Prevention, Cure)
                    dn_lower = (disease_name or "").strip().lower()
                    if dn_lower and dn_lower not in ["healthy", "unknown", "none"]:
                        try:
                            insight_prompt_other = f"""
                            Analyze the following plant disease data and provide comprehensive insights, including causes, natural remedies, and prevention strategies.

                            Context:
                            - Disease Name: {disease_name}
                            - Affected Plant: {plant_name}

                            Task:
                            1. Disease Cause:
                               - Briefly explain potential causes in bullet points using simple and easy-to-understand language.

                            2. Natural Cures:
                               - Suggest natural, organic, or traditional remedies to cure the disease in bullet points.
                               - Emphasize eco-friendly and sustainable methods, such as natural sprays, companion planting, or homemade remedies.

                            3. Cure Recommendations:
                               - If natural remedies are insufficient, provide actionable solutions using fertilizers.
                               - Prioritize non-chemical fertilizers. If necessary, recommend chemical fertilizers as a last resort.

                            4. Preventative Measures:
                               - Provide straightforward, actionable suggestions to prevent the disease in the future using natural methods wherever possible.

                            5. Recommended Fertilizers:
                               - List the names of both natural and chemical fertilizers (if required) suitable for addressing this particular disease.

                            Additional Note:
                            - Include any other helpful tips for better plant care, sustainable practices, or disease management in 2-3 sentences.
                            """

                            if model_generative:
                                # First attempt
                                try:
                                    resp_other = try_generate_content(insight_prompt_other)
                                except exceptions.ResourceExhausted:
                                    # Short backoff and retry once
                                    time.sleep(2)
                                    resp_other = try_generate_content(insight_prompt_other)

                                insights_other = resp_other.candidates[0].content.parts[0].text.strip()
                                st.markdown(f'<div class="insight-box"><h3>🧪 Disease Insights</h3><div style="white-space: pre-line;">{insights_other}</div></div>', unsafe_allow_html=True)
                        except Exception:
                            # Offline generic fallback to ensure the user still gets help
                            generic_insights = f"""
                            Disease: {disease_name}

                            Causes
                            - Overwatering or poor drainage can stress leaves.
                            - Nutrient imbalance or deficiency.
                            - Fungal or bacterial pathogens favored by humidity.
                            - Pests causing wounds that invite infection.

                            Natural Cures
                            - Remove and dispose of heavily infected leaves (do not compost).
                            - Improve airflow: prune crowded foliage and avoid leaf wetting.
                            - Apply neem oil or baking soda spray (1 tsp baking soda + few drops mild soap in 1 liter water) weekly on affected leaves.
                            - Use compost tea or Trichoderma-based bio-fungicide as a preventive spray.

                            Cure Recommendations
                            - If symptoms progress, use a labeled fungicide for {plant_name} and this disease. Follow local agricultural guidelines.
                            - Rotate actives to avoid resistance. Spot-treat first and monitor response.

                            Preventative Measures
                            - Water at soil level, early morning; avoid wet leaves overnight.
                            - Ensure well-drained soil and balanced NPK fertilization.
                            - Sanitize tools; remove plant debris from around the plant.

                            Recommended Fertilizers
                            - Organic: well-aged compost, seaweed extract.
                            - If required: a balanced NPK (e.g., 10-10-10) at recommended dose for {plant_name}; avoid over-fertilization.
                            """
                            st.markdown(f'<div class="insight-box"><h3>🧪 Disease Insights</h3><div style="white-space: pre-line;">{generic_insights}</div></div>', unsafe_allow_html=True)
                else:
                    st.warning("Be patient.....")
            else:
                # Original flow for predefined plant types
                is_plant_type_valid = validate_image_with_llm(test_image, plant_type)
                if is_plant_type_valid:
                    # Run the disease model first
                    result_index, predicted_plant = model_prediction(test_image, plant_type)
                    
                    # Now, check if the disease model agreed with the plant type
                    if result_index is not None:
                        # If both models agree on the plant type, show the success message
                        ## st.success(f"✅ AI confirmed the image is a **{plant_type}** leaf. Now double-checking the disease...")
                        st.snow()

                        # Reading Labels
                        class_name = {
                        "Apple": ["Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy"],
                        "Blueberry": ["Blueberry___healthy"],
                        "Cherry": ["Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy"],
                        "Corn (maize)": ["Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy"],
                        "Grape": ["Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy"],
                        "Orange": ["Orange___Haunglongbing_(Citrus_greening)"],
                        "Peach": ["Peach___Bacterial_spot", "Peach___healthy"],
                        "Pepper (bell)": ["Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy"],
                        "Potato": ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"],
                        "Raspberry": ["Raspberry___healthy"],
                        "Soybean": ["Soybean___healthy"],
                        "Squash": ["Squash___Powdery_mildew"],
                        "Strawberry": ["Strawberry___Leaf_scorch", "Strawberry___healthy"],
                        "Tomato": ["Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy"]
                    }

                    # Extract predicted disease name
                    disease_name_with_plant = class_name[plant_type][result_index]
                    disease_name = disease_name_with_plant.split("___")[1] if "___" in disease_name_with_plant else disease_name_with_plant

                    # Show final diagnosis from the model (after plant-type validation)
                    st.success(f"🔍 Diagnosis: **{disease_name.replace('_', ' ')}**")
   
                        

                     
                    try:
                        # Generate insights based on whether the plant is healthy or diseased
                        if disease_name == "healthy":
                            insights_text = f"""
                            Your <b>{plant_type}</b> plant is in great health! Here are some tips to maintain its health:<br>
                            - <b>Watering:</b> Ensure regular watering but avoid overwatering.<br>
                            - <b>Sunlight:</b> Provide the appropriate amount of sunlight.<br>
                            - <b>Soil Nutrition:</b> Use compost or organic fertilizers.<br>
                            - <b>Pest Prevention:</b> Monitor for pests and use eco-friendly methods.<br>
                            - <b>Plant Health Monitoring:</b> Use Eco Vision AI regularly to monitor for any signs of plant diseases and take timely action.
                            """
                            # Directly passing insights_text to st.markdown
                            st.markdown(f'<div class="insight-box"><h3>Few Tips</h3><p>{insights_text}</p></div>', unsafe_allow_html=True)
                        else:
                            # Generate detailed disease insights based on plant disease
                            insight_prompt = f"""
                            Analyze the following plant disease data and provide comprehensive insights, including causes, natural remedies, and prevention strategies.

                            **Context:**
                            - Disease Name: {disease_name}
                            - Affected Plant: {plant_type}

                            **Task:**
                            1. **Disease Cause:** 
                            - Briefly explain potential causes in bullet points using simple and easy-to-understand language.

                            2. **Natural Cures:** 
                            - Suggest natural, organic, or traditional remedies to cure the disease in bullet points. 
                            - Emphasize eco-friendly and sustainable methods, such as natural sprays, companion planting, or homemade remedies.

                            3. **Cure Recommendations:** 
                            - If natural remedies are insufficient, provide actionable solutions using fertilizers. 
                            - Prioritize non-chemical fertilizers. If necessary, recommend chemical fertilizers as a last resort.

                            4. **Preventative Measures:** 
                            - Provide straightforward, actionable suggestions to prevent the disease in the future using natural methods wherever possible.

                            5. **Recommended Fertilizers:** 
                            - List the names of both natural and chemical fertilizers (if required) suitable for addressing this particular disease.

                            **Additional Note:** 
                            Include any other helpful tips for better plant care, sustainable practices, or disease management in 2-3 sentences.
                            """



                            # Use generative model to generate insights (if applicable)
                            if model_generative:
                                response = try_generate_content(insight_prompt)
                                st.session_state.insights_text = response.candidates[0].content.parts[0].text.strip()
                            else:
                                insights_text = "No generative model configured for insights."
                            
                            st.markdown(f'<div class="insight-box"><h3>Disease Insights</h3><p>{st.session_state.insights_text}</p></div>', unsafe_allow_html=True)
                            st.markdown("""
                                <div class="fertilizer-shops-container">
                                    <h3>Nearby Fertilizer Shops:</h3>
                                    <div class="fertilizer-shop">
                                        <h4>Vyankatesh Krushi Kendra</h4>
                                        <img src="data:image/jpeg;base64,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" alt="Konkan Krushi Seva Kendra" style="width:150px; height:150px; margin-bottom:10px;">
                                        <p><strong>Distance:</strong> 9.1 km</p>
                                        <p><a href="https://www.google.com/maps/dir/20.8759211,77.7337622/Vyankatesh+Krushi+Kendra,+Cotton+Market+Rd,+square,+Amravati,+Maharashtra+444601/@20.8745748,77.7276659,15.72z/data=!4m9!4m8!1m1!4e1!1m5!1m1!1s0x3bd6a4a8f4420a07:0xb5ec2a574ee2059e!2m2!1d77.7549136!2d20.9328837?entry=ttu&g_ep=EgoyMDI1MDQxNi4xIKXMDSoJLDEwMjExNDU1SAFQAw%3D%3D" target="_blank">Get Directions</a></p>
                                    </div>
                                    <div class="fertilizer-shop">
                                        <h4>Kisan Center</h4>
                                        <img src="data:image/jpeg;base64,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">
                                        <p><strong>Distance:</strong> 19.7 km</p>
                                        <p><a href="https://www.google.com/maps/dir/20.8759211,77.7337622/KISAN+CENTER,+Cotton+Market+Rd,+Amravati,+Maharashtra+444601/@20.9069426,77.7175619,13z/data=!3m1!4b1!4m9!4m8!1m1!4e1!1m5!1m1!1s0x3bd6a5d6a1e2ad2d:0x92181deb33142066!2m2!1d77.7552765!2d20.932566?entry=ttu&g_ep=EgoyMDI1MDQxNi4xIKXMDSoJLDEwMjExNDU1SAFQAw%3D%3D" target="_blank">Get Directions</a></p>
                                    </div>
                                </div>
                            """, unsafe_allow_html=True)
                            st.markdown("""
                                <div class="fertilizer-shops-container">
                                    <div class="fertilizer-shop">
                                        <h4>Anand Krishi Kendra</h4>
                                        <img src="https://shop.plantix.net/en/assets/img/home/default_shop.jpg" alt="Bhumi Prayogshala" style="width:150px; height:150px; margin-bottom:10px;">
                                        <p><strong>Distance:</strong> 29.1 km</p>
                                        <p><a href="https://www.google.com/maps/dir/20.8759211,77.7337622/Anand+Krishi+Kendra+Badnera,+Nayi+Basti,+Badnera,+Maharashtra+444701/@20.8644973,77.7227501,15z/data=!3m1!4b1!4m9!4m8!1m1!4e1!1m5!1m1!1s0x3bd6babb3078596f:0x20c09c0d7a0a2793!2m2!1d77.7300682!2d20.8529054?entry=ttu&g_ep=EgoyMDI1MDQxNi4xIKXMDSoJLDEwMjExNDU1SAFQAw%3D%3D" target="_blank">Get Directions</a></p>   
                                    </div>
                                    <div class="fertilizer-shop">
                                        <h4>Lale Krushi Kendra</h4>
                                        <img src="data:image/jpeg;base64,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" alt="Bhumi Prayogshala" style="width:150px; height:150px; margin-bottom:10px;">
                                        <p><strong>Distance:</strong> 18.7 km</p>
                                        <p><a href="https://www.google.com/maps/dir/20.8759211,77.7337622/Lale+Krushi+Kendra,+Chatrapati+shivaji+maharaj+chouk,+Aathawadi+bazar,+Badnera,+Amravati,+Maharashtra+444701/@20.8643055,77.7227501,15z/data=!3m1!4b1!4m9!4m8!1m1!4e1!1m5!1m1!1s0x3bd6bbda11744cc9:0x6c2c28bc7a5f14d1!2m2!1d77.7303633!2d20.8526902?entry=ttu&g_ep=EgoyMDI1MDQxNi4xIKXMDSoJLDEwMjExNDU1SAFQAw%3D%3D" target="_blank">Get Directions</a></p>
                                    </div>
                                </div>
                            """, unsafe_allow_html=True)
                            st.markdown("""
                            <div class="fertilizer-shops-container">
                                <h3>Nearby Labs For Testing Soil :</h3>
                                <div class="fertilizer-shop">
                                    <h4>Bhumi Prayogshala</h4>
                                    <p><strong>Distance:</strong>  NA </p>
                                    <img src="https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcTUe_erA1_W40PvBYfHm1jisqWB8Ux0sqIrnw&s" alt="Bhumi Prayogshala" style="width:150px; height:150px; margin-bottom:10px;">
                                    <p><a href="https://www.google.com/maps/dir/20.8759211,77.7337622/Bhumi+Prayogshala,+A-70,+MIDC+Industrial+Area,+Amravati+MIDC,+Amravati,+Maharashtra+444607/@20.8885691,77.7283282,14z/data=!3m1!4b1!4m9!4m8!1m1!4e1!1m5!1m1!1s0x3bd6bb89672038c1:0xd18f37badb4139d!2m2!1d77.763443!2d20.9033995?entry=ttu&g_ep=EgoyMDI1MDQxNi4xIKXMDSoJLDEwMjExNDU1SAFQAw%3D%3D" target="_blank">Get Directions</a></p>
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                    except exceptions.ResourceExhausted:
                        st.warning(" Could not generate insights. Please try again in a moment.")
                    except Exception as e:
                        st.error(f"An error occurred while generating insights: {e}")
                else:
                    st.error(f"Model enable to identify disease. For an accurate diagnosis, please try a different, clearer photo of the plant leaf. or Show in regional agricultural labs.")

                # Handle invalid plant type validation
                if not is_plant_type_valid:
                    st.error(f"Image Mismatch:  '{plant_type}' leaf. Please upload a clear and valid image of a '{plant_type}' leaf ")
                # Button to trigger read aloud
                if st.button("Read Aloud"):
                    if st.session_state.insights_text:
                        # Reset stop event for fresh reading
                        st.session_state.stop_event.clear()
                        # Use multiprocessing to avoid event loop conflict
                        process = multiprocessing.Process(target=read_aloud_process, args=(st.session_state.insights_text, st.session_state.stop_event))
                        process.start()
                        st.session_state.reading_process = process  # Store process reference
                        st.success("Insight text is being read aloud!")
                    else:
                        st.warning("No insight text available.")

                # Button to stop the reading
                if st.button("Stop Reading"):
                    if 'reading_process' in st.session_state:
                        st.session_state.stop_event.set()  # Signal the process to stop
                        st.session_state.reading_process.terminate()  # Terminate the process
                        st.session_state.stop_event.clear()  # Reset the stop event for next time
                        st.success("Reading stopped!")
                    else:
                        st.warning("No reading process running.")
    

# Chat with Flora Page
elif app_mode == "CHAT WITH FLORA":
     
    st.markdown("""
        <style>
            .title {
                text-align: center;
                font-size: 3rem;
                color: #2e8b57;
                font-family: 'Arial', sans-serif;
                text-transform: uppercase;
                letter-spacing: 3px;
            }
            .chat-box {
                max-height: 400px;
                overflow-y: auto;
                padding: 20px;
                background-color: #f9f9f9;
                border-radius: 10px;
                box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
            }
            .message {
                padding: 10px;
                border-radius: 8px;
                margin-bottom: 10px;
                background-color: #66cc66;
                color: white;
                font-size: 1.2rem;
            }
            .message.bot {
                background-color:rgb(197, 243, 185);
                color: #333;
            }
            .input-container {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-top: 20px;
                padding: 10px;
                background-color: #fff;
                border-radius: 10px;
                box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
            }
            .input-field {
                width: 80%;
                padding: 10px;
                font-size: 1rem;
                border-radius: 8px;
                border: 1px solid #ccc;
                margin-right: 10px;
            }
            .button {
                padding: 12px 25px;
                font-size: 1.2rem;
                border-radius: 8px;
                background-color: #008080;
                color: white;
                border: none;
                cursor: pointer;
                box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
                transition: background-color 0.3s ease;
            }
            .button:hover {
                background-color:rgb(92, 107, 113);
            }
        </style>
    """, unsafe_allow_html=True)

    st.markdown('<h1 class="floravision-title">🌾 Eco Vision AI </h1>', unsafe_allow_html=True)
     
    # Create a container for the chat history (make it scrollable)
        # Function to handle user input
    def handle_input():
        user_message = st.session_state.temp_input.strip()
        
        if user_message:
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": user_message})

            # Construct conversation history for continuity
            conversation_history = "\n".join(
                [f"{msg['role'].capitalize()}: {msg['content']}" for msg in st.session_state.messages]
            )

            # Input text for Gemini
            input_text = FLORA_PROMPT + "\n\n" + conversation_history + "\nBot:"

            # Generate Gemini response
            if model_generative:
                response = try_generate_content(input_text)
                # Extract response text properly
                response_text = response.text if hasattr(response, "text") else "I'm not sure how to respond."
            else:
                response_text = "AI features are unavailable. Set a Gemini API key in Secrets to enable chat."

            # Add Flora's response to chat history
            st.session_state.messages.append({"role": "bot", "content": response_text})

            # Clear input field
            st.session_state.temp_input = ""

    # Chat container
    chat_container = st.container()

    with chat_container:
        # Display chat messages
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f"<div class='message'>{message['content']}</div>", unsafe_allow_html=True)
            elif message["role"] == "bot":
                st.markdown(f"<div class='message bot'>{message['content']}</div>", unsafe_allow_html=True)

    # Buttons layout: Microphone and Send
    col1, col2 = st.columns([0.1, 0.9])  # Small column for mic button, larger for Send

    # Microphone button
    with col1:
        if st.button("🎤"):  # Mic icon
            pyautogui.hotkey("win", "h")

    # Input field and Send button
    with col2:
        user_input = st.text_input(
            "You:",
            key="temp_input",  # Corrected key
            placeholder="Ask me anything about plants!",
            label_visibility="collapsed",
            on_change=handle_input  # Triggered when Enter is pressed
        )

        if st.button("Send"):
            handle_input()  # Process input manually
elif app_mode == "TUTORIAL VIDEO":


    # Header
    st.markdown("<h1> Eco Vision AI - Tutorial Videos</h1>", unsafe_allow_html=True)
    st.markdown("""
    <p>
    Welcome to the Tutorial Videos
    Welcome to the <strong>Tutorial Videos</strong>
    </p>
    """, unsafe_allow_html=True)
    st.markdown("<hr />", unsafe_allow_html=True)

    # List of videos with details
    videos =[ 
        
        {"image": "static/image6.jpg", "title": "Advance Israel Agriculture Technique", "duration": "06:53", "video_url": "https://youtu.be/jdtP1VUGFmA?si=oi8E7IWS2hCgm0KM"},
        {"image": "static/image7.jpg", "title": "7 technologies used in Isreael", "duration": "02:50", "video_url": "https://youtu.be/v1DT4yvxpMw?si=Vrv8bUA82qAIB575 "},
        {"image": "static/image8.jpg", "title": "Innovative agriculture in Israel", "duration": "23:05", "video_url": "https://youtu.be/gMua6elTmHg?si=6Sa2a4jiKq24K1_U"},
        {"image": "static/image9.jpg", "title": "Hydrophonic Farming in Israel ", "duration": "08:05", "video_url": "https://youtu.be/mV4DyeSg0P0?si=oZT6EE0M_wZ4N7nS"},
        {"image": "static/image10.jpg", "title": "Transform of the desert land of israel in agricultural", "duration": "17:10", "video_url": "https://youtu.be/JDjkGGQg9Ko?si=5nF-gp-CRoRZPGyB"},
        {"image": "static/image1.jpg", "title": "Insecticide Formulation", "duration": "29:33", "video_url": "https://youtu.be/pUWRsG-4cdY?si=t_tKjPBsyOb5f2hc"},
        {"image": "static/image2.jpg", "title": "How to control plant diseases", "duration": "9:23", "video_url": "https://youtu.be/WSLzV6Qh44Q?si=dXAUsofxaMkvlMDT"},
        {"image": "static/image3.jpg", "title": "All Crop Solution- Pesticide , Insecticide , Miticide so on ..", "duration": "27:07", "video_url": "https://youtu.be/Saip4YcQLOQ?si=Z56_bQrG0KEOzIYq"},
        {"image": "static/image4.jpg", "title": "Organic Farming Secrets ", "duration": "13:15", "video_url": "https://youtu.be/HgPt61uRs20?si=4slH1amovSupAJl0"},
        {"image": "static/image5.jpg", "title": "Plant Nutrition DAP , Urea  ", "duration": "11:53", "video_url": "https://youtu.be/7_JUYbHQXb8?si=xYk7JwBYWrFYhjQe"}
    ]

    # Display videos with CSS effects
    for idx, video in enumerate(videos):
        st.markdown("<hr />", unsafe_allow_html=True)
        col1, col2 = st.columns([1, 3])

        with col1:
            st.image(video["image"], caption=video["title"], use_container_width=True)

        with col2:
            st.markdown(f"<h3 style='color: #4CAF50;'>{video['title']}</h3>", unsafe_allow_html=True)
            st.text(f"⏱ Duration: {video['duration']}")
            st.markdown(f"""
            <a href="{video['video_url']}" target="_blank">
                <button class="button">▶ Watch: {video['title']}</button>
            </a>
            """, unsafe_allow_html=True)
    

# About Page
elif app_mode == "ABOUT":
    st.markdown('<h1 class="floravision-title">🌾 Eco Vision AI </h1>', unsafe_allow_html=True)
    st.markdown("""
        <div class="about-container" style="background: linear-gradient(to bottom, #f1f1f1, #e1f7d5); padding: 20px; border-radius: 15px;">
            <h1 style="text-align: center; color: #2e8b57; font-size: 3rem; font-family: 'Arial', sans-serif; text-transform: uppercase; letter-spacing: 3px; animation: fadeIn 2s ease-in-out;">
                About Eco Vision AI
            </h1>
            <p style="font-size: 1.5rem; text-align: center; color: #555; font-style: italic; animation: fadeIn 2s ease-in-out;">
                <em>"Empowering farmers with the vision to see the future of agriculture."</em>
            </p>
            <div style="max-width: 1000px; margin: 0 auto; padding: 20px; animation: slideUp 1.5s ease-in-out;">
                <p style="font-size: 1.2rem; text-align: justify; color: #333; line-height: 1.6;">
                    <strong>Eco Vision AI</strong> is a revolutionary plant disease detection system designed to empower farmers with cutting-edge artificial intelligence. 
                    Leveraging the power of machine learning, the application enables early diagnosis of plant diseases, helping farmers make informed decisions 
                    to protect their crops and ensure sustainable agricultural practices.
                </p>
                <p style="font-size: 1.2rem; text-align: justify; color: #333; line-height: 1.6;">
                    With an intuitive interface, Eco Vision AI quickly identifies diseases and offers actionable insights and recommendations to combat them. 
                    This system not only helps improve plant health but also contributes to optimizing agricultural productivity, ensuring that crops 
                    grow in a more sustainable and eco-friendly manner.
                </p>
                <p style="font-size: 1.2rem; text-align: justify; color: #333; line-height: 1.6;">
                    <strong>Inspiration:</strong> The idea behind Eco Vision AI is to uplift Indian farmers, enabling them to overcome challenges in crop management. 
                    By providing easy access to expert-level disease diagnosis and prevention tips, the application supports farmers in rural India who may have limited access 
                    to agricultural extension services. Through technology, we aim to make farming more efficient and less dependent on external resources, 
                    fostering a more self-sufficient and empowered agricultural community.
                </p>
                <p style="font-size: 1.2rem; text-align: justify; color: #333; line-height: 1.6;">
                    <b>A Crisis in Indian Agriculture:</b>
                    Every day, farmers in India face the overwhelming burden of crop diseases that threaten their livelihoods. Plant diseases, such as blight, rust, and powdery mildew, 
                    can devastate entire crops, leading to substantial financial losses. Sadly, many farmers resort to extreme measures, with a rising number of suicides due to crop failures and 
                    mounting debts.
                </p>
                <p style="font-size: 1.2rem; text-align: justify; color: #333; line-height: 1.6;">
                    <b> The consequences are dire:</b> crop yields continue to decline, while the mental and emotional toll on farmers escalates. As plant diseases go undiagnosed or misdiagnosed, 
                    farmers struggle to take appropriate action in time, leading to further losses and frustration. This vicious cycle needs to be broken. Eco Vision AI aims to provide 
                    immediate, accessible solutions to farmers, helping them detect plant diseases early and restore hope to India's agricultural community.
                </p>
                <p style="font-size: 1.2rem; text-align: justify; color: #333; line-height: 1.6;">
                    Together, we can turn the tide on this crisis, offering farmers the tools they need to safeguard their crops and their futures. Eco Vision AI is more than just an 
                    app; it's a lifeline for Indian farmers striving for a better tomorrow.
                </p>
                <div style="text-align: center; animation: fadeIn 2s ease-in-out;">
                    <i style="font-size: 1.5rem; color:rgba(126, 214, 214, 0.77); font-weight: bold;">
                    Crafted with innovation & powered by passion
                    </i>
                </div>
            </div>
        </div>
        
        <style>
            @keyframes fadeIn {
                0% { opacity: 0; }
                100% { opacity: 1; }
            }
            @keyframes slideUp {
                0% { transform: translateY(50px); opacity: 0; }
                100% { transform: translateY(0); opacity: 1; }
            }
            @keyframes zoomIn {
                0% { transform: scale(0.8); opacity: 0; }
                100% { transform: scale(1); opacity: 1; }
            }
            .about-container {
                animation: fadeIn 2s ease-in-out;
            }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <style>
        .footer {
            background-color: #2e8b57;
            color: white;
            padding: 20px 0;
            text-align: center;
            font-family: 'Arial', sans-serif;
            border-top: 5px solid #006400;
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
        }
        .footer h4 {
            font-size: 1.5rem;
            margin-bottom: 10px;
        }
        .footer p {
            font-size: 1rem;
            margin-bottom: 5px;
        }
        .footer a {
            color: #ffffff;
            text-decoration: none;
            font-weight: bold;
            transition: color 0.3s ease;
        }
        .footer a:hover {
            color: #ffcc00;
        }
        .footer .social-icons {
            margin-top: 10px;
        }
        .footer .social-icons a {
            margin: 0 10px;
            font-size: 1.5rem;
        }
    </style>
""", unsafe_allow_html=True)
    
elif app_mode == "WEATHER":
    st.markdown(
        """
        <style>
        body {
            background-color: #f0fff0;
            color: #2f4f2f;
        }
        .stButton>button {
            background-color: #6B8E23 !important;
            color: white !important;
            border-radius: 5px !important;
        }
        .stMetric {
            background-color: #dfffe0;
            border-radius: 10px;
            padding: 10px;
        }
        .explanation-box {
            background-color: #eaf8e6;
            border: 2px solid #6B8E23;
            border-radius: 10px;
            padding: 15px;
            font-family: Arial, sans-serif;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Title and description
    st.title("🌾 Eco Vision - Weather")
    st.write("Get weather updates")

    # Load city dataset
    file = "worldcities.csv"
    data = pd.read_csv(file)

    # Set default values for Maharashtra and Amravati
    default_country = "India"  
    default_city = "Amravati"

    # UI for Country and City selection
    col1, col2 = st.columns(2)
    with col1:
        country = st.selectbox('🌎 Select a Country', sorted(data["country"].unique()), index=sorted(data["country"].unique()).index(default_country))
    with col2:
        city = st.selectbox(
            '🏙 Select a City', sorted(data[data["country"] == country]["city_ascii"]),
            index=sorted(data[data["country"] == country]["city_ascii"]).index(default_city)
        )

    # Get latitude and longitude
    selected_city_data = data[(data["country"] == country) & (data["city_ascii"] == city)]
    lat, lng = selected_city_data.iloc[0]["lat"], selected_city_data.iloc[0]["lng"]

    # Fetch Current Weather
    weather_api_url = f'https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lng}&current_weather=true'
    current_weather = requests.get(weather_api_url).json()["current_weather"]

    # Display current weather
    st.subheader("🌡 Current Weather")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Temperature", value=f"{current_weather['temperature']} °C")
    with col2:
        st.metric(label="Wind Speed", value=f"{current_weather['windspeed']} m/s")
    with col3:
        st.metric(label="Wind Direction", value=current_weather['winddirection'])

    # Fetch Hourly Weather Data
    forecast_api_url = f'https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lng}&hourly=temperature_2m,windspeed_10m,precipitation'
    forecast = requests.get(forecast_api_url).json()
    hourly_data = pd.DataFrame(forecast["hourly"])

     
    # Convert time to localized timezone
    tf = TimezoneFinder()
    timezone_str = tf.timezone_at(lat=lat, lng=lng)
    timezone_loc = pytz.timezone(timezone_str)
    hourly_data["time"] = pd.to_datetime(hourly_data["time"]) + timezone_loc.utcoffset(datetime.now())

    # Visualizations
    st.subheader("📊 Weather Forecast")
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Add Temperature line
    fig.add_trace(
        go.Scatter(
            x=hourly_data["time"],
            y=hourly_data["temperature_2m"],
            name="🌡 Temperature",
            mode="markers+lines",
            marker=dict(color="green", size=10, symbol="circle"),
            line=dict(color="green"),
        ),
        secondary_y=False,
    )

    # Add Wind Speed line
    fig.add_trace(
        go.Scatter(
            x=hourly_data["time"],
            y=hourly_data["windspeed_10m"],
            name="🍃 Wind Speed",
            mode="markers+lines",
            marker=dict(color="#90EE90", size=10, symbol="triangle-up"),
            line=dict(color="#90EE90"),
        ),
        secondary_y=True,
    )

    # Add Precipitation Bar
    fig.add_trace(
        go.Bar(
            x=hourly_data["time"],
            y=hourly_data["precipitation"],
            name="💧 Precipitation",
            marker_color="blue",
        ),
        secondary_y=False,
    )

    fig.update_layout(
        xaxis_title="Time",
        yaxis_title="Temperature (°C) / Precipitation (mm)",
        yaxis2=dict(title="Wind Speed (m/s)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.1, x=0.5, xanchor="center"),
        margin=dict(l=20, r=20, t=50, b=20),
        font=dict(size=14),
    )

    st.plotly_chart(fig, use_container_width=True)

    insight_prompt1 = f"""Weather Data and Farming Tips:

    **Current Temperature:** {current_weather['temperature']} °C<br>
    **Current Wind Speed:** {current_weather['windspeed']} m/s<br>
    **Current Wind Direction:** {current_weather['winddirection']}°<br>
    **Hourly Forecast:** (Temperature, Wind Speed, Precipitation , Rain): {hourly_data}<br>


    **Task:** Deliver concise and actionable insights to help farmers plan effectively.

    **For Farmers:**
    
    - Provide tips on irrigation, planting, or harvesting based on temperature and precipitation trends.
    - Suggest protective measures for crops and livestock during high winds or extreme weather.
    - Recommend whether this is a suitable time for pesticide spraying based on wind speed, precipitation, and temperature.
    - Advise on the optimal times for applying fertilizers or pesticides considering weather conditions.
    - Focus on delivering practical, actionable advice that aligns with the current and forecasted weather. """  

    insights_text1 = "⚠ No generative model configured for weather insights."
    if model_generative:
        response = try_generate_content(insight_prompt1)
        insights_text1 = response.candidates[0].content.parts[0].text.strip()
    
    st.markdown(f'<div class="explanation-box"><h3>Recommendations Based on the Weather :</h3><p>{insights_text1}</p></div>', unsafe_allow_html=True)
    
     
    
    # Map Display
    st.subheader("🗺 City Location")
    m = folium.Map(location=[lat, lng], zoom_start=8, tiles="cartodbpositron")
    folium.Marker(
        [lat, lng],
        popup=f"{city}, {country}",
        tooltip=f"📍 {city}",
        icon=folium.Icon(color="green", icon="cloud"),
    ).add_to(m)
    folium.CircleMarker(
        [lat, lng],
        radius=10,
        color="green",
        fill=True,
        fill_color="#90EE90",
        fill_opacity=0.7,
    ).add_to(m)

    # Display map
    folium_static(m, height=500)

    # Footer
    st.success("Crafted with innovation & powered by passion")


elif app_mode == "INPUT SYMPTOMS":

    from html import escape

    # Expanded dictionary of plants with their symptoms and diseases

    st.markdown("""
        <style>
                .insight-box {
                background-color: #ecf0f1;
                border: 2px solid #bdc3c7;
                padding: 20px;
                border-radius: 8px;
                margin-top: 20px;
                box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);
            }
            .insight-box h3 {
                color: #16a085;
                font-size: 24px;
                margin-bottom: 10px;
            }
            .insight-box p {
                font-size: 16px;
                color: #34495e;
            }
              
        </style>""",
        unsafe_allow_html=True,
        )

    plant_diseases = {
        "Tomato": {
            "Early Blight": {
                "symptoms": [
                    "Yellow spots", "Brown lesions", "Concentric rings on leaves",
                    "Leaf wilting", "Dark spots on stems"
                ],
                "images": [
                    "https://cdn.mos.cms.futurecdn.net/sJKG3H4McZPhF8Wg6EK6PW-1024-80.jpg.webp",
                    "https://tse1.mm.bing.net/th?id=OIP.zS3FY1QMQBTS4EjsKpn6wwHaJ4&w=474&h=474&c=7",
                    "https://tse2.mm.bing.net/th?id=OIP.lktUIjgyPk6ygS0OmIFIGAHaI4&w=474&h=474&c=7",
                    "https://dev.mos.cms.futurecdn.net/T9D4NzzqxvqDoWNPNgRHXo.jpg",
                    "https://tse2.mm.bing.net/th?id=OIP.CWCpDB4VOx4F9LHl69grNwHaFj&w=355&h=355&c=7"
                ],
            },
            "Fusarium Wilt": {
                "symptoms": [
                    "Wilting", "Yellowing leaves", "Stunted growth",
                    "Brown streaks in stems", "Leaf drop"
                ],
                "images": [
                    "https://tse2.mm.bing.net/th?id=OIP.30sUJagiuc_KPPqH172GrQAAAA&w=474&h=474&c=7",
                    "https://tse3.mm.bing.net/th?id=OIP.QyWdopedVvhQX26-zz9USwHaJ4&w=474&h=474&c=7",
                    "https://tse2.mm.bing.net/th?id=OIP.z7hU0pjIV6xH-F-aJn7e5QHaJh&w=474&h=474&c=7",
                    "https://tse4.mm.bing.net/th?id=OIP.QLAnjPmNRfy8vIzxculOjQHaJ3&w=474&h=474&c=7",
                    "https://tse2.mm.bing.net/th?id=OIP.TNowLQHcn9fT1e1l_4MhLQHaE8&w=316&h=316&c=7"
                ],
            },
            "Tomato Leaf Curl Virus": {
                "symptoms": [
                    "Leaf curl", "Yellowing of leaves", "Stunted plant growth",
                    "Upward curling leaves", "Reduced fruit production"
                ],
                "images": [
                    "https://tse2.mm.bing.net/th?id=OIP.EIzfAyPpFqWAH-o30XtaqQHaJ3&w=474&h=474&c=7",
                    "https://tse1.mm.bing.net/th?id=OIP._8xIAzWVOQlCtjgFojBavAHaLF&w=474&h=474&c=7",
                    "https://tse3.mm.bing.net/th?id=OIP.ncRHQkrVc9pr9yZMadioFwHaJ3&w=474&h=474&c=7",
                    "https://tse2.mm.bing.net/th?id=OIP.EIzfAyPpFqWAH-o30XtaqQHaJ3&w=474&h=474&c=7",
                    "https://tse3.mm.bing.net/th?id=OIP.Fb3dosiz96BmTy0z28hSTgHaJ4&w=474&h=474&c=7"
                ],
            },
            "Septoria Leaf Spot": {
                "symptoms": [
                    "Brown lesions", "Small circular spots",
                    "Yellow halos around spots", "Premature leaf drop"
                ],
                "images": [
                    "https://tse1.mm.bing.net/th?id=OIP.zS3FY1QMQBTS4EjsKpn6wwHaJ4&w=474&h=474&c=7",
                    "https://tse3.mm.bing.net/th?id=OIP.1jqyulc8pIxxAyWiJ83EUQHaJ3&w=474&h=474&c=7",
                    "https://tse1.mm.bing.net/th?id=OIP.S4lXowymdYSmhucCAdTJyQHaNK&w=474&h=474&c=7",
                    "https://tse3.mm.bing.net/th?id=OIP.vI2MzjWFuj76HWaPZG1VkQHaJ4&w=474&h=474&c=7"
                ],
            },
            "Bacterial Wilt": {
                "symptoms": [
                    "Yellowing veins", "Wilting during the day",
                    "Dark discoloration in stems", "Rapid plant death"
                ],
                "images": [
                    "https://tse4.mm.bing.net/th?id=OIP.nFNCsIzr2_v3SQkxARZ7BAAAAA&w=400&h=400&c=7",
                    "https://tse4.mm.bing.net/th?id=OIP.gU5rPm6LGhV7RlXQUC56RgHaE8&w=316&h=316&c=7",
                    "https://tse4.mm.bing.net/th?id=OIP.UfzzM7vXaWOVlOLpSbb7tAHaFj&w=355&h=355&c=7",
                    "https://tse3.mm.bing.net/th?id=OIP.KEUWu68RVlN7VrS5S029TAHaEK&w=266&h=266&c=7"
                ],
            },
            "Powdery Mildew": {
                "symptoms": [
                    "White powder on leaves", "Dry leaves", "Fungal growth on stems"
                ],
                "images": [
                    "https://tse1.mm.bing.net/th?id=OIP.KnfF5OL5kO9gpw-4PUk-gAHaFB&w=321&h=321&c=7",
                    "https://tse3.mm.bing.net/th?id=OIP.XCSMKww2Rpb-2XNUig4NEwHaE8&w=316&h=316&c=7",
                    "https://tse2.mm.bing.net/th?id=OIP.ZHMI27rCzZXm2mNGQ4TbswHaEK&w=266&h=266&c=7"
                ],
            },
            "Anthracnose": {
                "symptoms": [
                    "Black mold on fruit", "Sunken dark lesions on fruit",
                    "Rotting fruit", "Discoloration of leaves"
                ],
                "images": [
                    "https://tse2.mm.bing.net/th?id=OIP.zeCohaJuE3OFJYGD3_7t_QHaE6&w=314&h=314&c=7",
                    "https://tse1.mm.bing.net/th?id=OIP.fqgVvzxCr-y0lfBMTMMttAHaFj&w=355&h=355&c=7",
                    "https://tse3.mm.bing.net/th?id=OIP.9OgNRUPzmBRreppdSw_xIwHaFv&w=367&h=367&c=7",
                    "https://tse1.mm.bing.net/th?id=OIP.445HeLkL3nJBICWdTKUihAHaJ4&w=474&h=474&c=7"
                ],
            },
            "Late Blight": {
                "symptoms": [
                    "Blotches on leaves", "Water-soaked lesions",
                    "White fungal growth on undersides", "Dark brown patches on fruit"
                ],
                "images": [
                    "https://tse4.mm.bing.net/th?id=OIP.F60G0_g-RQG-FimV6edSaAHaE8&w=316&h=316&c=7",
                    "https://tse3.mm.bing.net/th?id=OIP.LWQsxLZhXBlD3-PgkiEtSAHaFj&w=355&h=355&c=7",
                    "https://tse2.mm.bing.net/th?id=OIP.9_WY-jPs3gUNx-1cAjMe6AHaFj&w=355&h=355&c=7",
                    "https://tse4.mm.bing.net/th?id=OIP.bzLDoQCfS135nrP45GRM_gHaFF&w=325&h=325&c=7"
                ],
            },
        },
        "Potato": {
            "Late Blight": {
                "symptoms": [
                    "Brown spots", "Water-soaked lesions",
                    "Dark blight patches", "White fungal growth", "Tubers rotting"
                ],
                "images": [
                    "https://chatgpt.com/c/67845e1b-ebe0-8009-a13a-12e157259ca2",
                    "https://chatgpt.com/c/67845e1b-ebe0-8009-a13a-12e157259ca2potato",
                    "https://tse1.mm.bing.net/th?id=OIP.OmqByoKWmTCM4P0sF_5W9QHaGL&w=395&h=395&c=7",
                    "https://tse4.mm.bing.net/th?id=OIP.lej0MzFQjEUWb_8PU-m5TgHaDz&w=243&h=243&c=7",
                    "https://tse1.mm.bing.net/th?id=OIP.TTjjlOvGfnBKcftzgrcNPgHaFj&w=355&h=355&c=7"
                ],
            },
            "Potato Virus Y": {
                "symptoms": [
                    "Yellowing leaves", "Mosaic patterns on leaves",
                    "Leaf crinkling", "Stunted plant growth", "Reduced tuber yield"
                ],
                "images": [
                    "https://example.com/potato_virus_y_yellowing.jpg",
                    "https://example.com/potato_virus_y_mosaic_patterns.jpg",
                    "https://example.com/potato_virus_y_leaf_crinkling.jpg",
                    "https://example.com/potato_virus_y_stunted_growth.jpg",
                    "https://example.com/potato_virus_y_reduced_tuber.jpg"
                ],
            },
            "Black Scurf": {
                "symptoms": [
                    "Black spots on tubers", "Roughened tuber skin",
                    "Stunted plant growth", "Dark lesions on stems"
                ],
                "images": [
                    "https://example.com/potato_black_scurf_black_spots.jpg",
                    "https://example.com/potato_black_scurf_rough_skin.jpg",
                    "https://example.com/potato_black_scurf_stunted_growth.jpg",
                    "https://example.com/potato_black_scurf_dark_lesions.jpg"
                ],
            },
            "Aphid Infestation": {
                "symptoms": [
                    "Curling leaves", "Yellowing leaves",
                    "Sticky residue on leaves", "Presence of aphids"
                ],
                "images": [
                    "https://example.com/potato_aphid_infestation_curling_leaves.jpg",
                    "https://example.com/potato_aphid_infestation_yellowing.jpg",
                    "https://example.com/potato_aphid_infestation_sticky_residue.jpg",
                    "https://example.com/potato_aphid_infestation_aphids.jpg"
                ],
            },
            "Bacterial Soft Rot": {
                "symptoms": [
                    "Soft rotting tubers", "Foul smell",
                    "Watery tubers", "Darkened tissue inside tubers"
                ],
                "images": [
                    "https://example.com/potato_bacterial_soft_rot_soft_rotting.jpg",
                    "https://example.com/potato_bacterial_soft_rot_foul_smell.jpg",
                    "https://example.com/potato_bacterial_soft_rot_watery_tubers.jpg",
                    "https://example.com/potato_bacterial_soft_rot_dark_tissue.jpg"
                ],
            },
            "Powdery Mildew": {
                "symptoms": [
                    "White fungal growth on leaves", "Powdery patches",
                    "Leaf discoloration", "Drying and falling leaves"
                ],
                "images": [
                    "https://example.com/potato_powdery_mildew_white_growth.jpg",
                    "https://example.com/potato_powdery_mildew_powdery_patches.jpg",
                    "https://example.com/potato_powdery_mildew_leaf_discoloration.jpg",
                    "https://example.com/potato_powdery_mildew_drying_falling.jpg"
                ],
            },
            "Verticillium Wilt": {
                "symptoms": [
                    "Wilting plants", "Yellowing lower leaves",
                    "Dark streaks in stems", "Reduced tuber size"
                ],
                "images": [
                    "https://example.com/potato_verticillium_wilt_wilting_plants.jpg",
                    "https://example.com/potato_verticillium_wilt_yellowing_leaves.jpg",
                    "https://example.com/potato_verticillium_wilt_dark_streaks.jpg",
                    "https://example.com/potato_verticillium_wilt_reduced_tubers.jpg"
                ],
            },
            "Rhizoctonia (Stem Canker)": {
                "symptoms": [
                    "Sunken brown lesions on stems", "Delayed emergence",
                    "Reduced root system", "Black scurf on tubers"
                ],
                "images": [
                    "https://example.com/potato_rhizoctonia_sunken_lesions.jpg",
                    "https://example.com/potato_rhizoctonia_delayed_emergence.jpg",
                    "https://example.com/potato_rhizoctonia_reduced_roots.jpg",
                    "https://example.com/potato_rhizoctonia_black_scurf.jpg"
                ],
            },
            "Common Scab": {
                "symptoms": [
                    "Corky lesions on tubers", "Pitted or raised spots on tubers",
                    "Reduced market quality", "Stunted plant growth"
                ],
                "images": [
                    "https://example.com/potato_common_scab_corky_lesions.jpg",
                    "https://example.com/potato_common_scab_pitted_spots.jpg",
                    "https://example.com/potato_common_scab_reduced_quality.jpg",
                    "https://example.com/potato_common_scab_stunted_growth.jpg"
                ],
            },
        },
        "Corn": {
            "Gray Leaf Spot": {
                "symptoms": [
                    "Gray rectangular lesions", "Brown to gray streaks",
                    "Premature leaf death", "Reduced photosynthesis"
                ],
                "images": [
                    "https://example.com/corn_gray_leaf_spot_gray_lesions.jpg",
                    "https://example.com/corn_gray_leaf_spot_brown_streaks.jpg",
                    "https://example.com/corn_gray_leaf_spot_leaf_death.jpg",
                    "https://example.com/corn_gray_leaf_spot_reduced_photosynthesis.jpg"
                ],
            },
            "Northern Corn Leaf Blight": {
                "symptoms": [
                    "Long gray lesions", "Dark green leaves turning pale",
                    "Brown elliptical spots", "Wilting of leaves"
                ],
                "images": [
                    "https://www.bing.com/images/search?view=detailV2&ccid=Ms4Mg0yi&id=438C9DBB5AFE78E47D1CCFED469F36B655C4C655&thid=OIP.Ms4Mg0yi-p1Pi4SPIWO5UgHaFB&mediaurl=https%3A%2F%2Fextension.umn.edu%2Fsites%2Fextension.umn.edu%2Ffiles%2Fstyles%2Flarge%2Fpublic%2Fgrayleafspot_600px.jpg%3Fitok%3D5BjV1vQK&exph=326&expw=480&q=corn++%22Long+gray+lesions&simid=608002361794314278&form=IRPRST&ck=DEEE2CF30C9C2D28176B4F5B76CB5386&selectedindex=16&itb=0&cw=1229&ch=572&ajaxhist=0&ajaxserp=0&vt=1",
                    "https://example.com/corn_northern_leaf_blight_pale_leaves.jpg",
                    "https://example.com/corn_northern_leaf_blight_brown_spots.jpg",
                    "https://example.com/corn_northern_leaf_blight_leaf_wilting.jpg"
                ],
            },
            "Corn Smut": {
                "symptoms": [
                    "Tumor-like growths on kernels", "White fungal masses",
                    "Blistered appearance on ears"
                ],
                "images": [
                    "https://example.com/corn_smut_tumor_growths.jpg",
                    "https://example.com/corn_smut_white_fungal_masses.jpg",
                    "https://example.com/corn_smut_blistered_ears.jpg"
                ],
            },
            "Common Rust": {
                "symptoms": [
                    "Red-brown pustules on leaves", "Yellowing leaves",
                    "Leaf drying", "Reduced yield"
                ],
                "images": [
                    "https://example.com/corn_common_rust_red_pustules.jpg",
                    "https://example.com/corn_common_rust_yellowing_leaves.jpg",
                    "https://example.com/corn_common_rust_leaf_drying.jpg",
                    "https://example.com/corn_common_rust_reduced_yield.jpg"
                ],
            },
            "Southern Rust": {
                "symptoms": [
                    "Orange to brown pustules on leaves", "Yellowing and browning of leaves",
                    "Premature leaf drying", "Reduced kernel production"
                ],
                "images": [
                    "https://example.com/corn_southern_rust_orange_pustules.jpg",
                    "https://example.com/corn_southern_rust_yellowing_browning.jpg",
                    "https://example.com/corn_southern_rust_leaf_drying.jpg",
                    "https://example.com/corn_southern_rust_reduced_kernel.jpg"
                ],
            },
            "Anthracnose Leaf Blight": {
                "symptoms": [
                    "Small oval lesions on leaves", "Dark streaks on stalks",
                    "Premature leaf death", "Top dieback of plants"
                ],
                "images": [
                    "https://example.com/corn_anthracnose_small_lesions.jpg",
                    "https://example.com/corn_anthracnose_dark_streaks.jpg",
                    "https://example.com/corn_anthracnose_leaf_death.jpg",
                    "https://example.com/corn_anthracnose_top_dieback.jpg"
                ],
            },
            "Fusarium Ear Rot": {
                "symptoms": [
                    "White to pink mold on kernels", "Shriveled kernels",
                    "Discolored husks", "Reduced ear quality"
                ],
                "images": [
                    "https://example.com/corn_fusarium_ear_rot_white_mold.jpg",
                    "https://example.com/corn_fusarium_ear_rot_shriveled_kernels.jpg",
                    "https://example.com/corn_fusarium_ear_rot_discolored_husks.jpg",
                    "https://example.com/corn_fusarium_ear_rot_reduced_quality.jpg"
                ],
            },
            "Diplodia Ear Rot": {
                "symptoms": [
                    "White fungal growth between kernels", "Rotting ears",
                    "Hardened and matted husks", "Dark specks on kernels"
                ],
                "images": [
                    "https://example.com/corn_diplodia_ear_rot_white_growth.jpg",
                    "https://example.com/corn_diplodia_ear_rot_rotting_ears.jpg",
                    "https://example.com/corn_diplodia_ear_rot_matted_husks.jpg",
                    "https://example.com/corn_diplodia_ear_rot_dark_specks.jpg"
                ],
            },
        },
        "Apple": {
            "Apple Scab": {
                "symptoms": [
                    "Olive-green spots on leaves",
                    "Dark lesions on leaves and fruit",
                    "Cracked and scabby fruit",
                    "Premature fruit drop"
                ],
                "images": [
                    "https://us.v-cdn.net/6030279/uploads/ForumPostImages/c2203dea-72b2-4357-8a0f-50d0f288bb6a.jpg",
                    "https://chatgpt.com/c/67846090-c1e4-8009-9dbf-d620bd40ebd1",
                    "https://example.com/apple_scab_scabby_fruit.jpg",
                    "https://example.com/apple_scab_fruit_drop.jpg"
                ],
            },
            "Fire Blight": {
                "symptoms": [
                    "Wilted shoots with a burnt appearance",
                    "Burnt or blackened flowers",
                    "Oozing cankers on branches",
                    "Blossom and fruit blight"
                ],
                "images": [
                    "https://example.com/apple_fire_blight_wilted_shoots.jpg",
                    "https://example.com/apple_fire_blight_burnt_flowers.jpg",
                    "https://example.com/apple_fire_blight_cankers.jpg",
                    "https://example.com/apple_fire_blight_blossom_blight.jpg"
                ],
            },
            "Powdery Mildew": {
                "symptoms": [
                    "White powdery growth on leaves",
                    "Twisted or curled shoots",
                    "Stunted growth",
                    "Discolored or distorted fruit"
                ],
                "images": [
                    "https://example.com/apple_powdery_mildew_powder_growth.jpg",
                    "https://example.com/apple_powdery_mildew_twisted_shoots.jpg",
                    "https://example.com/apple_powdery_mildew_stunted_growth.jpg",
                    "https://example.com/apple_powdery_mildew_discolored_fruit.jpg"
                ],
            },
            "Cedar Apple Rust": {
                "symptoms": [
                    "Bright orange spots on leaves",
                    "Yellowish lesions on leaf undersides",
                    "Galls on branches",
                    "Deformed or spotted fruit"
                ],
                "images": [
                    "https://example.com/apple_cedar_rust_orange_spots.jpg",
                    "https://example.com/apple_cedar_rust_yellow_lesions.jpg",
                    "https://example.com/apple_cedar_rust_galls.jpg",
                    "https://example.com/apple_cedar_rust_spotted_fruit.jpg"
                ],
            },
            "Black Rot": {
                "symptoms": [
                    "Dark circular spots on leaves with yellow halos",
                    "Rotten areas on fruit turning black",
                    "Cankers on branches and twigs",
                    "Shriveled fruit hanging on the tree"
                ],
                "images": [
                    "https://example.com/apple_black_rot_spots.jpg",
                    "https://example.com/apple_black_rot_rotten_fruit.jpg",
                    "https://example.com/apple_black_rot_cankers.jpg",
                    "https://example.com/apple_black_rot_shriveled_fruit.jpg"
                ],
            },
            "Bitter Rot": {
                "symptoms": [
                    "Sunken brown spots on fruit",
                    "V-shaped lesions on fruit skin",
                    "Rings of spores on lesions",
                    "Foul-smelling decayed fruit"
                ],
                "images": [
                    "https://example.com/apple_bitter_rot_brown_spots.jpg",
                    "https://example.com/apple_bitter_rot_v_lesions.jpg",
                    "https://example.com/apple_bitter_rot_spore_rings.jpg",
                    "https://example.com/apple_bitter_rot_decayed_fruit.jpg"
                ],
            },
        },
        "Grape": {
            "Downy Mildew": {
                "symptoms": [
                    "Yellow oil spots on leaves",
                    "White fungal growth on leaf undersides",
                    "Leaf curling",
                    "Stunted plant growth",
                    "Premature leaf drop"
                ],
                "images": [
                    "https://example.com/grape_downy_mildew_yellow_spots.jpg",
                    "https://example.com/grape_downy_mildew_fungal_growth.jpg",
                    "https://example.com/grape_downy_mildew_leaf_curling.jpg",
                    "https://example.com/grape_downy_mildew_stunted_growth.jpg",
                    "https://example.com/grape_downy_mildew_leaf_drop.jpg"
                ],
            },
            "Powdery Mildew": {
                "symptoms": [
                    "White powdery growth on leaves and stems",
                    "Drying and cracking of berries",
                    "Reduced vine growth",
                    "Leaf distortion"
                ],
                "images": [
                    "https://example.com/grape_powdery_mildew_powder_growth.jpg",
                    "https://example.com/grape_powdery_mildew_cracked_berries.jpg",
                    "https://example.com/grape_powdery_mildew_reduced_vine_growth.jpg",
                    "https://example.com/grape_powdery_mildew_leaf_distortion.jpg"
                ],
            },
            "Black Rot": {
                "symptoms": [
                    "Dark circular spots on leaves",
                    "Shriveled and blackened berries",
                    "Blackened fruit clusters",
                    "Wilted and dying shoots"
                ],
                "images": [
                    "https://example.com/grape_black_rot_spots.jpg",
                    "https://example.com/grape_black_rot_shriveled_berries.jpg",
                    "https://example.com/grape_black_rot_blackened_clusters.jpg",
                    "https://example.com/grape_black_rot_wilted_shoots.jpg"
                ],
            },
            "Botrytis Bunch Rot (Gray Mold)": {
                "symptoms": [
                    "Gray fuzzy fungal growth on fruit",
                    "Shriveled berries",
                    "Brown lesions on berries",
                    "Rapid fruit decay"
                ],
                "images": [
                    "https://example.com/grape_gray_mold_fungal_growth.jpg",
                    "https://example.com/grape_gray_mold_shriveled_berries.jpg",
                    "https://example.com/grape_gray_mold_brown_lesions.jpg",
                    "https://example.com/grape_gray_mold_fruit_decay.jpg"
                ],
            },
            "Anthracnose": {
                "symptoms": [
                    "Round brown lesions with dark margins on leaves",
                    "Cracked and sunken lesions on berries",
                    "Stem lesions causing dieback",
                    "Premature fruit drop"
                ],
                "images": [
                    "https://example.com/grape_anthracnose_brown_lesions.jpg",
                    "https://example.com/grape_anthracnose_cracked_berries.jpg",
                    "https://example.com/grape_anthracnose_stem_lesions.jpg",
                    "https://example.com/grape_anthracnose_fruit_drop.jpg"
                ],
            },
        },
        "Orange": {
            "Citrus Canker": {
                "symptoms": [
                    "Brown corky lesions on leaves and fruit",
                    "Yellow halos around spots",
                    "Leaf drop",
                    "Cracked fruit",
                    "Stem lesions"
                ],
                "images": [
                    "https://example.com/orange_canker_lesions.jpg",
                    "https://example.com/orange_canker_yellow_halos.jpg",
                    "https://example.com/orange_canker_leaf_drop.jpg",
                    "https://example.com/orange_canker_cracked_fruit.jpg",
                    "https://example.com/orange_canker_stem_lesions.jpg"
                ],
            },
            "Greening Disease (Huanglongbing)": {
                "symptoms": [
                    "Yellow mottling on leaves",
                    "Lopsided and underdeveloped fruit",
                    "Green patches on ripened fruit",
                    "Twig dieback",
                    "Stunted tree growth"
                ],
                "images": [
                    "https://example.com/orange_greening_yellow_mottling.jpg",
                    "https://example.com/orange_greening_lopsided_fruit.jpg",
                    "https://example.com/orange_greening_green_patches.jpg",
                    "https://example.com/orange_greening_twig_dieback.jpg",
                    "https://example.com/orange_greening_stunted_growth.jpg"
                ],
            },
            "Black Spot": {
                "symptoms": [
                    "Dark sunken spots on fruit",
                    "Yellowing leaves",
                    "Early fruit drop",
                    "Stem lesions",
                    "Leaf spots with black centers"
                ],
                "images": [
                    "https://example.com/orange_black_spot_fruit.jpg",
                    "https://example.com/orange_black_spot_yellowing_leaves.jpg",
                    "https://example.com/orange_black_spot_fruit_drop.jpg",
                    "https://example.com/orange_black_spot_stem_lesions.jpg",
                    "https://example.com/orange_black_spot_leaf_spots.jpg"
                ],
            },
            "Anthracnose": {
                "symptoms": [
                    "Dark brown spots on fruit and leaves",
                    "Wilted and dried twigs",
                    "Premature fruit drop",
                    "Discolored bark on branches"
                ],
                "images": [
                    "https://example.com/orange_anthracnose_brown_spots.jpg",
                    "https://example.com/orange_anthracnose_wilted_twigs.jpg",
                    "https://example.com/orange_anthracnose_fruit_drop.jpg",
                    "https://example.com/orange_anthracnose_discolored_bark.jpg"
                ],
            },
            "Citrus Blackfly": {
                "symptoms": [
                    "Sticky residue on leaves (honeydew)",
                    "Sooty mold growth on leaves",
                    "Yellowing and curling leaves",
                    "Presence of small black flies"
                ],
                "images": [
                    "https://example.com/orange_blackfly_honeydew.jpg",
                    "https://example.com/orange_blackfly_sooty_mold.jpg",
                    "https://example.com/orange_blackfly_yellowing_leaves.jpg",
                    "https://example.com/orange_blackfly_black_flies.jpg"
                ],
            }
        }
    }



    # Function to display symptoms and their images
    def show_symptoms_with_images(plant, selected_symptoms):
        st.markdown("### Symptoms")
        for disease, details in plant_diseases[plant].items():
            symptoms = details["symptoms"]
            images = details["images"]

            for idx, symptom in enumerate(symptoms):
                symptom_key = f"{plant}_{disease}_{idx}"
                selected = st.checkbox(f"🔍 {symptom}", key=symptom_key)

                if selected:
                    # Show the symptom image below
                    st.image(
                        images[idx],
                        caption=f"{symptom} - {disease}",
                        use_container_width=True,
                    )
                    selected_symptoms.append(symptom)

    # Function to generate insights for predicted diseases
    def generate_disease_insights(diseases, plant_type):

        
        insights_text = ""
        
        # Check if more than one disease is predicted
        if len(diseases) > 1:
            insights_text += "🌟 Multiple diseases are predicted. It is recommended to conduct lab testing for precise diagnosis. Below are the insights for each possible disease:\n\n"
        else:
            insights_text += "🌟 Below are the insights for the predicted disease:\n\n"
        
        for disease_name in diseases:
            insight_prompt = f"""
            Analyze the following plant disease data and provide comprehensive insights, including causes, natural remedies, and prevention strategies.

            **Context:**
            - Disease Name: {disease_name}
            - Affected Plant: {plant_type}

            **Task:**
            1. **Disease Cause:** 
            - Briefly explain potential causes in bullet points using simple and easy-to-understand language.

            2. **Natural Cures:** 
            - Suggest natural, organic, or traditional remedies to cure the disease in bullet points. 
            - Emphasize eco-friendly and sustainable methods, such as natural sprays, companion planting, or homemade remedies.

            3. **Cure Recommendations:** 
            - If natural remedies are insufficient, provide actionable solutions using fertilizers. 
            - Prioritize non-chemical fertilizers. If necessary, recommend chemical fertilizers as a last resort.

            4. **Preventative Measures:** 
            - Provide straightforward, actionable suggestions to prevent the disease in the future using natural methods wherever possible.

            5. **Recommended Fertilizers:** 
            - List the names of both natural and chemical fertilizers (if required) suitable for addressing this particular disease.

            **Additional Note:** 
            Include any other helpful tips for better plant care, sustainable practices, or disease management in 2-3 sentences.
            """



            
            # Use generative model to generate insights
            if model_generative:
                response = try_generate_content(insight_prompt)
                disease_insight = response.candidates[0].content.parts[0].text.strip()
            else:
                disease_insight = f"No generative model configured for insights on {disease_name}."
            
            insights_text += f"### {disease_name}\n\n{disease_insight}\n\n"

        return insights_text

    # Prediction function with insight generation
    def predict_disease_with_insights(plant, selected_symptoms):
        possible_diseases = []
        for disease, details in plant_diseases[plant].items():
            if any(symptom in selected_symptoms for symptom in details["symptoms"]):
                possible_diseases.append(disease)
        
        if possible_diseases:
            insights = generate_disease_insights(possible_diseases, plant)
            return f"🌟 Possible Disease(s): {', '.join(possible_diseases)}", insights
        else:
            return "🚫 No matching disease found for the selected symptoms.", ""


    st.title("🌾 Eco Vision AI")
    st.subheader("Diagnose plant diseases by selecting observed symptoms.")

    # Plant selection
    plant = st.selectbox("Select the crop:", options=list(plant_diseases.keys()), help="Choose the plant for which you want to diagnose a disease.")

    # Initialize a list for selected symptoms
    selected_symptoms = []

    # Display symptoms and show images when selected
    if plant:
        st.write(f"📝 **Select the symptoms observed in {plant}:**")
        show_symptoms_with_images(plant, selected_symptoms)

        # Predict diseases and provide insights
        if st.button("🔍 Predict Disease"):
             

            if not selected_symptoms:
                st.warning("⚠️ Please select at least one symptom.")
            else:
                prediction, insights = predict_disease_with_insights(plant, selected_symptoms)
                st.snow()
                st.success(prediction)
                if insights:
                    st.markdown(f'<div class="insight-box"><h3>Disease Insights</h3><p>{insights}</p></div>', unsafe_allow_html=True)

elif app_mode == "CROP RECOMMENDATION":
            # Custom CSS for the Streamlit Header
        st.markdown("""
            <style>
                    .insight-box {
                        background-color: #ecf0f1;
                        border: 2px solid #bdc3c7;
                        padding: 20px;
                        border-radius: 8px;
                        margin-top: 20px;
                        box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);
                    }
                    .insight-box h3 {
                        color: #16a085;
                        font-size: 24px;
                        margin-bottom: 10px;
                    }
                    .insight-box p {
                        font-size: 16px;
                        color: #34495e;
                    }
                        
            </style>
        """, unsafe_allow_html=True)
        st.markdown("Get personalized crop suggestions based on your location and soil conditions.")

        with st.form("crop_recommendation_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                country = st.text_input("🌍 Country", "India")
                state = st.text_input("🏛️ State", "")
                district = st.text_input("📍 District", "")
                soil_type = st.selectbox("🧪 Soil Type", ["Clay", "Loam", "Sandy", "Black", "Red"])
            
            submitted = st.form_submit_button("🚜 Get Recommendation", help="Click to generate AI-powered crop insights")

        if submitted:
            with st.spinner('🔄 Analyzing your input and generating insights...'):
                time.sleep(2)
                insight_prompt = f"""
                    Generate agricultural insights based on the following parameters:  
                    - Country: {country}  
                    - State: {state}  
                    - District: {district}  
                    - Soil Type: {soil_type}  

                    ### Focus Areas:  
                    1. Recommend the best crop variety suitable for this location.  
                    2. Suggest **high-yield seed varieties** that are resistant to local climate conditions and diseases.  
                    3. Provide insights on **seed treatment, germination rate, and ideal sowing time**.  
                    4. Include recommendations on **soil preparation techniques, fertilizers, and irrigation methods** to maximize seed productivity. 
                    5. Include recommendations on **Market Analysis for the given seeds** to maximize productivity. 

                    Ensure the recommendations are practical, research-backed, and tailored to the given location.  

                """

                if model_generative:
                    try:
                        response = try_generate_content(insight_prompt)
                        st.session_state.insights_text = response.candidates[0].content.parts[0].text.strip()
                    except Exception as e:
                        st.session_state.insights_text = f"⚠ Error generating insights: {str(e)}"
                else:
                    st.session_state.insights_text = "⚠ No generative model configured for insights."

            st.markdown(
                f"""
                <div class="insight-box">
                    <h3>🌿 AI-Powered Farming Insights</h3>
                    <p>{st.session_state.insights_text}</p>
                </div>
                """,
                unsafe_allow_html=True
            )    

elif app_mode == "SOIL TYPE":
        from html import escape

        # CSS Styling for Insights Box
        st.markdown("""
            <style>
                .insight-box {
                    background-color: #ecf0f1;
                    border: 2px solid #bdc3c7;
                    padding: 20px;
                    border-radius: 8px;
                    margin-top: 20px;
                    box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);
                }
                .insight-box h3 {
                    color: #16a085;
                    font-size: 24px;
                    margin-bottom: 10px;
                }
                .insight-box p {
                    font-size: 16px;
                    color: #34495e;
                }
            </style>
            """,
            unsafe_allow_html=True
        )

        # Soil data with additional insights
        soil_types = {
            "Alluvial": {
                "image": "https://5.imimg.com/data5/SELLER/Default/2023/12/365720287/WR/IA/GJ/46402544/brown-alluvium-soil-500x500.jpg",
                "type": "Sedimentary Soil",
                "water_retention": "Moderate to High",
                "fertility": "Highly fertile",
                "best_crops": "Wheat, rice, sugarcane, pulses, cotton",
                "regions": "River basins and floodplains"
            },
            "Black": {
                "image": "https://img1.wsimg.com/isteam/ip/6fcd349c-2861-42d1-941f-96a3c6d2d169/imageforentry6-h10.webp/:/cr=t:0%25,l:0%25,w:100%25,h:100%25/rs=w:1280",
                "type": "Clayey Soil",
                "water_retention": "Very High",
                "fertility": "Highly fertile, rich in iron & calcium",
                "best_crops": "Cotton, oilseeds, pulses, wheat",
                "regions": "Deccan Plateau, Maharashtra, Madhya Pradesh"
            },
            "Red": {
                "image": "https://s3.amazonaws.com/libapps/accounts/7306/images/red_soil.png",
                "type": "Iron-rich Soil",
                "water_retention": "Low",
                "fertility": "Moderate, needs fertilizers",
                "best_crops": "Groundnut, pulses, millets, cotton",
                "regions": "Eastern & Southern India, Tamil Nadu, Karnataka"
            },
            "Yellow": {
                "image": "https://www.shutterstock.com/image-photo/yellow-soil-formed-under-broadleaved-260nw-1319677112.jpg",
                "type": "Leached Soil",
                "water_retention": "Low",
                "fertility": "Poor, requires manure",
                "best_crops": "Rice, millets, pulses",
                "regions": "Odisha, West Bengal, Chhattisgarh"
            },
            "Clay": {
                "image": "https://www.thespruce.com/thmb/gLlYEJlSvb2lE_DqBy0jFfS3AlE=/1500x0/filters:no_upscale():max_bytes(150000):strip_icc()/SPR-understanding-and-improving-clay-soil-2539857-01-6a1c7bb45c6e4eb4985798da8591caf1.jpg",
                "type": "Heavy Soil",
                "water_retention": "Very High",
                "fertility": "Good but needs aeration",
                "best_crops": "Rice, wheat, vegetables",
                "regions": "Valleys and river banks"
            },
            "Loam": {
                "image": "https://www.thespruce.com/thmb/vIHE8xrRVuNiFeNOYPSuoaT4xhY=/1500x0/filters:no_upscale():max_bytes(150000):strip_icc()/what-is-loam-1401908-01-a8ed5af19c7243fcb5d108e893a43bbe.jpg",
                "type": "Balanced Soil",
                "water_retention": "Moderate",
                "fertility": "Very High",
                "best_crops": "Almost all crops, including fruits & vegetables",
                "regions": "Widely found, suitable for farming"
            },
            "Sandy": {
                "image": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSzGlR4m2hu1g0d7Emuob4iIRrSycXNGPixnA&s",
                "type": "Loose Soil",
                "water_retention": "Very Low",
                "fertility": "Poor, needs irrigation & nutrients",
                "best_crops": "Coconut, groundnut, melon, carrot",
                "regions": "Deserts and coastal areas"
            }
        }

        # Streamlit UI
        st.title("🌱 Soil Type Insights for Farmers")
        st.markdown("Select the soil type to view a reference image and detailed insights.")

        # Dropdown for soil selection
        selected_soil = st.selectbox("Choose a Soil Type:", list(soil_types.keys()))

        # Display selected soil image and insights
        if selected_soil:
            soil_info = soil_types[selected_soil]
            
            st.image(soil_info["image"], caption=f"{selected_soil} Soil", use_container_width=True)

            insight_prompt2 = f"""Soil Type and Farming Insights

            **Selected Soil Type:** {selected_soil}  
            **Soil Properties:**  
            - **Soil Type:** {soil_info['type']}  
 

            ### **Task:** Provide expert agricultural recommendations based on soil type.

            ### **For Farmers:**  
            - Recommend **best farming practices** for this soil type.  
            - Suggest **nutrients or fertilizers** to improve soil health and productivity.  
            - Advise on **water management** techniques based on soil's water retention.  
            - Highlight potential **challenges** and ways to overcome them.  
            - Recommend **seasonal crop rotation strategies** for sustainable farming.  
            - Suggest any **organic or eco-friendly alternatives** for maintaining soil quality.  

            **Goal:** Deliver clear, practical, and actionable insights to help farmers optimize their yield based on soil characteristics.
            """

            # Generate AI-based insights (if model_generative is available)
            if model_generative:
                response = try_generate_content(insight_prompt2)
                insights_text2 = response.candidates[0].content.parts[0].text.strip()

                # Display insights in a styled box
                st.markdown(f"""
                <div class="insight-box">
                    <h3>🌱 Recommendations Based on {selected_soil} Soil:</h3>
                    <p>{insights_text2}</p>
                </div>
                """, unsafe_allow_html=True)                 

# Load custom CSS
load_css("static/css/style.css")

# Footer HTML code with Eco Vision AI theme-inspired design
footer_html = """
    

    <div class="footer">
        <p>&copy; 2025 Eco Vision AI | Developed by <a href="www.linkedin.com/in/yash-lawankar-17a752259" target="_blank"> Team LeafCode </a></p>
        <p>Explore more on <a href="https://github.com/devloperYash" target="_blank">GitHub</a></p>
        <ul class="social-icons">
            <!-- Colorful Icons -->
            <li><a href="www.linkedin.com/in/yash-lawankar-17a752259" target="_blank"><img src="https://img.icons8.com/ios/452/linkedin.png" alt="LinkedIn" width="40"></a></li> <!-- LinkedIn -->
            <li><a href="https://github.com/devloperYash" target="_blank"><img src="https://img.icons8.com/ios/452/github.png" alt="GitHub" width="40"></a></li>
        </ul>
        <div class="scroll-top" onclick="window.scrollTo(0, 0)">↑</div>
    </div>
"""
# Display the footer in Streamlit
st.markdown(footer_html, unsafe_allow_html=True)

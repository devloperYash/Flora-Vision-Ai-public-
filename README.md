# 🌿 Flora Vision AI (Eco Vision AI)

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![Gemini AI](https://img.shields.io/badge/Gemini_AI-Integrated-green.svg)

**Flora Vision AI** (also known as Eco Vision AI) is an intelligent, AI-powered agricultural assistant designed to empower farmers, gardeners, and plant enthusiasts. By leveraging deep learning and generative AI, the platform provides real-time plant disease detection, actionable gardening advice, weather insights, and crop recommendations.

---

## ✨ Key Features

- **🔍 Plant Disease Detection:** Upload an image of a plant leaf, and the app will predict its disease using a trained TensorFlow model.
- **🤖 Generative AI Integration:** Uses Google's Gemini AI to validate uploaded images, double-check disease symptoms, and provide comprehensive insights on unknown plants.
- **💬 Chat with Flora:** An interactive AI chatbot (Flora) specialized in plant health, gardening advice, and preventive care.
- **⛅ Weather Insights:** Get real-time weather information based on your location to help you plan your agricultural activities.
- **🌾 Crop Recommendation & Soil Type Analysis:** Provides intelligent recommendations tailored to your specific environmental conditions.
- **🎙️ Text-to-Speech:** Built-in TTS engine to read aloud insights and diagnoses.

---

## 🚀 How It Works

1. **Upload an Image:** Go to the *UPLOAD IMAGE* section and upload a clear picture of a plant leaf.
2. **AI Analysis:** The deep learning model identifies the plant and detects any diseases.
3. **Gemini Validation:** The generative AI model validates the findings and provides detailed actionable insights, including treatment options.
4. **Chat for More Info:** Use the *CHAT WITH FLORA* section to ask further questions about plant care.

---

## 🛠️ Technology Stack

- **Frontend UI:** [Streamlit](https://streamlit.io/) with custom CSS for a modern, responsive design.
- **Machine Learning:** [TensorFlow](https://www.tensorflow.org/) & [Keras](https://keras.io/) for disease classification.
- **Generative AI:** [Google Gemini API](https://deepmind.google/technologies/gemini/) (gemini-2.5-flash).
- **Other Tools:** OpenCV, PIL, Plotly, Folium, Geocoder, pyttsx3.

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/devloperYash/Flora-Vision-Ai.git
   cd Flora-Vision-Ai
   ```

2. **Install the dependencies:**
   Ensure you have Python 3.8+ installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API Keys:**
   Create a `.streamlit/secrets.toml` file in the root directory and add your Google Gemini API key:
   ```toml
   API_KEY = "your_google_gemini_api_key_here"
   ```
   *(Note: You can also set it as an environment variable `API_KEY`)*

4. **Run the Application:**
   ```bash
   streamlit run main.py
   ```

---

## 🔒 Security Note

Please ensure that you **never** commit your `.streamlit/secrets.toml` or any `.env` files containing API keys to a public repository. This project is configured to ignore these files to keep your keys safe.

---

## 👨‍💻 Developed By

Developed by **DeveloperYash (Yashh Sudhir Lawankar)** and Team.

If you find this project helpful, please give it a ⭐ on GitHub!

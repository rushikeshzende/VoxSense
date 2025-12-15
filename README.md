# 🎧 VoxSense

High-fidelity speech emotion recognition using Whisper-Large-V3 embeddings with a premium Streamlit interface.

# **🔍 Overview**

Emotion AI Scanner is a production-grade speech emotion recognition system built on top of the Whisper-Large-V3 encoder.
It extracts robust speech representations and classifies emotional states from short audio samples with high reliability across accents and noise conditions.

# **✨ Features**

🎙 Microphone recording and audio file upload

🎵 Supports WAV, MP3, and FLAC formats

🧠 Whisper-Large-V3 encoder for deep speech embeddings

⚡ Fast emotion classification using pooled embeddings

📊 Waveform visualization for transparency

🎨 Emotion-aware dynamic UI styling

♻ Cached model loading for efficient reruns

## 🧱 Architecture Overview

**Flow of the system:**

Audio Input (Microphone / File Upload)  
↓  
Preprocessing (Resample to 16 kHz → Normalize waveform)  
↓  
Whisper-Large-V3 Encoder (feature extraction only)  
↓  
Mean-Pooled Embedding Vector  
↓  
Emotion Classifier  
↓  
Prediction + Visual Feedback (Streamlit UI)

# **🛠 Tech Stack**

## **Frontend**

Streamlit

## **Machine Learning**

PyTorch

Hugging Face Transformers

Whisper-Large-V3 (Encoder)

## **Audio Processing**

sounddevice

torchaudio

soundfile

## **Utilities**

NumPy

SciPy

scikit-learn

joblib

Matplotlib

# **📦 Installation**
**1. Clone the repository**
git clone https://github.com/<your-username>/emotion-ai-scanner.git
cd emotion-ai-scanner

**2. Create and activate a virtual environment**
python3 -m venv whisper_env
source whisper_env/bin/activate

**3. Install dependencies**
pip install -r requirements.txt

macOS users (microphone support)
brew install portaudio

**▶️ Run the Application**
streamlit run app.py


**Open your browser at:**

http://localhost:8501

## 📁 Project Structure

├── app.py # Main Streamlit application

├── emotion_classifier.pkl # Trained emotion classifier

├── label_encoder.pkl # Label encoder

├── requirements.txt # Python dependencies

├── whisper_env/ # Virtual environment

└── README.md # Project documentation

# **🧪 Supported Emotions**

Typical predicted classes include:

1. Happy

2. Sad

3. Angry

4. Neutral

5. Fear

6. Surprise

(Exact labels depend on the trained classifier.)

# **📈 Performance Notes**

Whisper embeddings provide strong generalization across accents and noise

Encoder-only usage ensures low-latency inference

Cached models prevent repeated CPU/GPU initialization

Lightweight classifier enables real-time predictions

# **🚀 Roadmap**

Browser-native WebRTC audio recording

Emotion confidence scores and probability bars

Real-time streaming inference

Emotion-specific fine-tuning

Dockerized deployment and Streamlit Cloud support

# **⚠️ Disclaimer**

This project provides probabilistic emotion inference from speech and is intended for educational and research purposes.
It should not be used for medical, legal, or high-stakes decision-making without rigorous validation.

# **👤 Author**

**Rushikesh Zende**

AI Engineer · Speech & Audio Intelligence · Applied Machine Learning

If you find this project useful, consider starring the repository ⭐

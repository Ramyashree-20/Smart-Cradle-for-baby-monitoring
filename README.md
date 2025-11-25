🌟 Smart Cradle – AI-Based Baby Monitoring System

An intelligent, AI-powered baby monitoring system designed to help parents monitor their baby’s sleep patterns, crying, movements, and overall well-being. The system consists of:

✔ A Flask cloud web application
✔ A Raspberry Pi hardware monitoring module
✔ A camera to monitor baby
✔ AI models for cry detection, sleep cycle analytics, and real-time alerts
✔ PWA support (installable web app)
✔ Integrated chatbot for baby-related queries

🚀 Features
🧠 AI-Based Baby Cry Detection

Uses a TFLite audio classification model (YAMNet)

Detects crying, noise, silence

Sends alerts through Raspberry Pi + Pushover API

💤 Sleep Analyzer

Tracks baby’s sleep patterns

Generates interactive charts using Plotly

Shows daily, weekly sleep duration

📹 Real-Time Monitoring (Raspberry Pi)

Camera-based monitoring for unsafe movements

Sound level analysis

Automatic crib music soothing

🔔 Smart Alerts

Crying alerts

Sleep interruption alerts

Pushover notifications

🗣 Voice + Text Chatbot

Integrated chatbot that answers baby-related questions

Supports voice input and voice output

💉 Vaccination Reminders

Automatically calculates upcoming baby vaccinations based on:

Date of birth

Standard pediatric vaccine schedule

🏗 Project Architecture
Smart-Cradle/
│
├── cloud-app/               # Cloud Web Application (Flask)
│   ├── app.py               # Main Flask backend
│   ├── baby_sleep_analyzer.py
│   ├── chatbot.py
│   ├── model_performance.py
│   ├── static/              # CSS, JS, Images, Service Worker
│   ├── templates/           # HTML pages
│   ├── requirements.txt
│   ├── Procfile             # For Render deployment
│   └── yamnet.tflite        # Model files
│
└── raspberry-pi/            # Hardware monitoring module
    ├── live_monitor.py
    ├── baby_detect.py
    ├── camera_monitor.py
    ├── monitor_and_play_music.py
    └── pushover integration

🛠 Technologies Used
Backend

Python (Flask)

Gunicorn (production)

Raspberry Pi (hardware module)

AI / ML

TensorFlow Lite (YAMNet)

CNN sleep analysis model

SciPy, NumPy, Librosa for signal processing

Frontend

HTML, CSS, JavaScript

Plotly charts

PWA (manifest + service worker)

Voice Processing

SpeechRecognition

pydub

gTTS (Text to Speech)

Notifications

Pushover API (for Raspberry Pi hardware mode)

Deployment

Render Web Service

GitHub

⚙️ How to Run Locally
1️⃣ Clone the repo
git clone https://github.com/your-username/Smart-Cradle-for-baby-monitoring.git
cd Smart-Cradle-for-baby-monitoring/cloud-app

2️⃣ Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Run the app
python app.py


App runs at:
👉 http://127.0.0.1:5000

🌐 Deployed on Render
https://smart-cradle-for-baby-monitoring-1.onrender.com

🙌 Author
Ramya Shree R
AI & Machine Learning Engineer
Smart IoT + Cloud + Machine Learning Applications

🎉 Enjoy using the Smart Cradle Baby Monitoring System!

If you find this helpful, consider ⭐ starring the repo.

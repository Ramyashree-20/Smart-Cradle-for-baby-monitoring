# app.py
import os
import uuid
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, send_from_directory
from threading import Thread
from datetime import datetime, timedelta 
from pydub import AudioSegment
from dotenv import load_dotenv

load_dotenv()

# --- Main Project Modules ---
import baby_sleep_analyzer
import chatbot
import model_performance

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY')

notifications = []

# --- PWA Route ---
@app.route('/service-worker.js')
def service_worker():
    return send_from_directory(os.path.abspath(os.path.dirname(__file__)), 'service-worker.js')

# --- Main Application Routes ---
@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        session['logged_in'] = True
        return redirect(url_for('baby_details'))
    return render_template('login.html')

@app.route('/baby_details', methods=['GET', 'POST'])
def baby_details():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    if request.method == 'POST':
        session['baby_details'] = request.form.to_dict()
        return redirect(url_for('dashboard'))
    return render_template('baby_details.html')

@app.route('/dashboard')
def dashboard():
    if not session.get('logged_in') or not session.get('baby_details'):
        return redirect(url_for('login'))
    
    # This now calls the new, working function
    vaccination_reminders = get_vaccination_reminders(
        session['baby_details']['dob'],
        session['baby_details'].get('gender', 'Not Specified') # Safely get gender
    )
    
    graph_html = baby_sleep_analyzer.generate_sleep_graph()
    
    return render_template('dashboard.html',
                           baby_name=session['baby_details']['name'],
                           notifications=notifications,
                           vaccination_reminders=vaccination_reminders,
                           sleep_graph=graph_html)

@app.route('/performance')
def performance():
    if not session.get('logged_in'): return redirect(url_for('login'))
    cnn_graph = model_performance.generate_cnn_comparison_graph()
    rf_graph = model_performance.generate_rf_comparison_graph()
    return render_template('performance.html', cnn_graph=cnn_graph, rf_graph=rf_graph)

# --- API Endpoints ---
@app.route('/add_notification', methods=['POST'])
def add_notification():
    alert = request.json
    timestamp = datetime.now().strftime('%H:%M:%S')
    notifications.insert(0, f"[{timestamp}] {alert['message']}")
    if len(notifications) > 10: notifications.pop()
    return jsonify({'status': 'success'})

@app.route('/get_notifications')
def get_notifications():
    return jsonify(notifications)

@app.route('/ask_chatbot', methods=['POST'])
def ask_chatbot():
    user_message = request.json['message']
    bot_response = chatbot.get_response(user_message)
    return jsonify({'response': bot_response})

@app.route('/ask_voice_chatbot', methods=['POST'])
def ask_voice_chatbot():
    if 'audio_data' not in request.files: return jsonify({'error': 'No audio file found'}), 400
    audio_file = request.files['audio_data']
    filename_webm = f"temp_audio_{uuid.uuid4()}.webm"
    path_webm = os.path.join("static", filename_webm)
    audio_file.save(path_webm)
    path_wav = path_webm.replace(".webm", ".wav")
    try:
        sound = AudioSegment.from_file(path_webm)
        sound.export(path_wav, format="wav")
        response_path, user_text, bot_text = chatbot.get_voice_response(path_wav)
        if response_path:
            return jsonify({'audio_url': '/' + response_path.replace('\\', '/'), 'user_text': user_text, 'bot_text': bot_text})
        else:
             return jsonify({'error': user_text, 'bot_text': bot_text}), 500
    except Exception as e:
        print(f"Error processing audio file: {e}")
        return jsonify({'error': 'Failed to process audio file'}), 500
    finally:
        if os.path.exists(path_webm): os.remove(path_webm)
        if os.path.exists(path_wav): os.remove(path_wav)

# --- Helper Functions (UPDATED) ---
def get_vaccination_reminders(dob_str, gender_str):
    """
    Calculates upcoming vaccination reminders based on the baby's age.
    """
    vaccination_schedule = [
        {"age_weeks": 0, "name": "BCG, OPV 0, Hep-B 1"},
        {"age_weeks": 6, "name": "DTwP 1, IPV 1, Hep-B 2, Hib 1, Rotavirus 1, PCV 1"},
        {"age_weeks": 10, "name": "DTwP 2, IPV 2, Hib 2, Rotavirus 2, PCV 2"},
        {"age_weeks": 14, "name": "DTwP 3, IPV 3, Hib 3, Rotavirus 3, PCV 3"},
        {"age_weeks": 24, "name": "OPV 1, Hep-B 3 (at 6 Months)"},
        {"age_weeks": 36, "name": "OPV 2, MMR 1 (at 9 Months)"},
        {"age_weeks": 52, "name": "Typhoid Vaccine (at 1 Year)"},
        {"age_weeks": 65, "name": "DTwP B1, IPV B1 (at 15 Months)"},
    ]
    try:
        date_of_birth = datetime.strptime(dob_str, '%Y-%m-%d')
        today = datetime.now()
        age_in_weeks = (today - date_of_birth).days // 7
        
        upcoming_reminders = []
        for vaccine in vaccination_schedule:
            # Notify for vaccines due now or in the next 8 weeks
            if age_in_weeks <= vaccine["age_weeks"] < age_in_weeks + 8:
                due_date = date_of_birth + timedelta(weeks=vaccine["age_weeks"])
                reminder_text = f"Due Soon (around {due_date.strftime('%b %d, %Y')}): {vaccine['name']}"
                upcoming_reminders.append(reminder_text)

        if not upcoming_reminders:
            return ["No vaccinations due in the next 8 weeks. All clear!"]
        return upcoming_reminders
    except Exception as e:
        print(f"Error calculating reminders: {e}")
        return ["Could not calculate vaccination reminders."]

if __name__ == '__main__':
    print("Starting the Flask web server...")

    # Start hardware monitoring only on Raspberry Pi
    if os.getenv("USE_HARDWARE") == "TRUE":
        try:
            # Import from raspberry-pi folder
            from raspberry_pi.live_monitor import start_live_monitoring

            print("Starting hardware monitor thread...")
            monitor_thread = Thread(target=start_live_monitoring, daemon=True)
            monitor_thread.start()

        except Exception as e:
            print("Hardware monitor could not be started:", e)

    # Start Flask for both Render and local
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)))

# live_monitor.py 
import cv2
import requests
import numpy as np
import time
import os
import csv
import pygame
from datetime import datetime
from threading import Thread
from collections import deque
from pushover import Client
import librosa

import tflite_runtime.interpreter as tflite
from picamera2 import Picamera2
from gpiozero import Servo
from time import sleep as time_sleep
import sounddevice as sd

# ============================ CONFIGURATION ============================
VISUAL_MODEL_PATH = "baby_model_final.tflite"
AUDIO_MODEL_PATH = "yamnet.tflite"
AUDIO_LABELS_PATH = "yamnet_label_list.txt"

LOG_FILE = "sleep_log.csv"
MUSIC_FILE = "soothing_music.mp3"
FLASK_URL = "http://127.0.0.1:5000/add_notification"
CHECK_INTERVAL_SECONDS = 3
SERVO_PIN = 18

# --- Pushover Keys ---
PUSHOVER_USER_KEY = os.getenv("PUSHOVER_USER_KEY")
PUSHOVER_API_TOKEN = os.getenv("PUSHOVER_API_TOKEN")

# --- Visual Model Config ---
IMG_HEIGHT = 224
IMG_WIDTH = 224
VISUAL_CLASS_LABELS = ['awake', 'cry', 'sleep']
CONFIDENCE_THRESHOLD = 0.70

# --- YAMNet Audio Model Config ---
YAMNET_EXPECTED_SAMPLE_RATE = 16000
YAMNET_CONFIDENCE_THRESHOLD = 0.3
CRY_LABEL = "Infant cry, crying baby"

# Initialize Pushover client
if PUSHOVER_USER_KEY != "YOUR_USER_KEY_HERE" and PUSHOVER_API_TOKEN != "YOUR_API_TOKEN_HERE":
    pushover_client = Client(PUSHOVER_USER_KEY, api_token=PUSHOVER_API_TOKEN)
else:
    pushover_client = None
    print("[Warning] Pushover keys not set. Push notifications will be disabled.")

# ============================ AI MODELS INITIALIZATION ============================
class LiveDetector:
    def __init__(self, model_path):
        self.interpreter = tflite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        print(f"[Visual Monitor] TFLite Model '{model_path}' loaded.")
    def get_visual_state(self, frame):
        resized_frame = cv2.resize(frame, (IMG_HEIGHT, IMG_WIDTH))
        input_data = np.expand_dims(resized_frame, axis=0).astype(np.float32) / 255.0
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        prediction_probabilities = output_data[0]
        confidence = np.max(prediction_probabilities)
        predicted_class_index = np.argmax(prediction_probabilities)
        predicted_class_label = VISUAL_CLASS_LABELS[predicted_class_index]
        return predicted_class_label, confidence

class AudioClassifier:
    def __init__(self, model_path, labels_path):
        self.interpreter = tflite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        with open(labels_path, 'r') as f:
            self.labels = [line.strip() for line in f.readlines()]
        print(f"[Audio Monitor] YAMNet Model '{model_path}' loaded.")
    def classify_audio(self, audio_data):
        self.interpreter.set_tensor(self.input_details[0]['index'], audio_data)
        self.interpreter.invoke()
        scores = self.interpreter.get_tensor(self.output_details[0]['index'])[0]
        top_prediction_index = np.argmax(scores)
        top_prediction_label = self.labels[top_prediction_index]
        top_prediction_confidence = scores[top_prediction_index]
        print(f"[Audio] Top sound detected: '{top_prediction_label}' (Confidence: {top_prediction_confidence:.2f})")
        return top_prediction_label, top_prediction_confidence

# ============================ NEW is_crying() FUNCTION ============================
def is_crying(audio_classifier, duration=2, samplerate=44100):
    print("[Audio] Listening for specific sounds...")
    try:
        recording = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='float32')
        sd.wait()
        waveform = librosa.resample(recording.flatten(), orig_sr=samplerate, target_sr=YAMNET_EXPECTED_SAMPLE_RATE)
        label, confidence = audio_classifier.classify_audio(waveform)
        if label == CRY_LABEL and confidence > YAMNET_CONFIDENCE_THRESHOLD:
            return True
        return False
    except Exception as e:
        print(f"[Audio] Error processing audio: {e}")
        return False

# ============================ HARDWARE CONTROL (Correctly Formatted) ============================
servo = Servo(SERVO_PIN, min_pulse_width=0.5/1000, max_pulse_width=2.5/1000)
swinging = False
swing_thread = None

def swing_loop():
    steps = 100
    while swinging:
        for i in range(steps):
            if not swinging: return
            servo.value = -1 + (i * 2 / steps); time_sleep(0.03)
        for i in range(steps):
            if not swinging: return
            servo.value = 1 - (i * 2 / steps); time_sleep(0.03)

def start_swinging():
    global swinging, swing_thread
    if not swinging:
        print("[Servo Control] Starting cradle swing...")
        swinging = True
        swing_thread = Thread(target=swing_loop)
        swing_thread.start()

def stop_swinging():
    global swinging
    if swinging:
        print("[Servo Control] Stopping cradle swing...")
        swinging = False
        if swing_thread is not None:
            swing_thread.join()
        servo.mid()
        time_sleep(0.5)
        servo.detach()

def play_music():
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.play(-1)

def stop_music():
    if pygame.mixer.music.get_busy():
        pygame.mixer.music.stop()

# ============================ MAIN MONITORING LOOP (UPDATED) ============================
def start_live_monitoring():
    visual_detector = LiveDetector(VISUAL_MODEL_PATH)
    audio_classifier = AudioClassifier(AUDIO_MODEL_PATH, AUDIO_LABELS_PATH)
    
    try:
        pygame.mixer.init(); pygame.mixer.music.load(MUSIC_FILE)
    except Exception as e:
        print(f"[Live Monitor] ERROR: Pygame init failed: {e}")
        return
    try:
        picam2 = Picamera2()
        config = picam2.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"})
        picam2.configure(config); picam2.start(); time_sleep(2.0)
        print("[Live Monitor] Camera started successfully.")
    except Exception as e:
        print(f"[Live Monitor] ERROR: Camera init failed: {e}")
        return

    print("[Live Monitor] Hybrid AI system (Visual+Audio) is running.")
    
    official_state = 'sleep'
    last_notified_state = 'sleep'
    prediction_history = deque(maxlen=3)

    try:
        while True:
            frame = picam2.capture_array()
            visual_state, confidence = visual_detector.get_visual_state(frame)
            
            if confidence < CONFIDENCE_THRESHOLD:
                if official_state != 'no_baby':
                    print(f"Confidence {confidence:.2f} < {CONFIDENCE_THRESHOLD}. Assuming NO BABY.")
                    print("STABLE STATE CHANGE: -> 'no_baby'")
                    stop_music()
                    stop_swinging()
                    official_state = 'no_baby'
                time_sleep(CHECK_INTERVAL_SECONDS)
                continue

            final_raw_prediction = visual_state
            
            if visual_state == 'awake' and is_crying(audio_classifier):
                final_raw_prediction = 'cry'
            
            print(f"Raw visual prediction: {visual_state} -> Final prediction: {final_raw_prediction}")
            prediction_history.append(final_raw_prediction)
            
            if len(prediction_history) == prediction_history.maxlen:
                stable_state = max(set(prediction_history), key=list(prediction_history).count)
                if stable_state != official_state:
                    print(f"STABLE STATE CHANGE DETECTED: -> '{stable_state}'")
                    official_state = stable_state
                    if official_state in ['awake', 'cry']:
                        play_music()
                        start_swinging()
                    else:
                        stop_music()
                        stop_swinging()

                    timestamp = datetime.now()
                    # --- CORRECTED CODE BLOCK ---
                    # We open in simple append mode ('a') and let the csv writer handle newlines.
                    file_exists = os.path.isfile(LOG_FILE)
                    with open(LOG_FILE, 'a') as f:
                        writer = csv.writer(f)
                        # Write the header only if the file is new or empty
                        if not file_exists or os.stat(LOG_FILE).st_size == 0:
                            writer.writerow(['timestamp', 'detected_state'])
                        # Write the new data row
                        writer.writerow([timestamp.isoformat(), official_state])
                    # --- END OF CORRECTED BLOCK ---
                    print(f"[Live Monitor] State change logged: {official_state}")

                    if official_state in ['awake', 'cry'] and official_state != last_notified_state:
                        message = f"Baby is now {official_state}!"
                        print(f"[Alert] Sending PUSH NOTIFICATION: {message}")
                        if pushover_client:
                            try:
                                pushover_client.send_message(message, title="Smart Cradle Alert")
                            except Exception as e:
                                print(f"Pushover Error: {e}")
                        
                        print(f"[Alert] Updating web dashboard...")
                        try:
                            requests.post(FLASK_URL, json={'message': message})
                        except Exception as e:
                            print(f"Flask dashboard update Error: {e}")
                        
                        last_notified_state = official_state
                    elif official_state == 'sleep':
                        last_notified_state = 'sleep'
            
            time_sleep(CHECK_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("\n[Live Monitor] Stopping all hardware...")
    finally:
        picam2.stop()
        stop_swinging()
        stop_music()
        pygame.mixer.quit()
        print("[Live Monitor] All systems shut down.")

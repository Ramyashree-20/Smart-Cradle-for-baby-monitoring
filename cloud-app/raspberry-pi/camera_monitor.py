# camera_monitor.py
import torch
import cv2
import numpy as np
import time
import pygame
import requests
from model import get_model
from dataset import REV_CLASS_MAPPING
from picamera2 import Picamera2 # For Raspberry Pi Camera
from gpiozero import Servo      # For Servo Motor Control
from time import sleep

SERVO_PIN = 17
# Servo positions for rocking motion
ROCKING_START_POS = -0.5
ROCKING_END_POS = 0.5
ROCKING_SLEEP_SECONDS = 0.7 # Time between servo movements

# --- Function to Gently Rock the Cradle ---
def rock_cradle(servo, duration_seconds=10):
    """Activates the servo to rock for a specific duration."""
    print("[Servo] Starting to rock the cradle...")
    start_time = time.time()
    while time.time() - start_time < duration_seconds:
        servo.value = ROCKING_START_POS
        sleep(ROCKING_SLEEP_SECONDS)
        servo.value = ROCKING_END_POS
        sleep(ROCKING_SLEEP_SECONDS)
    # Return servo to a neutral position
    servo.mid()
    print("[Servo] Rocking stopped.")

# --- Music Control Functions (Unchanged) ---
def play_music():
    if not pygame.mixer.music.get_busy():
        print("[Audio] Playing soothing music.")
        pygame.mixer.music.play(-1) # Loop indefinitely

def stop_music():
    if pygame.mixer.music.get_busy():
        print("[Audio] Stopping music.")
        pygame.mixer.music.stop()

# --- Main Monitoring Function for Raspberry Pi ---
def start_monitoring(flask_app_url="http://127.0.0.1:5000"):
    """ The main monitoring loop, adapted for Raspberry Pi hardware. """
    # 1. Initialize Hardware and Model
    print("[Init] Initializing hardware and AI model...")
    device = torch.device('cpu') # Use CPU for Pi
    model = get_model(num_classes=4)
    model.load_state_dict(torch.load("baby_state_model.pth", map_location=device))
    model.to(device).eval()

    # Initialize Pygame Mixer for audio
    pygame.mixer.init()
    pygame.mixer.music.load("soothing_music.mp3")

    # Initialize Servo
    servo = Servo(SERVO_PIN)
    servo.mid() # Start in neutral position

    # Initialize Pi Camera
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"})
    picam2.configure(config)
    picam2.start()
    print("[Init] Initialization complete. Starting monitor.")

    # 2. Monitoring Loop
    last_alert_state = 'sleep' # Start with a neutral state
    ALERT_COOLDOWN_SECONDS = 20 # Wait 20s before sending a new alert for the same state
    last_alert_time = 0

    try:
        while True:
            # Capture frame from Pi Camera
            frame = picam2.capture_array()

            # Preprocess the image for the model
            image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) # Model expects BGR
            image_float = image.astype(np.float32) / 255.0
            image_tensor = torch.from_numpy(image_float.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

            # Get model prediction
            with torch.no_grad():
                outputs = model(image_tensor)

            # Determine the baby's current state from detections
            detected_states = set()
            for score, label in zip(outputs[0]['scores'], outputs[0]['labels']):
                if score > 0.7: # Confidence threshold
                    detected_states.add(REV_CLASS_MAPPING.get(label.item()))

            current_state = "sleep" # Default state is sleep
            if 'cry' in detected_states:
                current_state = 'cry'
            elif 'awake' in detected_states:
                current_state = 'awake'

            print(f"[Monitor] Current detected state: {current_state.upper()}")

            # 3. Act based on the detected state
            if current_state in ['cry', 'awake']:
                # If the baby is upset, start soothing actions
                play_music()
                rock_cradle(servo, duration_seconds=15) # Rock for 15 seconds

                # Send a notification to the web app, but with a cooldown
                if current_state != last_alert_state or (time.time() - last_alert_time > ALERT_COOLDOWN_SECONDS):
                    message = f"Baby is {current_state}!"
                    print(f"[Alert] Sending notification: {message}")
                    try:
                        requests.post(f'{flask_app_url}/add_notification', json={'message': message})
                        last_alert_state = current_state
                        last_alert_time = time.time()
                    except requests.exceptions.RequestException as e:
                        print(f"[Alert] Could not connect to Flask app: {e}")
            else:
                # If baby is sleeping, stop all actions
                stop_music()
                servo.mid() # Ensure servo is stopped

            # A short delay to prevent overwhelming the CPU
            time.sleep(2)

    except KeyboardInterrupt:
        print("\n[System] Monitoring stopped by user.")
    finally:
        # Cleanup
        picam2.stop()
        pygame.mixer.quit()
        servo.close()
        print("[System] Hardware resources released.")

if __name__ == '__main__':
    # This script will run independently to monitor the baby.
    # The Flask web app should be running in a separate terminal.
    start_monitoring()
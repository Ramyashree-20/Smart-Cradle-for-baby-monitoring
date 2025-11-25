# baby_detect.py
import cv2
import numpy as np
import tensorflow as tf
import time

interpreter = tf.lite.Interpreter(model_path="baby_mobilenetv2.tflite")
interpreter.allocate_tensors()

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Labels (make sure order matches training generator.class_indices)
class_names = ["awake", "cry", "sleep"]

def preprocess_frame(frame):
    img = cv2.resize(frame, (224, 224))  # MobileNetV2 input size
    img = img.astype("float32") / 255.0  # Normalize
    img = np.expand_dims(img, axis=0)    # Add batch dimension
    return img

# -------------------------------
# Step 3: Run Inference
# -------------------------------
def predict(frame):
    input_data = preprocess_frame(frame)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    pred_idx = np.argmax(output_data)
    confidence = np.max(output_data)
    return class_names[pred_idx], confidence

# -------------------------------
# Step 4: Open Camera
# -------------------------------
cap = cv2.VideoCapture(0)  # 0 for default camera (Pi Cam/USB cam)

if not cap.isOpened():
    print("? Error: Could not open camera")
    exit()

print("? Baby State Detection Started...")
time.sleep(2)  # Warm-up for camera

while True:
    ret, frame = cap.read()
    if not ret:
        print("? Failed to grab frame")
        break

    # Predict baby state
    label, confidence = predict(frame)

    # Display results on frame
    text = f"{label} ({confidence*100:.1f}%)"
    cv2.putText(frame, text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Baby Monitor", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

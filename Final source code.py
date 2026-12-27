import tensorflow as tf
from flask import Flask, request
import threading

app = Flask(__name__)

gps_data = {"lat": 12.9713, "lon": 77.5946}

@app.route('/gps', methods=['POST'])
def receive_gps():
    global gps_data

    # Use FAKE GPS for demo
    gps_data = {
        "lat": 12.9716,
        "lon": 77.5946
    }

    print("📍GPS location:", gps_data)
    return "OK"

@app.route('/start')
def start():
    global start_detection
    start_detection = True
    print("🚀 Trigger received from ESP32")
    start_detection_thread()
    return "OK"

def run_server():
    app.run(host='0.0.0.0', port=5000)

threading.Thread(target=run_server, daemon=True).start()
import cv2
import numpy as np
import tensorflow as tf
import requests

import firebase_admin
from firebase_admin import credentials, db

# Class names
class_names = [
    "anthracnose",
    "bacterial_spot",
    "downy_mildew",
    "early_blight",
    "late_blight",
    "mosaic_virus",
    "powdery_mildew",
    "rust_mildew",
    "septoria_leaf_spot",
    "healthy"
]

suggestions = {
    "healthy": "Plant is healthy. Maintain proper care.",

    "anthracnose": "Use copper fungicide. Remove infected leaves.",
    "bacterial_spot": "Avoid overhead watering. Remove infected parts.",
    "downy_mildew": "Improve airflow. Use fungicide like Mancozeb.",
    "early_blight": "Use Chlorothalonil. Remove infected leaves.",
    "late_blight": "Use Metalaxyl. Destroy infected plants.",
    "mosaic_virus": "Remove infected plants. Control insects.",
    "powdery_mildew": "Use sulfur fungicide. Increase sunlight exposure.",
    "rust_mildew": "Apply fungicide. Remove affected leaves.",
    "septoria_leaf_spot": "Remove lower leaves. Use fungicide spray."
}

# Telegram
bot_token = "8118545600:AAEXOoY-kb6SYPPSzbl6Z3kfjL-aMUVhZOI"
chat_id = "8287813677"

def send_alert(disease, confidence):
    suggestion = suggestions.get(disease, "")

    lat = gps_data["lat"]
    lon = gps_data["lon"]

    message = f"""
🚨 Disease Detected!

🌿 Disease: {disease}
📊 Confidence: {confidence:.2f}

📍 Location:
https://maps.google.com/?q={lat},{lon}

💡 Suggestion:
{suggestion}
"""
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    requests.get(url, params={"chat_id": chat_id, "text": message})

# Firebase
cred = credentials.Certificate("leaf-disease-detection-34d34-firebase-adminsdk-fbsvc-1285d4bb06.json")

firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://leaf-disease-detection-34d34-default-rtdb.asia-southeast1.firebasedatabase.app/'
})

# Load model

import tensorflow as tf

model=tf.keras.layers.TFSMLayer(
    "fiinal_model",
    call_endpoint="serving_default"
)
def run_detection():
    global detection_running

    if detection_running:
        print("⚠ Detection already running")
        return

    detection_running = True
cap = cv2.VideoCapture("video.mp4")

last_sent = None
prediction_buffer = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Crop center
    h, w, _ = frame.shape
    crop = frame[h//4:3*h//4, w//4:3*w//4]

    # Sharpen
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    crop = cv2.filter2D(crop, -1, kernel)

    # Preprocess
    crop = cv2.resize(crop, (224, 224))
    crop = crop / 255.0
    crop = np.expand_dims(crop, axis=0)

    # Predict
    pred = model(crop)
    pred_array = list(pred.values())[0].numpy()[0]

    pred_index = np.argmax(pred_array)
    if pred_index >= len(class_names):
        print("⚠ Invalid prediction index, skipping...")
        continue
    pred_value = pred_array[pred_index]
    disease_name = class_names[pred_index]

    # Confidence filter
    if pred_value > 0.7:
        prediction_buffer.append(disease_name)
    else:
        prediction_buffer.append("uncertain")

    if len(prediction_buffer) > 15:
        prediction_buffer.pop(0)

    final_prediction = max(set(prediction_buffer), key=prediction_buffer.count)

    print(f"Raw: {disease_name} | Final: {final_prediction} | Conf: {pred_value:.2f}")

    ref = db.reference("drone")

    # Disease case
    if final_prediction not in ["healthy", "uncertain"]:

        ref.set({
            "status": "DISEASE DETECTED",
            "disease": final_prediction,
            "confidence": float(pred_value)
        })

        if final_prediction != last_sent:
            print("📩 Sending Telegram alert...")
            send_alert(final_prediction, pred_value)
            last_sent = final_prediction

    # Healthy case
    else:
        ref.set({
            "status": "HEALTHY",
            "confidence": float(pred_value)
        })

    # Display
    cv2.putText(frame, f"{final_prediction} ({pred_value:.2f})",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.imshow("Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detection_running = False
def start_detection_thread():
    thread = threading.Thread(target=run_detection, daemon=True)
    thread.start()
import cv2
import numpy as np
import tensorflow as tf
import requests

import firebase_admin
from firebase_admin import credentials, db

# Class names
class_names = ["bacterial_spot", "early_blight", "healthy", "late_blight"]

suggestions = {
    "healthy": "Plant is healthy. Maintain regular watering and proper sunlight.",
    "late_blight": "Remove infected leaves. Use Mancozeb or Metalaxyl.",
    "early_blight": "Use Chlorothalonil. Improve air circulation.",
    "bacterial_spot": "Remove infected parts. Avoid overhead watering."
}

# Telegram
bot_token = "8118545600:AAEXOoY-kb6SYPPSzbl6Z3kfjL-aMUVhZOI"
chat_id = "8287813677"

def send_alert(disease, confidence):
    suggestion = suggestions.get(disease, "")

    message = f"""
🚨 Disease Detected!

🌿 Disease: {disease}
📊 Confidence: {confidence:.2f}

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
model = tf.keras.layers.TFSMLayer(
    "final_model",
    call_endpoint="serving_default"
)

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
    pred_value = pred_array[pred_index]
    disease_name = class_names[pred_index]

    # Confidence filter
    if pred_value > 0.5:
        prediction_buffer.append(disease_name)
    else:
        prediction_buffer.append("uncertain")

    if len(prediction_buffer) > 10:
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
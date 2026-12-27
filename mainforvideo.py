import cv2
import numpy as np
import tensorflow as tf
import requests

import firebase_admin
from firebase_admin import credentials, db

# ✅ Correct class names (must match training)
class_names = ["bacterial_spot", "early_bright", "healthy", "late_bright"]

suggestions = {
    "healthy": "Plant is healthy. Maintain regular watering and proper sunlight.",
    "late_bright": "Remove infected leaves immediately. Apply fungicides like Mancozeb or Metalaxyl.",
    "early_bright": "Use fungicides such as Chlorothalonil. Improve air circulation.",
    "bacterial_spot": "Remove infected parts. Avoid overhead watering. Use copper-based bactericides."
}

# 🔔 Telegram setup
bot_token = "8118545600:AAEXOoY-kb6SYPPSzbl6Z3kfjL-aMUVhZOI"
chat_id = "8287813677"

def send_alert(disease, confidence):
    suggestion = suggestions.get(disease, "No suggestion available")

    message = f"""
🚨 Disease Detected!

🌿 Disease: {disease}
📊 Confidence: {confidence:.2f}

💡 Suggestion:
{suggestion}
"""

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"

    requests.get(url, params={
        "chat_id": chat_id,
        "text": message
    })

# Firebase setup
cred = credentials.Certificate("leaf-disease-detection-34d34-firebase-adminsdk-fbsvc-1285d4bb06.json")

firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://leaf-disease-detection-34d34-default-rtdb.asia-southeast1.firebasedatabase.app/'
})

# ✅ Load model (.keras)
model = tf.keras.layers.TFSMLayer(
    "final_model",
    call_endpoint="serving_default"
)

# Read video
import cv2
import numpy as np

cap = cv2.VideoCapture("video.mp4")  # or 0 for webcam

last_sent = None
prediction_buffer = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    crop = frame[h//4:3*h//4, w//4:3*w//4]

    # ✅ STEP 1: Deblur (Sharpening)
    kernel = np.array([[0, -1, 0],
                       [-1, 5,-1],
                       [0, -1, 0]])
    crop = cv2.filter2D(crop, -1, kernel)

    # Resize + normalize
    crop = cv2.resize(crop, (224,224))
    crop = crop / 255.0
    crop = np.reshape(crop, (1,224,224,3))

    # Prediction
    pred = model(crop)
    pred_array = list(pred.values())[0].numpy()[0]

    pred_index = np.argmax(pred_array)
    pred_value = pred_array[pred_index]
    disease_name = class_names[pred_index].strip()

    # ✅ STEP 2: Confidence filter
    if pred_value > 0.6:
        prediction_buffer.append(disease_name)
    else:
        prediction_buffer.append("uncertain")

    # Keep last 10 predictions
    if len(prediction_buffer) > 10:
        prediction_buffer.pop(0)

    # ✅ STEP 3: Majority voting (stability)
    final_prediction = max(set(prediction_buffer), key=prediction_buffer.count)

    print(f"Raw: {disease_name} | Final: {final_prediction} | Conf: {pred_value:.2f}")

    ref = db.reference("drone")
    last_sent = None
    if final_prediction != "healthy" and final_prediction != "uncertain":

        ref.set({
            "status": "DISEASE DETECTED",
            "disease": final_prediction,
            "confidence": float(pred_value)
        })

        # ✅ TELEGRAM CALL (ONLY ONCE)
        if final_prediction != last_sent:
            print("📩 Sending Telegram alert...")
            send_alert(final_prediction, pred_value)
            last_sent = final_prediction

        else:
            ref.set({
                "status": "HEALTHY",
                "confidence": float(pred_value)
            })

    # Display
    cv2.putText(frame, f"{final_prediction} ({pred_value:.2f})",
                (20,40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0,255,0), 2)

    cv2.imshow("Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

    # ✅ Correct prediction
pred = model(frame)

pred_array = list(pred.values())[0].numpy()[0]

pred_index = np.argmax(pred_array)
pred_value = pred_array[pred_index]

disease_name = class_names[pred_index]

print(f"Confidence: {pred_value:.4f}")
print(f"Disease: {disease_name}")

ref = db.reference("drone")
disease_name = disease_name.strip()

if disease_name != "Healthy":
    print("Detected:", disease_name)
    print("✅ Disease detected")


    ref.set({
        "status": "DISEASE DETECTED",
        "disease": disease_name,
        "confidence": float(pred_value)
    })

    send_alert(disease_name, pred_value)

else:
    print("✅ Plant is healthy")

    ref.set({
        "status": "HEALTHY",
        "confidence": float(pred_value)
    })
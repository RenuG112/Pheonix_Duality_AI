import cv2
import numpy as np
from tensorflow.keras.models import model_from_json  # ✅ Updated import

# Load trained model
with open("Model/model.json", "r") as json_file:
    loaded_model = model_from_json(json_file.read())

loaded_model.load_weights("Model/model_weights.h5")
print("✅ Model loaded successfully")

# Load face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Path to video
video_path = "sample_test_video.mp4"  # ✅ Make sure this file exists
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Could not open video.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    resized = cv2.resize(frame, (640, 360))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        face = resized[y:y+h, x:x+w]
        face = cv2.resize(face, (64, 64))
        face = np.asarray(face).astype("float32") / 255.0
        face = face.reshape(1, 64, 64, 3)

        pred = loaded_model.predict(face)
        label = np.argmax(pred)

        text = "FAKE" if label == 0 else "REAL"
        color = (0, 0, 255) if label == 0 else (0, 255, 0)

        cv2.rectangle(resized, (x, y), (x + w, y + h), color, 2)
        cv2.putText(resized, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Prediction", resized)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

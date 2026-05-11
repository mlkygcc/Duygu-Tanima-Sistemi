from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
import cv2
import io

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = tf.keras.models.load_model("fer2013_model.h5") 

EMOTIONS = ['Kizgin', 'Igrenme', 'Korku', 'Mutlu', 'Uzgun', 'Saskin', 'Notr']

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

@app.post("/predict")
async def predict_emotion(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) == 0:
        return {"error": "Yuz bulunamadi."}
    
    x, y, w, h = faces[0]
    
    face_roi = gray_image[y:y+h, x:x+w]

    resized_face = cv2.resize(face_roi, (48, 48))

    normalized_face = resized_face / 255.0

    reshaped_face = np.reshape(normalized_face, (1, 48, 48, 1))

    predictions = model.predict(reshaped_face)

    max_index = int(np.argmax(predictions[0]))

    predicted_emotion = EMOTIONS[max_index]
    confidence = float(predictions[0][max_index])

    return {
        "emotion": predicted_emotion,
        "confidence": confidence,
        "face_coordinates": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
    }
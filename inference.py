import cv2
import os
import numpy as np
from tensorflow.keras.models import load_model

IMG_SIZE = (96, 96)
AGE_BINS = [0,10,20,30,40,50,60,70,80,90,120]  # 10 classes
AGE_BIN_LABELS = ["0-10","11-20","21-30","31-40","41-50","51-60","61-70","71-80","81-90","91+"]

def preprocess_image(img_bgr):
    img = cv2.resize(img_bgr, IMG_SIZE)
    img = img.astype(np.float32) / 255.0
    return img

def load_models(gender_path="models/gender_model.h5", age_path="models/age_model.h5"):
    gender_model = load_model(gender_path)
    age_model = load_model(age_path)
    return gender_model, age_model

def detect_face_or_full(img_bgr, cascade_path="haarcascade_frontalface_default.xml"):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Try local file; otherwise fallback to OpenCV's built-in path
    if not os.path.exists(cascade_path):
        import cv2
import os
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))
    if len(faces) == 0:
        # fallback: use whole image
        h, w = img_bgr.shape[:2]
        return [(0,0,w,h)]
    return faces

def predict(gender_model, age_model, img_bgr):
    faces = detect_face_or_full(img_bgr)
    results = []
    for (x,y,w,h) in faces:
        face_bgr = img_bgr[y:y+h, x:x+w]
        face = preprocess_image(face_bgr)
        face_in = np.expand_dims(face, axis=0)

        # Gender (sigmoid)
        gprob = float(gender_model.predict(face_in, verbose=0)[0][0])
        gender_idx = 1 if gprob >= 0.5 else 0
        gender_label = "Female" if gender_idx == 1 else "Male"
        gender_conf = gprob if gender_idx == 1 else (1.0 - gprob)

        # Age (softmax over 10 bins)
        age_probs = age_model.predict(face_in, verbose=0)[0]
        age_idx = int(np.argmax(age_probs))
        age_label = AGE_BIN_LABELS[age_idx]
        age_conf = float(np.max(age_probs))

        results.append({
            "box": (int(x), int(y), int(w), int(h)),
            "gender": {"label": gender_label, "confidence": gender_conf},
            "age": {"label": age_label, "confidence": age_conf}
        })
    return results

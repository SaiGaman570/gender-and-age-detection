import os
import io
import cv2
import numpy as np
from PIL import Image
import streamlit as st
from inference import load_models, predict

st.set_page_config(page_title="Gender & Age Prediction", page_icon="🧠", layout="centered")
st.title("🧠 Gender & Age Prediction (UTKFace CNN)")
st.caption("Upload an image or use your webcam. The app detects faces and predicts gender + age bin.")

# Model paths
GENDER_PATH = "models/gender_model.h5"
AGE_PATH = "models/age_model.h5"

# Check models exist
if not (os.path.exists(GENDER_PATH) and os.path.exists(AGE_PATH)):
    st.warning("Models not found. Train them first with `python train_models.py` or place your .h5 files in `models/`.")
else:
    gender_model, age_model = load_models(GENDER_PATH, AGE_PATH)
    st.success("Models loaded successfully.")

mode = st.sidebar.radio("Input mode", ["Upload Image", "Webcam"], index=0)

def pil_to_bgr(pil_img: Image.Image):
    rgb = np.array(pil_img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr

if mode == "Upload Image":
    file = st.file_uploader("Choose an image", type=["jpg","jpeg","png"])
    if file is not None and os.path.exists(GENDER_PATH) and os.path.exists(AGE_PATH):
        pil_img = Image.open(file).convert("RGB")
        img_bgr = pil_to_bgr(pil_img)
        results = predict(gender_model, age_model, img_bgr)

        # Draw results
        img_draw = img_bgr.copy()
        for r in results:
            x,y,w,h = r["box"]
            cv2.rectangle(img_draw, (x,y), (x+w,y+h), (0,255,0), 2)
            label = f"{r['gender']['label']} {r['gender']['confidence']*100:.1f}% | Age: {r['age']['label']} {r['age']['confidence']*100:.1f}%"
            cv2.putText(img_draw, label, (x, max(0,y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2, cv2.LINE_AA)

        st.image(cv2.cvtColor(img_draw, cv2.COLOR_BGR2RGB), caption="Predictions", use_container_width=True)

else:  # Webcam
    cam_img = st.camera_input("Take a picture")
    if cam_img is not None and os.path.exists(GENDER_PATH) and os.path.exists(AGE_PATH):
        pil_img = Image.open(cam_img).convert("RGB")
        img_bgr = pil_to_bgr(pil_img)
        results = predict(gender_model, age_model, img_bgr)

        # Draw results
        img_draw = img_bgr.copy()
        for r in results:
            x,y,w,h = r["box"]
            cv2.rectangle(img_draw, (x,y), (x+w,y+h), (0,255,0), 2)
            label = f"{r['gender']['label']} {r['gender']['confidence']*100:.1f}% | Age: {r['age']['label']} {r['age']['confidence']*100:.1f}%"
            cv2.putText(img_draw, label, (x, max(0,y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2, cv2.LINE_AA)

        st.image(cv2.cvtColor(img_draw, cv2.COLOR_BGR2RGB), caption="Predictions", use_container_width=True)

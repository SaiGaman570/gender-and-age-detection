# Gender & Age Prediction (UTKFace) — Streamlit App

This repo contains:
- `train_models.py` — trains separate CNNs for gender and age (binned).
- `inference.py` — shared preprocessing + prediction helpers.
- `app_streamlit.py` — Streamlit web app for image upload or webcam capture.
- `haarcascade_frontalface_default.xml` — OpenCV face detector.

## Setup
```bash
pip install -r requirements.txt
```

## Train (optional if you already have models)
Place the UTKFace folder at `./UTKFace/` or change the path in `train_models.py`.
```bash
python train_models.py
```
The script will save:
- `models/gender_model.h5`
- `models/age_model.h5`

## Run the app
```bash
streamlit run app_streamlit.py
```

## Notes
- Age is predicted as one of 10 bins: `0-10, 11-20, ..., 91+`.
- Gender is binary: `0=Male, 1=Female` by UTKFace convention.
- If no face is detected, the whole image is used as fallback.

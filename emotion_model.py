import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Path to the pretrained emotion model
EMOTION_MODEL_PATH = "models/emotion/fer2013_mini_XCEPTION.102-0.66.hdf5"

# Load model once at import time
emotion_model = load_model(EMOTION_MODEL_PATH, compile=False)

# FER2013 label order used by Mini-Xception models:
# 0: Angry, 1: Disgust, 2: Fear, 3: Happy, 4: Sad, 5: Surprise, 6: Neutral
EMOTION_LABELS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
]

def predict_raw_emotion(face_bgr):
    """
    Take a face image (BGR, from OpenCV), return:
      - raw_label: one of EMOTION_LABELS
      - confidence: probability of that label (0-1)
    Model expects 48x48 grayscale input.
    """
    # Convert BGR -> grayscale
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)

    # Resize to 64x64 as expected by model
    gray_resized = cv2.resize(gray, (64, 64))


    # Normalize to [0, 1]
    gray_norm = gray_resized.astype("float32") / 255.0

    # Shape to (1, 64, 64, 1)
    input_img = np.expand_dims(gray_norm, axis=0)    # (1, 64, 64)
    input_img = np.expand_dims(input_img, axis=-1)   # (1, 64, 64, 1)
    # Predict probabilities
    preds = emotion_model.predict(input_img, verbose=0)[0]  # shape: (7,)

    idx = int(np.argmax(preds))
    label = EMOTION_LABELS[idx]
    confidence = float(preds[idx])

    return label, confidence

def classify_emotion_high_level(face_bgr):
    """
    Map 7 raw emotions -> 3 categories for your app:
      - 'happy'
      - 'sad'
      - 'neutral'
    """
    raw_label, confidence = predict_raw_emotion(face_bgr)

    # Group multiple negative emotions as "sad"
    if raw_label == "happy":
        return "happy"
    elif raw_label in ["sad", "angry", "fear", "disgust"]:
        return "sad"
    else:
        # surprise, neutral -> neutral
        return "neutral"
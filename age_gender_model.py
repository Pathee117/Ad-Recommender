import cv2
import numpy as np

# Paths to age/gender model files
AGE_PROTO = "models/age_gender/age_deploy.prototxt"
AGE_MODEL = "models/age_gender/age_net.caffemodel"
GENDER_PROTO = "models/age_gender/gender_deploy.prototxt"
GENDER_MODEL = "models/age_gender/gender_net.caffemodel"

# Mean values used during training of these models (BGR)
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

# Age buckets from the model (Adience dataset)
AGE_BUCKETS = [
    "(0-2)",
    "(4-6)",
    "(8-12)",
    "(15-20)",
    "(25-32)",
    "(38-43)",
    "(48-53)",
    "(60-100)",
]

# Midpoint ages for each bucket to map into kid/adult/old
AGE_BUCKET_MIDPOINTS = [1, 5, 10, 18, 28, 40, 50, 80]

# Gender labels from the model
GENDER_LABELS = ["male", "female"]

# Load the networks once
age_net = cv2.dnn.readNetFromCaffe(AGE_PROTO, AGE_MODEL)
gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)


def _make_blob(face_bgr):
    """
    Preprocess face image for the Caffe models:
    - BGR image
    - Resize to 227x227
    - Subtract mean values
    """
    blob = cv2.dnn.blobFromImage(
        face_bgr,
        scalefactor=1.0,
        size=(227, 227),
        mean=MODEL_MEAN_VALUES,
        swapRB=False,
        crop=False,
    )
    return blob


def predict_age_and_gender(face_bgr):
    """
    Run both age and gender models on a single face crop.

    Returns:
        gender (str): 'male' or 'female'
        age_bucket (str): e.g. '(25-32)'
        approx_age (float): midpoint of bucket, e.g. 28
    """
    if face_bgr is None or face_bgr.size == 0:
        return None, None, None

    blob = _make_blob(face_bgr)

    # Predict gender
    gender_net.setInput(blob)
    gender_preds = gender_net.forward()[0]  # shape: (2,)
    gender_idx = int(np.argmax(gender_preds))
    gender = GENDER_LABELS[gender_idx]

    # Predict age
    age_net.setInput(blob)
    age_preds = age_net.forward()[0]  # shape: (8,)
    age_idx = int(np.argmax(age_preds))
    age_bucket = AGE_BUCKETS[age_idx]
    approx_age = AGE_BUCKET_MIDPOINTS[age_idx]

    return gender, age_bucket, approx_age


def classify_age_group_and_gender(face_bgr):
    """
    High-level helper for your app.

    Returns:
        age_group (str): 'kid', 'adult', or 'old'
        gender (str): 'male' or 'female'
    """
    gender, age_bucket, approx_age = predict_age_and_gender(face_bgr)

    if approx_age is None:
        # Fallback if something goes wrong
        return "adult", "male"

    if approx_age < 16:
        age_group = "kid"
    elif approx_age < 60:
        age_group = "adult"
    else:
        age_group = "old"

    return age_group, gender
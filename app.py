import cv2
import numpy as np

from emotion_model import classify_emotion_high_level

# Paths
FACE_CASCADE_PATH = "cascades/haarcascade_frontalface_default.xml"

# Load face cascade
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

def classify_age_group(face_img):
    """
    Placeholder: classify as kid/adult/old.
    For now, always return 'adult'.
    Later, we'll plug in a CNN model.
    """
    return "adult"

def classify_gender(face_img):
    """
    Placeholder: male/female.
    For now, always return 'male'.
    """
    return "male"



def recommend_ad(age_group, gender, emotion):
    """
    Simple rule-based ad recommendation.
    Later we can load real ad data.
    """
    if age_group == "kid":
        return "Toy Store Ad"
    if age_group == "old":
        return "Health Insurance Ad"

    # Adult
    if gender == "male" and emotion == "happy":
        return "Sports Car Ad"
    if gender == "female" and emotion == "happy":
        return "Fashion Brand Ad"

    # Default
    return "Generic Online Shopping Ad"

def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open webcam")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break


        # Flip the frame horizontally for display
        flipped_frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(flipped_frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(60, 60)
        )

        ad_text = "No face detected"

        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(flipped_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Extract face ROI
            face_roi_color = flipped_frame[y:y + h, x:x + w]

            # Classify attributes (placeholder for now)
            age_group = classify_age_group(face_roi_color)
            gender = classify_gender(face_roi_color)
            emotion = classify_emotion_high_level(face_roi_color)

            # Recommend ad
            ad_text = recommend_ad(age_group, gender, emotion)

            # Put the labels above the face
            label = f"{age_group}, {gender}, {emotion}"
            cv2.putText(flipped_frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Show ad recommendation at bottom
        cv2.rectangle(flipped_frame, (0, flipped_frame.shape[0] - 40),
                      (flipped_frame.shape[1], flipped_frame.shape[0]), (0, 0, 0), -1)
        cv2.putText(flipped_frame, f"Ad: {ad_text}", (10, flipped_frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Smart Ad Recommender - Press q to quit", flipped_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
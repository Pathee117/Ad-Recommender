# AD-Recommender

An intelligent real-time advertisement recommendation system that analyzes facial attributes using computer vision and deep learning to suggest personalized ads.

## 🚀 Features

- **Real-time Face Detection**: Uses Haar Cascade classifier to detect faces from webcam feed
- **Emotion Recognition**: Classifies emotions into happy, sad, or neutral using a pre-trained Mini-Xception model trained on FER2013 dataset
- **Age Estimation**: Predicts age groups (kid, adult, old) using Caffe-based deep learning models
- **Gender Classification**: Identifies gender (male/female) using pre-trained Caffe models
- **Smart Ad Recommendations**: Rule-based system that recommends targeted advertisements based on detected attributes

## 📋 Requirements

### Python Version
This project requires **Python 3.11**. 

### Dependencies
- TensorFlow/Keras (for emotion recognition)
- OpenCV (for face detection and DNN models)
- NumPy (for array operations)

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Pathee117/Ad-Recommender.git
   cd ad-recommender
   ```

2. **Create and activate virtual environment**
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate  # On macOS/Linux
   ```

3. **Install required packages**
   ```bash
   pip install tensorflow keras opencv-python numpy
   ```

4. **Download required model files**
   
   The project requires several pre-trained models:
   
   - **Emotion Model**: `models/emotion/fer2013_mini_XCEPTION.102-0.66.hdf5`
   - **Age Model**: 
     - `models/age_gender/age_deploy.prototxt`
     - `models/age_gender/age_net.caffemodel`
   - **Gender Model**:
     - `models/age_gender/gender_deploy.prototxt`
     - `models/age_gender/gender_net.caffemodel`
   - **Face Cascade**: `cascades/haarcascade_frontalface_default.xml`

## 🎯 Usage

Run the main application:
```bash
python app.py
```

- The webcam feed will open showing real-time face detection and analysis
- Press **'q'** to quit the application

## 📁 Project Structure

```
ad-recommender/
├── app.py                      # Main application entry point
├── emotion_model.py            # Emotion classification module
├── age_gender_model.py         # Age and gender prediction module
├── cascades/                   # Haar Cascade files
│   └── haarcascade_frontalface_default.xml
├── models/
│   ├── emotion/               # Emotion recognition model
│   │   └── fer2013_mini_XCEPTION.102-0.66.hdf5
│   └── age_gender/            # Age and gender models
│       ├── age_deploy.prototxt
│       ├── age_net.caffemodel
│       ├── gender_deploy.prototxt
│       └── gender_net.caffemodel
└── .venv/                     # Virtual environment
```

## 🧠 How It Works

### 1. Face Detection
- Uses OpenCV's Haar Cascade classifier to detect faces in real-time from webcam
- Draws bounding boxes around detected faces

### 2. Emotion Recognition
- Extracts face ROI (Region of Interest)
- Converts to grayscale and resizes to 64x64 pixels
- Uses Mini-Xception CNN model trained on FER2013 dataset
- Classifies into 7 emotions: angry, disgust, fear, happy, sad, surprise, neutral
- Maps to 3 high-level categories: happy, sad, neutral

### 3. Age & Gender Prediction
- Uses pre-trained Caffe models from the Adience dataset
- Preprocesses face to 227x227 pixels with mean subtraction
- **Age**: Predicts one of 8 age buckets, then maps to kid (<16), adult (16-59), old (60+)
- **Gender**: Binary classification (male/female)

### 4. Ad Recommendation
Rule-based system:
- **Kids**: Toy Store Ads
- **Elderly**: Health Insurance Ads
- **Adult Male + Happy**: Sports Car Ads
- **Adult Female + Happy**: Fashion Brand Ads
- **Default**: Generic Online Shopping Ads

## 🔧 Key Functions

### `emotion_model.py`
- `predict_raw_emotion(face_bgr)`: Returns raw emotion label and confidence
- `classify_emotion_high_level(face_bgr)`: Returns simplified emotion (happy/sad/neutral)

### `age_gender_model.py`
- `predict_age_and_gender(face_bgr)`: Returns gender, age bucket, and approximate age
- `classify_age_group_and_gender(face_bgr)`: Returns age group (kid/adult/old) and gender

### `app.py`
- `recommend_ad(age_group, gender, emotion)`: Returns personalized ad recommendation
- `main()`: Main loop for webcam capture, face detection, and real-time analysis

## 🎨 Display Features

- **Mirrored Camera Feed**: Horizontally flipped for natural viewing
- **Face Detection Box**: Green rectangle around detected faces
- **Attribute Labels**: Displays age group, gender, and emotion above face
- **Ad Banner**: Black banner at bottom showing recommended advertisement

## 🐛 Troubleshooting

### Model Loading Errors
If you encounter `ValueError: Argument(s) not recognized: {'lr': ...}`:
- This is due to Keras version compatibility
- Solution: Load models with `compile=False` (already implemented)

### Import Errors
If `tensorflow.keras.models` cannot be resolved:
- Ensure virtual environment is activated
- Verify TensorFlow is installed: `pip list | grep tensorflow`
- Restart VS Code and select correct Python interpreter (`.venv/bin/python`)

### Camera Issues
- Ensure webcam permissions are granted
- Try changing camera index in `cv2.VideoCapture(0)` to 1 or 2

## 📝 Future Enhancements

- [ ] Load real advertisement data from database
- [ ] Implement A/B testing for ad effectiveness
- [ ] Add multi-face support with individual recommendations
- [ ] Integrate with actual ad serving platforms
- [ ] Add analytics dashboard for demographic insights
- [ ] Improve emotion detection accuracy with ensemble models

## 📄 License

This project is for educational purposes.

## 👥 Contributors

- Pathee117

## 🙏 Acknowledgments

- FER2013 dataset for emotion recognition training
- Adience dataset for age/gender models
- OpenCV community for Haar Cascade classifiers

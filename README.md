
<p align="center">
   <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" alt="Python Version">
   <img src="https://img.shields.io/badge/OpenCV-%3E=4.0-green?logo=opencv" alt="OpenCV">
   <img src="https://img.shields.io/badge/TensorFlow-%3E=2.0-orange?logo=tensorflow" alt="TensorFlow">
   <img src="https://img.shields.io/badge/License-MIT-lightgrey.svg" alt="License">
</p>

<h1 align="center">AD-Recommender</h1>

<p align="center">
   <b>Real-time Smart Advertisement Recommendation System</b><br>
   <i>Personalized ads using face, age, gender, and emotion recognition</i>
</p>

---



An intelligent real-time advertisement recommendation system that analyzes facial attributes using computer vision and deep learning to suggest personalized ads.


## 🚀 Features

✨ <b>Real-time Face Detection</b>: Haar Cascade classifier for fast webcam face detection<br>
😊 <b>Emotion Recognition</b>: Mini-Xception model (FER2013) for happy, sad, neutral<br>
🎂 <b>Age Estimation</b>: Caffe DNN predicts kid, adult, old<br>
🚻 <b>Gender Classification</b>: Caffe DNN for male/female<br>
🎯 <b>Smart Ad Recommendations</b>: Rule-based, personalized ad suggestions


## 📋 Requirements


### Python Version

* This project requires <b>Python 3.11</b>.


### Dependencies

* TensorFlow/Keras (for emotion recognition)
* OpenCV (for face detection and DNN models)
* NumPy (for array operations)


## 🛠️ Installation

<ol>
<li><b>Clone the repository</b>

<pre><code>git clone https://github.com/Pathee117/Ad-Recommender.git
cd ad-recommender
</code></pre>
</li>
<li><b>Create and activate virtual environment</b>

<pre><code>python3.11 -m venv .venv
source .venv/bin/activate  # On macOS/Linux
</code></pre>
</li>
<li><b>Install required packages</b>

<pre><code>pip install tensorflow keras opencv-python numpy
</code></pre>
</li>
<li><b>Download required model files</b>

<pre><code>chmod +x scripts/download_models.sh
./scripts/download_models.sh
</code></pre>


#### Model files downloaded:

• <b>Emotion Model</b>: <code>models/emotion/fer2013_mini_XCEPTION.102-0.66.hdf5</code><br>
• <b>Age Model</b>: <code>models/age_gender/age_deploy.prototxt</code>, <code>models/age_gender/age_net.caffemodel</code><br>
• <b>Gender Model</b>: <code>models/age_gender/gender_deploy.prototxt</code>, <code>models/age_gender/gender_net.caffemodel</code><br>
• <b>Face Cascade</b>: <code>cascades/haarcascade_frontalface_default.xml</code>
</li>
</ol>


## 🎯 Usage

<pre><code>python app.py
</code></pre>

• The webcam feed will open showing real-time face detection and analysis<br>
• Press <b>'q'</b> to quit the application


## 📁 Project Structure

<details>
<summary>Click to expand</summary>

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
</pre>
</details>


```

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

### 1. Face Detection

• Uses OpenCV's Haar Cascade classifier to detect faces in real-time from webcam<br>
• Draws bounding boxes around detected faces


### 2. Emotion Recognition

• Extracts face ROI (Region of Interest)<br>
• Converts to grayscale and resizes to 64x64 pixels<br>
• Uses Mini-Xception CNN model trained on FER2013 dataset<br>
• Classifies into 7 emotions: angry, disgust, fear, happy, sad, surprise, neutral<br>
• Maps to 3 high-level categories: happy, sad, neutral


### 3. Age & Gender Prediction

• Uses pre-trained Caffe models from the Adience dataset<br>
• Preprocesses face to 227x227 pixels with mean subtraction<br>
• <b>Age</b>: Predicts one of 8 age buckets, then maps to kid (<16), adult (16-59), old (60+)<br>
• <b>Gender</b>: Binary classification (male/female)


### 4. Ad Recommendation

Rule-based system:<br>
• <b>Kids</b>: Toy Store Ads<br>
• <b>Elderly</b>: Health Insurance Ads<br>
• <b>Adult Male + Happy</b>: Sports Car Ads<br>
• <b>Adult Female + Happy</b>: Fashion Brand Ads<br>
• <b>Default</b>: Generic Online Shopping Ads


## 🔧 Key Functions


#### emotion_model.py

• `predict_raw_emotion(face_bgr)`: Returns raw emotion label and confidence<br>
• `classify_emotion_high_level(face_bgr)`: Returns simplified emotion (happy/sad/neutral)

#### age_gender_model.py

• `predict_age_and_gender(face_bgr)`: Returns gender, age bucket, and approximate age<br>
• `classify_age_group_and_gender(face_bgr)`: Returns age group (kid/adult/old) and gender

#### app.py

• `recommend_ad(age_group, gender, emotion)`: Returns personalized ad recommendation<br>
• `main()`: Main loop for webcam capture, face detection, and real-time analysis


## 🎨 Display Features

• <b>Mirrored Camera Feed</b>: Horizontally flipped for natural viewing<br>
• <b>Face Detection Box</b>: Green rectangle around detected faces<br>
• <b>Attribute Labels</b>: Displays age group, gender, and emotion above face<br>
• <b>Ad Banner</b>: Black banner at bottom showing recommended advertisement


## 🐛 Troubleshooting


#### Model Loading Errors

If you encounter `ValueError: Argument(s) not recognized: {'lr': ...}`:
• This is due to Keras version compatibility<br>
• Solution: Load models with `compile=False` (already implemented)

#### Import Errors

If `tensorflow.keras.models` cannot be resolved:
• Ensure virtual environment is activated<br>
• Verify TensorFlow is installed: `pip list | grep tensorflow`<br>
• Restart VS Code and select correct Python interpreter (`.venv/bin/python`)

#### Camera Issues

• Ensure webcam permissions are granted<br>
• Try changing camera index in `cv2.VideoCapture(0)` to 1 or 2


## 📝 Future Enhancements

- [ ] Load real advertisement data from database
- [ ] Implement A/B testing for ad effectiveness
- [ ] Add multi-face support with individual recommendations
- [ ] Integrate with actual ad serving platforms
- [ ] Add analytics dashboard for demographic insights
- [ ] Improve emotion detection accuracy with ensemble models


## 📄 License

This project is for educational purposes.

---


#### Contributors

• Pathee117

#### Acknowledgments

• FER2013 dataset for emotion recognition training<br>
• Adience dataset for age/gender models<br>
• OpenCV community for Haar Cascade classifiers

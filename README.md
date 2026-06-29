# 😊 Real-Time Facial Emotion Detection using Deep Learning

A real-time facial emotion recognition system built using **PyTorch**, **OpenCV**, and **Deep Learning**. The project classifies facial expressions from images or a live webcam feed into different emotions and demonstrates an end-to-end computer vision pipeline, including data preprocessing, model training, evaluation, and real-time inference.

---

## 🚀 Features

* 🎥 Real-time emotion detection using a webcam
* 🧠 Deep learning-based facial emotion classification
* 📊 Model evaluation using confusion matrix and classification report
* 📈 Training and validation performance visualization
* ⚡ GPU acceleration support with PyTorch
* 🖼️ Image-based emotion prediction
* 💾 Pre-trained model included for inference

---

## 📌 Supported Emotions

The model is trained to recognize the following facial expressions:

* 😀 Happy
* 😢 Sad
* 😠 Angry
* 😲 Surprise
* 😨 Fear
* 🤢 Disgust
* 😐 Neutral

---

# 🛠 Tech Stack

* Python
* PyTorch
* OpenCV
* NumPy
* Matplotlib
* Torchvision

---

# 📂 Project Structure

```text
Emotion-Detection/
│
├── dataset/
│   ├── train/
│   └── test/
│
├── models/
│   ├── best_emotion_model.pth
│   └── emotion_model.pth
│
├── train.py
├── predict.py
├── webcam.py
├── gpu_test.py
├── classes.py
├── requirements.txt
├── classification_report.txt
├── confusion_matrix.png
├── training_curves.png
├── .gitignore
└── README.md
```

---

# 🧠 Model Pipeline

```
Dataset
     │
     ▼
Image Preprocessing
     │
     ▼
Model Training
     │
     ▼
Model Evaluation
     │
     ▼
Real-Time Webcam Prediction
```

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/arnav123puri/Emotion-Detection-Deep-Learning.git
cd Emotion-Detection-Deep-Learning
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it (Windows):

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 🏋️ Train the Model

```bash
python train.py
```

The trained model will be saved in the `models/` directory.

---

# 🔍 Predict Emotion from an Image

```bash
python predict.py
```

---

# 🎥 Run Real-Time Emotion Detection

```bash
python webcam.py
```

The application will:

* Open the webcam
* Detect a face
* Predict the facial emotion
* Display the predicted emotion in real time

---

# 📊 Evaluation

Model performance is evaluated using:

* Classification Report
* Confusion Matrix
* Training & Validation Curves

Results included in this repository:

* `classification_report.txt`
* `confusion_matrix.png`
* `training_curves.png`

You can display the figures directly in GitHub:

```markdown
![Training Curves](training_curves.png)

![Confusion Matrix](confusion_matrix.png)
```

---

# 📁 Dataset

This project expects the dataset to be organized as:

```text
dataset/
├── train/
│   ├── angry/
│   ├── happy/
│   ├── sad/
│   ├── surprise/
│   ├── fear/
│   ├── disgust/
│   └── neutral/
│
└── test/
    ├── angry/
    ├── happy/
    ├── sad/
    ├── surprise/
    ├── fear/
    ├── disgust/
    └── neutral/
```

> If you are using the FER2013 dataset or another public dataset, download it separately and place it in the `dataset/` directory before training.

---

# 🚀 Future Improvements

* Improve accuracy using modern architectures such as EfficientNet or Vision Transformers
* Deploy as a web application using Flask or FastAPI
* Optimize inference for edge devices
* Add support for multiple face detection
* Export the model to ONNX or TensorRT
* Build a mobile version

---

# 👨‍💻 Author

**Arnav Puri**

B.Tech – Computer Science (Artificial Intelligence & Data Engineering)

GitHub: https://github.com/arnav123puri

---

## ⭐ If you found this project useful, consider giving it a star on GitHub!

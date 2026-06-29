import cv2
import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np
import mediapipe as mp

# ==================== CONFIG ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "./models/best_emotion_model.pth"
NUM_CLASSES = 7
CLASSES = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

EMOTION_COLORS = {
    'angry': (0, 0, 255),
    'disgust': (0, 140, 255),
    'fear': (0, 255, 255),
    'happy': (0, 255, 0),
    'sad': (255, 0, 0),
    'surprise': (255, 0, 255),
    'neutral': (128, 128, 128)
}

# ==================== PYTORCH MODEL ====================
class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super(EmotionCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.classifier(self.features(x))

model = EmotionCNN(NUM_CLASSES).to(DEVICE)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"Model loaded from {MODEL_PATH}")

# ==================== TRANSFORMS ====================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

# ==================== MEDIAPIPE FACE DETECTION ====================
# Legacy API (works with mediapipe 0.10.x)
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

face_detection = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

def predict_emotion(face_img):
    tensor = transform(face_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
    pred_idx = np.argmax(probabilities)
    emotion = CLASSES[pred_idx]
    confidence = probabilities[pred_idx] * 100
    top3_idx = np.argsort(probabilities)[-3:][::-1]
    top3 = [(CLASSES[i], probabilities[i]*100) for i in top3_idx]
    return emotion, confidence, top3

# ==================== WEBCAM LOOP ====================
def run_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    print("Webcam started with MediaPipe. Press 'Q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)
        
        if results.detections:
            for detection in results.detections:
                # Get bounding box
                bbox = detection.location_data.relative_bounding_box
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                box_w = int(bbox.width * w)
                box_h = int(bbox.height * h)
                
                x = max(0, x)
                y = max(0, y)
                x2 = min(w, x + box_w)
                y2 = min(h, y + box_h)
                
                if x2 - x < 48 or y2 - y < 48:
                    continue
                
                # Extract face and predict
                face_roi = cv2.cvtColor(frame[y:y2, x:x2], cv2.COLOR_BGR2GRAY)
                emotion, confidence, top3 = predict_emotion(face_roi)
                color = EMOTION_COLORS.get(emotion, (255, 255, 255))
                
                # Draw box
                cv2.rectangle(frame, (x, y), (x2, y2), color, 2)
                
                # Label
                label = f"{emotion.upper()} {confidence:.1f}%"
                (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x, y - text_h - 15), (x + text_w, y), color, -1)
                cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Top 3 side panel
                bar_x = x2 + 10
                for i, (emo, prob) in enumerate(top3):
                    if bar_x < w - 100:
                        bar_text = f"{emo}: {prob:.1f}%"
                        bar_y = y + 20 + (i * 25)
                        cv2.putText(frame, bar_text, (bar_x, bar_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
                # Draw MediaPipe keypoints
                mp_drawing.draw_detection(frame, detection)
        
        cv2.putText(frame, "MediaPipe | Press 'Q' to quit", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        cv2.imshow('Emotion Detector (MediaPipe)', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    face_detection.close()
    print("Webcam closed.")

if __name__ == "__main__":
    run_webcam()
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import sys

# ==================== CONFIG ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "./models/best_emotion_model.pth"
NUM_CLASSES = 7
CLASSES = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# ==================== MODEL (Same architecture as train.py) ====================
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

# Load model
model = EmotionCNN(NUM_CLASSES).to(DEVICE)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"Loaded model from {MODEL_PATH} (val acc: {checkpoint.get('val_acc', 'N/A')})")

# Transforms
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

def predict_image(image_path):
    if not os.path.exists(image_path):
        print(f"Error: File not found: {image_path}")
        return None
    
    image = Image.open(image_path)
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]
    
    # Sort by confidence
    results = sorted(zip(CLASSES, probabilities), key=lambda x: x[1], reverse=True)
    
    print(f"\nPrediction for: {image_path}")
    print("-" * 30)
    for emotion, prob in results:
        bar = "█" * int(prob * 20)
        print(f"{emotion:>10}: {prob*100:>5.1f}% {bar}")
    print("-" * 30)
    print(f"Result: {results[0][0].upper()} ({results[0][1]*100:.1f}%)\n")
    
    return results[0][0], results[0][1]

if __name__ == "__main__":
    # You can pass image path as argument: python predict.py ./dataset/test/happy/img.jpg
    if len(sys.argv) > 1:
        predict_image(sys.argv[1])
    else:
        # Default test - change this path to your image
        test_path = "./dataset/test/happy/example.jpg"
        predict_image(test_path)
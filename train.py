import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ==================== CONFIG ====================
DATA_PATH = "./dataset"          # Folder containing train/ and test/
IMG_SIZE = 48
BATCH_SIZE = 64                  # Higher batch size = more stable GPU training
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4              # L2 regularization (prevents overfitting)
NUM_CLASSES = 7
MODEL_SAVE_PATH = "./models/best_emotion_model.pth"

# 7 FER2013 emotions
CLASSES = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ==================== DATA AUGMENTATION (Anti-Overfitting) ====================
train_transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3)),  # Randomly blocks parts of face
])

val_test_transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

# ==================== LOAD DATA ====================
train_dir = os.path.join(DATA_PATH, 'train')
test_dir = os.path.join(DATA_PATH, 'test')

# If test folder doesn't exist, split train 80/20
if not os.path.exists(test_dir):
    print("No test folder found. Splitting train 80/20...")
    full_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    # Val should use NO augmentation
    val_dataset.dataset.transform = val_test_transform
else:
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(train_dir, transform=val_test_transform)
    # Split train into train/val (80/20)
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

test_dataset = datasets.ImageFolder(test_dir, transform=val_test_transform) if os.path.exists(test_dir) else None

# ==================== CLASS WEIGHTS (Handles Imbalance) ====================
# FER2013 is heavily imbalanced (disgust has very few images)
def get_class_weights(dataset):
    if isinstance(dataset, torch.utils.data.Subset):
        targets = [dataset.dataset.targets[i] for i in dataset.indices]
    else:
        targets = dataset.targets
    counts = Counter(targets)
    total = sum(counts.values())
    weights = [total / (NUM_CLASSES * counts[i]) for i in range(NUM_CLASSES)]
    return torch.tensor(weights, dtype=torch.float32)

class_weights = get_class_weights(train_dataset).to(device)
print(f"Class weights: {dict(zip(CLASSES, [round(w, 2) for w in class_weights.cpu().tolist()]))}")

# ==================== SAMPLER (Oversample minority classes) ====================
# Optional: Use weighted sampler so every batch has balanced classes
train_targets = [train_dataset.dataset.targets[i] for i in train_dataset.indices] if isinstance(train_dataset, torch.utils.data.Subset) else train_dataset.targets
sample_weights = [class_weights[t] for t in train_targets]
sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0) if test_dataset else None

print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset) if test_dataset else 'N/A'}")

# ==================== MODEL (Deeper + Regularized) ====================
class EmotionCNN(nn.Module):
    def __init__(self, num_classes=7):
        super(EmotionCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1: 48x48 -> 24x24
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            # Block 2: 24x24 -> 12x12
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            # Block 3: 12x12 -> 6x6
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            # Block 4: 6x6 -> Global Average Pooling
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),   # Reduces overfitting vs huge FC layers
            nn.Dropout(0.25),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),           # Heavy dropout before final decision
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = EmotionCNN(NUM_CLASSES).to(device)
print(f"Model params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# ==================== LOSS + OPTIMIZER + SCHEDULER ====================
# Label smoothing = 0.1 (prevents model from being too confident = overfitting)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1, weight=class_weights)

# AdamW = Adam + proper weight decay (much better than Adam for regularization)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# OneCycleLR: climbs to max LR then decays + momentum cycling (best for convergence)
steps_per_epoch = len(train_loader)
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LEARNING_RATE, epochs=EPOCHS,
    steps_per_epoch=steps_per_epoch, pct_start=0.3, anneal_strategy='cos'
)

# ==================== TRAINING LOOP ====================
train_losses, val_losses = [], []
train_accs, val_accs = [], []

best_val_acc = 0.0
patience = 12
patience_counter = 0

for epoch in range(EPOCHS):
    # ---- TRAIN ----
    model.train()
    train_loss, train_correct, train_total = 0, 0, 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # Gradient clipping (prevents exploding gradients)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        scheduler.step()
        
        train_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()
    
    train_acc = 100 * train_correct / train_total
    train_losses.append(train_loss / len(train_loader))
    train_accs.append(train_acc)
    
    # ---- VALIDATION ----
    model.eval()
    val_loss, val_correct, val_total = 0, 0, 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    
    val_acc = 100 * val_correct / val_total
    val_losses.append(val_loss / len(val_loader))
    val_accs.append(val_acc)
    
    current_lr = optimizer.param_groups[0]['lr']
    print(f"Epoch [{epoch+1:02d}/{EPOCHS}] LR:{current_lr:.1e} | "
          f"Train:{train_acc:.2f}% | Val:{val_acc:.2f}% | "
          f"Loss T:{train_losses[-1]:.4f} V:{val_losses[-1]:.4f}")
    
    # ---- SAVE BEST + EARLY STOPPING ----
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'classes': CLASSES,
        }, MODEL_SAVE_PATH)
        print(f"  -> Saved best model (val: {val_acc:.2f}%)")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered! No improvement for {patience} epochs.")
            break

print(f"\nBest validation accuracy: {best_val_acc:.2f}%")

# ==================== PLOTS ====================
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(train_accs, label='Train', linewidth=2)
plt.plot(val_accs, label='Val', linewidth=2)
plt.axhline(y=best_val_acc, color='g', linestyle='--', alpha=0.5, label=f'Best: {best_val_acc:.1f}%')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(train_losses, label='Train', linewidth=2)
plt.plot(val_losses, label='Val', linewidth=2)
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150)
plt.show()

# ==================== TEST EVALUATION ====================
if test_loader:
    # Load best model
    checkpoint = torch.load(MODEL_SAVE_PATH)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Confusion Matrix')
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()
    
    # Classification Report
    report = classification_report(all_labels, all_preds, target_names=CLASSES, digits=4)
    print("\nClassification Report:\n")
    print(report)
    
    with open('classification_report.txt', 'w') as f:
        f.write(f"Best Val Accuracy: {best_val_acc:.2f}%\n\n")
        f.write(report)
    
    print(f"\nSaved: training_curves.png | confusion_matrix.png | classification_report.txt")
    print(f"Model saved: {MODEL_SAVE_PATH}")
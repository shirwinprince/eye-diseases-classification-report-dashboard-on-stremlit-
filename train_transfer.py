import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import os

# ===== DEVICE SETUP =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ===== PATH SETTINGS =====
BASE_DIR = os.getcwd()
DATASET_PATH = os.path.join(BASE_DIR, "dataset")

# ===== TRANSFORMS =====
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ===== LOAD DATASET =====
# Corrected root and transform variable usage
full_dataset = datasets.ImageFolder(root=DATASET_PATH, transform=transform)

class_names = full_dataset.classes
print("\nClasses Found:", class_names)
print("Total Images:", len(full_dataset))

# ===== SPLIT DATASET =====
total = len(full_dataset)
train_size = int(0.7 * total)
valid_size = int(0.15 * total)
test_size  = total - train_size - valid_size

train_data, valid_data, test_data = random_split(
    full_dataset,
    [train_size, valid_size, test_size]
)

print("\nDataset Split:")
print("Train :", train_size)
print("Valid :", valid_size)
print("Test  :", test_size)

# ===== DATALOADERS =====
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_data, batch_size=32, shuffle=False)
test_loader  = DataLoader(test_data, batch_size=32, shuffle=False)

# ===== TRANSFER LEARNING MODEL =====
print("\nLoading Pretrained ResNet18...")
model = models.resnet18(pretrained=True)

# Freeze feature extraction layers
for param in model.parameters():
    param.requires_grad = False

num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, len(class_names))
)

model = model.to(device)

# ===== LOSS & OPTIMIZER =====
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# ===== TRAIN FUNCTION =====
def train_model(model, train_loader, valid_loader, epochs=10):
    train_acc_list = []
    valid_acc_list = []

    for epoch in range(epochs):
        model.train()
        correct = 0
        total = 0
        running_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_acc = 100 * correct / total
        train_acc_list.append(train_acc)

        print(f"\nEpoch {epoch+1}")
        print(f"Loss: {running_loss:.4f}")
        print(f"Train Accuracy: {train_acc:.2f}%")

        # ----- VALIDATION -----
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in valid_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        valid_acc = 100 * correct / total
        valid_acc_list.append(valid_acc)
        print(f"Validation Accuracy: {valid_acc:.2f}%")

    return train_acc_list, valid_acc_list

# ===== TRAINING START =====
train_acc, valid_acc = train_model(model, train_loader, valid_loader, epochs=10)

# ===== PLOT GRAPH =====
plt.plot(train_acc, label="Train Accuracy")
plt.plot(valid_acc, label="Validation Accuracy")
plt.legend()
plt.title("Training vs Validation Accuracy")
plt.show()

# ===== TEST EVALUATION =====
print("\nEvaluating on Test Data...")
all_preds = []
all_labels = []

model.eval()
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(all_labels, all_preds, target_names=class_names))

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(6,6))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=class_names,
            yticklabels=class_names)
plt.title("Confusion Matrix")
plt.show()

# ===== SAVE MODEL =====
MODEL_PATH = os.path.join(BASE_DIR, "eye_disease_model.pth")
torch.save(model.state_dict(), MODEL_PATH)
print("\nModel Saved at:", MODEL_PATH)

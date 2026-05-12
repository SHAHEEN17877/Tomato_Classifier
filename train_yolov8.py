from ultralytics import YOLO
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import os
import numpy as np

# 🔧 CONFIG
DATASET_PATH = "tomato_dataset"  # Update if needed
MODEL_TYPE = "yolov8n-cls.pt"
EPOCHS = 50
IMGSZ = 224

# ✅ Verify paths
train_dir = os.path.join(DATASET_PATH, "train")
val_dir = os.path.join(DATASET_PATH, "val")
assert os.path.isdir(train_dir), f"Train dir missing: {train_dir}"
assert os.path.isdir(val_dir), f"Val dir missing: {val_dir}"

# ✅ Load model
model = YOLO(MODEL_TYPE)

# ✅ Train
model.train(
    data=DATASET_PATH,
    epochs=EPOCHS,
    imgsz=IMGSZ,
    verbose=True
)

# ✅ Load best model
best_model_path = model.ckpt_path
model = YOLO(best_model_path)

# ✅ Evaluation
val_loader = torch.utils.data.DataLoader(
    torch.utils.data.ImageFolder(val_dir, transform=model.transforms["val"]),
    batch_size=32,
    shuffle=False
)

true_labels = []
pred_labels = []

with torch.no_grad():
    for imgs, labels in val_loader:
        preds = model(imgs, verbose=False)
        pred_classes = torch.argmax(preds[0].probs.data, dim=1)
        true_labels.extend(labels.numpy())
        pred_labels.extend(pred_classes.numpy())

# ✅ Class names
class_names = sorted(os.listdir(val_dir))

# 📊 Classification report
print("\n📝 Classification Report:\n")
print(classification_report(true_labels, pred_labels, target_names=class_names))

# 📉 Confusion matrix
cm = confusion_matrix(true_labels, pred_labels)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# 🧪 Optional: save report to CSV
import pandas as pd
report = classification_report(true_labels, pred_labels, target_names=class_names, output_dict=True)
df = pd.DataFrame(report).transpose()
df.to_csv("evaluation_report.csv")
print("✅ Evaluation saved: confusion_matrix.png, evaluation_report.csv")
import os
import torch
from ultralytics import YOLO


# ✅ Required YOLOv8 blocks
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules.conv import Conv, Concat
from ultralytics.nn.modules.block import C2f, Bottleneck, SPPF
from ultralytics.nn.modules.head import Detect  # ✅ Final addition!
from ultralytics.nn.modules.block import C2f, Bottleneck, SPPF, DFL  # ✅ Add DFL here


# ✅ Standard torch internals
import torch.nn.modules.container as container
import torch.nn.modules.conv as torch_conv
import torch.nn.modules.batchnorm as batchnorm
import torch.nn.modules.activation as activation
import torch.nn.modules.pooling as pooling
import torch.nn.modules.upsampling as upsampling

# ✅ Construct the absolute path safely
model_path = os.path.join("runs1", "classify", "train", "weights", "best.pt")
model = YOLO(model_path)

def load_yolo_model(model_path):
    model = YOLO(model_path)
    return model

model = load_yolo_model(model_path)


def run_inference(image_path, save_dir="static/results"):
    os.makedirs(save_dir, exist_ok=True)
    results = model(image_path, save=True, save_dir=save_dir)

    image_name = os.path.basename(image_path)
    saved_path = os.path.join(save_dir, image_name)

    predictions = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            coords = box.xyxy[0].tolist()
            predictions.append({
                "class_id": cls_id,
                "confidence": round(conf, 2),
                "bbox": [round(c, 2) for c in coords]
            })

    return saved_path, predictions

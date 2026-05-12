import cv2
from ultralytics import YOLO
import time
import os
import csv
from datetime import datetime

# === Setup ===
model = YOLO("backend/model/yolov8n.pt")
cap = cv2.VideoCapture(0)
assert cap.isOpened(), "❌ Could not open webcam"

class_names = ["Growing Stage", "Not Good", "Ripe", "Unripe"]

SAVE_DIR = "real_time/saved_alerts"
LOG_FILE = "real_time/detections_log.csv"
os.makedirs(SAVE_DIR, exist_ok=True)

# === Prepare CSV Logging ===
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "class", "confidence", "bbox"])

# === Main Loop ===
while True:
    ret, frame = cap.read()
    if not ret:
        break

    start = time.time()
    results = model(frame, imgsz=640, conf=0.5)

    save_this_frame = False

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = class_names[cls_id]

            # 🔴 Save if "Not Good"
            if label == "Not Good":
                save_this_frame = True

            # Log to CSV
            with open(LOG_FILE, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    datetime.now().isoformat(),
                    label,
                    round(conf, 2),
                    f"{x1},{y1},{x2},{y2}"
                ])

            # Draw box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255) if label == "Not Good" else (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # Save frame if needed
    if save_this_frame:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(os.path.join(SAVE_DIR, f"not_good_{ts}.jpg"), frame)

    # Show FPS
    fps = 1 / (time.time() - start)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # Display the frame
    cv2.imshow("🍅 Real-Time Detection (Q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
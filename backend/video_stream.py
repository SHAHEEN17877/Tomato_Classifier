# import cv2
# import os
# import csv
# import glob
# import time
# import requests
# from datetime import datetime
# from ultralytics import YOLO
# from flask import current_app, jsonify, Blueprint, render_template
# from flask_mail import Message
# from flask_login import current_user
# from extensions import mail
# import telegram
# from dotenv import load_dotenv
# load_dotenv()

# # Load model
# model_path = os.path.join("runs1", "classify", "train", "weights", "best.pt")
# model = YOLO(model_path)

# # Class names used in training
# class_names = ["Damaged", "Old", "Ripe", "Unripe"]

# # Alert & log setup
# SAVE_DIR = "static/results/not_good_stream"
# LOG_FILE = "detections_stream.csv"
# CONFIDENCE_THRESHOLD = 0.6

# os.makedirs(SAVE_DIR, exist_ok=True)

# if not os.path.exists(LOG_FILE):
#     with open(LOG_FILE, "w", newline="") as f:
#         writer = csv.writer(f)
#         writer.writerow(["timestamp", "class", "confidence", "note"])

# # Clean old alert images
# alert_images = sorted(glob.glob(os.path.join(SAVE_DIR, "alert_*.jpg")))
# if len(alert_images) > 50:
#     os.remove(alert_images[0])

# # Telegram alert
# def send_telegram_alert(timestamp, image_path):
#     try:
#         bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
#         chat_id = os.getenv("TELEGRAM_CHAT_ID")
#         if not bot_token or not chat_id:
#             print("❌ Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in environment")
#             return

#         bot = telegram.Bot(token=bot_token)
#         msg = f"🚨 Tomato Alert: 'Damaged' or 'Not Good' detected at {timestamp}"
#         bot.send_message(chat_id=chat_id, text=msg)

#         with open(image_path, "rb") as photo:
#             bot.send_photo(chat_id=chat_id, photo=photo)

#         print(f"✅ Telegram alert sent at {timestamp}")
#     except Exception as e:
#         print(f"❌ Telegram alert failed: {e}")

# # Email alert
# def send_alert_email(user_email, timestamp):
#     msg = Message(
#         subject="🚨 Tomato Alert: Damaged Detected",
#         recipients=[user_email],
#         body=f"A damaged tomato was detected at {timestamp}.\nCheck your saved images."
#     )
#     try:
#         mail.send(msg)
#         print(f"✅ Email alert sent to {user_email}")
#     except Exception as e:
#         print(f"❌ Email alert failed: {e}")

# # Stream from webcam
# cap = cv2.VideoCapture(0)

# import time

# CONFIDENCE_THRESHOLD = 0.5  # Change this to adjust filtering threshold

# def generate_frames():
#     prev_time = time.time()
    
#     while True:
#         success, frame = cap.read()
#         if not success:
#             break

#         # FPS calculation
#         current_time = time.time()
#         fps = 1.0 / (current_time - prev_time)
#         prev_time = current_time

#         results = model(frame, imgsz=224, conf=CONFIDENCE_THRESHOLD)
#         save_this_frame = False

#         for r in results:
#             if r.probs is None:
#                 continue
#             global latest_detection_result    
#             cls_id = int(r.probs.top1)
#             conf = float(r.probs.top1conf)
#             label = class_names[cls_id]
#             latest_detection_result = f"{label} ({conf:.2f})"
#             # Skip low-confidence predictions
#             if conf < CONFIDENCE_THRESHOLD:
#                 continue

#             # Draw label
#             cv2.putText(frame, f"{label} {conf:.2f}", (10, 30),
#                         cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

#             # 🚨 Save alert frame
#             if label in ["Not Good", "Damaged"]:
#                 ts = datetime.now().strftime("%Y%m%d_%H%M%S")
#                 img_path = os.path.join(SAVE_DIR, f"alert_{ts}.jpg")
#                 cv2.imwrite(img_path, frame)

#                 if current_user and hasattr(current_user, 'is_authenticated') and current_user.is_authenticated:
#                     send_alert_email(current_user.email, ts)

#                 send_telegram_alert(ts, img_path)

#             # Log to CSV
#             with open(LOG_FILE, "a", newline="") as f:
#                 writer = csv.writer(f)
#                 writer.writerow([datetime.now().isoformat(), label, round(conf, 2), "-"])

#         # Draw FPS
#         cv2.putText(frame, f"FPS: {fps:.2f}", (10, 60),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

#         # Stream frame
#         ret, buffer = cv2.imencode('.jpg', frame)
#         frame = buffer.tobytes()
    
#         yield (b'--frame\r\n'
#                b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# video_routes = Blueprint("video_routes", __name__)

# @video_routes.route("/detection_result")
# def get_detection_result():
#     return jsonify({"result": latest_detection_result})

import cv2
import os
import csv
import glob
from datetime import datetime
from ultralytics import YOLO
from flask import Response, Blueprint, jsonify
from flask_login import current_user
from flask_mail import Message
from dotenv import load_dotenv
import telegram

load_dotenv()

# Blueprint for routes
video_routes = Blueprint("video_routes", __name__)

# Load model
model = YOLO('runs1/classify/train/weights/best.pt')
class_names = ["Damaged", "Old", "Ripe", "Unripe"]

# Shared state
latest_detection_result = "Waiting for detection..."

# Constants
SAVE_DIR = "static/results/not_good_stream"
LOG_FILE = "detections_stream.csv"
CONFIDENCE_THRESHOLD = 0.6

os.makedirs(SAVE_DIR, exist_ok=True)

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "class", "confidence", "note"])

def send_telegram_alert(timestamp, image_path):
    try:
        bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
        chat_id = os.getenv("TELEGRAM_CHAT_ID")
        if not bot_token or not chat_id:
            print("❌ Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID in .env")
            return

        bot = telegram.Bot(token=bot_token)
        msg = f"🚨 Tomato Alert: 'Damaged' or 'Not Good' detected at {timestamp}"
        bot.send_message(chat_id=chat_id, text=msg)
        with open(image_path, "rb") as photo:
            bot.send_photo(chat_id=chat_id, photo=photo)
        print(f"✅ Telegram alert sent at {timestamp}")
    except Exception as e:
        print(f"❌ Telegram alert failed: {e}")

def send_alert_email(user_email, timestamp):
    msg = Message(
        subject="🚨 Tomato Alert: Damaged Detected",
        recipients=[user_email],
        body=f"A damaged tomato was detected at {timestamp}.\nCheck your saved images."
    )
    try:
        from extensions import mail
        mail.send(msg)
        print(f"✅ Email alert sent to {user_email}")
    except Exception as e:
        print(f"❌ Email alert failed: {e}")

@video_routes.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@video_routes.route("/detection_result")
def get_detection_result():
    return jsonify({"result": latest_detection_result})

def generate_frames():
    global latest_detection_result

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    while True:
        success, frame = cap.read()
        if not success:
            break

        results = model(frame, imgsz=224)

        for r in results:
            if r.probs is None:
                continue

            cls_id = int(r.probs.top1)
            conf = float(r.probs.top1conf)
            label = class_names[cls_id]

            latest_detection_result = f"{label} ({conf:.2f})"

            if conf >= CONFIDENCE_THRESHOLD:
                cv2.putText(frame, f"{label} {conf:.2f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

                if label in ["Damaged", "Not Good"]:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    img_path = os.path.join(SAVE_DIR, f"alert_{ts}.jpg")
                    cv2.imwrite(img_path, frame)

                    if current_user and hasattr(current_user, 'is_authenticated') and current_user.is_authenticated:
                        send_alert_email(current_user.email, ts)

                    send_telegram_alert(ts, img_path)

                    with open(LOG_FILE, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([datetime.now().isoformat(), label, round(conf, 2), "-"])

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

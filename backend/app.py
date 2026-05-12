from flask import Flask, request, render_template, send_from_directory, Response, redirect, url_for, jsonify, make_response, flash, Blueprint
import os, shutil, uuid
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, login_required, current_user
from flask_migrate import Migrate
from ultralytics import YOLO
from dotenv import load_dotenv
from pathlib import Path
from extensions import mail
from config import Config
from auth.models import db, User
from auth.routes import auth  # ✅ All routes are now in this file, already defined
from auth.models import DetectionLog  # Import your model for detection logs
from video_stream import video_routes, generate_frames  # Import video stream functions
from datetime import datetime
from random import random
from datetime import datetime

# === Setup Flask App ===
app = Flask(__name__)
@app.after_request
def add_header(response):
    # Disable caching for all responses
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response
load_dotenv()

# === Path Setup ===
app.config['UPLOAD_FOLDER'] = os.path.join(os.getcwd(), 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

RESULT_FOLDER = os.path.join(os.getcwd(), 'static', 'results')
os.makedirs(RESULT_FOLDER, exist_ok=True)

# === Config ===
app.config.from_object(Config)
db.init_app(app)
mail.init_app(app)

PROFILE_UPLOAD_FOLDER = os.path.join('static', 'profile_pics')
app.config['UPLOAD_FOLDER_PROFILE'] = PROFILE_UPLOAD_FOLDER
os.makedirs(PROFILE_UPLOAD_FOLDER, exist_ok=True)

app.jinja_env.globals['random'] = random

migrate = Migrate(app, db)
# === Login Setup ===
login_manager = LoginManager()
login_manager.login_view = 'auth.login'
login_manager.init_app(app)

# === Load YOLO Model ===

model = YOLO("runs1/classify/train/weights/best.pt")

# === Register Blueprints (after routes are defined) ===
app.register_blueprint(auth)
app.register_blueprint(video_routes) 


upload_bp = Blueprint('upload', __name__)

# === Index Route (Upload + Predict) ===

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        file = request.files.get('image')
        if file:
            filename = secure_filename(file.filename)
            upload_path = os.path.join('static/results', filename)
            file.save(upload_path)

            # Run prediction
            results = model(upload_path)
            result = results[0]
            class_id = int(result.probs.top1)  # or however your model returns it
            class_names = model.names[class_id]  # Get class names from the model
            confidence = round(float(result.probs.top1conf) * 100, 2)  # e.g., 92.4
            if confidence < 70:
                return render_template('error.html', message="Low confidence in prediction. Please try again with a clearer image.")
            prediction = {
                'label': class_names,
                'confidence': confidence
            }

            cache_buster = uuid.uuid4().hex
            return render_template(
                'index.html',
                predictions=prediction,
                filename=filename,
                cache_buster=cache_buster
            )

    return render_template('index.html')

# === Dashboard Route ===
@app.route("/", methods=["GET", "POST"])
@login_required
def dashboard():
    import random
    from datetime import datetime, timedelta

    chart_labels = ["Damaged", "Old", "Ripe", "Unripe"]
    chart_data = [random.randint(5, 25) for _ in chart_labels]
    total_classified = sum(chart_data)
    total_alerts = chart_data[0]  # Assume "Damaged" is alert-worthy

    recent_logs = []
    for _ in range(5):
        recent_logs.append({
            "timestamp": (datetime.now() - timedelta(minutes=random.randint(1, 60))).strftime("%Y-%m-%d %H:%M:%S"),
            "label": random.choice(chart_labels),
            "confidence": round(random.uniform(60, 99), 2)
        })

    return render_template(
        "homepage.html",
        total_classified=total_classified,
        total_alerts=total_alerts,
        chart_labels=chart_labels,
        chart_data=chart_data,
        recent_logs=recent_logs
    )

# === Serve Prediction Image ===
@app.route('/static/results/<path:filename>')
def result_image(filename):
    return send_from_directory(RESULT_FOLDER, filename)

# === Realtime Video Stream Page ===
@app.route('/realtime')
@login_required
def realtime():
    return render_template("stream.html")

@app.route('/error')
@login_required
def error():
    return render_template('error.html')


# === Realtime Feed Endpoint ===
@app.route('/video_feed')
def video_feed():
    from video_stream import generate_frames
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/history')
@login_required
def history():
    from datetime import datetime, timedelta

    # Fake data, replace with DB logs
    all_logs = [
        {"timestamp": "2025-07-11 12:30:10", "label": "Damaged", "confidence": 78.5},
        {"timestamp": "2025-07-10 18:22:01", "label": "Ripe", "confidence": 94.2},
        {"timestamp": "2025-07-10 15:10:00", "label": "Old", "confidence": 66.1},
        {"timestamp": "2025-07-09 09:42:30", "label": "Unripe", "confidence": 81.3},
        # Add more...
    ]

    # Filters
    selected_label = request.args.get("label")
    min_conf = request.args.get("min_conf", type=float)
    sort = request.args.get("sort", "desc")

    # Apply filters
    filtered_logs = all_logs
    if selected_label:
        filtered_logs = [log for log in filtered_logs if log["label"] == selected_label]
    if min_conf is not None:
        filtered_logs = [log for log in filtered_logs if log["confidence"] >= min_conf]

    # Sort
    filtered_logs.sort(key=lambda x: x["timestamp"], reverse=(sort == "desc"))

    unique_labels = sorted(set(log["label"] for log in all_logs))

    return render_template(
        "history.html",
        filtered_logs=filtered_logs,
        unique_labels=unique_labels,
        selected_label=selected_label,
        min_conf=min_conf,
        sort=sort
    )


@app.route("/detection_result")
def detection_result():
    return jsonify({"result": latest_detection_result})


@app.route("/alerts")
@login_required
def alerts():
    import csv
    alert_logs = []

    with open("detections_stream.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["class"] in ["Damaged", "Not Good"]:
                try:
                    timestamp = datetime.fromisoformat(row["timestamp"])
                except ValueError:
                    continue  # skip invalid rows

                alert_logs.append({
                    "timestamp": timestamp,
                    "label": row["class"],
                    "confidence": f"{float(row['confidence']) * 100:.2f}"
                })

    return render_template("alerts.html", alert_logs=alert_logs[::-1])  # newest first


# === Load User (Flask-Login) ===
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# === Create DB Tables ===
with app.app_context():
    db.create_all()

# === Run App ===
if __name__ == "__main__":
    app.run(debug=True)
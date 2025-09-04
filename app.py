import datetime
import json
import re
import pytz
import base64
import io
import cv2
import requests
import glob
import torch
import torchvision
import secrets
import torchvision.transforms as transforms
import numpy as np
import random, time, os, string
import concurrent.futures
import hopenet.utils as utils
from flask import Flask, jsonify, render_template, request, redirect, url_for, session
from flask_pymongo import PyMongo
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_mail import Mail, Message
from bson.objectid import ObjectId
from werkzeug.utils import secure_filename
from flask_socketio import SocketIO, emit, join_room
from PIL import Image
from hopenet.hopenet import Hopenet

# Initialize app
app = Flask(__name__)
app.config["SECRET_KEY"] = "your_secret_key_here"
app.config["MONGO_URI"] = "mongodb://admin:securepassword@127.0.0.1:27017/mydatabase?authSource=admin"
app.config['PROPAGATE_EXCEPTIONS'] = True
app.config['DEBUG'] = True

# Email configuration
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 465
app.config['MAIL_USERNAME'] = 'quahjh-pp21@student.tarc.edu.my'
app.config['MAIL_PASSWORD'] = 'hwwg yzdj ifax elrd'
app.config['MAIL_USE_TLS'] = False
app.config['MAIL_USE_SSL'] = True
app.config['MAIL_DEFAULT_SENDER'] = 'legionqjh@gmail.com'  # Default sender
mail = Mail(app)

# Profile Pic Upload
app.config['UPLOAD_FOLDER'] = 'static/uploads/profile_pictures'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 5MB max file size

# Extensions
mongo = PyMongo(app)
bcrypt = Bcrypt(app)
socketio = SocketIO(app, cors_allowed_origins="*")
login_manager = LoginManager(app)
login_manager.login_view = "login"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_hopenet_model():
    try:
        model = Hopenet(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], num_bins=1)
        model.fc_yaw = torch.nn.Linear(2048, 1)
        model.fc_pitch = torch.nn.Linear(2048, 1)
        model.fc_roll = torch.nn.Linear(2048, 1)
        
        # Load the .pth model file
        model_path = "hopenet/fine-tuned-models/hopenet_aflw2000.pth"
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        print(f"Loading model from: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()
        
        print("Model loaded successfully!")
        return model
        
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None

# Load the model
try:
    model = load_hopenet_model()
    if model is None:
        print("Model loading failed. Focus monitoring will be disabled.")
except Exception as e:
    print(f"Critical error loading model: {e}")
    print("The application will continue but focus monitoring will be disabled.")
    model = None

# Face cascade and transforms 
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# Flask-Login User Model
class User(UserMixin):
    def __init__(self, user_data):
        self.id = str(user_data["_id"])
        self._id = user_data["_id"]
        self.username = user_data.get("username", "")
        self.email = user_data["email"]
        self.role = user_data.get("role", "student") # set default as student
        self.profile_pic = user_data.get("profile_pic", "")
        self.student_id = user_data.get("student_id", "")
        self.lecturer_id = user_data.get("lecturer_id", "") 
        self.intake_year = user_data.get("intake_year","")


@login_manager.user_loader
def load_user(user_id):
    try:
        user = mongo.db.users.find_one({"_id": ObjectId(user_id)})
        return User(user) if user else None
    except:
        return None

# Home redirects to login
@app.route("/")
def home():
    return redirect(url_for("login"))

# == Focus part ===
@app.route("/api/focus-monitor", methods=["POST"])
def focus_monitor():
    try:
        data = request.get_json()
        student_id = data.get("student_id")
        session_code = data.get("session_code")
        camera_status = data.get("camera_status")

        if not student_id or not session_code:
            return jsonify({"error": "Missing 'student_id' or 'session_code'"}), 400

        data["student_id"] = student_id
        data["session_code"] = session_code
        now = datetime.datetime.utcnow()

        # ===== Initialize log =====
        log = {
            "student_id": data["student_id"],
            "session_code": data["session_code"],
            "timestamp": now,
            "camera_status": camera_status,
            "yaw": None,
            "pitch": None
        }

        # ===== Handle camera off case =====
        if camera_status == "off":
            log["focus"] = "not_focused"  # Log that the camera is off
            mongo.db.focus.insert_one(log)  # Insert the log with camera off status

            # Notify the student to turn on the camera
            return jsonify({
                "status": "camera_off",
                "message": "Your camera is off. Please turn it on."
            })
        
        # ===== Skip logging if last log was <60 seconds ago =====
        last_log = mongo.db.focus.find_one(
            {"student_id": data["student_id"], "session_code": data["session_code"]},
            sort=[("timestamp", -1)]
        )
        if last_log:
            last_time = last_log["timestamp"]
            if (now - last_time).total_seconds() < 60:
                return jsonify({"skip": True, "reason": "Log within 10 seconds already exists"})

        # ===== Decode and load image =====
        try:
            if "image" not in data or not data["image"]:
                return jsonify({"skip": True, "reason": "No image data"})
                
            image_data = data["image"].split(",")[1]
            image_bytes = base64.b64decode(image_data)
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        except Exception as img_error:
            return jsonify({"skip": True, "reason": "Image processing error"})

        # ===== Face Detection =====
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Try more relaxed parameters if no faces detected
        if len(faces) == 0:
            faces = face_cascade.detectMultiScale(gray, 1.1, 3, minSize=(30, 30))
        
        # ===== NO PERSON DETECTED =====
        if len(faces) == 0:
            log["focus"] = "not_focused"

            # Get logs from the last 5 minutes to calculate streak
            five_min_ago = now - datetime.timedelta(minutes=5)
            recent_logs = list(mongo.db.focus.find({
                "student_id": data["student_id"],
                "session_code": data["session_code"],
                "timestamp": {"$gte": five_min_ago}
            }).sort("timestamp", -1))

            # Count continuous not_focused streak
            not_focused_streak = 1  # Current log counts as 1
            for log_item in recent_logs:
                if log_item.get("focus") == "not_focused":
                    not_focused_streak += 1
                else:
                    break  # Stop counting if focused is found

            # Set alert level based on streak
            if not_focused_streak >= 15:
                log["level"] = "final_warning"
            elif not_focused_streak >= 10:
                log["level"] = "warn2"
            elif not_focused_streak >= 5:
                log["level"] = "warn1"
            else:
                log["level"] = "not_focused"

            # Take snapshot after 5 consecutive not_focused logs
            if not_focused_streak >= 5:
                screenshot_count = mongo.db.focus.count_documents({
                    "student_id": data["student_id"],
                    "session_code": data["session_code"],
                    "focus": "not_focused",
                    "screenshot_path": {"$exists": True}
                })
                
                if screenshot_count < 3:  # Max 3 screenshots per session
                    os.makedirs("static/focus_snapshots", exist_ok=True)
                    safe_time = now.strftime("%Y%m%d_%H%M%S")
                    filename = f"{data['student_id']}_{data['session_code']}_{safe_time}_nofocus.jpg"
                    filepath = os.path.join("static/focus_snapshots", filename)
                    cv2.imwrite(filepath, cv_image)
                    log["screenshot_path"] = f"/static/focus_snapshots/{filename}"

            log["streak_count"] = not_focused_streak
            mongo.db.focus.insert_one(log)
            return jsonify(log)

        # ===== PERSON DETECTED - HEAD POSE ANALYSIS =====
        x, y, w, h = faces[0]
        
        # Ensure face coordinates are within image bounds
        img_height, img_width = cv_image.shape[:2]
        x = max(0, x)
        y = max(0, y)
        w = min(w, img_width - x)
        h = min(h, img_height - y)
        
        # Extract and process face
        face_img = cv_image[y:y + h, x:x + w]
        
        if face_img.size == 0:
            return jsonify({"skip": True, "reason": "Invalid face region"})
            
        face_img = cv2.resize(face_img, (224, 224))
        face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        input_tensor = transform(face_pil).unsqueeze(0).to(device)

        # ===== Model Prediction =====
        if model is None:
            # No model available, assume focused if person detected
            log.update({
                "focus": "focused",
                "yaw": 0.0,
                "pitch": 0.0,
                "level": "focused",
                "detection_method": "face_only"
            })
        else:
            try:
                with torch.no_grad():
                    yaw, pitch, roll = model(input_tensor)

                yaw_deg = yaw.item()
                pitch_deg = pitch.item()
                
                # Thresholds for focus detection
                YAW_THRESHOLD = 10.0  # degrees
                PITCH_THRESHOLD = 8.0  # degrees
                
                is_focused = abs(yaw_deg) < YAW_THRESHOLD and abs(pitch_deg) < PITCH_THRESHOLD
                status = "focused" if is_focused else "not_focused"
                
                log.update({
                    "focus": status,
                    "yaw": round(yaw_deg, 2),
                    "pitch": round(pitch_deg, 2),
                    "detection_method": "head_pose"
                })

            except Exception as model_error:
                print(f"Model prediction error: {model_error}")
                # Fallback to basic presence detection
                log.update({
                    "focus": "focused",
                    "yaw": 0.0,
                    "pitch": 0.0,
                    "detection_method": "face_only_fallback"
                })

        # ===== HANDLE ALERTS FOR NOT_FOCUSED =====
        if log["focus"] == "not_focused":
            # Get recent logs for streak calculation
            five_min_ago = now - datetime.timedelta(minutes=5)
            recent_logs = list(mongo.db.focus.find({
                "student_id": data["student_id"],
                "session_code": data["session_code"],
                "timestamp": {"$gte": five_min_ago}
            }).sort("timestamp", -1))

            # Count continuous not_focused streak
            not_focused_streak = 1  # Current log counts as 1
            for log_item in recent_logs:
                if log_item.get("focus") == "not_focused":
                    not_focused_streak += 1
                elif log_item.get("focus") == "focused":
                    break  # Stop at first focused state

            # Set alert level based on streak
            if not_focused_streak >= 15:
                log["level"] = "final_warning"
            elif not_focused_streak >= 10:
                log["level"] = "warn2"
            elif not_focused_streak >= 5:
                log["level"] = "warn1"
            else:
                log["level"] = "not_focused"
                
            log["streak_count"] = not_focused_streak
            
        else:
            # Student is focused
            log["level"] = "focused"
            log["streak_count"] = 0

        # ===== SAVE LOG AND RETURN =====
        mongo.db.focus.insert_one(log)
        return jsonify(log)

    except Exception as e:
        print(f"Focus monitor error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/focus-monitor/manual-focus", methods=["POST"])
def manual_focus_log():
    try:
        data = request.get_json()
        student_id = data.get("student_id")
        session_code = data.get("session_code")

        if not student_id or not session_code:
            return jsonify({"error": "Missing 'student_id' or 'session_code'"}), 400
        
        now = datetime.datetime.utcnow()

        mongo.db.focus.insert_one({
            "student_id": student_id,
            "session_code": session_code,
            "timestamp": now,
            "focus": "focused",
            "manual_override": True
        })

        return jsonify({"status": "manual focus logged", "timestamp": now.isoformat()})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/focus/participants/<room>")
@login_required
def get_room_focus(room):
    # returns the live_users entry for this room with focus states
    users = live_users.get(room, [])
    # (optional) filter to students only:
    data = [
        {
            "sid": u["sid"],
            "username": u.get("username"),
            "role": u.get("role"),
            "focus": u.get("focus", "unknown"),
            "profile_pic": u.get("profile_pic")
        }
        for u in users
    ]
    return jsonify({"participants": data})

# ========================= Login =========================
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        user_data = mongo.db.users.find_one({"email": email})
        if user_data and bcrypt.check_password_hash(user_data["password"], password):
            user = User(user_data)
            login_user(user)

            session['role'] = user_data.get("role", "student")
            session['message'] = "Login successful!"
            session['category'] = "success"

            if user.role == "lecturer":
                return redirect(url_for("lecturer_dashboard"))
            return redirect(url_for("student_dashboard"))

        session['message'] = "Invalid email or password."
        session['category'] = "error"
        return redirect(url_for("login"))

    return render_template("login.html")
        
# ========================= Register =========================
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username").strip()
        email = request.form.get("email").strip()
        password = request.form.get("password")
        confirm_password = request.form.get("confirm_password")

        if not username or not email or not password or not confirm_password:
            session['message'] = "All fields are required."
            session['category'] = "warning"
            return redirect(url_for("register"))

        if password != confirm_password:
            session['message'] = "Passwords do not match."
            session['category'] = "error"
            return redirect(url_for("register"))

        if mongo.db.users.find_one({"email": email}):
            session['message'] = "This email is already registered."
            session['category'] = "error"
            return redirect(url_for("register"))

        if mongo.db.users.find_one({"username": username}):
            session['message'] = "Username is already taken."
            session['category'] = "error"
            return redirect(url_for("register"))

        # Generate unique student ID
        student_id = generate_unique_student_id()

        hashed_pw = bcrypt.generate_password_hash(password).decode("utf-8")
        mongo.db.users.insert_one({
            "username": username,
            "email": email,
            "password": hashed_pw,
            "role": "student",
            "student_id": student_id
        })

        session['message'] = "Registration successful! You can now log in."
        session['category'] = "success"
        return redirect(url_for("login"))

    return render_template("register.html")

# === Helper function for student ID generation 
def generate_unique_student_id():
    year_prefix = str(datetime.datetime.now().year)[-2:]  # e.g., '24'
    while True:
        suffix = ''.join(random.choices("0123456789", k=5))
        student_id = year_prefix + suffix
        if not mongo.db.users.find_one({"student_id": student_id}):
            return student_id
        
# ========================= Forgot Password =========================
@app.route("/forget-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form["email"]

        # Check if email exists in the database
        user_data = mongo.db.users.find_one({"email": email})
        if not user_data:
            session['message'] = "This email is not registered."
            session['category'] = "error"
            return redirect(url_for("forgot_password"))

        # Generate OTP
        otp = str(random.randint(1000, 9999))  # 4-digit OTP
        session['otp'] = otp
        session['otp_timestamp'] = time.time()  # Store the time of OTP creation
        session['otp_email'] = email  # Store the email for validation

        # Send OTP via email
        msg = Message("Your OTP Code", sender="your_email@gmail.com", recipients=[email])
        msg.body = f"Your OTP code is: {otp}. It will expire in 5 minutes."
        mail.send(msg)

        session['message'] = "A verification code has been sent to your email."
        session['category'] = "info"
        return redirect(url_for("verify_otp"))

    return render_template("forget_password.html")

# ========================= OTP Verification =========================
@app.route("/verify-otp", methods=["GET", "POST"])
def verify_otp():
    if request.method == "POST":
        entered_otp = request.form.get("otp", "").strip()

        if not entered_otp.isdigit() or len(entered_otp) != 4:
            session['message'] = "Invalid OTP format. Please enter a 4-digit code."
            session['category'] = "error"
            return redirect(url_for("verify_otp"))

        if 'otp' not in session or 'otp_email' not in session:
            session['message'] = "OTP session expired. Please request a new code."
            session['category'] = "error"
            return redirect(url_for("forgot_password"))

        if time.time() - session['otp_timestamp'] > 300:
            session['message'] = "OTP expired. Please request a new code."
            session['category'] = "error"
            return redirect(url_for("forgot_password"))

        if entered_otp == session['otp']:
            session['verified_email'] = session['otp_email']
            session.pop('otp', None)
            session.pop('otp_timestamp', None)
            session['message'] = "OTP verified successfully!"
            session['category'] = "success"
            return redirect(url_for("reset_password"))
        else:
            session['message'] = "Incorrect OTP. Please try again."
            session['category'] = "error"
            return redirect(url_for("verify_otp"))

    return render_template("verify_otp.html")

# ========================= Reset Password =========================
def validate_password_simple(password):
    # Check minimum length
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    
    # Check for repeated characters (like aaa, 111)
    if re.search(r'(.)\1{2,}', password):
        return False, "Password should not contain repeated characters (like aaa or 111)."
    
    # Check for sequential characters (like 123456 or abcdef)
    sequential_patterns = [
        '012', '123', '234', '345', '456', '567', '678', '789',
        'abc', 'bcd', 'cde', 'def', 'efg', 'fgh', 'ghi', 'hij',
        'ijk', 'jkl', 'klm', 'lmn', 'mno', 'nop', 'opq', 'pqr',
        'qrs', 'rst', 'stu', 'tuv', 'uvw', 'vwx', 'wxy', 'xyz'
    ]
    
    for pattern in sequential_patterns:
        if pattern in password.lower():
            return False, f"Password should not contain sequential characters (like {pattern})."
    
    return True, "Password is valid."

@app.route("/reset-password", methods=["GET", "POST"])
def reset_password():
    verified_email = session.get('verified_email') or session.get('otp_email')

    if not verified_email:
        session['message'] = "Session expired. Please restart the password reset process."
        session['category'] = "error"
        return redirect(url_for("forgot_password"))
    
    if request.method == "POST":
        new_password = request.form.get("new_password", "").strip()
        confirm_password = request.form.get("confirm_password", "").strip()

        # Check if passwords are provided
        if not new_password or not confirm_password:
            session['message'] = "Both password fields are required."
            session['category'] = "error"
            return redirect(url_for("reset_password"))

        # Simple password validation
        is_valid, validation_message = validate_password_simple(new_password)
        if not is_valid:
            session['message'] = validation_message
            session['category'] = "error"
            return redirect(url_for("reset_password"))

        # Check if passwords match
        if new_password != confirm_password:
            session['message'] = "Passwords do not match."
            session['category'] = "error"
            return redirect(url_for("reset_password"))

        # Check if new password is different from current password
        user = mongo.db.users.find_one({"email": verified_email})
        if user and bcrypt.check_password_hash(user["password"], new_password):
            session['message'] = "New password must be different from your current password."
            session['category'] = "error"
            return redirect(url_for("reset_password"))

        # Update the password in the database
        hashed_pw = bcrypt.generate_password_hash(new_password).decode("utf-8")
        mongo.db.users.update_one({"email": verified_email}, {"$set": {"password": hashed_pw}})

        session.pop('verified_email', None)
        session.pop('otp_email', None)
        session['message'] = "Your password has been updated successfully."
        session['category'] = "success"
        return redirect(url_for("login"))

    return render_template("reset_pass.html")

# ========================= Logout =========================
@app.route("/logout")
@login_required
def logout():
    logout_user()
    session['message'] = "You have been logged out."
    session['category'] = "info" 
    session.clear()
    return redirect(url_for("login"))

# ========================= Dashboards =========================
@app.route("/student/dashboard")
@login_required
def student_dashboard():
    if session.get("role") != "student":
        return redirect(url_for("login"))

    student_id = current_user.student_id  
    upcoming_sessions = []

    enrolled_classes = list(mongo.db.enrollment.find({"studentID": student_id, "status": "active"}, {"classCode": 1}))
    class_codes = [e["classCode"] for e in enrolled_classes]

    # Check if the student is enrolled in any class
    if not class_codes:
        return render_template("stu_dash.html", upcoming_sessions=[], live_session=None)

    # Fetch upcoming sessions (sessions that haven't started yet)
    sessions_cursor = mongo.db.session.find({
        "classCode": {"$in": class_codes},
        "startTime": {"$gte": datetime.datetime.utcnow()},
        "isDeleted": {"$ne": True}  # Make sure sessions are not deleted
    }).sort("startTime", 1)  # Sort by start time (ascending)

    # Process the sessions and convert to local time
    for sessions in sessions_cursor:
        # Convert UTC time to Malaysia time
        start_time_utc = sessions.get("startTime")
        end_time_utc = sessions.get("endTime")

        if isinstance(start_time_utc, datetime.datetime) and start_time_utc.tzinfo is None:
            start_time_utc = pytz.utc.localize(start_time_utc)
        if isinstance(end_time_utc, datetime.datetime) and end_time_utc.tzinfo is None:
            end_time_utc = pytz.utc.localize(end_time_utc)

        malaysia_tz = pytz.timezone("Asia/Kuala_Lumpur")
        start_time_myt = start_time_utc.astimezone(malaysia_tz) if start_time_utc else None
        end_time_myt = end_time_utc.astimezone(malaysia_tz) if end_time_utc else None

        # Fetch the course title based on courseID
        course_doc = mongo.db.course.find_one({"courseID": sessions.get("courseID")})
        course_title = course_doc["title"] if course_doc else "Unknown Course"

        # Calculate session duration in minutes
        duration = 0
        if start_time_myt and end_time_myt:
            duration = int((end_time_myt - start_time_myt).total_seconds() // 60)

        sessions["courseTitle"] = course_title
        sessions["startTime"] = start_time_myt
        sessions["endTime"] = end_time_myt
        sessions["duration"] = duration

        upcoming_sessions.append(sessions)

    return render_template("stu_dash.html", upcoming_sessions=upcoming_sessions)

@app.route("/student/get_notifications")
@login_required
def get_notifications():
    if session.get("role") != "student":
        return redirect(url_for("login"))

    student_id = current_user.student_id
    
    # Clean up expired rejoin notifications
    mongo.db.notifications.update_many(
        {
            'recipientID': student_id,
            'type': 'rejoin',
            'expires_at': {'$lt': datetime.datetime.utcnow()},
            'isRead': False
        },
        {'$set': {'isRead': True}}
    )
    
    notifications = mongo.db.notifications.find({
        "recipientID": student_id,
        "isRead": False
    }).sort("sentAt", -1)

    notifications_list = []
    
    for notification in notifications:
        sent_at = notification["sentAt"]
        if isinstance(sent_at, str):
            sent_at = datetime.datetime.fromisoformat(sent_at)

        if notification.get('type') == 'rejoin':
            expires_at = notification.get('expires_at')
            time_left = expires_at - datetime.datetime.utcnow() if expires_at else datetime.timedelta(0)
            minutes_left = max(0, int(time_left.total_seconds() / 60))
            
            # 📊 GET REAL ATTEMPT DATA FROM NOTIFICATION
            kick_number = notification.get('kick_number', 1)
            attempts_left = notification.get('attempts_left', 2)
            
            notifications_list.append({
                "title": notification["title"],
                "content": notification["content"],
                "sentAt": sent_at.strftime("%b %d, %Y %I:%M %p"),
                "notificationID": str(notification["_id"]),
                "type": "rejoin",
                "rejoin_token": notification.get('rejoin_token'),
                "session_code": notification.get('session_code'),
                "minutes_left": minutes_left,
                "attempts_left": attempts_left,  # ✅ Real attempt tracking
                "kick_number": kick_number
            })
        elif notification.get('type') == 'blocked':
            notifications_list.append({
                "title": notification["title"],
                "content": notification["content"],
                "sentAt": sent_at.strftime("%b %d, %Y %I:%M %p"),
                "notificationID": str(notification["_id"]),
                "type": "blocked",
                "session_code": notification.get('session_code'),
                "total_kicks": notification.get('total_kicks', 3)
            })
        else:
            # Regular notification
            notifications_list.append({
                "title": notification["title"],
                "content": notification["content"],
                "sentAt": sent_at.strftime("%b %d, %Y %I:%M %p"),
                "notificationID": str(notification["_id"]),
                "type": "regular"
            })

    return jsonify({"notifications": notifications_list}), 200

@app.route('/rejoin/<token>')
@login_required
def rejoin_session(token):
    try:
        # Find notification by token
        notification = mongo.db.notifications.find_one({
            'rejoin_token': token,
            'recipientID': current_user.student_id,
            'type': 'rejoin',
            'isRead': False
        })
        
        if not notification:
            session['message'] = 'Invalid or expired rejoin link'
            session['category'] = 'error'
            return redirect(url_for('student_dashboard'))
        
        # Check if token is expired
        expires_at = notification.get('expires_at')
        if expires_at and expires_at < datetime.datetime.utcnow():
            session['message'] = 'Rejoin link has expired'
            session['category'] = 'error'
            return redirect(url_for('student_dashboard'))
        
        kick_number = notification.get('kick_number', 1)
        session_code = notification.get('session_code')
        
        # Create a rejoin attempt log
        mongo.db.notifications.insert_one({
            'title': '✅ Session Rejoined',
            'content': f'You successfully rejoined session {session_code}',
            'recipientID': current_user.student_id,
            'isRead': True,  # Auto-mark as read
            'sentAt': datetime.datetime.utcnow(),
            'type': 'rejoin_success',
            'session_code': session_code,
            'kick_number': kick_number
        })
        
        # Mark original rejoin notification as read
        mongo.db.notifications.update_one(
            {'_id': notification['_id']},
            {'$set': {'isRead': True}}
        )
        
        attempts_left = notification.get('attempts_left', 0)
        session['message'] = f'Rejoined session successfully! {attempts_left} attempts remaining.'
        session['category'] = 'success'
        
        # Redirect to session
        return redirect(f"/student/session-room/{session_code}")
        
    except Exception as e:
        print(f"Rejoin error: {e}")
        session['message'] = 'Error processing rejoin request'
        session['category'] = 'error'
        return redirect(url_for('student_dashboard'))
    
@app.route('/student/mark_notification_read/<notification_id>', methods=['POST'])
@login_required
def mark_notification_read(notification_id):
    if session.get("role") != "student":
        return jsonify({"success": False}), 403
    
    try:
        if notification_id.startswith('rejoin_'):
            # Handle rejoin notification dismissal
            record_id = notification_id.replace('rejoin_', '')
            mongo.db.session_kicks.update_one(
                {'_id': ObjectId(record_id), 'student_id': current_user.student_id},
                {'$set': {
                    'rejoin_token': None,
                    'token_expires_at': None
                }}
            )
            return jsonify({'success': True})
            
        elif notification_id.startswith('blocked_'):
            # Handle blocked notification dismissal - just return success
            return jsonify({'success': True})
            
        else:
            # Handle regular notifications (your existing logic)
            result = mongo.db.notifications.update_one(
                {'_id': ObjectId(notification_id), 'recipientID': current_user.student_id},
                {'$set': {'isRead': True}}
            )
            
            if result.modified_count > 0:
                return jsonify({'success': True})
            else:
                return jsonify({'success': False, 'message': 'Notification not found'})
                
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route("/lecturer/dashboard")
@login_required
def lecturer_dashboard():
    if session.get("role") != "lecturer":
        return redirect(url_for("login"))
    return render_template("lec_dash.html")

@app.route("/lecturer/courses", methods=["GET"])
@login_required
def get_lecturer_courses():
    """Get all courses for the current lecturer"""
    if session.get("role") != "lecturer":
        return redirect(url_for("login"))
    
    try:
        
        scheduled_classes = list(mongo.db.scheduledClass.find(
            {"lecturerID": current_user.lecturer_id},
            {"courseID": 1, "_id": 0}
        ))
        
     
        course_ids = list(set([sc["courseID"] for sc in scheduled_classes if sc.get("courseID")]))
        
        if not course_ids:
            return jsonify({"courses": []}), 200
        
      
        courses = list(mongo.db.course.find(
            {"courseID": {"$in": course_ids}},
            {"_id": 0, "courseID": 1, "title": 1}  # Note: using "title" not "courseName"
        ))
        
       
        formatted_courses = []
        for course in courses:
            formatted_courses.append({
                "id": course.get("courseID"),
                "name": course.get("title"),  # Using "title" field from your schema
                "code": course.get("courseID")  # courseID can serve as code
            })
        
        return jsonify({"courses": formatted_courses}), 200
        
    except Exception as e:
        print(f"Error fetching courses: {e}")
        return jsonify({"error": "Failed to fetch courses"}), 500

@app.route("/lecturer/create_notification", methods=["POST"])
@login_required
def create_notification():
    if session.get("role") != "lecturer":
        return jsonify({"success": False, "message": "Unauthorized"}), 403

    try:
        data = request.get_json()
        print(f"Received notification data: {data}")  # Debug log
        
        title = data.get("title")
        content = data.get("content")  
        course_id = data.get("course_id")
        
        # Validation
        if not title or not content or not course_id:
            return jsonify({
                "success": False, 
                "message": "Missing required fields"
            }), 400
        
        scheduled_classes = list(mongo.db.scheduledClass.find({"courseID": course_id}))
        
        if not scheduled_classes:
            return jsonify({
                "success": False, 
                "message": "No scheduled classes found for this course"
            }), 404
        
        # Get all class codes for this course
        class_codes = [sc["classCode"] for sc in scheduled_classes]
        
        # Get enrolled students
        enrollments = list(mongo.db.enrollment.find(
            {"classCode": {"$in": class_codes}, "status": "active"}
        ))
        
        if not enrollments:
            return jsonify({
                "success": False, 
                "message": "No enrolled students found"
            }), 404
        
        student_ids = [e["studentID"] for e in enrollments]
        
        # Create notifications for each student
        notifications_created = 0
        for student_id in student_ids:
            notification_doc = {
                "title": title,
                "content": content,  # Make sure this matches your frontend
                "recipientID": student_id,
                "senderID": current_user.lecturer_id,
                "isRead": False,
                "sentAt": datetime.datetime.utcnow(),
                "type": "announcement",
                "courseID": course_id
            }
            
            mongo.db.notifications.insert_one(notification_doc)
            notifications_created += 1
        
        return jsonify({
            "success": True, 
            "message": f"Notification sent to {notifications_created} students"
        }), 200
        
    except Exception as e:
        print(f"Error creating notification: {str(e)}")  # Debug log
        return jsonify({
            "success": False, 
            "message": f"Server error: {str(e)}"
        }), 500


@app.context_processor
def calculate_student_year():
    if current_user.is_authenticated and session.get("role") == "student":
        user_data = mongo.db.users.find_one({"_id": ObjectId(current_user.id)})
        if user_data and "intake_year" in user_data:
            try:
                current_year = datetime.datetime.now().year
                intake_year = int(user_data["intake_year"])
                if intake_year <= current_year:
                    year_diff = current_year - intake_year + 1
                    student_year = f"Year {year_diff} Student"
                else:
                    student_year = "New Student"
            except:
                student_year = ""
            return {"student_year": student_year}
    return {"student_year": ""}

# ========================= Student Route =========================
@app.route("/student/profile")
@login_required
def student_profile():
    if session.get("role") != "student":
        return redirect(url_for("login"))

    user_data = mongo.db.users.find_one({"_id": ObjectId(current_user.id)})

    # fetch programme
    programmes = list(mongo.db.programme.find())

    return render_template("stu_profile.html", user=user_data, programmes=programmes)

# == Update Profile
@app.route("/student/update-profile", methods=["GET", "POST"])
@login_required
def update_profile():
    if session.get("role") != "student":
        return redirect(url_for("login"))
    
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        phone_number = request.form.get("phone_number", "").strip()
        intake_year = request.form.get("intake_year", "").strip()
        programme_id = request.form.get("programme_id", "").strip()

        # Profile Picture Handling
        profile_pic = None
        if 'profile_picture' in request.files:
            file = request.files['profile_picture']
            if file.filename != '':
                if allowed_file(file.filename):
                    # Generate a secure filename
                    filename = f"{current_user.id}_{secure_filename(file.filename)}"
                    # Define the folder to save the profile picture
                    upload_folder = os.path.join(app.config['UPLOAD_FOLDER'], 'profile_pics')
                    os.makedirs(upload_folder, exist_ok=True)
                    file_path = os.path.join(upload_folder, filename)
                    
                    file.save(file_path)
                    profile_pic = filename

        # Validation
        if not name or not email or not intake_year or not programme_id:
            session['message'] = "Name, email, intake year, and programme are required."
            session['category'] = "warning"
            return redirect(url_for("student_profile"))

        # Check if email is already taken by another user
        existing_user = mongo.db.users.find_one({
            "email": email,
            "_id": {"$ne": ObjectId(current_user.id)}
        })
        if existing_user:
            session['message'] = "This email is already registered by another user."
            session['category'] = "error"
            return redirect(url_for("student_profile"))

        # Validate intake year
        try:
            intake_year_int = int(intake_year)
            current_year = datetime.datetime.now().year

            if intake_year_int < 2020 or intake_year_int > current_year:
                raise ValueError("Invalid year range")
        except ValueError:
            session['message'] = "Please enter a valid intake year (2020 to current year)."
            session['category'] = "error"
            return redirect(url_for("student_profile"))

        # Prepare update data - ONLY include profile_pic if a new one was uploaded
        update_data = {
            "username": name,
            "email": email,
            "phone_number": phone_number,
            "intake_year": intake_year_int,
            "programme_id": programme_id
        }
        
        # Only add profile_pic to update_data if a new file was uploaded
        if profile_pic is not None:
            update_data["profile_pic"] = profile_pic

        result = mongo.db.users.update_one(
            {"_id": ObjectId(current_user.id)},
            {"$set": update_data}
        )

        if result.modified_count > 0:
            session['message'] = "Profile updated successfully!"
            session['category'] = "success"
        else:
            session['message'] = "No changes were made to your profile."
            session['category'] = "info"

        return redirect(url_for("student_profile"))

    return render_template("stu_profile.html")

@app.route("/api/programmes")
def get_programmes():
    programmes = list(mongo.db.programme.find({}, {"_id": 0, "programmeID": 1, "programmeName": 1, "faculty": 1}))
    return jsonify(programmes)

# == Change Password 
@app.route("/student/change-password", methods=["GET", "POST"])
@login_required
def stu_change_password():
    if session.get("role") != "student":
        return redirect(url_for("login"))
    
    if request.method == "POST":
        current_password = request.form.get("current_password", "")
        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get("confirm_password", "")

        # Validation
        if not current_password or not new_password or not confirm_password:
            session['message'] = "All password fields are required."
            session['category'] = "warning"
            return redirect(url_for("student_profile"))

        if new_password != confirm_password:
            session['message'] = "New passwords do not match."
            session['category'] = "error"
            return redirect(url_for("student_profile"))

        # Simple password validation
        is_valid, validation_message = validate_password_simple(new_password)
        if not is_valid:
            session['message'] = validation_message
            session['category'] = "error"
            return redirect(url_for("student_profile"))
        
        # Verify current password
        user_data = mongo.db.users.find_one({"_id": ObjectId(current_user.id)})
        if not user_data or not bcrypt.check_password_hash(user_data["password"], current_password):
            session['message'] = "Current password is incorrect."
            session['category'] = "error"
            return redirect(url_for("student_profile"))

        # Check if new password is different from current password
        if bcrypt.check_password_hash(user_data["password"], new_password):
            session['message'] = "New password must be different from your current password."
            session['category'] = "error"
            return redirect(url_for("student_profile"))

        # Update password
        hashed_pw = bcrypt.generate_password_hash(new_password).decode("utf-8")
        result = mongo.db.users.update_one(
            {"_id": ObjectId(current_user.id)},
            {
                "$set": {
                    "password": hashed_pw,
                }
            }
        )

        if result.modified_count > 0:
            session['message'] = "Password changed successfully!"
            session['category'] = "success"
            return redirect(url_for("student_profile"))
        else:
            session['message'] = "Failed to update password. Please try again."
            session['category'] = "error"
            return redirect(url_for("student_profile"))

    return render_template("stu_profile.html")

# == Profile Picture Upload
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

def allowed_imagefile(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS

@app.route("/upload-profile-picture", methods=["POST"])
@login_required
def upload_profile_picture():
    if 'profile_picture' not in request.files:
        return jsonify({"message": "No file selected", "success": False})
    
    file = request.files['profile_picture']
    
    if file.filename == '':
        return jsonify({"message": "No file selected", "success": False})
    
    if file and allowed_imagefile(file.filename):
        # Create upload directory if it doesn't exist
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        
        # Generate unique filename
        filename = f"{current_user.id}_{secure_filename(file.filename)}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        try:
            file.save(file_path)
            
            # Update user's profile picture path in the database
            mongo.db.users.update_one(
                {"_id": ObjectId(current_user.id)},
                {"$set": {"profile_pic": filename}}
            )
            
            # Return the file path to the front-end
            return jsonify({"message": "Profile picture updated", "success": True, "file_path": filename})
        except Exception as e:
            return jsonify({"message": "Failed to upload profile picture", "success": False})
    else:
        return jsonify({"message": "Invalid file type", "success": False})

# == My Course
@app.route("/student/courses")
@login_required
def student_courses():
    if session.get("role") != "student":
        return redirect(url_for("login"))

    student_id = current_user.student_id

    enrollments = list(mongo.db.enrollment.find({"studentID": student_id, "status": "active"}))
    class_codes = [e["classCode"] for e in enrollments]
    classes = list(mongo.db.scheduledClass.find({"classCode": {"$in": class_codes}}))

    # Aggregate enrolled counts for each classCode
    enrolled_counts = mongo.db.enrollment.aggregate([
        {
            "$match": {
                "classCode": {"$in": class_codes}
            }
        },
        {
            "$group": {
                "_id": "$classCode",
                "count": {"$sum": 1}
            }
        }
    ])
    counts_dict = {doc["_id"]: doc["count"] for doc in enrolled_counts}

    courses = []
    for cls in classes:
        course = mongo.db.course.find_one({"courseID": cls["courseID"]})
        if course:
            courses.append({
                "classCode": cls["classCode"],
                "courseID": course["courseID"],
                "title": course["title"],
                "description": course.get("description", ""),
                "schedule": cls.get("schedule", "TBA"),
                "lecturerID": cls.get("lecturerID", ""),
                "enrolledCount": counts_dict.get(cls["classCode"], 0)
            })

    return render_template("stu_course.html", courses=courses)

# == Enroll Course
@app.route("/student/enroll", methods=["POST"])
@login_required
def enroll_course():
    data = request.get_json()
    class_code = data.get("classCode", "").strip()

    if not re.match(r"^[A-Za-z]{7}$", class_code):
        return jsonify({"success": False, "message": "Invalid class code format."}), 400

    student_id = current_user.student_id

    class_data = mongo.db.scheduledClass.find_one({"classCode": class_code})
    if not class_data:
        return jsonify({"success": False, "message": "Class not found."}), 404

    # Check if already enrolled
    existing = mongo.db.enrollment.find_one({
        "studentID": student_id,
        "classCode": class_code,
        "status": "active"
    })

    if existing:
        return jsonify({"success": False, "message": "You are already enrolled in this class."}), 400

    mongo.db.enrollment.insert_one({
        "enrollmentID": "ENR" + ''.join(random.choices(string.digits, k=4)),
        "studentID": student_id,
        "classCode": class_code,
        "enrollmentDate": datetime.datetime.utcnow(),
        "status": "active"
    })

    mongo.db.scheduledClass.update_one({"classCode": class_code}, {"$inc": {"enrolledCount": 1}})

    return jsonify({"success": True, "message": "Enrolled successfully."})

# == Course details
@app.route("/student/course-details/<class_code>")
@login_required
def student_course_details(class_code):
    if session.get("role") != "student":
        return redirect(url_for("login"))

    cls = mongo.db.scheduledClass.find_one({"classCode": class_code})
    if not cls:
        return "Class not found", 404

    course = mongo.db.course.find_one({"courseID": cls["courseID"]})
    if not course:
        return "Course not found", 404

    course_data = {
        "code": course.get("courseID", ""),
        "title": course.get("title", ""),
        "semester": cls.get("semester", "TBA")
    }

    # Fetch live session data 
    live_session = mongo.db.session.find_one({
        "courseID": course["courseID"],
        "isActive": True,
        "startTime": {"$lte": datetime.datetime.utcnow()},
        "endTime": {"$gte": datetime.datetime.utcnow()}
    })

     # === GET: Load posts and stream ===
    announcements = list(mongo.db.announcement.find({"classCode": class_code}))
    materials = list(mongo.db.material.find({"classCode": class_code}))

    def normalize_material(m):
        if isinstance(m.get("postedAt"), str):
            m["postedAt"] = datetime.datetime.fromisoformat(m["postedAt"])
        if "file_url" in m and "files" not in m:
            m["files"] = [m["file_url"]]
            m["preview_urls"] = [m.get("preview_url", "")]
        if "comments" not in m:
            m["comments"] = []
        return m

    def normalize_announcement(a):
        if isinstance(a.get("postedAt"), str):
            a["postedAt"] = datetime.datetime.fromisoformat(a["postedAt"])
        if "comments" not in a:
            a["comments"] = []
        return a

    announcements = [normalize_announcement(a) for a in announcements]
    materials = [normalize_material(m) for m in materials]

    for doc in announcements + materials:
        doc["_id"] = str(doc["_id"])

    stream = sorted(announcements + materials, key=lambda x: x["postedAt"], reverse=True)

    return render_template(
        "stu_course_details.html", 
        course=course_data, 
        stream=stream, 
        live_session=live_session, 
        class_code=class_code
    )

# == Course Announcement (Comment)
@app.route("/student/comment/<post_id>", methods=["POST"])
@login_required
def post_comment(post_id):
    content = request.form.get("content")
    if not content:
        return redirect(request.referrer)

    comment = {
        "user": current_user.username,
        "userId": str(current_user._id),
        "content": content,
    }

    # Push comment to post (either announcement or material)
    mongo.db.announcement.update_one({"_id": ObjectId(post_id)}, {"$push": {"comments": comment}})
    mongo.db.material.update_one({"_id": ObjectId(post_id)}, {"$push": {"comments": comment}})

    return redirect(request.referrer)

# == Course Materials
@app.route("/student/course-materials/<class_code>" , methods=['GET'])
@login_required
def student_course_materials(class_code):
    if session.get("role") != "student":
        return redirect(url_for("login"))

    cls = mongo.db.scheduledClass.find_one({"classCode": class_code})
    if not cls:
        return "Class not found", 404

    course = mongo.db.course.find_one({"courseID": cls["courseID"]})
    if not course:
        return "Course not found", 404

    course_data = {
        "code": course.get("courseID", ""),
        "title": course.get("title", ""),
        "semester": cls.get("semester", "TBA")
    }

    # === GET: Load materials ===
    materials = list(mongo.db.material.find({"classCode": class_code}))

    def normalize_material(m):
        if isinstance(m.get("postedAt"), str):
            m["postedAt"] = datetime.datetime.fromisoformat(m["postedAt"])
        if "file_url" in m and "files" not in m:
            m["files"] = [m["file_url"]]
            m["preview_urls"] = [m.get("preview_url", "")]
        if "comments" not in m:
            m["comments"] = []
        return m

    materials = [normalize_material(m) for m in materials]

    # Categorize
    lecture_materials = [m for m in materials if m.get("category", "").lower() == "lecture"]
    tutorial_materials = [m for m in materials if m.get("category", "").lower() == "tutorial"]
    practical_materials = [m for m in materials if m.get("category", "").lower() == "practical"]
    extra_materials = [m for m in materials if m.get("category", "").lower() == "extra"]

    for cat_list in [lecture_materials, tutorial_materials, practical_materials, extra_materials]:
        cat_list.sort(key=lambda x: x.get("postedAt", datetime.datetime.min), reverse=True)

    # Passing categorized data to the template
    return render_template(
        "stu_course_mate.html",
        course=course_data,
        lecture_materials=lecture_materials,
        tutorial_materials=tutorial_materials,
        practical_materials=practical_materials,
        extra_materials=extra_materials,
        class_code=class_code
    )

#== Course People
@app.route("/student/course-people/<class_code>")
@login_required
def student_people(class_code):
    if session.get("role") != "student":
        return redirect(url_for("login"))
    
    # Fetch the scheduled class data using class_code
    cls= mongo.db.scheduledClass.find_one({"classCode": class_code})
    if not cls:
        return "Class not found", 404
    
    # Fetch the course data for the class
    course = mongo.db.course.find_one({"courseID": cls["courseID"]})
    if not course:
        return "Course not found", 404
    
    course_data = {
        "code": course.get("courseID", ""),
        "title": course.get("title", ""),
        "semester": cls.get("semester", "TBA")
    }

    # Fetch the list of students enrolled in the class
    enrolled_students = mongo.db.enrollment.find({"classCode": class_code, "status": "active"})
    
    students_data = []
    for enrollment in enrolled_students:
        student = mongo.db.users.find_one({"student_id": enrollment["studentID"]})
        if student:
            student_data = {
                "studentID": student.get("student_id"),
                "name": student.get("username"),
                "profile_pic": student.get("profile_pic")
            }
            students_data.append(student_data)
    
    # Fetch the lecturer information
    lecturer = mongo.db.users.find_one({"lecturer_id": cls["lecturerID"]})
    lecturer_data = {
        "lecturerID": lecturer.get("lecturer_id"),
        "name": lecturer.get("username"),
        "profile_pic": lecturer.get("profile_pic"),
        "email":lecturer.get("email")
    } if lecturer else None

    return render_template(
        "stu_course_pp.html",
        course=course_data,
        class_code=class_code,
        students=students_data,
        lecturer=lecturer_data
    )

#== Quizzes
def get_student_id():
    """Return the current student's ID from user/session."""
    return (
        getattr(current_user, "student_id", None)
        or getattr(current_user, "studentID", None)
        or session.get("studentID")
    )

def format_date(value) -> str:
    """Accepts datetime, Mongo {'$date': ...}, ISO str, or None; returns 'Mon DD, YYYY'."""
    try:
        if isinstance(value, dict) and "$date" in value:
            value = value["$date"]
        if isinstance(value, datetime.datetime):
            return value.strftime("%b %d, %Y")
        if value:
            return datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00")).strftime("%b %d, %Y")
        return "-"
    except Exception:
        return str(value) if value else "-"

def grade_from_percentage(pct: int) -> str:
    if pct >= 90: return "A"
    if pct >= 85: return "B+"
    if pct >= 80: return "B"
    if pct >= 75: return "C+"
    if pct >= 70: return "C"
    if pct >= 60: return "D"
    return "F"


# ========== Page Route ==========

@app.route("/student/quizzes")
@login_required
def view_student_quizzes():
    if session.get("role") != "student":
        return redirect(url_for("login"))
    return render_template("stu_quizz.html", student_year=getattr(current_user, "year", ""))


# ========== API: List results (cards) ==========

@app.route("/api/student/quiz-results", methods=["GET"])
@login_required
def get_student_quiz_results():
    sid = get_student_id()
    if not sid:
        return jsonify({"success": False, "message": "Missing student id"}), 400

    attempts = list(
        mongo.db.quiz_responses
        .find({"studentID": str(sid)})
        .sort("submittedAt", -1)
    )

    results = []
    for att in attempts:
        quiz = mongo.db.quiz.find_one({"quizID": att.get("quizID")}) or {}
        total_questions = len(quiz.get("questions", [])) or max(len(att.get("responses", [])), 1)
        correct = int(att.get("totalScore") or 0)
        pct = round((correct / total_questions) * 100)

        time_taken_min = att.get("timeTakenMin")
        if time_taken_min is None:
            sa = att.get("startedAt")
            sb = att.get("submittedAt")
            try:
                if isinstance(sa, dict) and "$date" in sa: sa = sa["$date"]
                if isinstance(sb, dict) and "$date" in sb: sb = sb["$date"]
                if isinstance(sa, str): sa = datetime.datetime.fromisoformat(sa.replace("Z", "+00:00"))
                if isinstance(sb, str): sb = datetime.datetime.fromisoformat(sb.replace("Z", "+00:00"))
                if isinstance(sa, datetime.datetime) and isinstance(sb, datetime.datetime):
                    time_taken_min = max(int((sb - sa).total_seconds()) // 60, 0)
            except Exception:
                time_taken_min = 0

        results.append({
            "qresponseID": att.get("qresponseID") or str(att.get("_id")),
            "quizID": att.get("quizID"),
            "quiz_title": quiz.get("title", att.get("quizID", "Quiz")),
            "completed_date": format_date(att.get("submittedAt")),
            "time_taken_min": time_taken_min or 0,
            "total_questions": total_questions,
            "correct": correct,
            "incorrect": max(total_questions - correct, 0),
            "score_pct": pct,
            "grade": grade_from_percentage(pct),
        })

    return jsonify({"success": True, "results": results})

@app.route("/api/student/quiz-results/<attempt_id>", methods=["GET"])
@login_required
def get_quiz_attempt_details(attempt_id):
    sid = get_student_id()
    if not sid:
        return jsonify({"success": False, "message": "Missing student id"}), 400

    att = mongo.db.quiz_responses.find_one({"qresponseID": attempt_id, "studentID": str(sid)})
    if not att:
        try:
            att = mongo.db.quiz_responses.find_one({"_id": ObjectId(attempt_id), "studentID": str(sid)})
        except Exception:
            att = None
    if not att:
        return jsonify({"success": False, "message": "Attempt not found"}), 404

    quiz = mongo.db.quiz.find_one({"quizID": att.get("quizID")}) or {}
    questions_meta = quiz.get("questions", [])
    labels = ["A", "B", "C", "D"]
    label_to_idx = {l: i for i, l in enumerate(labels)}

    # Build question meta map
    qmeta = {
        q.get("questionID"): {
            "number": i + 1,
            "text": q.get("questionText", ""),
            "options": (q.get("options") or [])[:4],
            "correct_letter": (q.get("correctOption") or q.get("correctAnswer") or "").strip().upper()
        }
        for i, q in enumerate(questions_meta)
    }

    # Build response lookup PER QUESTION with priority: selectedIndex > selectedLetter > selectedOption(letter) > text
    resp_by_qid = {}
    for r in (att.get("responses") or []):
        qid = r.get("questionID")
        if not qid:
            continue
        sel_idx = r.get("selectedIndex")
        sel_letter = r.get("selectedLetter")
        sel_opt = r.get("selectedOption")  # could be letter or text in legacy attempts

        # Normalize to index first
        if isinstance(sel_idx, int):
            resp_by_qid[qid] = {"sel_idx": sel_idx}
        else:
            # derive letter if possible
            if isinstance(sel_letter, str) and sel_letter.strip().upper() in label_to_idx:
                resp_by_qid[qid] = {"sel_idx": label_to_idx[sel_letter.strip().upper()]}
            elif isinstance(sel_opt, str) and sel_opt.strip().upper() in label_to_idx:
                resp_by_qid[qid] = {"sel_idx": label_to_idx[sel_opt.strip().upper()]}
            else:
                # last resort: match by text (ambiguous with duplicates)
                resp_by_qid[qid] = {"sel_text": str(sel_opt or "").strip().lower()}

    # Order: quiz order, else responses order
    order = list(qmeta.keys()) or list(resp_by_qid.keys())

    questions = []
    for qid in order:
        meta = qmeta.get(qid, {"number": len(questions) + 1, "text": "", "options": [], "correct_letter": ""})
        opts_list = meta["options"]
        correct_idx = label_to_idx.get(meta["correct_letter"], None)

        # resolve selected index
        sel_idx = None
        sr = resp_by_qid.get(qid, {})
        if "sel_idx" in sr and isinstance(sr["sel_idx"], int):
            sel_idx = sr["sel_idx"]
        elif "sel_text" in sr and opts_list:
            # fallback: first index of matching text (still ambiguous with duplicates)
            lowered = [str(o).strip().lower() for o in opts_list]
            try:
                sel_idx = lowered.index(sr["sel_text"])
            except ValueError:
                sel_idx = None

        # build options with index-based flags
        options = []
        for i, text in enumerate(opts_list):
            options.append({
                "text": text,
                "isCorrect": (i == correct_idx),
                "selected": (i == sel_idx)
            })

        questions.append({
            "qid": qid,
            "number": meta["number"],
            "text": meta["text"],
            "options": options
        })

    total_q = max(len(questions), 1)
    total_correct = int(att.get("totalScore") or 0)
    pct = round((total_correct / total_q) * 100)

    return jsonify({
        "success": True,
        "data": {
            "quizID": quiz.get("quizID", att.get("quizID")),
            "quiz_title": quiz.get("title", att.get("quizID", "Quiz")),
            "completed_date": format_date(att.get("submittedAt")),
            "score_pct": pct,
            "questions": questions
        }
    })

# === Practice Management (Student) ===
@app.route("/student/practice")
@login_required
def student_practice():
    if session.get("role") != "student":
        return redirect(url_for("login"))

    # Fetch all practice documents
    practices = list(mongo.db.practice.find())

    # Prepare data for the template
    questions = []
    for p in practices:
        uploaded_date = p.get("uploaded_date")
        if isinstance(uploaded_date, datetime.datetime):
            date_str = uploaded_date.strftime("%b %d, %Y")
        else:
            date_str = "N/A"

        questions.append({
            "id": p.get("practice_id", ""),
            "title": p.get("practice_id", ""),
            "preview_text": p.get("title", ""), 
            "faculty": p.get("faculty",""),
            "category": p.get("category", "").capitalize(), 
            "attempt_count": p.get("downloads", 0),
            "date_created": uploaded_date if isinstance(uploaded_date, datetime.datetime) else datetime.datetime.now(),
            "file_path": p.get("file_path", "")
        })

    # === Filter values ===
    all_count = mongo.db.practice.count_documents({})
    pastyear_count = mongo.db.practice.count_documents({"category": "pastyear"})
    exercise_count = mongo.db.practice.count_documents({"category": "exercise"})
    faculties = mongo.db.practice.distinct("faculty")

    return render_template(
        "stu_prac.html",
        questions=questions,
        faculties=faculties,
        all_count=all_count,
        pastyear_count=pastyear_count,
        exercise_count=exercise_count
    )

@app.route("/student/practice/view/<practice_id>", methods=['GET'])
@login_required
def view_practice(practice_id):
    if session.get("role") != "student":
        return redirect(url_for("login"))

    practice = mongo.db.practice.find_one({"practice_id": practice_id})
    if not practice or "file_path" not in practice:
        return "File not found", 404
    
    mongo.db.practice.update_one(
        {"practice_id": practice_id},
        {"$inc": {"views": 1}}
    )

    return redirect(practice["file_path"])

@app.route("/student/practice/download/<practice_id>")
@login_required
def track_practice_download(practice_id):
    mongo.db.practice.update_one(
        {"practice_id": practice_id},
        {"$inc": {"downloads": 1}}
    )
    return jsonify({"success": True})

# == Live Session
@app.route("/student/session")
@login_required
def student_session():
    if session.get("role") != "student":
        return redirect(url_for("login"))

    malaysia_tz = pytz.timezone("Asia/Kuala_Lumpur")
    now = datetime.datetime.now(malaysia_tz)

    # ---------- helpers ----------
    def to_myt(dt):
        if not isinstance(dt, datetime.datetime):
            return None
        if dt.tzinfo is None:
            dt = pytz.utc.localize(dt)
        return dt.astimezone(malaysia_tz)

    def parse_to_myt(dt):
        if isinstance(dt, datetime.datetime):
            return to_myt(dt)
        if isinstance(dt, str):
            try:
                parsed = datetime.datetime.fromisoformat(dt)
            except Exception:
                return None
            if parsed.tzinfo is None:
                parsed = pytz.utc.localize(parsed)
            return parsed.astimezone(malaysia_tz)
        return None

    def is_deleted_flag_false(doc):
        return (doc.get("isDeleted") is False) or ("isDeleted" not in doc)

    # ---------- identify student + enrolled classes ----------
    user_doc = mongo.db.users.find_one({"_id": ObjectId(current_user.id)}, {"student_id": 1})
    if not user_doc or not user_doc.get("student_id"):
        return "student_id not found in user record", 400
    student_id = user_doc["student_id"]

    enrolled = list(mongo.db.enrollment.find(
        {"studentID": student_id, "status": "active"},
        {"classCode": 1, "_id": 0}
    ))
    class_codes = [e["classCode"] for e in enrolled]

    if not class_codes:
        return render_template(
            "stu_session.html",
            now=now,
            live_session=None,
            upcoming_sessions=[],
            recordings_by_course={},
            participant_count=0,
            matching_class=None,
            courses=[],
            course_dict={},
            lecturer_dict={},
            scheduled_classes=[]
        )

    # classes the student attends
    scheduled_classes = list(mongo.db.scheduledClass.find({"classCode": {"$in": class_codes}}))
    course_ids = sorted({sc.get("courseID") for sc in scheduled_classes if sc.get("courseID")})
    lecturer_ids = sorted({sc.get("lecturerID") for sc in scheduled_classes if sc.get("lecturerID")})

    # course & lecturer lookup
    course_docs = list(mongo.db.course.find({"courseID": {"$in": course_ids}}))
    course_dict = {c["courseID"]: c.get("title", c["courseID"]) for c in course_docs}

    lecturer_docs = list(mongo.db.users.find(
        {"lecturer_id": {"$in": lecturer_ids}},
        {"lecturer_id": 1, "username": 1, "firstName": 1, "lastName": 1}
    ))
    
    lecturer_dict = {}
    for l in lecturer_docs:
        if l.get("firstName") and l.get("lastName"):
            full_name = f"{l['firstName']} {l['lastName']}"
        elif l.get("username"):
            full_name = l["username"]
        else:
            full_name = "Unknown Lecturer"
        lecturer_dict[l["lecturer_id"]] = full_name

    # ---------- fetch sessions ----------
    session_query = {
        "$and": [
            {"$or": [{"isDeleted": {"$exists": False}}, {"isDeleted": False}]},
            {
                "$or": [
                    {"courseID": {"$in": list(course_ids)} if course_ids else {"$exists": False}},
                    {"classCode": {"$in": class_codes}},
                    {"lecturerID": {"$in": lecturer_ids} if lecturer_ids else {"$exists": False}}
                ]
            }
        ]
    }
    
    all_sessions_cursor = mongo.db.session.find(session_query).sort("startTime", 1)
    all_sessions = list(all_sessions_cursor)

    # FIXED: Initialize variables at the top
    live_session = None
    upcoming_sessions = []
    participant_count = 0
    matching_class = None

    # Debug course_dict
    print("=== COURSE DICT DEBUG ===")
    print(f"course_dict contents: {course_dict}")
    print(f"Available course IDs: {list(course_dict.keys())}")

    # Helper function for getting correct course title
    def get_correct_title(s):
        """Get the correct title for a session"""
        course_id = s.get("courseID")
        class_code = s.get("classCode")
        
        print(f"\nGetting title for session:")
        print(f"  courseID: {course_id}")
        print(f"  classCode: {class_code}")
        print(f"  existing title: {s.get('title')}")
        
        # Method 1: Direct courseID lookup
        if course_id and course_dict.get(course_id):
            title = course_dict[course_id]
            print(f"  Found via courseID: {title}")
            return title
        
        # Method 2: Via classCode -> scheduledClass -> courseID
        if class_code:
            for sc in scheduled_classes:
                if sc.get("classCode") == class_code and sc.get("courseID"):
                    found_course_id = sc["courseID"]
                    if course_dict.get(found_course_id):
                        title = course_dict[found_course_id]
                        print(f"  Found via classCode->courseID: {title}")
                        return title
        
        # Method 3: Use existing title if it's meaningful
        if s.get("title") and not s["title"].startswith("Live Session"):
            return s["title"]
        
        # Fallback
        fallback = f"Live Session - {class_code or 'Unknown'}"
        print(f"  Using fallback: {fallback}")
        return fallback

    # Helper function for getting correct instructor
    def get_correct_instructor(s):
        """Get the correct instructor for a session"""
        lecturer_id = s.get("lecturerID")
        class_code = s.get("classCode")
        
        # Method 1: Direct lecturerID lookup
        if lecturer_id and lecturer_dict.get(lecturer_id):
            return lecturer_dict[lecturer_id]
        
        # Method 2: Via classCode -> scheduledClass -> lecturerID
        if class_code:
            for sc in scheduled_classes:
                if sc.get("classCode") == class_code and sc.get("lecturerID"):
                    found_lecturer_id = sc["lecturerID"]
                    if lecturer_dict.get(found_lecturer_id):
                        return lecturer_dict[found_lecturer_id]
        
        # Fallback
        return s.get("instructor", "Instructor")

    # ---------- process sessions ----------
    for s in all_sessions:
        if not is_deleted_flag_false(s):
            continue

        s["startTime"] = parse_to_myt(s.get("startTime"))
        s["endTime"] = parse_to_myt(s.get("endTime"))
        s["startTimestamp"] = s["startTime"]
        s["endTimestamp"] = s["endTime"]

        if s["startTime"] and s["endTime"]:
            s["duration"] = int(max(0, (s["endTime"] - s["startTime"]).total_seconds() // 60))
        else:
            s["duration"] = s.get("duration", 60)

        # Apply correct title and instructor
        s["title"] = get_correct_title(s)
        s["instructor"] = get_correct_instructor(s)

        # ---------- classify ----------
        if s.get("isActive") is True:
            if live_session is None:  
                live_session = s
                print(f"\n=== LIVE SESSION FOUND ===")
                print(f"Title: {live_session['title']}")
                print(f"Instructor: {live_session['instructor']}")
                print(f"CourseID: {live_session.get('courseID')}")
                print(f"ClassCode: {live_session.get('classCode')}")
                
                # find matching_class
                s_course_id = s.get("courseID")
                s_class_code = s.get("classCode")
                
                if s_course_id:
                    matching_class = next(
                        (sc for sc in scheduled_classes if sc.get("courseID") == s_course_id),
                        None
                    )
                elif s_class_code:
                    matching_class = next(
                        (sc for sc in scheduled_classes if sc.get("classCode") == s_class_code),
                        None
                    )
                
                if matching_class:
                    matching_class = matching_class.copy()
                    matching_class["courseTitle"] = course_dict.get(matching_class.get("courseID"), "Unknown Course")
                    matching_class["lecturerName"] = lecturer_dict.get(matching_class.get("lecturerID"), "Unknown Lecturer")

                session_id_for_count = s.get("sessionID") or str(s.get("_id"))
                participant_count = mongo.db.sessionParticipants.count_documents(
                    {"sessionID": session_id_for_count}
                )
            continue

        # Non-active: check if upcoming
        if s["startTime"] and s["endTime"]:
            if now < s["startTime"]:
                upcoming_sessions.append(s)
        elif s.get("plannedStartTime"):
            pt = parse_to_myt(s["plannedStartTime"])
            if pt and now < pt:
                upcoming_sessions.append(s)

    # sort upcoming
    def sort_key(x):
        ts = x.get("startTime")
        return ts if ts else datetime.datetime.max.replace(tzinfo=malaysia_tz)

    upcoming_sessions.sort(key=sort_key)

    # ---------- recordings ----------
    recs = list(mongo.db.recording.find({"courseID": {"$in": list(course_ids)}}).sort("startTime", -1))
    recordings_by_course = {}
    for r in recs:
        st = parse_to_myt(r.get("startTime"))
        r["startTime"] = st
        r["dateStr"] = st.strftime("%b %d, %Y") if st else ""
        if r.get("lecturerID") and lecturer_dict.get(r["lecturerID"]):
            r["lecturerName"] = lecturer_dict[r["lecturerID"]]
        recordings_by_course.setdefault(r.get("courseID"), []).append(r)

    return render_template(
        "stu_session.html",
        now=now,
        live_session=live_session,
        upcoming_sessions=upcoming_sessions,
        recordings_by_course=recordings_by_course,
        participant_count=participant_count,
        matching_class=matching_class,
        courses=[],
        course_dict=course_dict,
        lecturer_dict=lecturer_dict,
        scheduled_classes=scheduled_classes,
        student_year="Student"
    )

def get_student_year(student_id):
    """Helper function to get student's year level"""
    student_doc = mongo.db.users.find_one(
        {"student_id": student_id}, 
        {"year": 1, "level": 1, "program": 1}
    )
    if student_doc:
        year = student_doc.get("year") or student_doc.get("level")
        program = student_doc.get("program", "")
        if year and program:
            return f"Year {year} {program}"
        elif year:
            return f"Year {year} Student"
        else:
            return "Student"
    return "Student"

def set_session_status(session):
    now = datetime.datetime.utcnow()

    if session["startTime"] <= now <= session["endTime"]:
        session["status"] = "Live"  # Session is active (live)
    elif session["startTime"] > now:
        session["status"] = "Upcoming"  # Session has not started yet
    else:
        session["status"] = "Finished"  # Session has ended

    return session

#== Session (Lobby)
@app.route("/student/session-lobby/<session_id>")
@login_required
def session_lobby(session_id):
    if session.get("role") != "student":
        return redirect(url_for("login"))

    session_data = mongo.db.session.find_one({ "sessionID": session_id })
    if not session_data:
        return "Session not found", 404

    course_id = session_data.get("courseID", "").strip().upper()
    lecturer_id = session_data.get("lecturerID")

    class_code = session_data.get("classCode")
    if not class_code:
        sc = mongo.db.scheduledClass.find_one({"courseID": course_id})
        class_code = sc["classCode"] if sc and "classCode" in sc else session_id

    if not lecturer_id:
        scheduled_class = mongo.db.scheduledClass.find_one({ "courseID": course_id })
        if scheduled_class and "lecturerID" in scheduled_class:
            lecturer_id = scheduled_class["lecturerID"]
            mongo.db.session.update_one(
                { "sessionID": session_id },
                { "$set": { "lecturerID": lecturer_id } }
            )

    lecturer_name = "Unknown Lecturer"
    if lecturer_id:
        lecturer = mongo.db.users.find_one({ "lecturer_id": lecturer_id })
        if lecturer:
            lecturer_name = lecturer.get("username", lecturer_name)

    participant_count = len(live_users.get(class_code, []))

    session_info = {
        "sessionID": session_data["sessionID"],
        "title": mongo.db.course.find_one({ "courseID": course_id }).get("title", "Untitled Course"),
        "instructor": lecturer_name,
        "participant_count": participant_count,
        "is_live": session_data.get("isActive", False)
    }

    return render_template("stu_session_lobby.html", session=session_info, room_key=class_code)

# == Socket event ==
live_users = {}
quiz_store = {}
focus_streaks = {} 
active_attendance = {}
@socketio.on("join-room")
def handle_join_room(data):
    room = data["room"]
    username = data["username"]
    role = data["role"]
    sid = request.sid

    join_room(room)
    print(f"[JOIN] {username} ({role}) joined room {room}")

    # Initialize room if not exists
    if room not in live_users:
        live_users[room] = []

    # Add current user
    live_users[room].append({
        "sid": sid,
        "username": username,
        "role": role,
        "profile_pic": current_user.profile_pic if current_user.is_authenticated else None,
        "focus": "active" if role == "student" else None
    })

    # Send info to others
    emit("user-joined", {
        "sid": sid,
        "username": username,
        "role": role,
        "profile_pic": current_user.profile_pic if current_user.is_authenticated else None
    }, room=room, include_self=False)

    # Send full participant list to new user only
    emit("update-participants", {"participants": live_users[room]}, room=sid)
    emit("update-participants", {"participants": live_users[room]}, room=room)

    # Trigger WebRTC offer only if student
    if role == "student":
        lecturer_sid = next((u["sid"] for u in live_users[room] if u["role"] == "lecturer"), None)
        if lecturer_sid:
            emit("request-offer", {"from": sid}, to=lecturer_sid)

    if role == "student":
        student_id = getattr(current_user, "studentID", None) or getattr(current_user, "student_id", None)
        if student_id:
            join_time = datetime.datetime.utcnow()
            active_attendance[sid] = {
                "student_id": student_id,
                "session_code": room,
                "join_time": join_time
            }
            _start_segment_on_join(student_id, room, join_time)

@socketio.on("offer")
def handle_offer(data):
    target_sid = data["to"]
    emit("offer", {
        "offer": data["offer"],
        "from": request.sid
    }, to=target_sid)

@socketio.on("answer")
def handle_answer(data):
    target_sid = data["to"]
    emit("answer", {
        "answer": data["answer"],
        "from": request.sid
    }, to=target_sid)

@socketio.on("ice-candidate")
def handle_ice_candidate(data):
    target_sid = data["to"]
    emit("ice-candidate", {
        "candidate": data["candidate"],
        "from": request.sid
    }, to=target_sid)

@socketio.on("send_message")
def handle_send_message(data):
    emit("receive_message", data, room=data["room"])

    try:
        if current_user.is_authenticated and getattr(current_user, "role", "student") == "student":
            mongo.db.engagement_events.insert_one({
                "classCode": data.get("room"),
                "studentID": getattr(current_user, "student_id", None),
                "eventType": "chat",
                "createdAt": datetime.datetime.utcnow(),
                "payload": {
                    "messageLen": len((data.get("message") or ""))  # optional
                }
            })
    except Exception as e:
        app.logger.debug(f"[engagement] chat log failed: {e}")

@socketio.on("raise-hand")
def handle_raise_hand(data):
    emit("raise-hand", {
        "sid": data.get("sid"),
        "username": data.get("username"),
        "isRaised": data.get("isRaised") 
    }, room=data.get("room"))

    try:
        if data.get("isRaised") and current_user.is_authenticated and getattr(current_user, "role", "student") == "student":
            mongo.db.engagement_events.insert_one({
                "classCode": data.get("room"),
                "studentID": getattr(current_user, "student_id", None),
                "eventType": "hand",
                "createdAt": datetime.datetime.utcnow()
            })
    except Exception as e:
        app.logger.debug(f"[engagement] hand log failed: {e}")
    
@socketio.on("send-emoji")
def handle_send_emoji(data):
    emit("receive-emoji", {
        "emoji": data["emoji"]
    }, room=data["room"])

    try:
        if current_user.is_authenticated and getattr(current_user, "role", "student") == "student":
            mongo.db.engagement_events.insert_one({
                "classCode": data.get("room"),
                "studentID": getattr(current_user, "student_id", None),
                "eventType": "emoji",
                "createdAt": datetime.datetime.utcnow(),
                "payload": {
                    "emoji": data.get("emoji")  # optional
                }
            })
    except Exception as e:
        app.logger.debug(f"[engagement] emoji log failed: {e}")

@socketio.on("mute-student")
def handle_mute_student(data):
    target_sid = data.get("to")
    if target_sid:
        emit("mute-student", {}, to=target_sid)
        print(f"[MUTE] Lecturer requested mute for student {target_sid}")

@socketio.on("remove-student")
def handle_remove_student(data):
    target_sid = data.get("to")
    if target_sid:
        emit("force-remove", {}, to=target_sid)
        print(f"[REMOVE] Lecturer removed student {target_sid}")

@socketio.on("end-session")
def handle_end_session(data):
    room = data["room"]
    end_time = datetime.datetime.utcnow()

    # close open segments for students still tracked in this room
    for sid, meta in list(active_attendance.items()):
        if meta["session_code"] == room:
            _close_last_segment_on_leave(meta["student_id"], room, end_time)
            active_attendance.pop(sid, None)

    # finalize status for any still-open doc in this room
    for d in mongo.db.attendance.find({"sessionID": room, "closed": {"$ne": True}}):
        _finalize_status(d["studentID"], room, closed=True)

    emit("session-ended", {}, room=room)
    print(f"[SESSION] Ended session in room {room}")

@socketio.on("disconnect")
def handle_disconnect():
    sid = request.sid
    meta = active_attendance.pop(sid, None)
    if meta:
        _close_last_segment_on_leave(meta["student_id"], meta["session_code"], datetime.datetime.utcnow())
    for room, users in live_users.items():
        user = next((u for u in users if u["sid"] == sid), None)
        if user:
            users.remove(user)
            print(f"[DISCONNECT] {user['username']} left room {room}")
            emit("user-left", {"sid": sid,"username": user["username"]}, room=room)
            emit("user-disconnected", {"sid": sid, "username": user["username"]}, room=room)
            emit("update-participants", {"participants": live_users[room]}, room=room)
            break

@socketio.on("launch-quiz")
def handle_launch_quiz(data):
    room = data["room"]
    quiz = data["quiz"]
    quiz_id = quiz.get("quizID")
    join_room(quiz["quizID"]) 

    # Normalize each question to ensure 'correctIndex'
    for q in quiz.get("questions", []):
        if "correctIndex" not in q:
            # If legacy key 'correctAnswer' exists (could be int or option text)
            if "correctAnswer" in q:
                ca = q["correctAnswer"]
                if isinstance(ca, int):
                    q["correctIndex"] = ca
                else:
                    # assume string of the correct option text
                    try:
                        q["correctIndex"] = q["options"].index(ca)
                    except ValueError:
                        q["correctIndex"] = None
            else:
                q["correctIndex"] = None

    if quiz_id:
        quiz_store[quiz_id] = quiz

    emit("receive-quiz", quiz, room=room)

    questions_stats = []
    for q in quiz["questions"]:
        questions_stats.append({
            "questionID": q["questionID"],
            "text": q.get("questionText", ""),
            "options": [{"option": opt, "count": 0, "percentage": 0} for opt in q["options"]],
            "correctRate": 0
        })

    socketio.emit("quiz-response-update", {
        "quizTitle": quiz.get("title", "Live Quiz"),
        "avgScore": 0,
        "questions": questions_stats
    }, room=quiz_id)

@socketio.on("submit-answer")
def handle_quiz_submission(data):
    quiz_id = data.get("quizID")
    student_id = data.get("studentID")
    answers = data.get("answers", [])

    if not quiz_id or not student_id:
        print(f"[QUIZ ERROR] Missing quizID or studentID - quizID:{quiz_id}, studentID:{student_id}")
        return
    
    quiz = mongo.db.quiz.find_one({"quizID": quiz_id})
    if not quiz:
        print(f"[QUIZ] Quiz {quiz_id} not found")
        return

    responses_array = []
    total_score = 0
    submitted_at = datetime.datetime.utcnow()
    started_at = None

    start = data.get("startedAt")
    if start:
        try:
            if isinstance(start, (int, float)):
                # unix epoch (s or ms)
                if start > 10_000_000_000:
                    started_at_aware = datetime.datetime.fromtimestamp(start / 1000.0, tz=datetime.timezone.utc)
                else:
                    started_at_aware = datetime.datetime.fromtimestamp(start, tz=datetime.timezone.utc)
            else:
                # ISO-8601 string (client sends ...Z)
                started_at_aware = datetime.datetime.fromisoformat(str(start).replace("Z", "+00:00"))
                if started_at_aware.tzinfo is None:
                    started_at_aware = started_at_aware.replace(tzinfo=datetime.timezone.utc)

            # store as naive UTC for Mongo consistency
            started_at = started_at_aware.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        except Exception as e:
            print("[QUIZ WARN] Cannot parse startedAt:", start, e)

    if not started_at:
        # only if parsing truly failed
        started_at = submitted_at

    # duration
    try:
        time_taken_sec = int((submitted_at - started_at).total_seconds())
    except Exception as e:
        print("[QUIZ WARN] duration calc failed:", e)
        time_taken_sec = 0
    if time_taken_sec < 0:
        time_taken_sec = 0
    time_taken_min = time_taken_sec // 60

    for q in quiz["questions"]:
        ans = next((a for a in answers if a.get("questionID") == q["questionID"]), None)
        option_map = {"A": 0, "B": 1, "C": 2, "D": 3}
        selected = ans.get("selectedOption") if ans else None
        selected_idx = option_map.get(selected) if selected else None

        selected_text = None
        if selected_idx is not None and 0 <= selected_idx < len(q["options"]):
            selected_text = q["options"][selected_idx]

        correct_opt = q.get("correctOption") or q.get("correctAnswer")  # A/B/C/D
        correct_idx = option_map.get(correct_opt) if correct_opt else None

        is_correct = (selected_idx is not None and correct_idx is not None and selected_idx == correct_idx)
        score = 1 if is_correct else 0
        total_score += score

        responses_array.append({
            "questionID": q["questionID"],
            "selectedIndex": selected_idx,  
            "selectedLetter": selected,  
            "selectedText": selected_text,  
            "isCorrect": is_correct,
            "score": score
        })

    # Insert quiz response
    mongo.db.quiz_responses.insert_one({
        "qresponseID": "QR" + ''.join(random.choices(string.digits, k=4)),
        "quizID": quiz_id,
        "studentID": student_id,
        "startedAt":started_at,
        "submittedAt": submitted_at,
        "timeTakenSec":time_taken_sec,
        "timeTakenMin":time_taken_min,
        "responses": responses_array,
        "totalScore": total_score
    })

    # ===== Update quiz collection =====
    mongo.db.quiz.update_one(
        {"quizID": quiz_id},
        {"$inc": {"responses": 1}}
    )

    print(f"[QUIZ SUBMIT] {student_id} scored {total_score}/{len(quiz['questions'])}")

    # === Leaderboard data ===
    leaderboard_data = list(mongo.db.quiz_responses.find({"quizID": quiz_id}, {"_id": 0, "studentID": 1, "totalScore": 1}))
    leaderboard_data.sort(key=lambda x: x["totalScore"], reverse=True)

    socketio.emit("update-leaderboard", {
        "quizID": quiz_id,
        "leaderboard": leaderboard_data
    }, room=quiz_id)

    # === Build per-question stats for live chart ===
    questions_stats = []
    for q in quiz["questions"]:
        total_responses_q = mongo.db.quiz_responses.count_documents({
            "quizID": quiz_id,
            "responses.questionID": q["questionID"]
        })

        # Count votes per option
        option_counts = []
        for i, opt in enumerate(q["options"]):
            # primary: count by selectedIndex (unique even if text duplicates)
            opt_count = mongo.db.quiz_responses.count_documents({
                "quizID": quiz_id,
                "responses": {"$elemMatch": {"questionID": q["questionID"], "selectedIndex": i}}
            })

            # fallback for older submissions saved as text
            if opt_count == 0:
                opt_count = mongo.db.quiz_responses.count_documents({
                    "quizID": quiz_id,
                    "responses": {"$elemMatch": {"questionID": q["questionID"], "selectedOption": opt}}
                })

            percentage = round((opt_count / total_responses_q) * 100, 2) if total_responses_q > 0 else 0
            option_counts.append({
                "option": opt,
                "count": opt_count,
                "percentage": percentage
            })

        correct_responses_q = mongo.db.quiz_responses.count_documents({
            "quizID": quiz_id,
            "responses": {
                "$elemMatch": {
                    "questionID": q["questionID"],
                    "isCorrect": True
                }
            }
        })
        correct_rate = round((correct_responses_q / total_responses_q) * 100, 2) if total_responses_q > 0 else 0

        questions_stats.append({
            "questionID": q["questionID"],
            "text": q.get("questionText", ""),
            "options": option_counts,
            "correctRate": correct_rate,
            "correctOption": q.get("correctOption") or q.get("correctAnswer"),
            "participants": mongo.db.quiz_responses.count_documents({"quizID": quiz_id})
        })

    socketio.emit("quiz-response-update", {
        "quizTitle": quiz["title"],
        "participants": mongo.db.quiz_responses.count_documents({"quizID": quiz_id}),
        "questions": questions_stats
    }, room=quiz_id)

@socketio.on("end-quiz")
def handle_end_quiz(data):
    quiz_id = data.get("quizID")
    room = (data or {}).get("room")
    if not quiz_id:
        return

    mongo.db.quiz.update_one(
        {"quizID": quiz_id},
        {"$set": {"status": "completed"}}
    )
    if room:
        emit("quiz-ended", {"quizID": quiz_id}, room=room)
    else:
        emit("quiz-ended", {"quizID": quiz_id}, broadcast=True)

@socketio.on("get-leaderboard")
def handle_get_leaderboard(data):
    quiz_id = data.get("quizID")
    if not quiz_id:
        return

    responses = list(mongo.db.quiz_responses.find({"quizID": quiz_id}).sort("totalScore", -1))

    leaderboard = []
    for r in responses:
        student = mongo.db.users.find_one({"student_id": r["studentID"]})
        leaderboard.append({
            "name": student["username"] if student and "username" in student else "Unknown",
            "score": r.get("totalScore", 0)
        })

    emit("update-leaderboard", leaderboard, broadcast=True)

@socketio.on("pose-alert")
def handle_pose_alert(data):
    print(f"[FOCUS ALERT] {data['username']} is {data['status']}")
    
@socketio.on("start-screen-share")
def handle_start_screen_share(data):
    room = data["room"]
    username = data["username"]
    emit("screen-share-started", { "by": username }, to=room)

@socketio.on("stop-screen-share")
def handle_stop_screen_share(data):
    room = data["room"]
    emit("screen-share-stopped", { "by": data.get("by", "lecturer") }, to=room)

@socketio.on("focus:warn")
def handle_focus_warn_colon(data):
    target_sid = data.get("to")
    room = data.get("room")
    message = data.get("message", "Please refocus on the session.")
    
    if target_sid:
        # Emit to student with correct event name (dash, not colon)
        emit("focus-warn", {
            "message": message
        }, to=target_sid)
        
        # Send confirmation back to lecturer
        if room:
            emit("focus-action-sent", {
                "action": "warn", 
                "target": target_sid,
                "message": "Warning sent successfully"
            }, room=room)
        
        print(f"[FOCUS WARN] Sent warning to {target_sid}: {message}")

@socketio.on("focus:prompt")
def handle_focus_prompt_colon(data):
    target_sid = data.get("to")
    room = data.get("room")
    timeout_sec = int(data.get("timeoutSec", 60))
    reason = data.get("reason", "You appear to be inactive")
    
    if target_sid:
        # Emit to student with correct event name (dash, not colon)
        emit("focus-prompt", {
            "seconds": timeout_sec,
            "reason": reason
        }, to=target_sid)
        
        # Send confirmation back to lecturer
        if room:
            emit("focus-action-sent", {
                "action": "prompt", 
                "target": target_sid,
                "message": f"Prompt sent with {timeout_sec}s timeout"
            }, room=room)
        
        print(f"[FOCUS PROMPT] Sent prompt to {target_sid}: {reason} ({timeout_sec}s)")

@socketio.on("focus:sweep")
def handle_focus_sweep(data):
    room = data.get("room")
    if not room:
        return
    
    print(f"[FOCUS SWEEP] Requesting focus status from all students in room {room}")
    
    # Ask all students to report their current focus state
    emit("focus:sweep:request", {}, room=room)
    
    # Send confirmation back to lecturer
    emit("focus-action-sent", {
        "action": "sweep",
        "message": "Focus sweep initiated"
    }, room=room)

# Enhanced focus alert handler with better streak tracking
@socketio.on("focus-alert")
def handle_focus_alert(data):
    room = data["room"]
    sid = request.sid
    focus_type = data["type"]
    username = data.get("username", "Unknown")

    # Map focus types to status
    if focus_type == "tab-hidden":
        status = "inactive"
    elif focus_type == "idle":
        status = "idle"
    elif focus_type == "tab-visible":
        status = "active"
    else:
        status = "unknown"

    # Update live_users and track streak timing
    if room in live_users:
        for user in live_users[room]:
            if user["sid"] == sid:
                if user.get("role") == "lecturer":
                    break
                
                # Update focus status
                prev_status = user.get("focus")
                user["focus"] = status
                
                # Initialize streak tracking for this room
                focus_streaks.setdefault(room, {})
                
                # Reset streak timer if status changed
                if not focus_streaks[room].get(sid) or focus_streaks[room][sid].get("state") != status:
                    focus_streaks[room][sid] = {
                        "state": status, 
                        "since": datetime.datetime.utcnow()
                    }
                
                print(f"[FOCUS] {username} ({sid}) is now {status}")
                break

        # Broadcast updated participant list
        emit("update-participants", {"participants": live_users[room]}, room=room)

    # Send current streaks to the room
    now = datetime.datetime.utcnow()
    streaks_sec = {}
    for user_sid, info in focus_streaks.get(room, {}).items():
        if info:
            streaks_sec[user_sid] = (now - info["since"]).total_seconds()
    
    emit("focus:streaks", {"streaks": streaks_sec}, room=room)


# === Session Room ===
@app.route('/api/check-session-access', methods=['POST'])
@login_required
def check_session_access():
    """Check if student can access a session"""
    data = request.get_json()
    session_code = data.get('session_code')
    student_id = current_user.student_id
    
    # CHECK IF STUDENT IS BLOCKED FROM THIS SESSION
    blocked_notification = mongo.db.notifications.find_one({
        'recipientID': student_id,
        'session_code': session_code,
        'type': 'blocked',
        'isRead': False  # Active block
    })
    
    if blocked_notification:
        return jsonify({
            'allowed': False,
            'reason': 'blocked',
            'message': 'You have been blocked from this session due to multiple violations'
        })
    
    return jsonify({'allowed': True})

@app.route("/student/session-room/<session_id>")
@login_required
def student_session_room(session_id):
    if session.get("role") != "student":
        return redirect(url_for("login"))

    session_data = mongo.db.session.find_one({ "sessionID": session_id })
    if not session_data:
        return "Session not found", 404

    course_id = session_data.get("courseID", "").strip().upper()
    course = mongo.db.course.find_one({ "courseID": course_id })
    lecturer = mongo.db.users.find_one({ "lecturer_id": session_data.get("lecturerID") })
    scheduled_class = mongo.db.scheduledClass.find_one({ "courseID": course_id })
    class_code = scheduled_class.get("classCode") if scheduled_class else "N/A"

    # CHECK IF STUDENT IS BLOCKED FROM THIS SESSION
    blocked_notification = mongo.db.notifications.find_one({
        'recipientID': current_user.student_id,
        'session_code': class_code,  # Use class_code for blocking check
        'type': 'blocked',
        'isRead': False  # Only check active blocks
    })
    
    if blocked_notification:
        session['message'] = 'You have been blocked from this session due to multiple violations'
        session['category'] = 'error'
        return redirect(url_for('student_dashboard'))

    # ALSO CHECK FOR SESSION_ID AS BACKUP (in case blocking used sessionID)
    blocked_by_session_id = mongo.db.notifications.find_one({
        'recipientID': current_user.student_id,
        'session_code': session_id,
        'type': 'blocked',
        'isRead': False
    })
    
    if blocked_by_session_id:
        session['message'] = 'You have been blocked from this session due to multiple violations'
        session['category'] = 'error'
        return redirect(url_for('student_dashboard'))

    session_info = {
        "sessionID": session_data["sessionID"],
        "title": course.get("title", "Untitled Course"),
        "courseID": course_id,
        "instructor": mongo.db.users.find_one({ "lecturer_id": session_data.get("lecturerID") }).get("username", "Unknown"),
        "classCode": class_code  
    }

    return render_template("stu_session_room.html",
        session=session_info,
        class_code=class_code,  
        current_time=datetime.datetime.now().strftime("%H:%M")
    )

@app.route('/api/session-kick', methods=['POST'])
@login_required  
def handle_session_kick():
    data = request.get_json()
    student_id = data.get('student_id')
    session_code = data.get('session_code')
    kick_reason = data.get('reason', 'Inactivity')
    
    try:
        # COUNT EXISTING KICKS FOR THIS SESSION
        total_kicks = mongo.db.notifications.count_documents({
            'recipientID': student_id,
            'session_code': session_code,
            'type': {'$in': ['rejoin', 'blocked']}  # Count both rejoin and blocked notifications
        })
        
        current_kick = total_kicks + 1  # This is the current kick number
        attempts_left = max(0, 3 - current_kick)
        
        print(f"Student {student_id} - Kick #{current_kick}, Attempts left: {attempts_left}")
        
        # CHECK IF STUDENT SHOULD BE BLOCKED
        if current_kick >= 3:
            # Create blocked notification
            mongo.db.notifications.insert_one({
                'title': 'Session Access Blocked',
                'content': f'You have been blocked from session {session_code} and marked absent due to multiple violations (3 kicks total).',
                'recipientID': student_id,
                'isRead': False,
                'sentAt': datetime.datetime.utcnow(),
                'type': 'blocked',
                'session_code': session_code,
                'kick_number': current_kick,
                'total_kicks': current_kick
            })
            
            return jsonify({
                'status': 'success',
                'blocked': True,
                'attempts': current_kick,
                'message': 'Student blocked from session'
            })
        
        # CREATE REJOIN NOTIFICATION
        rejoin_token = secrets.token_urlsafe(32)
        expires_at = datetime.datetime.utcnow() + datetime.timedelta(minutes=30)
        
        # Remove any existing active rejoin notifications for this session
        mongo.db.notifications.update_many(
            {
                'recipientID': student_id,
                'session_code': session_code,
                'type': 'rejoin',
                'isRead': False
            },
            {'$set': {'isRead': True}}
        )
        
        # Create new rejoin notification with attempt tracking
        mongo.db.notifications.insert_one({
            'title': 'Session Rejoin Required',
            'content': f'You were removed from session {session_code} due to inactivity. This is kick #{current_kick}/3.',
            'recipientID': student_id,
            'isRead': False,
            'sentAt': datetime.datetime.utcnow(),
            'type': 'rejoin',
            'rejoin_token': rejoin_token,
            'session_code': session_code,
            'expires_at': expires_at,
            'kick_number': current_kick,
            'total_kicks': current_kick,
            'attempts_left': attempts_left
        })
        
        return jsonify({
            'status': 'success',
            'blocked': False,
            'attempts': current_kick,
            'attempts_left': attempts_left,
            'message': 'Rejoin notification sent'
        })
        
    except Exception as e:
        print(f"Session kick error: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500
    
def send_rejoin_email_notification(student_id, session_code, rejoin_token):
    """Send email notification with rejoin link"""
    try:
        student = mongo.db.users.find_one({'student_id': student_id})
        if not student or not student.get('email'):
            return
        
        rejoin_url = url_for('rejoin_session', token=rejoin_token, _external=True)
        
        msg = Message(
            subject=f"Rejoin Session {session_code}",
            recipients=[student['email']],
            html=f"""
            <h3>Session Rejoin Required</h3>
            <p>Hello {student.get('username', 'Student')},</p>
            <p>You have been removed from session <strong>{session_code}</strong> due to inactivity.</p>
            <p><a href="{rejoin_url}" style="background: #007bff; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px;">Rejoin Session Now</a></p>
            <p><small>This link expires in 30 minutes.</small></p>
            """
        )
        
        mail.send(msg)
        print(f"Rejoin email sent to {student['email']}")
        
    except Exception as e:
        print(f"Failed to send rejoin email: {e}")
# ========================= Lecturer Route =========================
@app.route("/lecturer/profile")
@login_required
def lecturer_profile():

    if session.get("role") != "lecturer":
        return redirect(url_for("login"))
    return render_template("lec_profile.html")

# == Update Profile
@app.route("/lecturer/update-profile", methods=["GET", "POST"])
@login_required
def lec_update_profile():
    if session.get("role") != "lecturer":
        return redirect(url_for("login"))
    
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        programme_id = request.form.get("programme_id", "").strip()

    # Profile Picture Handling
        profile_pic = None
        if 'profile_picture' in request.files:
            file = request.files['profile_picture']
            if file.filename != '':
                # Ensure the file is an allowed type (e.g., jpg, png, gif)
                if allowed_file(file.filename):
                    # Generate a secure filename
                    filename = f"{current_user.id}_{secure_filename(file.filename)}"
                    # Define the folder to save the profile picture
                    upload_folder = os.path.join(app.config['UPLOAD_FOLDER'], 'profile_pics')
                    os.makedirs(upload_folder, exist_ok=True)
                    file_path = os.path.join(upload_folder, filename)
                    
                    # Save the file to the server
                    file.save(file_path)
                    
                    # Set the profile picture path in the update data
                    profile_pic = filename

        # Validation
        if not name or not email or not programme_id:
            session['message'] = "Name, email, and faculty are required."
            session['category'] = "warning"
            return redirect(url_for("lecturer_profile"))

        # Check if email is already taken by another user
        existing_user = mongo.db.users.find_one({
            "email": email,
            "_id": {"$ne": ObjectId(current_user.id)}
        })
        if existing_user:
            session['message'] = "This email is already registered by another user."
            session['category'] = "error"
            return redirect(url_for("lecturer_profile"))

        # Update user data
        update_data = {
            "username": name,
            "email": email,
            "faculty_id": programme_id,
            "profile_pic":profile_pic
        }

        result = mongo.db.users.update_one(
            {"_id": ObjectId(current_user.id)},
            {"$set": update_data}
        )

        if result.modified_count > 0:
            session['message'] = "Profile updated successfully!"
            session['category'] = "success"
        else:
            session['message'] = "No changes were made to your profile."
            session['category'] = "info"

        return redirect(url_for("lecturer_profile"))

    return render_template("lec_profile.html")

# == Change Password 
@app.route("/lecturer/change-password", methods=["GET", "POST"])
@login_required
def lec_change_password():
    if session.get("role") != "lecturer":
        return redirect(url_for("login"))
    
    if request.method == "POST":
        current_password = request.form.get("current_password", "")
        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get("confirm_password", "")

        # Validation
        if not current_password or not new_password or not confirm_password:
            session['message'] = "All password fields are required."
            session['category'] = "warning"
            return redirect(url_for("lecturer_profile"))

        if new_password != confirm_password:
            session['message'] = "New passwords do not match."
            session['category'] = "error"
            return redirect(url_for("lecturer_profile"))

        # Verify current password
        user_data = mongo.db.users.find_one({"_id": ObjectId(current_user.id)})
        if not user_data or not bcrypt.check_password_hash(user_data["password"], current_password):
            session['message'] = "Current password is incorrect."
            session['category'] = "error"
            return redirect(url_for("lecturer_profile"))

        # Check if new password is different from current password
        if bcrypt.check_password_hash(user_data["password"], new_password):
            session['message'] = "New password must be different from your current password."
            session['category'] = "error"
            return redirect(url_for("lecturer_profile"))

        # Update password
        hashed_pw = bcrypt.generate_password_hash(new_password).decode("utf-8")
        result = mongo.db.users.update_one(
            {"_id": ObjectId(current_user.id)},
            {
                "$set": {
                    "password": hashed_pw,
                }
            }
        )

        if result.modified_count > 0:
            session['message'] = "Password changed successfully!"
            session['category'] = "success"
            return redirect(url_for("lecturer_profile"))
        else:
            session['message'] = "Failed to update password. Please try again."
            session['category'] = "error"
            return redirect(url_for("lecturer_profile"))

    return render_template("lec_profile.html")

# == Profile Picture Upload
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

def allowed_imagefile(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS

@app.route("/lecturer/upload-profile-picture", methods=["POST"])
@login_required
def lec_upload_profile_picture():
    if 'profile_picture' not in request.files:
        return jsonify({"message": "No file selected", "success": False})
    
    file = request.files['profile_picture']
    
    if file.filename == '':
        return jsonify({"message": "No file selected", "success": False})
    
    if file and allowed_imagefile(file.filename):
        # Create upload directory if it doesn't exist
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        
        # Generate unique filename
        filename = f"{current_user.id}_{secure_filename(file.filename)}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        try:
            file.save(file_path)
            
            # Update user's profile picture path in the database
            mongo.db.users.update_one(
                {"_id": ObjectId(current_user.id)},
                {"$set": {"profile_pic": filename}}
            )
            
            # Return the file path to the front-end
            return jsonify({"message": "Profile picture updated", "success": True, "file_path": filename})
        except Exception as e:
            return jsonify({"message": "Failed to upload profile picture", "success": False})
    else:
        return jsonify({"message": "Invalid file type", "success": False})

# == Course Management
@app.route("/lecturer/course-management", methods=["GET", "POST"])
@login_required
def lec_course_management():
    if session.get("role") != "lecturer":
        return redirect(url_for("login"))
    
    lecturer_id = current_user.lecturer_id
    current_year = datetime.datetime.now().year
    semester_filter = request.args.get("semester", "")
    courses = list(mongo.db.course.find())
    scheduled_classes = list(mongo.db.scheduledClass.find({"lecturerID": lecturer_id}))

    # Indicate whether have scheduled classes or not
    courses_with_classes = []
    for course in courses:
        has_scheduled_classes = any(cls["courseID"] == course["courseID"] for cls in scheduled_classes)
        class_info = [cls for cls in scheduled_classes if cls["courseID"] == course["courseID"]]

        if semester_filter and class_info and semester_filter not in class_info[0]["semester"]:
            continue

        material_count = 0
        if class_info:
            class_code = class_info[0]["classCode"]
            material_count = mongo.db.material.count_documents({"classCode": class_code, "type": "material"})
            class_info[0]["materialCount"] = material_count
        
        courses_with_classes.append({
            "course": course,
            "has_scheduled_classes": has_scheduled_classes,
            "classes": class_info,
        })

    all_courses_count = len(courses_with_classes)
    enrolled_courses_count = len([item for item in courses_with_classes if item["has_scheduled_classes"]])

    if request.method == "POST":
        action = request.form.get('action')

        # == Create New Course ==
        if action == "create_course":
            try:   
                course_name = request.form.get("courseName")
                course_code = request.form.get("courseCode")
                description = request.form.get("courseDescription")
                credits = request.form.get("credits")
                class_code = request.form.get("classCode")
                max_students = request.form.get("maxStudents")
                semester = request.form.get("semester")
                start_time = request.form.get("startTime")
                end_time = request.form.get("endTime")
                selected_days = request.form.getlist("days")
                days = ", ".join(selected_days)

                if not days:
                    session['message'] = "Please select at least one day."
                    session['category'] = "error"
                if not start_time or not end_time:
                    session['message'] = "Please select both start and end times for the class."
                    session['category'] = "error"
                if end_time <= start_time:
                    session['message'] = "End time must be later than start time."
                    session['category'] = "error"
                    
                existing_course = mongo.db.course.find_one({"courseID": course_code})
                if existing_course:
                    session['message'] = "Course code already exists. Please generate a new one."
                    session['category'] = "warning"
                    return redirect(url_for("lec_course_management"))

                existing_class = mongo.db.scheduledClass.find_one({"classCode": class_code})
                if existing_class:
                    session['message'] = "Class code already exists. Please generate a new one."
                    session['category'] = "warning"
                    return redirect(url_for("lec_course_management"))

                mongo.db.course.insert_one({
                    "courseID": course_code,
                    "title": course_name,
                    "description": description,
                    "credits": credits,
                    "createdBy": lecturer_id
                })
                
                mongo.db.scheduledClass.insert_one({
                    "classCode": class_code,
                    "courseID": course_code,
                    "lecturerID": lecturer_id,
                    "schedule": days,
                    "semester": semester,
                    "maxStudents":max_students,
                    "startTime":start_time,
                    "endTime":end_time
                })

                session['message'] = "Course created successfully!"
                session['category'] = "success"
                return redirect(url_for("lec_course_management"))
            
            except Exception as e:
                session['message'] = "Error creating course"
                session['category'] = "error"
                return redirect(url_for("lec_course_management")) 
        
        # === Bulk Actions ===
        elif request.form.get('bulkAction'):
            bulk_action = request.form.get('bulkAction')
            selected_courses = request.form.getlist('bulkCourses')

            if not selected_courses:
                session['message'] = "Please select at least one course."
                session['category'] = "warning"

            try:
                if bulk_action == "delete":
                    # Perform bulk deletion
                    for course_id in selected_courses:
                        print(f"Deleting course: {course_id}")  # Debugging line
                        mongo.db.course.delete_one({"courseID": course_id})
                        mongo.db.scheduledClass.delete_many({"courseID": course_id})
                        mongo.db.enrollment.delete_many({"courseID": course_id})
                        mongo.db.material.delete_many({"courseID": course_id})
                    session['message'] = "Selected courses deleted successfully!"
                    session['category'] = "success"
                    return redirect(url_for("lec_course_management"))

                elif bulk_action == "notify":
                    # Send notifications (havent)
                    notification_message = request.form.get('notificationMessage', 'Course notification')
                    for course_id in selected_courses:
                        print(f"Sending notification for course: {course_id}")
                        enrollments = mongo.db.enrollment.find({"courseID": course_id})
                        for enrollment in enrollments:
                            mongo.db.notification.insert_one({
                                "studentID": enrollment["studentID"],
                                "courseID": course_id,
                                "message": notification_message,
                                "timestamp": datetime.datetime.now(),
                                "read": False
                            })
                        session['message'] = "Notifications sent for selected courses."
                        session['category'] = "success"
                        return redirect(url_for('lec_course_management'))
                
            except Exception as e:
                session['message'] = "Error performing bulk action"
                session['category'] = "error"
                return redirect(url_for('lec_course_management'))
        
        # === Edit Course ===
        elif action == "edit_course":
                    course_id = request.form.get("editCourseID")
                    updated_data = {
                        "title": request.form.get("courseName"),
                        "description": request.form.get("courseDescription"),
                        "credits": request.form.get("credits"),
                    }
                    mongo.db.course.update_one({"courseID": course_id}, {"$set": updated_data})
                    session['message'] = "Course updated successfully!"
                    session['category'] = "success"
                    return redirect(url_for("lec_course_management"))
        
        # === Delete Entire Course ===
        elif action == "delete_course":
            course_id = request.form.get("courseID")
            try:
                class_codes = [cls["classCode"] for cls in mongo.db.scheduledClass.find({"courseID": course_id})]
                mongo.db.course.delete_one({"courseID": course_id})
                mongo.db.scheduledClass.delete_many({"courseID": course_id})
                
                if class_codes:
                    mongo.db.enrollment.delete_many({"classCode": {"$in": class_codes}})
                    mongo.db.material.delete_many({"classCode": {"$in": class_codes}})

                session['message'] = "Course deleted successfully!"
                session['category'] = "success"
            except Exception as e:
                session['message'] = "Error deleting course."
                session['category'] = "error"
            return redirect(url_for("lec_course_management"))

        # === Archive Scheduled Class  ===
        elif action == "remove_scheduled_class":
            class_code = request.form.get("classCode")
            try:
                mongo.db.scheduledClass.delete_one({"classCode": class_code})
                mongo.db.enrollment.delete_many({"classCode": class_code})
                mongo.db.material.delete_many({"classCode": class_code})  
                mongo.db.recording.delete_many({"classClode": class_code})  
                session['message'] = "Scheduled class hide successfully!"
                session['category'] = "success"
            except Exception:
                session['message'] = "Error hiding scheduled class."
                session['category'] = "error"
            return redirect(url_for("lec_course_management"))
        
        # === Enroll Course (Add Schedule) ===
        elif action == "enroll_course":
            course_id = request.form.get("courseID")
            class_code = request.form.get("classCode")
            semester = request.form.get("semester")
            max_students = request.form.get("maxStudents")
            start_time = request.form.get("startTime")
            end_time = request.form.get("endTime")
            selected_days = request.form.getlist("days")
            days = ", ".join(selected_days)

            if not days or not start_time or not end_time:
                session['message'] = "Please provide schedule, start time, and end time."
                session['category'] = "error"
                return redirect(url_for("lec_course_management"))

            if mongo.db.scheduledClass.find_one({"classCode": class_code}):
                session['message'] = "Class code already exists. Please generate a new one."
                session['category'] = "warning"
                return redirect(url_for("lec_course_management"))

            mongo.db.scheduledClass.insert_one({
                "classCode": class_code,
                "courseID": course_id,
                "lecturerID": lecturer_id,
                "semester": semester,
                "maxStudents": int(max_students),
                "startTime": start_time,
                "endTime": end_time,
                "schedule": days
            })

            session['message'] = "Successfully enrolled in course and scheduled the class."
            session['category'] = "success"
            return redirect(url_for("lec_course_management"))
    # ===========================
    return render_template("lec_course_manage.html", 
                           courses=courses,
                           courses_with_classes=courses_with_classes,
                           all_courses_count=all_courses_count,
                           enrolled_courses_count=enrolled_courses_count, 
                           current_year=current_year)

@app.route("/api/get_course/<course_id>")
@login_required
def api_get_course(course_id):
    course = mongo.db.course.find_one({"courseID": course_id})
    if course:
        return jsonify({
            "courseID": course["courseID"],
            "title": course["title"],
            "description": course.get("description", ""),
            "credits": course.get("credits", 3)
        })
    return jsonify({"error": "Course not found"})

# == Manage (Details)
def generate_pdfco_preview(local_pdf_path: str, api_key: str) -> str:
    upload_url = "https://api.pdf.co/v1/file/upload"
    with open(local_pdf_path, "rb") as f:
        files = {"file": f}
        headers = {"x-api-key": api_key}
        response = requests.post(upload_url, files=files, headers=headers)

    if response.status_code != 200 or not response.json().get("url"):
        return None

    pdf_url = response.json()["url"]

    convert_url = "https://api.pdf.co/v1/pdf/convert/to/png"
    payload = {"url": pdf_url, "pages": "1"}
    headers = {
        "x-api-key": api_key,
        "Content-Type": "application/json"
    }
    convert_response = requests.post(convert_url, json=payload, headers=headers)
    result = convert_response.json()

    if result.get("error") is True or "urls" not in result:
        return None

    preview_remote_url = result["urls"][0]

    try:
        preview_response = requests.get(preview_remote_url)
        preview_response.raise_for_status()

        preview_dir = "static/uploads/materials/previews"
        os.makedirs(preview_dir, exist_ok=True)

        pdf_filename = os.path.basename(local_pdf_path)
        preview_filename = os.path.splitext(pdf_filename)[0] + "_preview.png"
        preview_path = os.path.join(preview_dir, preview_filename)

        with open(preview_path, "wb") as f:
            f.write(preview_response.content)

        return f"/{preview_path}"

    except Exception as e:
        print(f"Error downloading preview: {e}")
        return None

@app.route('/lecturer/course-details/<class_code>', methods=['GET', 'POST'])
@login_required
def lec_course_details(class_code):
    if session.get("role") != "lecturer":
        return jsonify({"success": False, "message": "Unauthorized"}), 403

    cls = mongo.db.scheduledClass.find_one({"classCode": class_code})
    course = mongo.db.course.find_one({"courseID": cls["courseID"]})
    if not course:
        return jsonify({"success": False, "message": "Course not found"}), 404

    course_data = {
        "code": course.get("courseID", ""),
        "title": course.get("title", ""),
        "semester": cls.get("semester", "TBA")
    }

    # === Handle POST ===
    if request.method == "POST":
        post_type = request.form.get("type")
        title = request.form.get("title")
        content = request.form.get("content", "")
        profile_pic = current_user.profile_pic or ""
        now = datetime.datetime.now()

        if post_type == "announcement":
            mongo.db.announcement.insert_one({
                "classCode": class_code,
                "title": title,
                "content": content,
                "postedBy": current_user.username,
                "postedAt": now,
                "type": "announcement",
                "profile_pic": profile_pic,
                "comments": []
            })

        elif post_type == "material":
            uploaded_files = request.files.getlist("files")
            if not uploaded_files:
                return jsonify({"success": False, "message": "No files uploaded"}), 400

            file_urls = []
            preview_urls = []
            save_dir = "static/uploads/materials"
            os.makedirs(save_dir, exist_ok=True)

            api_key = "quahjh-pp21@student.tarc.edu.my_0lkNaWlX4bn6j8jyYyrS8pOLfxwRXBt9cYJJyA7ILbnmRQLUpgpu2fFREMoHqgEm"

            for file in uploaded_files:
                if file and file.filename.strip():
                    filename = secure_filename(file.filename)
                    save_path = os.path.join(save_dir, filename)
                    file.save(save_path)

                    file_url = f"/static/uploads/materials/{filename}"
                    file_urls.append(file_url)

                    if filename.lower().endswith(".pdf"):
                        preview_url = generate_pdfco_preview(save_path, api_key)
                        preview_urls.append(preview_url or "")
                    else:
                        preview_urls.append("")

            mongo.db.material.insert_one({
                "classCode": class_code,
                "title": title,
                "files": file_urls,
                "preview_urls": preview_urls,
                "postedBy": current_user.username,
                "postedAt": now,
                "type": "material",
                "category": request.form.get("category", "General"),
                "comments": [] 
            })

        else:
            return jsonify({"success": False, "message": "Invalid post type"}), 400

        return jsonify({"success": True})

    # === GET: Load posts and stream ===
    announcements = list(mongo.db.announcement.find({"classCode": class_code}))
    materials = list(mongo.db.material.find({"classCode": class_code}))

    def normalize_material(m):
        if isinstance(m.get("postedAt"), str):
            m["postedAt"] = datetime.datetime.fromisoformat(m["postedAt"])
        if "file_url" in m and "files" not in m:
            m["files"] = [m["file_url"]]
            m["preview_urls"] = [m.get("preview_url", "")]
        if "comments" not in m:
            m["comments"] = []
        return m

    def normalize_announcement(a):
        if isinstance(a.get("postedAt"), str):
            a["postedAt"] = datetime.datetime.fromisoformat(a["postedAt"])
        if "comments" not in a:
            a["comments"] = []
        return a

    announcements = [normalize_announcement(a) for a in announcements]
    materials = [normalize_material(m) for m in materials]

    for doc in announcements + materials:
        doc["_id"] = str(doc["_id"])

    stream = sorted(announcements + materials, key=lambda x: x["postedAt"], reverse=True)

    live_session = mongo.db.session.find_one({"classCode": class_code, "isLive": True})
    time_display = None
    if live_session and live_session.get("startTime"):
        time_display = live_session["startTime"].strftime("%I:%M %p")

    return render_template(
        "lec_course_details.html",
        course=course_data,
        class_code=class_code,
        stream=stream,
        live_session=live_session,
        time_display=time_display
    )

@app.route("/lecturer/course-materials/<class_code>", methods=['GET', 'POST'])
@login_required
def lec_course_materials(class_code):
    if session.get("role") != "lecturer":
        return jsonify({"success": False, "message": "Unauthorized"}), 403

    cls = mongo.db.scheduledClass.find_one({"classCode": class_code})
    if not cls:
        return jsonify({"success": False, "message": "Class not found"}), 404

    course = mongo.db.course.find_one({"courseID": cls["courseID"]})
    if not course:
        return jsonify({"success": False, "message": "Course not found"}), 404

    course_data = {
        "code": course.get("courseID", ""),
        "title": course.get("title", ""),
        "semester": cls.get("semester", "TBA")
    }

    save_dir = "static/uploads/materials"
    os.makedirs(save_dir, exist_ok=True)
    api_key = "quahjh-pp21@student.tarc.edu.my_0lkNaWlX4bn6j8jyYyrS8pOLfxwRXBt9cYJJyA7ILbnmRQLUpgpu2fFREMoHqgEm"

    # === POST: Upload / Edit / Delete ===
    if request.method == "POST":
        mode = request.form.get("mode", "").strip()

        # ---------------- DELETE ----------------
        if mode == "delete":
            material_id = request.form.get("material_id")
            if not material_id:
                return jsonify({"success": False, "message": "Material ID required"}), 400

            material = mongo.db.material.find_one({"_id": ObjectId(material_id)})
            if not material:
                return jsonify({"success": False, "message": "Material not found"}), 404

            # Optional: remove physical files
            for f in material.get("files", []):
                try:
                    file_path = f.lstrip("/")
                    if os.path.exists(file_path):
                        os.remove(file_path)
                except Exception:
                    pass

            mongo.db.material.delete_one({"_id": ObjectId(material_id)})
            return redirect(url_for('lec_course_materials', class_code=class_code))

        # ---------------- UPLOAD / EDIT ----------------
        title = request.form.get("title", "").strip()
        category = request.form.get("category", "Extra")
        now = datetime.datetime.now()

        uploaded_files = request.files.getlist("files")
        pdf_tasks = []
        file_urls = []
        preview_urls = []

        if mode == "edit":
            material_id = request.path.split("edit/")[-1] if "edit/" in request.path else request.form.get("material_id")
            material = mongo.db.material.find_one({"_id": ObjectId(material_id)})
            if not material:
                return jsonify({"success": False, "message": "Material not found"}), 404

            files_to_remove = request.form.get("remove_files", "[]")
            try:
                files_to_remove = json.loads(files_to_remove)
            except Exception:
                files_to_remove = []

            # Keep existing files not removed
            current_files = material.get("files", [])
            current_previews = material.get("preview_urls", [])
            for f, p in zip(current_files, current_previews):
                if f not in files_to_remove:
                    file_urls.append(f)
                    preview_urls.append(p)

        if not uploaded_files and mode != "edit":
            return jsonify({"success": False, "message": "Please provide title and at least one file"}), 400

        # Save new uploaded files
        for file in uploaded_files:
            if file and file.filename.strip():
                filename = secure_filename(file.filename)
                save_path = os.path.join(save_dir, filename)
                file.save(save_path)

                file_url = f"/static/uploads/materials/{filename}"
                file_urls.append(file_url)

                if filename.lower().endswith(".pdf"):
                    pdf_tasks.append((save_path, len(file_urls) - 1))
                    preview_urls.append(None)
                else:
                    preview_urls.append("")

        # Generate previews
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future_to_index = {
                executor.submit(generate_pdfco_preview, path, api_key): idx
                for path, idx in pdf_tasks
            }
            for future in concurrent.futures.as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    preview_urls[idx] = future.result() or ""
                except Exception:
                    preview_urls[idx] = ""

        if mode == "edit":
            mongo.db.material.update_one(
                {"_id": ObjectId(material_id)},
                {
                    "$set": {
                        "title": title,
                        "category": category,
                        "files": file_urls,
                        "preview_urls": preview_urls
                    }
                }
            )
        else:
            mongo.db.material.insert_one({
                "classCode": class_code,
                "title": title,
                "files": file_urls,
                "preview_urls": preview_urls,
                "postedBy": current_user.username,
                "postedAt": now,
                "type": "material",
                "category": category,
                "comments": []
            })

        return redirect(url_for('lec_course_materials', class_code=class_code))

    # === GET: Load materials ===
    materials = list(mongo.db.material.find({"classCode": class_code}))

    def normalize_material(m):
        if isinstance(m.get("postedAt"), str):
            m["postedAt"] = datetime.datetime.fromisoformat(m["postedAt"])
        if "file_url" in m and "files" not in m:
            m["files"] = [m["file_url"]]
            m["preview_urls"] = [m.get("preview_url", "")]
        if "comments" not in m:
            m["comments"] = []
        return m

    materials = [normalize_material(m) for m in materials]

    # Categorize
    lecture_materials = [m for m in materials if m.get("category", "").lower() == "lecture"]
    tutorial_materials = [m for m in materials if m.get("category", "").lower() == "tutorial"]
    practical_materials = [m for m in materials if m.get("category", "").lower() == "practical"]
    extra_materials = [m for m in materials if m.get("category", "").lower() == "extra"]

    for cat_list in [lecture_materials, tutorial_materials, practical_materials, extra_materials]:
        cat_list.sort(key=lambda x: x.get("postedAt", datetime.datetime.min), reverse=True)

    return render_template(
        "lec_course_mate.html",
        course=course_data,
        lecture_materials=lecture_materials,
        tutorial_materials=tutorial_materials,
        practical_materials=practical_materials,
        extra_materials=extra_materials,
        class_code=class_code
    )

#== Manage(People) 
@app.route("/lecturer/course-people/<class_code>", methods=["GET", "POST"])
@login_required
def lec_people(class_code):
    if session.get("role") != "lecturer":
        return redirect(url_for("login"))

    # === Handle Invite Student ===
    if request.method == "POST":
        action = request.form.get("action")
        if action == "invite_student":
            student_email = request.form.get("student_email")
            class_code = request.form.get("class_code")
            course_id = request.form.get("course_id")

            if not student_email or not class_code or not course_id:
                return jsonify({"status": "error", "message": "Missing required fields"}), 400

            student = mongo.db.users.find_one({"email": student_email})
            if not student:
                return jsonify({"status": "error", "message": "No student found with the provided email."}), 404

            existing_enrollment = mongo.db.enrollment.find_one({
                "studentID": student["student_id"],
                "classCode": class_code,
                "status": "active"
            })
            if existing_enrollment:
                return jsonify({"status": "warning", "message": "Student already enrolled."}), 409

            mongo.db.enrollment.insert_one({
                "enrollmentID": "ENR" + ''.join(random.choices(string.digits, k=4)),
                "studentID": student["student_id"],
                "classCode": class_code,
                "enrollmentDate": datetime.datetime.utcnow(),
                "status": "active"
            })

            return jsonify({"status": "success", "message": "Student invited and enrolled successfully."})
        
        elif action == "remove_student":
            student_id = request.form.get("student_id")
            if not student_id:
                return jsonify({"status": "error", "message": "Missing student ID"})

            # Set status to inactive
            result = mongo.db.enrollment.update_one(
                {"studentID": student_id, "classCode": class_code},
                {"$set": {"status": "inactive"}}
            )

            if result.modified_count > 0:
                # Optionally decrease enrolledCount
                mongo.db.scheduledClass.update_one(
                    {"classCode": class_code},
                    {"$inc": {"enrolledCount": -1}}
                )
                return jsonify({"status": "success", "message": "Student removed successfully"})
            else:
                return jsonify({"status": "warning", "message": "No enrollment updated"})

    # === GET: Load Class People Page ===
    cls = mongo.db.scheduledClass.find_one({"classCode": class_code})
    if not cls:
        return "Class not found", 404

    course = mongo.db.course.find_one({"courseID": cls["courseID"]})
    if not course:
        return "Course not found", 404

    course_data = {
        "code": course.get("courseID", ""),
        "title": course.get("title", ""),
        "semester": cls.get("semester", "TBA")
    }

    enrolled_students = mongo.db.enrollment.find({"classCode": class_code, "status": "active"})
    students_data = []
    for enrollment in enrolled_students:
        student = mongo.db.users.find_one({"student_id": enrollment["studentID"]})
        if student:
            students_data.append({
                "studentID": student.get("student_id"),
                "name": student.get("username"),
                "profile_pic": student.get("profile_pic"),
                "email": student.get("email")
            })

    lecturer = mongo.db.users.find_one({"lecturer_id": cls["lecturerID"]})
    lecturer_data = {
        "lecturerID": lecturer.get("lecturer_id"),
        "name": lecturer.get("username"),
        "profile_pic": lecturer.get("profile_pic"),
        "email": lecturer.get("email")
    } if lecturer else None

    return render_template(
        "lec_course_pp.html",
        course=course_data,
        class_code=class_code,
        students=students_data,
        lecturer=lecturer_data
    )

# == Student Management
@app.route("/lecturer/student-management", methods=["GET", "POST", "PUT", "DELETE"])
@login_required
def lec_stu_management():
    if session.get("role") != "lecturer":
        return redirect(url_for("login"))

    # Handle AJAX requests
    if request.method in ["POST", "PUT", "DELETE"]:
        try:
            # Get action from JSON body
            if request.is_json:
                data = request.get_json()
                action = data.get('action') if data else None
                action_type = data.get('action_type')
            else:
                # Fallback to URL parameters for DELETE requests
                action = request.args.get('action')
            
            # Handle different actions
            if action == "load_students":
                return handle_load_students()
            elif action == "add_student":
                return handle_add_student()
            elif action == "edit_student":
                return handle_edit_student()
            elif action == "delete_student":
                return handle_delete_student()
            elif action == "bulk_action" and action_type:
                return handle_bulk_action(action_type)
            elif action == "load_programmes":
                return handle_load_programmes()
            else:
                return jsonify({"error": "Invalid action"}), 400
                
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    # Handle regular GET request - render the page
    programmes = list(mongo.db.programme.find(
        {},
        {"_id": 0, "programmeID": 1, "programmeName": 1, "faculty": 1}
    ))

    return render_template("lec_stu_manage.html", programmes=programmes)

def handle_load_students():
    # Get data from JSON body instead of URL parameters
    data = request.get_json()
    
    programme_id = data.get('programme_id')
    status = data.get('status')
    search = data.get('search', '')
    page = int(data.get('page', 1))
    limit = 10
    
    # Build query
    query = {"role": "student"}
    
    if programme_id and programme_id != "All":
        query["programme_id"] = programme_id
        
    if status:
        query["status"] = status
        
    if search:
        search_regex = re.compile(search, re.IGNORECASE)
        query["$or"] = [
            {"username": search_regex},
            {"email": search_regex},
            {"student_id": search_regex}
        ]
    
    # Get total count
    total = mongo.db.users.count_documents(query)
    
    # Get students with pagination
    students = list(mongo.db.users.find(
        query,
        {"password": 0}  # Exclude password
    ).skip((page - 1) * limit).limit(limit))
    
    # Convert ObjectId to string and get programme info
    for student in students:
        student["id"] = str(student["_id"])
        del student["_id"]
        
        # Get programme information
        if student.get("programme_id"):
            programme = mongo.db.programme.find_one(
                {"programmeID": student["programme_id"]},
                {"programmeName": 1, "_id": 0}
            )
            student["programme_name"] = programme["programmeName"] if programme else "Unknown"
        else:
            student["programme_name"] = "Not Assigned"
        
        # Set default values
        student.setdefault("status", "active")
        student.setdefault("phone_number", "")
        student.setdefault("intake_year", "")
    
    return jsonify({
        "students": students,
        "total": total,
        "page": page,
        "total_pages": (total + limit - 1) // limit
    })

def handle_add_student():
    data = request.get_json()
    
    # Validate required fields
    required_fields = ["username", "email", "programme_id"]
    for field in required_fields:
        if not data.get(field):
            return jsonify({"error": f"{field} is required"}), 400
    
    # Check if student_id or email already exists
    existing = mongo.db.users.find_one({"email": data["email"]})
    if existing:
        return jsonify({"error": "Email already exists"}), 400
    
    # Generate unique student ID
    student_id = generate_unique_student_id()
    
    # Generate default password and hash it
    default_password = "abc123"  # You can make this configurable
    hashed_password = bcrypt.generate_password_hash(default_password).decode("utf-8")
    
    # Create new student
    new_student = {
        "student_id": student_id,
        "username": data["username"],
        "email": data["email"],
        "password": hashed_password,
        "role": "student",
        "programme_id": data["programme_id"],
        "intake_year": data.get("intake_year", datetime.datetime.now().year),
        "phone_number": data.get("phone_number", ""),
        "status": data.get("status", "active"),
        "profile_pic": ""
    }
    
    try:
        result = mongo.db.users.insert_one(new_student)
        new_student["id"] = str(result.inserted_id)
        del new_student["_id"]
        del new_student["password"]  # Don't return password in response
        
        return jsonify({
            "message": "Student added successfully",
            "student": new_student,
            "default_password": default_password  # Return for lecturer to share with student
        }), 201
        
    except Exception as e:
        return jsonify({"error": f"Failed to create student: {str(e)}"}), 500

def handle_edit_student():
    data = request.get_json()
    student_id = data.get("id")
    
    if not student_id:
        return jsonify({"error": "Student ID is required"}), 400
    
    # Remove fields that shouldn't be updated
    update_data = {k: v for k, v in data.items() if k not in ["_id", "id", "password", "role","action"]}
    
    result = mongo.db.users.update_one(
        {"_id": ObjectId(student_id)},
        {"$set": update_data}
    )
    
    if result.matched_count == 0:
        return jsonify({"error": "Student not found"}), 404
        
    return jsonify({"message": "Student updated successfully"})

def handle_delete_student():
    student_id = request.args.get('student_id') or request.json.get('student_id')
    
    if not student_id:
        return jsonify({"error": "Student ID is required"}), 400
    
    result = mongo.db.users.delete_one({"_id": ObjectId(student_id)})
    
    if result.deleted_count == 0:
        return jsonify({"error": "Student not found"}), 404
        
    return jsonify({"message": "Student deleted successfully"})

def handle_bulk_action(action_type):
    data = request.get_json()
    student_ids = data.get("student_ids", [])
    
    if not student_ids:
        return jsonify({"error": "No students selected for action"}), 400
    
    try:
        # Convert string IDs to ObjectIds
        object_ids = [ObjectId(id) for id in student_ids]
        
        if action_type == "delete":
            # Perform bulk delete
            result = mongo.db.users.delete_many({"_id": {"$in": object_ids}})
            message = f"{result.deleted_count} student(s) deleted successfully"
        
        elif action_type == "activate":
            # Perform bulk activate
            result = mongo.db.users.update_many(
                {"_id": {"$in": object_ids}},
                {"$set": {"status": "active", "updated_at": datetime.datetime.utcnow()}}
            )
            message = f"{result.modified_count} student(s) activated successfully"
        
        elif action_type == "deactivate":
            # Perform bulk deactivate
            result = mongo.db.users.update_many(
                {"_id": {"$in": object_ids}},
                {"$set": {"status": "inactive", "updated_at": datetime.datetime.utcnow()}}
            )
            message = f"{result.modified_count} student(s) deactivated successfully"
        
        elif action_type == "export":
            # Export selected students
            students = list(mongo.db.users.find(
                {"_id": {"$in": object_ids}},
                {"password": 0}  # Exclude password
            ))
            
            # Add programme information
            for student in students:
                if student.get("programme_id"):
                    programme = mongo.db.programme.find_one(
                        {"programmeID": student["programme_id"]},
                        {"programmeName": 1, "_id": 0}
                    )
                    student["programme_name"] = programme["programmeName"] if programme else "Unknown"
                else:
                    student["programme_name"] = "Not Assigned"
            
            return jsonify({
                "message": f"{len(students)} student(s) exported successfully",
                "students": students
            })
            
        else:
            return jsonify({"error": "Invalid bulk action"}), 4000
            
        return jsonify({"message": message})
        
    except Exception as e:
        return jsonify({"error": f"Bulk action failed: {str(e)}"}), 500

def handle_load_programmes():
    programmes = list(mongo.db.programme.find(
        {},
        {"_id": 0, "programmeID": 1, "programmeName": 1, "faculty": 1}
    ))
    
    return jsonify({"programmes": programmes})

# == Live Session
@app.route("/lecturer/session")
@login_required
def lec_session():
    if session.get("role") != "lecturer":
        return redirect(url_for("login"))
    
    lecturer_id = current_user.lecturer_id
    malaysia_tz = pytz.timezone('Asia/Kuala_Lumpur')

    # Load courses and schedules
    scheduled_classes = list(mongo.db.scheduledClass.find({"lecturerID": lecturer_id}))
    now = datetime.datetime.now(malaysia_tz)

    all_sessions = list(mongo.db.session.find({
        "lecturerID": lecturer_id,
        "$or": [{"isDeleted": {"$exists": False}}, {"isDeleted": False}]
    }).sort("startTime", -1))

    used_course_ids = list({str(s["courseID"]) for s in all_sessions})
    courses = list(mongo.db.course.find({"courseID": {"$in": used_course_ids}}))
    course_dict = {c["courseID"]: c["title"] for c in courses}

    today_str = now.strftime("%Y-%m-%d")

    # Auto-create today's session if scheduled
    for sc in scheduled_classes:
        if is_today_scheduled(sc["schedule"]):
            start_local = datetime.datetime.strptime(f"{today_str} {sc['startTime']}", "%Y-%m-%d %H:%M")
            end_local = datetime.datetime.strptime(f"{today_str} {sc['endTime']}", "%Y-%m-%d %H:%M")
            day_start = malaysia_tz.localize(datetime.datetime.combine(now.date(), datetime.time.min)).astimezone(pytz.utc)
            day_end = malaysia_tz.localize(datetime.datetime.combine(now.date(), datetime.time.max)).astimezone(pytz.utc)
            start_utc = malaysia_tz.localize(start_local).astimezone(pytz.utc)
            end_utc = malaysia_tz.localize(end_local).astimezone(pytz.utc)

            existing = mongo.db.session.find_one({
                "courseID": sc["courseID"],
                "lecturerID": lecturer_id,
                "startTime": {
                    "$gte": day_start,
                    "$lt": day_end
                }
            })

            if not existing:
                session_id =  "SS" + ''.join(random.choices(string.digits, k=4))
                mongo.db.session.insert_one({
                    "sessionID": session_id,
                    "startTime": start_utc,
                    "endTime": end_utc,
                    "isActive": False,
                    "courseID": sc["courseID"],
                    "lecturerID": lecturer_id,
                    "classCode": sc["classCode"],
                    "isDeleted": False
                })

    live_session = None
    upcoming_sessions = []
    sessions = []

    for s in all_sessions:
        s["courseID"] = str(s["courseID"])
        # Fix datetime
        if isinstance(s.get("startTime"), datetime.datetime):
            if s["startTime"].tzinfo is None:
                s["startTime"] = pytz.utc.localize(s["startTime"]).astimezone(malaysia_tz)
            else:
                s["startTime"] = s["startTime"].astimezone(malaysia_tz)

        if isinstance(s.get("endTime"), datetime.datetime):
            if s["endTime"].tzinfo is None:
                s["endTime"] = pytz.utc.localize(s["endTime"]).astimezone(malaysia_tz)
            else:
                s["endTime"] = s["endTime"].astimezone(malaysia_tz)

        class_code = s.get("classCode")
        if class_code:
            s["enrolledCount"] = mongo.db.enrollment.count_documents({
                "classCode": class_code,
                "status": "active"
            })
        else:
            s["enrolledCount"] = 0

        if s.get("isActive") and s["endTime"] < now:
            mongo.db.session.update_one(
                {"_id": s["_id"]},
                {"$set": {"isActive": False}}
            )

        if s["startTime"] <= now <= s["endTime"]:
            if s.get("isActive"):
                if live_session is None:
                    live_session = s
            else:
                upcoming_sessions.append(s)
        elif now < s["startTime"]:
            if not s.get("isActive"):
                upcoming_sessions.append(s)

        # Always add to full list
        sessions.append(s)

        print(f"Session: {s['sessionID']}, start: {s['startTime']}, now: {now}, active: {s.get('isActive')}")


    # === Fetch and group recordings from separate collection
    all_recordings = list(mongo.db.recording.find({"lecturerID": lecturer_id}))
    recordings_by_course = {}
    for rec in all_recordings:
        if isinstance(rec["startTime"], str):
            rec["startTime"] = datetime.datetime.fromisoformat(rec["startTime"])

        course_id = rec["courseID"]
        if course_id not in recordings_by_course:
            recordings_by_course[course_id] = []
        recordings_by_course[course_id].append(rec)

    return render_template(
        "lec_session.html",
        now=now,
        scheduled_classes=scheduled_classes,
        live_session=live_session,
        upcoming_sessions=upcoming_sessions,
        sessions=sessions,
        courses=courses,
        recordings_by_course=recordings_by_course,
        course_dict=course_dict
    )

def is_today_scheduled(schedule_str):
    malaysia_tz = pytz.timezone('Asia/Kuala_Lumpur')
    today = datetime.datetime.now(malaysia_tz).strftime("%a")
    return today in [day.strip() for day in schedule_str.split(",")]

@app.route("/lecturer/session/start/<session_id>", methods=["POST"])
@login_required
def start_session(session_id):
    lecturer_id = current_user.lecturer_id
    result = mongo.db.session.update_one(
        {"sessionID": session_id, "lecturerID": lecturer_id},
        {"$set": {"isActive": True}}
    )
    if result.modified_count > 0:
        return jsonify({"status": "success"})
    else:
        return jsonify({"status": "failed", "message": "Session not found or already active"}), 404

@app.route("/lecturer/session/create", methods=["POST"])
@login_required
def create_session():
    data = request.get_json()
    lecturer_id = current_user.lecturer_id
    malaysia_tz = pytz.timezone('Asia/Kuala_Lumpur')

    mode = data.get("mode") 
    session_id =  "SS" + ''.join(random.choices(string.digits, k=4))
    course_id = data.get("courseID")
    class_code = data.get("classCode")

    try:
        duration_minutes = int(data.get("duration", 60))
    except:
        return jsonify({"status": "failed", "message": "Invalid duration"}), 400

    # ========== QUICK MODE ==========
    if mode == "quick":
        # Prevent overlapping if ongoing live session
        active_session = mongo.db.session.find_one({"isActive": True})
        if active_session:
            return jsonify({"status": "failed", "message": "A live session is already ongoing. Please end it before starting a new one."}), 400

        now_local = datetime.datetime.now(malaysia_tz)
        start_local = now_local + datetime.timedelta(minutes=1)
        end_local = start_local + datetime.timedelta(minutes=duration_minutes)

    # ========== SCHEDULE MODE ==========
    elif mode == "schedule":
        try:
            start_local = datetime.datetime.strptime(data["startTime"], "%Y-%m-%dT%H:%M")
        except Exception:
            return jsonify({"status": "failed", "message": "Invalid startTime format"}), 400

        end_local = start_local + datetime.timedelta(minutes=duration_minutes)

    else:
        return jsonify({"status": "failed", "message": "Invalid session mode."}), 400

    # Time zone conversion
    if start_local.tzinfo is None:
        start_utc = malaysia_tz.localize(start_local).astimezone(pytz.utc)
    else:
        start_utc = start_local.astimezone(pytz.utc)

    if end_local.tzinfo is None:
        end_utc = malaysia_tz.localize(end_local).astimezone(pytz.utc)
    else:
        end_utc = end_local.astimezone(pytz.utc)

    # Prevent overlapping for same course, same time
    conflict = mongo.db.session.find_one({
        "courseID": course_id,
        "isDeleted": {"$ne": True},
        "$and": [
            {"startTime": {"$lt": end_utc}},
            {"endTime": {"$gt": start_utc}}
        ]
    })
    if conflict:
        return jsonify({"status": "failed", "message": "Another session for this course already exists in the selected time range."}), 400

    session = {
        "sessionID": session_id,
        "startTime": start_utc,
        "endTime": end_utc,
        "isActive": True if mode == "quick" else False,
        "courseID": course_id,
        "lecturerID": lecturer_id,
        "classCode": class_code,
    }

    mongo.db.session.insert_one(session)
    return jsonify({"status": "success", "session": session})

@app.route("/api/session/<session_id>")
@login_required
def get_session_by_id(session_id):
    session = mongo.db.session.find_one({"sessionID": session_id})
    if not session:
        return jsonify({"status": "failed", "message": "Session not found"}), 404

    # Convert datetime to ISO string
    session["startTime"] = session["startTime"].isoformat() if isinstance(session["startTime"], datetime.datetime) else session["startTime"]
    session["endTime"] = session["endTime"].isoformat() if isinstance(session["endTime"], datetime.datetime) else session["endTime"]

    return jsonify({"status": "success", "session": session})

@app.route("/lecturer/session/delete/<session_id>", methods=["DELETE"])
@login_required
def delete_session(session_id):
    result = mongo.db.session.update_one(
        {"sessionID": session_id},
        {"$set": {"isDeleted": True}}
    )
    if result.modified_count > 0:
        return jsonify({"status": "success"})
    else:
        return jsonify({"status": "failed", "message": "Session not found"}), 404

@app.after_request
def add_cross_origin_headers(response):
    if request.path == "/lecturer/session":
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return response

@app.route("/lecturer/upload-recording", methods=["POST"])
@login_required
def upload_recording():
    lecturer_id = current_user.lecturer_id

    # ---- read inputs
    recording_title = (request.form.get("title") or "").strip()
    recording_duration = (request.form.get("duration") or "").strip()
    class_code = (request.form.get("scheduled_class_id") or "").strip()
    video_file = request.files.get("video")

    # ---- validations BEFORE saving the file
    if not video_file or not video_file.filename:
        return jsonify(status="failed", message="No file selected"), 400

    if not class_code:
        return jsonify(status="failed", message="Class is required"), 400

    class_info = mongo.db.scheduledClass.find_one({"classCode": class_code})
    if not class_info:
        return jsonify(status="failed", message="Class not found"), 400

    if (not recording_duration) or recording_duration.lower().startswith("fetching"):
        return jsonify(status="failed", message="Duration not computed yet"), 400

    # ---- now it's safe to save the file
    base = secure_filename(video_file.filename)
    # make filename unique to avoid overwrite & caching issues
    ts = datetime.datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    name, ext = os.path.splitext(base)
    filename = f"{name}_{ts}{ext}"

    save_path = os.path.join("static", "uploads", "recordings", filename).replace("\\", "/")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    try:
        video_file.save(save_path)
    except Exception as e:
        return jsonify(status="failed", message=f"Failed to save file: {e}"), 500

    # root-relative URL (browser-valid)
    recording_link = url_for("static", filename=f"uploads/recordings/{filename}", _external=False)

    # ---- write DB
    try:
        start_time = datetime.datetime.utcnow()
        recording_id = "REC" + "".join(random.choices(string.digits, k=4))

        rec_doc = {
            "recordingID": recording_id,
            "courseID": class_info["courseID"],
            "lecturerID": lecturer_id,
            "title": recording_title or base,
            "recordingLink": recording_link,
            "duration": recording_duration,
            "lecturerName": current_user.username,
            "classCode": class_code,
            "startTime": start_time,
        }
        mongo.db.recording.insert_one(rec_doc)
    except Exception as e:
        # clean up the file if DB insert fails
        try:
            os.remove(save_path)
        except Exception:
            pass
        return jsonify(status="failed", message=f"Failed to save metadata: {e}"), 500

    return jsonify(status="success", message="Recording uploaded successfully!", recordingLink=recording_link)


@app.route("/lecturer/upload-recording", methods=["GET"])
@login_required
def get_upload_recording_page():
    lecturer_id = current_user.lecturer_id

    # Fetch scheduled classes for the lecturer
    scheduled_classes = mongo.db.scheduledClass.find({"lecturerID": lecturer_id})

    # Pass the data to the template
    return render_template(
        "lec_session.html", 
        scheduled_classes=scheduled_classes
    )

# == Lecturer Session Room
@app.route("/lecturer/session-room/<session_id>")
@login_required
def lecturer_session_room(session_id):
    # must be lecturer
    if session.get("role") != "lecturer":
        return redirect(url_for("login"))

    lecturer_id = getattr(current_user, "lecturer_id", None)
    if not lecturer_id:
        return "lecturer_id not found", 400

    # find session (not deleted)
    s = mongo.db.session.find_one({
        "sessionID": session_id,
        "$or": [{"isDeleted": {"$exists": False}}, {"isDeleted": False}]
    })
    if not s:
        return "Session not found", 404

    # if the session has no lecturer yet, attach this lecturer (consistent with your student lobby logic)
    if not s.get("lecturerID"):
        mongo.db.session.update_one({"sessionID": session_id}, {"$set": {"lecturerID": lecturer_id}})
        s["lecturerID"] = lecturer_id

    # ownership guard
    if str(s.get("lecturerID")) != str(lecturer_id):
        return "Unauthorized", 403

    # resolve class code (prefer session.classCode; else scheduled class)
    course_id = (s.get("courseID") or "").strip().upper()
    class_code = s.get("classCode")
    if not class_code:
        sc = mongo.db.scheduledClass.find_one({"courseID": course_id, "lecturerID": lecturer_id}) or {}
        class_code = sc.get("classCode", "N/A")

    session_info = {
        "sessionID": s["sessionID"],
        "classCode": class_code
    }

    return render_template(
        "lec_session_room.html",
        session=session_info,          
        class_code=class_code,
        current_time=datetime.datetime.now().strftime("%H:%M")   
    )

# == Quiz Section ==
@app.route('/api/list_quizzes')
def list_quizzes():
    quizzes = mongo.db.quiz.find(
        {"status": "scheduled"},  
        {"title": 1}              
    )
    return jsonify([{ "_id": str(q["_id"]), "title": q["title"] } for q in quizzes])

@app.route('/api/get_quiz/<quiz_id>')
def get_quiz(quiz_id):
    quiz = mongo.db.quiz.find_one({"_id": ObjectId(quiz_id)})
    if not quiz:
        return jsonify({"error": "Quiz not found"}), 404

    duration_min = int(quiz.get("duration", 60) or 60)
    quiz_data = {
        "quizID": quiz["quizID"],
        "title": quiz["title"],
        "course": quiz["courseTitle"],
        "questions": quiz["questions"],
        "duration": duration_min,  
        "durationSec": duration_min * 60
    }
    return jsonify(quiz_data)

def _find_quiz_by_any_id_for_owner(quiz_id: str, lecturer_id: str):
    lec = str(lecturer_id)
    # try by quizID
    q = mongo.db.quiz.find_one({"quizID": quiz_id, "lecturer_id": lec})
    if q:
        return q
    # try by _id
    try:
        oid = ObjectId(quiz_id)
        q = mongo.db.quiz.find_one({"_id": oid, "lecturer_id": lec})
        if q:
            return q
    except Exception:
        pass
    return None

@app.route('/api/quiz/<quiz_id>', methods=['GET'])
@login_required
def api_get_quiz(quiz_id):
    q = _find_quiz_by_any_id_for_owner(quiz_id, current_user.lecturer_id)
    if not q:
        return jsonify({"success": False, "message": "Quiz not found"}), 404

    q["_id"] = str(q["_id"])   # normalize for client
    return jsonify({"success": True, "data": q}), 200

@app.route('/api/quiz/<quiz_id>', methods=['PUT'])
@login_required
def api_update_quiz(quiz_id):
    q = _find_quiz_by_any_id_for_owner(quiz_id, current_user.lecturer_id)
    if not q:
        return jsonify({"success": False, "message": "Quiz not found"}), 404

    # (optional) block edits for completed quizzes
    if q.get("status") == "completed":
        return jsonify({"success": False, "message": "Completed quizzes cannot be edited"}), 400

    payload = request.get_json(force=True) or {}
    title = (payload.get("title") or "").strip()
    courseID = (payload.get("courseID") or "").strip()
    try:
        duration = int(payload.get("duration") or 0)
    except Exception:
        duration = 0
    questions = payload.get("questions") or []

    if not title or not courseID or duration <= 0 or not questions:
        return jsonify({"success": False, "message": "Invalid payload"}), 400

    # normalize questions
    norm_questions = []
    for i, item in enumerate(questions, start=1):
        norm_questions.append({
            "questionID": item.get("questionID") or f"Q{i}",
            "questionText": (item.get("questionText") or "").strip(),
            "options": (item.get("options") or [])[:4],
            "correctOption": (item.get("correctOption") or "").strip().upper()
        })

    # keep courseTitle in sync
    courseTitle = get_course_title(courseID)

    res = mongo.db.quiz.update_one(
        {"_id": q["_id"]},
        {"$set": {
            "title": title,
            "courseID": courseID,
            "courseTitle": courseTitle,
            "duration": duration,
            "questions": norm_questions,
            "updatedAt": datetime.datetime.utcnow()
        }}
    )
    if res.matched_count == 0:
        return jsonify({"success": False, "message": "Quiz not found"}), 404

    return jsonify({"success": True, "message": "Quiz updated"}), 200

@app.route('/api/quiz/<quiz_id>', methods=['DELETE'])
@login_required
def api_delete_quiz(quiz_id):
    if session.get("role") != "lecturer":
        return jsonify({"success": False, "message": "Unauthorized"}), 403

    q = _find_quiz_by_any_id_for_owner(quiz_id, current_user.lecturer_id)
    if not q:
        return jsonify({"success": False, "message": "Quiz not found"}), 404

    status = (q.get("status") or "").lower()
    if status != "scheduled":
        return jsonify({"success": False, "message": "Only scheduled quizzes can be deleted"}), 400
    
    mongo.db.quiz.delete_one({"_id": q["_id"]})
    return jsonify({"success": True})

@app.route('/api/quiz/<quiz_id>/results', methods=['GET'])
@login_required
def api_quiz_results(quiz_id):
    q = _find_quiz_by_any_id_for_owner(quiz_id, current_user.lecturer_id)
    if not q:
        return jsonify({"success": False, "message": "Quiz not found"}), 404

    quiz_id_key = q.get("quizID") or quiz_id
    total_questions = max(len(q.get("questions", [])), 1)  # avoid /0

    # load all responses from quiz_responses
    cursor = mongo.db.quiz_responses.find({"quizID": quiz_id_key})
    responses = list(cursor)

    # order + labels from quiz
    qmeta = {
        qq["questionID"]: {"number": i + 1, "text": qq.get("questionText", "")}
        for i, qq in enumerate(q.get("questions", []))
    }
    perq = {qid: {"correct": 0, "incorrect": 0} for qid in qmeta.keys()}

    student_ids = set()
    total_scores = []

    for r in responses:
        sid = r.get("studentID")
        if sid:
            student_ids.add(sid)

        # totalScore is number of correct answers in your schema
        try:
            total_scores.append(int(r.get("totalScore") or 0))
        except Exception:
            total_scores.append(0)

        for ans in (r.get("responses") or []):
            qid = ans.get("questionID")
            if not qid:
                continue
            if qid not in perq:
                perq[qid] = {"correct": 0, "incorrect": 0}
            if bool(ans.get("isCorrect")):
                perq[qid]["correct"] += 1
            else:
                perq[qid]["incorrect"] += 1

    # average score as percentage
    if total_scores:
        avg_correct = sum(total_scores) / len(total_scores)
        avg_pct = round((avg_correct / total_questions) * 100, 1)
    else:
        avg_pct = 0.0

    # build ordered per-question list
    per_question_list = []
    for qid, meta in qmeta.items():
        c = perq.get(qid, {}).get("correct", 0)
        ic = perq.get(qid, {}).get("incorrect", 0)
        t = c + ic
        acc = round((c / t) * 100, 1) if t else 0.0
        per_question_list.append({
            "questionID": qid,
            "number": meta["number"],
            "text": meta["text"],
            "correct": c,
            "incorrect": ic,
            "accuracy": acc
        })

    data = {
        "title": q.get("title", ""),
        "course": q.get("courseTitle") or q.get("courseID", ""),
        "totalResponses": len(student_ids) or len(responses),
        "avgScore": avg_pct,
        "questions": per_question_list
    }
    return jsonify({"success": True, "data": data}), 200

# == Quiz management
@app.route('/lecturer/quiz-management', methods=['GET', 'POST'])
@login_required
def quiz_management():
    if request.method == 'POST':
        try:
            data = request.get_json()  

            new_quiz = {
                "quizID": "Q" + ''.join(random.choices(string.digits, k=4)),
                "title": data['title'],
                "courseID": data['courseID'],
                "courseTitle": get_course_title(data['courseID']),
                "lecturer_id": current_user.lecturer_id,
                "duration": int(data['duration']),
                "status": "scheduled",
                "questions": data['questions'],
                "responses": 0,
                "createdAt": datetime.datetime.utcnow()
            }

            mongo.db.quiz.insert_one(new_quiz)
            if request.is_json:
                return jsonify({"success": True})
            return redirect('/lecturer/quiz-management')

        except Exception as e:
            print("Quiz creation failed:", e)
            if request.is_json:
                return jsonify({"success": False, "message": str(e)})
            return "An error occurred", 500

    # ===== GET request =====
    quizzes = list(mongo.db.quiz.find({"lecturer_id": current_user.lecturer_id}))

    # Get courses from scheduledClass taught by current lecturer
    scheduled_classes = mongo.db.scheduledClass.find({"lecturerID": current_user.lecturer_id})
    course_ids = {sc['courseID'] for sc in scheduled_classes}

    # Fetch course details based on those courseIDs
    courses = list(mongo.db.course.find({"courseID": {"$in": list(course_ids)}}))

    return render_template('lec_quizz.html', quizzes=quizzes, courses=courses)

def get_course_title(course_id):
    course = mongo.db.course.find_one({"courseID": course_id})
    return course['title'] if course else "Unknown Course"



# == Quesition bank
@app.route("/lecturer/practice", methods=["GET", "POST", "PUT", "DELETE"])
@login_required
def lec_prac_management():
    if session.get("role") != "lecturer":
        return redirect(url_for("login"))

    if request.method in ["POST", "PUT", "DELETE"]:
        try:
            if request.is_json:
                data = request.get_json()
                action = data.get('action')
            elif request.form:
                data = request.form
                action = data.get('action')
            else:
                data = None
                action = request.args.get('action')

            if action == "load_practices":
                return handle_load_practices()
            elif action == "add_practice":
                return handle_add_practice()
            elif action == "edit_practice":
                return handle_edit_practice()
            elif action == "delete_practice":
                return handle_delete_practice()
            elif action == "load_programmes":
                return handle_load_programmes()
            elif action == "view_practice_detail":
                return handle_view_practice_detail()
            else:
                return jsonify({"error": "Invalid action"}), 400

        except Exception as e:
            return jsonify({"error": str(e)}), 500

    faculties = mongo.db.practice.distinct("faculty")

    all_count = mongo.db.practice.count_documents({})
    pastyear_count = mongo.db.practice.count_documents({"category": "pastyear"})
    exercise_count = mongo.db.practice.count_documents({"category": "exercise"})

    return render_template("lec_prac.html", faculties=faculties, all_count=all_count, pastyear_count=pastyear_count, exercise_count=exercise_count)

def handle_load_practices():
    data = request.get_json()

    category = (data.get("category") or "").lower()
    faculty = data.get('faculty')  
    search = data.get('search', '')
    page = int(data.get('page', 1))
    limit = 10

    # Build query
    query = {}

    if category and category != "All":
        query["category"] = category

    if faculty and faculty != "All":
        query["faculty"] = faculty

    if search:
        search_regex = re.compile(search, re.IGNORECASE)
        query["$or"] = [
            {"title": search_regex},
            {"faculty": search_regex}
        ]

    total = mongo.db.practice.count_documents(query)

    materials = list(
        mongo.db.practice.find(query)
        .skip((page - 1) * limit)
        .limit(limit)
    )

    for material in materials:
        material["id"] = str(material["_id"])
        del material["_id"]
        material.setdefault("downloads", 0)
        material.setdefault("views", 0)
        material.setdefault("file_size", "N/A")

    return jsonify({
        "materials": materials,
        "total": total,
        "page": page,
        "total_pages": (total + limit - 1) // limit
    })

def allowed_file(filename):
    ALLOWED_DOCUMENT_EXTENSIONS = {'pdf', 'doc', 'docx', 'ppt', 'pptx'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_DOCUMENT_EXTENSIONS

def handle_add_practice():
    title = request.form.get("title")
    category = request.form.get("materialType")
    faculty = request.form.get("faculty")
    file = request.files.get("practiceFile")
    UPLOAD_PRACTICE = 'static/uploads/practices'

    if not title or not category or not faculty or not file:
        return jsonify({"error": "Missing required fields"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    # Ensure folder exists
    os.makedirs(UPLOAD_PRACTICE, exist_ok=True)

    # Create unique filename
    filename = secure_filename(file.filename)
    file_path = os.path.join("static/uploads/practices", filename)
    file.save(file_path)

    # Get file size
    file_size = f"{round(os.path.getsize(file_path) / 1024 / 1024, 2)} MB"

    # Generate new practice ID
    last = mongo.db.practice.find_one(sort=[("practice_id", -1)])
    if last and last.get("practice_id", "").startswith("PR"):
        next_num = int(last["practice_id"][2:]) + 1
    else:
        next_num = 1
    practice_id = f"PR{str(next_num).zfill(3)}"

    new_material = {
        "practice_id": practice_id,
        "title": title,
        "category": category,
        "faculty": faculty,
        "file_path": f"/{file_path.replace(os.sep, '/')}",
        "file_size": file_size,
        "downloads": 0,
        "views": 0,
        "uploaded_by": str(current_user.lecturer_id),
        "uploaded_date": datetime.datetime.utcnow()
    }

    mongo.db.practice.insert_one(new_material)
    return jsonify({"message": "Practice added successfully"})

def handle_edit_practice():
    data = request.get_json()
    practice_id = data.get("practice_id")
    if not practice_id:
        return jsonify({"error": "Missing practice_id"}), 400

    update_fields = {k: v for k, v in data.items() if k not in ["_id", "practice_id", "action"]}
    result = mongo.db.practice.update_one(
        {"practice_id": practice_id},
        {"$set": update_fields}
    )

    if result.matched_count == 0:
        return jsonify({"error": "Practice not found"}), 404

    return jsonify({"message": "Practice updated successfully"})


def handle_delete_practice():
    practice_id = request.args.get("practice_id")

    print("== DELETE DEBUG ==")
    print("practice_id received:", practice_id)
    if not practice_id:
        return jsonify({"error": "Missing practice_id"}), 400

    result = mongo.db.practice.delete_one({"practice_id": practice_id})

    if result.deleted_count == 0:
        return jsonify({"error": "Practice not found"}), 404

    material = mongo.db.practice.find_one({"practice_id": practice_id})

    if material and "file_path" in material:
        try:
            file_path = material["file_path"].lstrip('/')  # Remove leading slash
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception as e:
            print(f"Failed to delete file: {e}")

    return jsonify({"message": "Practice deleted successfully"})

def handle_view_practice_detail():
    data = request.get_json()
    practice_id = data.get("practice_id")

    if not practice_id:
        return jsonify({"error": "Missing practice_id"}), 400

    # Fetch the practice material
    practice = mongo.db.practice.find_one({"practice_id": practice_id})
    if not practice:
        return jsonify({"error": "Practice not found"}), 404

    # Lookup lecturer name from users collection
    lecturer = mongo.db.users.find_one({"lecturer_id": practice.get("uploaded_by")})
    lecturer_name = lecturer.get("username") if lecturer else "Unknown Lecturer"

    # Format uploaded_date
    uploaded_date = practice.get("uploaded_date")
    if uploaded_date and isinstance(uploaded_date, datetime.datetime):
        uploaded_date = uploaded_date.strftime("%d %B %Y, %I:%M %p")
    else:
        uploaded_date = "N/A"

    # Build response
    return jsonify({
        "material_code": practice.get("practice_id"),
        "title": practice.get("title"),
        "category": practice.get("category", "").upper(),
        "details": lecturer_name,
        "uploaded_date": uploaded_date,
        "downloads": practice.get("downloads", 0),
        "views": practice.get("views", 0),
        "file_size": practice.get("file_size", "N/A"),
        "file_path": practice.get("file_path", "")
    })

# == Report
@app.route("/lecturer/report")
@login_required
def lec_report():
    if session.get("role") != "lecturer":
        return redirect(url_for("login"))
    return render_template("lec_report.html")

## attendance part ##
def _minutes_between(t0, t1):
    return max(0, int((t1 - t0).total_seconds() // 60))

def _estimate_idle_minutes(student_id, session_code, start_time, end_time):
    def _as_utc(dt: datetime.datetime) -> datetime.datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc)

    start_utc = _as_utc(start_time)
    end_utc   = _as_utc(end_time)

    non_focus = ["idle", "inactive", "not_focused"]
    non_focus_count = mongo.db.focus.count_documents({
        "student_id": student_id,
        "session_code": session_code,
        "timestamp": {"$gte": start_utc , "$lte": end_utc}, 
        "focus": {"$in": non_focus}
    })

    estimated_idle = int(non_focus_count)  # 1 row = 1 minute
    total_minutes  = _minutes_between( start_utc, end_utc)  # still computed in UTC
    return min(estimated_idle, total_minutes)

def _ensure_open_attendance(student_id, session_code):
    doc = mongo.db.attendance.find_one(
        {"studentID": student_id, "sessionID": session_code, "closed": {"$ne": True}}
    )
    if doc:
        return doc

    now = datetime.datetime.utcnow()

    student_name = getattr(current_user, "username", None) or "-"
    sc_doc = mongo.db.scheduledClass.find_one(
        {"classCode": session_code},
        {"courseID": 1, "_id": 0}
    ) or {}
    session_course = sc_doc.get("courseID")

    mongo.db.attendance.insert_one({
        "studentID": student_id,
        "studentName": student_name,
        "sessionID": session_code,
        "sessionCourse": session_course, 
        "joinTime": now,
        "leaveTime": None,
        "stays": [],
        "idleTime": 0,
        "totalDuration": 0,
        "status": "In Progress",
        "closed": False,
        "attempts": 0
    })
    return mongo.db.attendance.find_one(
        {"studentID": student_id, "sessionID": session_code, "closed": {"$ne": True}}
    )

def _start_segment_on_join(student_id, session_code, join_time):
    doc = _ensure_open_attendance(student_id, session_code)

    # If last segment is still open, don't duplicate (handles duplicate join events)
    stays = doc.get("stays") or []
    last = stays[-1] if stays else None

    if last and last.get("out") is None:
        return

    # If this is NOT the very first join (i.e., already had at least one segment)
    update_fields = {
        "$push": {"stays": {"in": join_time, "out": None}},
        "$set": {"status": "In Progress"}
    }

    if stays:  # rejoin
        update_fields["$inc"] = {"attempts": 1}

    mongo.db.attendance.update_one(
        {"_id": doc["_id"]},
        update_fields
    )

def _close_last_segment_on_leave(student_id, session_code, leave_time):
    """
    Close the last open stay, update totals and leaveTime.
    """
    doc = mongo.db.attendance.find_one(
        {"studentID": student_id, "sessionID": session_code, "closed": {"$ne": True}}
    )
    if not doc:
        return

    stays = doc.get("stays") or []
    if not stays:
        return

    # Find last open segment
    idx = len(stays) - 1
    last = stays[idx]
    if last.get("out") is not None:
        return  # nothing open

    seg_in = last.get("in")
    # tolerate stored strings
    if isinstance(seg_in, str):
        seg_in = datetime.fromisoformat(seg_in)

    # compute segment totals
    seg_total = _minutes_between(seg_in, leave_time)
    seg_idle = _estimate_idle_minutes(student_id, session_code, seg_in, leave_time)

    # update the segment's out and accumulate totals
    mongo.db.attendance.update_one(
        {"_id": doc["_id"]},
        {
            "$set": {
                f"stays.{idx}.out": leave_time,
                "leaveTime": leave_time
            },
            "$inc": {
                "totalDuration": seg_total,
                "idleTime": seg_idle
            }
        }
    )

def _finalize_status(student_id, session_code, closed=True):
    doc = mongo.db.attendance.find_one(
        {"studentID": student_id, "sessionID": session_code, "closed": {"$ne": True}}
    )
    if not doc:
        return

    total_min = int(doc.get("totalDuration", 0))
    join_time = doc.get("joinTime")
    leave_time = doc.get("leaveTime") or datetime.datetime.utcnow()

    if isinstance(join_time, str):
        join_time = datetime.datetime.fromisoformat(join_time)

    # Rule: must attend >=50% of session AND not miss >60 minutes
    session_min = _minutes_between(join_time, leave_time)
    attended_min    = min(int(doc.get("totalDuration", 0)), session_min)
    idle_min        = min(int(doc.get("idleTime", 0)), attended_min)

    # Focused minutes = attended - idle
    focused_min = max(0, attended_min - idle_min)

    FOCUS_THRESHOLD = 0.75  # 75% of the session must be focused
    required = int(session_min * FOCUS_THRESHOLD)

    status_val = "Present" if focused_min >= required else "Absent"

    update = {
        "status": status_val,
        "leaveTime": leave_time,
        "focusedMinutes": focused_min   
    }
    if closed:
        update["closed"] = True

    mongo.db.attendance.update_one({"_id": doc["_id"]}, {"$set": update})


def _range_from_time_filter(time_range: str):
    now = datetime.datetime.now(datetime.timezone.utc)
    if time_range == "week":
        start = now - datetime.timedelta(days=7)
    elif time_range == "semester":
        start = now - datetime.timedelta(days=150)
    else:
        start = now - datetime.timedelta(days=31)
    return start, now

@app.route("/api/reports/class-codes")
@login_required
def api_get_class_codes():
    lecturer_id = getattr(current_user, "lecturer_id", None) or session.get("lecturerID")
    if not lecturer_id:
        return jsonify({"success": True, "options": []})

    cur = mongo.db.scheduledClass.find(
        {"lecturerID": str(lecturer_id)},
        {"classCode": 1, "courseID": 1}
    )

    seen = set()
    options = []
    for sc in cur:
        class_code = sc.get("classCode")
        if not class_code or class_code in seen:
            continue
        seen.add(class_code)

        # fetch course title for label
        title = "-"
        if sc.get("courseID"):
            c = mongo.db.course.find_one({"courseID": sc["courseID"]}) or {}
            title = c.get("title", "-")

        options.append({"value": class_code, "label": f"{title}"})

    return jsonify({"success": True, "options": options})

@app.route("/api/reports/attendance/<class_code>")
@login_required
def api_reports_attendance(class_code):
    time_range = request.args.get("timeRange", "month")
    status_filter = (request.args.get("status") or "").lower().strip()
    start_dt, now = _range_from_time_filter(time_range)

    # attendance.sessionID holds classCode
    query = {"joinTime": {"$gte": start_dt}}
    if class_code and class_code != "all":
        query["sessionID"] = class_code

    docs = list(mongo.db.attendance.find(query).sort("joinTime", -1))
    rows = []

    for d in docs:
        student_id = d.get("studentID", "-")
        class_code = d.get("sessionID", "-")  # classCode

        # users → username via users.student_id (note: underscore)
        user_doc = mongo.db.users.find_one({"student_id": student_id})
        student_name = user_doc.get("username", "-")

        # sessions → sessionID, courseID via sessions.classCode
        sess = (mongo.db.session.find_one({"classCode": class_code}))
        session_id = sess.get("sessionID")
        course_id = sess.get("courseID")

        # courses → title via courses.courseID
        course_title = "-"
        if course_id:
            c = mongo.db.course.find_one({"courseID": course_id})
            if c:
                course_title = c.get("title", "-")

        total_min = int(d.get("totalDuration", 0) or 0)
        idle_min = int(d.get("idleTime", 0) or 0)
        status_val = (d.get("status") or "-")

        # ---- status filter (server-side) ----
        if status_filter:
            if status_filter in ("present", "absent"):
                if status_val.lower() != status_filter:
                    continue
        
        jt = d.get("joinTime")
        lt = d.get("leaveTime")
        jt = jt.isoformat() if hasattr(jt, "isoformat") else (str(jt) if jt else None)
        lt = lt.isoformat() if hasattr(lt, "isoformat") else (str(lt) if lt else None)

        rows.append({
            "studentID": student_id,
            "studentName": student_name,
            "classCode":class_code,
            "sessionID": session_id,
            "sessionCourse": course_title,
            "totalDurationMin": total_min,
            "idleMin": idle_min,
            "status": status_val,
            "joinTime": jt,
            "leaveTime": lt,
        })

    return jsonify({"success": True, "rows": rows})

@app.route("/api/reports/attendance/detail")
@login_required
def attendance_detail():
    student = request.args.get("student")
    session_param = request.args.get("session")
    if not student or not session_param:
        return jsonify({"error": "Missing parameters"}), 400

    student = str(student)
    session_param = str(session_param)

    # 1) Assume the param is classCode (this is what attendance.sessionID stores)
    rec = mongo.db.attendance.find_one({"studentID": student, "sessionID": session_param})

    # 2) Fallback: if the param was a real sessionID, map to classCode then look up attendance
    if not rec:
        sess = mongo.db.session.find_one({"sessionID": session_param}) or {}
        cc = sess.get("classCode")
        if cc:
            rec = mongo.db.attendance.find_one({"studentID": student, "sessionID": cc})

    if not rec:
        return jsonify({"error": "Record not found"}), 404

    # Normalize stays and times to strings
    def _s(v): 
        return v.get("$date") if isinstance(v, dict) and "$date" in v else str(v) if v else None

    stays = []
    for s in rec.get("stays", []):
        stays.append({"in": _s(s.get("in")), "out": _s(s.get("out"))})

    return jsonify({
        "studentID": rec.get("studentID"),
        "sessionID": rec.get("sessionID"), 
        "joinTime": _s(rec.get("joinTime")),
        "leaveTime": _s(rec.get("leaveTime")),
        "stays": stays,
        "idleTime": rec.get("idleTime", 0),
        "totalDuration": rec.get("totalDuration", 0),
        "status": rec.get("status", "Unknown"),
        "closed": rec.get("closed", False),
    })

## engagement part ##
@app.route("/api/engagement/activities", methods=["GET"])
@login_required
def api_engagement_activities():
    # ---- inputs ----
    raw_filter = (request.args.get("class_code") or
                  request.args.get("course_id") or "all").strip()
    time_range = (request.args.get("timeRange") or "month").strip()

    # ---- time window (UTC) ----
    now = datetime.datetime.now(datetime.timezone.utc)
    if time_range == "week":
        start_utc = now - datetime.timedelta(days=7)
    elif time_range == "semester":
        start_utc = now - datetime.timedelta(days=150)
    else:  # month default
        start_utc = now - datetime.timedelta(days=31)
    end_utc = now

    # ---- resolve filtering: courseID -> classCodes (sessions), quizIDs (quizzes) ----
    course_id = None
    class_codes_for_course = None
    quiz_ids_for_course = None

    if raw_filter != "all":
        if raw_filter.upper().startswith("CID"):
            course_id = raw_filter
        else:
            sess_doc = mongo.db.session.find_one({"classCode": raw_filter}, {"courseID": 1})
            course_id = (sess_doc or {}).get("courseID")

        class_codes_for_course = set()
        if course_id:
            for s in mongo.db.session.find({"courseID": course_id}, {"classCode": 1}):
                if s.get("classCode"):
                    class_codes_for_course.add(s["classCode"])

        quiz_ids_for_course = set()
        for q in mongo.db.quiz.find({"courseID": course_id}, {"quizID": 1}):
            if q.get("quizID"):
                quiz_ids_for_course.add(q["quizID"])

    # ---- aggregate chat/hand/emoji from engagement_events ----
    participants = {}
    totals = {"chat": 0, "hand": 0, "emoji": 0, "quiz": 0}

    match_events = {"createdAt": {"$gte": start_utc, "$lte": end_utc}}
    if class_codes_for_course:
        match_events["classCode"] = {"$in": list(class_codes_for_course)}

    try:
        for row in mongo.db.engagement_events.aggregate([
            {"$match": match_events},
            {"$group": {
                "_id": {"sid": "$studentID", "typ": "$eventType"},
                "count": {"$sum": 1},
                "last": {"$max": "$createdAt"}
            }}
        ]):
            sid = row["_id"]["sid"]
            typ = row["_id"]["typ"]
            cnt = int(row.get("count", 0) or 0)
            last = row.get("last")

            rec = participants.setdefault(sid, {
                "chatMessages": 0, "quizAttempts": 0, "quizCorrect": 0,
                "handsRaised": 0, "emojisSent": 0, "lastActive": None,
                "quizAnswerCount": 0
            })

            if typ == "chat":  rec["chatMessages"] += cnt; totals["chat"]  += cnt
            elif typ == "hand":  rec["handsRaised"]  += cnt; totals["hand"]  += cnt
            elif typ == "emoji": rec["emojisSent"]   += cnt; totals["emoji"] += cnt

            if last and (rec["lastActive"] is None or last > rec["lastActive"]):
                rec["lastActive"] = last
    except Exception as e:
        app.logger.debug(f"[engagement] events aggregate skipped: {e}")

    # ---- aggregate quiz from quiz_responses via quizID filter ----
    match_quiz = {"submittedAt": {"$gte": start_utc, "$lte": end_utc}}
    if quiz_ids_for_course is not None:
        if not quiz_ids_for_course:
            quiz_ids_for_course = set(["__no_quiz__"])
        match_quiz["quizID"] = {"$in": list(quiz_ids_for_course)}

    try:
        for row in mongo.db.quiz_responses.aggregate([
            {"$match": match_quiz},
            {"$project": {
                "studentID": 1,
                "submittedAt": 1,
                "answersTotal": { "$size": { "$ifNull": ["$responses", []] } },
                "answersCorrect": {
                    "$size": {
                        "$filter": {
                            "input": { "$ifNull": ["$responses", []] },
                            "as": "r",
                            "cond": { "$eq": ["$$r.isCorrect", True] }
                        }
                    }
                }
            }},
            {"$group": {
                "_id": "$studentID",
                "attempts":       { "$sum": 1 },
                "answersCorrect": { "$sum": "$answersCorrect" },
                "answersTotal":   { "$sum": "$answersTotal" },
                "last":           { "$max": "$submittedAt" }
            }}
        ]):
            sid = row["_id"]
            attempts = int(row.get("attempts", 0) or 0)
            ans_ok = int(row.get("answersCorrect", 0) or 0)
            ans_total = int(row.get("answersTotal", 0) or 0)
            last = row.get("last")

            rec = participants.setdefault(sid, {
                "chatMessages": 0, "quizAttempts": 0, "quizCorrect": 0,
                "handsRaised": 0, "emojisSent": 0, "lastActive": None,
                "quizAnswerCount": 0
            })

            rec["quizAttempts"]     += attempts
            rec["quizCorrect"]      += ans_ok
            rec["quizAnswerCount"]  += ans_total
            totals["quiz"]          += attempts

            if last and (rec["lastActive"] is None or last > rec["lastActive"]):
                rec["lastActive"] = last
    except Exception as e:
        app.logger.debug(f"[engagement] quiz aggregate skipped: {e}")

    # ---- optional name lookup ----
    name_map = {}
    sid_list = list(participants.keys())
    if sid_list and "users" in mongo.db.list_collection_names():
        try:
            for u in mongo.db.users.find({"student_id": {"$in": sid_list}}, {"student_id": 1, "username": 1}):
                name_map[u["student_id"]] = u.get("username") or u["student_id"]
        except Exception:
            pass

    # ---- build rows ----
    rows = []
    for sid, rec in participants.items():
        attempts = rec["quizAttempts"]
        ok = rec.get("quizCorrect", 0)
        answered = rec.get("quizAnswerCount", 0)
        correct_rate = (ok / answered) if answered else 0.0
        score_raw = (rec["chatMessages"] * 1.0) + (rec["handsRaised"] * 2.0) + (rec["emojisSent"] * 0.5) + (attempts * (2.0 + correct_rate))
        participation_score = max(0.0, min(100.0, score_raw))

        rows.append({
            "studentID": sid,
            "studentName": name_map.get(sid, sid),
            "chatMessages": rec["chatMessages"],
            "quizAttempts": attempts,
            "quizCorrectRate": round(correct_rate, 4),
            "handsRaised": rec["handsRaised"],
            "emojisSent": rec["emojisSent"],
            "participationScore": round(participation_score, 1),
            "lastActive": rec["lastActive"].isoformat() if isinstance(rec["lastActive"], datetime.datetime) else None,
            "quizCorrectCount": ok,
            "quizAnswerCount": answered
        })

    return jsonify({
        "chart": {"values": totals},
        "participants": rows
    })

## focus part ##
@app.route("/api/reports/focus/patterns", methods=["GET"])
def get_focus_patterns():
    print("=== FOCUS PATTERNS DEBUG START ===")
    try:
        time_range = request.args.get("timeRange", "month")
        course_code = request.args.get("course_code")
        
        print(f"Parameters received:")
        print(f"  - timeRange: {time_range}")
        print(f"  - course_code (classCode): {course_code}")

        # Get time range
        now = datetime.datetime.utcnow()
        if time_range == "week":
            start_utc = now - datetime.timedelta(days=7)
        elif time_range == "semester":
            start_utc = now - datetime.timedelta(days=150)
        else:
            start_utc = now - datetime.timedelta(days=31)
        end_utc = now

        print(f"Time filter: {start_utc} to {end_utc}")

        # Base query for focus collection
        base_query = {"timestamp": {"$gte": start_utc, "$lt": end_utc}}
        
        # DEBUG: Let's test step by step
        if course_code and course_code.strip():
            print(f"Applying course filter for classCode: {course_code}")
            
            # Step 1: Check basic focus records with time filter
            basic_focus_count = mongo.db.focus.count_documents(base_query)
            print(f"Step 1 - Focus records with time filter: {basic_focus_count}")
            
            # Step 2: Check focus records with session_code filter (no time filter)
            session_focus_count = mongo.db.focus.count_documents({"session_code": course_code})
            print(f"Step 2 - Focus records with session_code '{course_code}': {session_focus_count}")
            
            # Step 3: Check focus records with BOTH filters
            combined_focus_count = mongo.db.focus.count_documents({
                **base_query,
                "session_code": course_code
            })
            print(f"Step 3 - Focus records with both time + session filter: {combined_focus_count}")
            
            # Step 4: Check if session exists
            session_exists = mongo.db.sessions.find_one({"classCode": course_code})
            print(f"Step 4 - Session with classCode '{course_code}' exists: {session_exists is not None}")
            if session_exists:
                print(f"Session details: {session_exists}")
            
            # SIMPLE APPROACH: Filter directly by session_code (like the table probably does)
            pipeline = [
                {"$match": {
                    **base_query,
                    "session_code": course_code  # Direct filter, no join needed!
                }},
                {"$project": {
                    "hour": {"$hour": "$timestamp"}, 
                    "focus": 1,
                    "session_code": 1  # Keep for debugging
                }},
                {"$group": {
                    "_id": {"hour": "$hour"},
                    "focusCount": {"$sum": {"$cond": [{"$eq": ["$focus", "focused"]}, 1, 0]}},
                    "notFocusedCount": {"$sum": {"$cond": [{"$eq": ["$focus", "not_focused"]}, 1, 0]}},
                    "totalCount": {"$sum": 1}
                }},
                {"$sort": {"_id.hour": 1}}
            ]
            
        else:
            # No course filter - use simple aggregation
            pipeline = [
                {"$match": base_query},
                {"$project": {
                    "hour": {"$hour": "$timestamp"}, 
                    "focus": 1
                }},
                {"$group": {
                    "_id": {"hour": "$hour"},
                    "focusCount": {"$sum": {"$cond": [{"$eq": ["$focus", "focused"]}, 1, 0]}},
                    "notFocusedCount": {"$sum": {"$cond": [{"$eq": ["$focus", "not_focused"]}, 1, 0]}},
                    "totalCount": {"$sum": 1}
                }},
                {"$sort": {"_id.hour": 1}}
            ]

        print(f"Aggregation pipeline: {pipeline}")
        
        # Execute aggregation
        focus_data = mongo.db.focus.aggregate(pipeline)
        patterns_list = list(focus_data)
        
        print(f"Aggregation result ({len(patterns_list)} hours): {patterns_list}")

        # Format data for frontend
        formatted_patterns = []
        for hour in range(24):
            pattern = next((p for p in patterns_list if p["_id"]["hour"] == hour), None)
            
            if pattern and pattern["totalCount"] > 0:
                focused_percentage = (pattern["focusCount"] / pattern["totalCount"]) * 100
                not_focused_percentage = (pattern["notFocusedCount"] / pattern["totalCount"]) * 100
                
                formatted_patterns.append({
                    "hour": hour,
                    "focused": round(focused_percentage, 2),
                    "not_focused": round(not_focused_percentage, 2),
                    "focusCount": pattern["focusCount"],
                    "notFocusedCount": pattern["notFocusedCount"],
                    "totalCount": pattern["totalCount"]
                })
            else:
                formatted_patterns.append({
                    "hour": hour,
                    "focused": 0,
                    "not_focused": 0,
                    "focusCount": 0,
                    "notFocusedCount": 0,
                    "totalCount": 0
                })

        print(f"Formatted patterns with data: {[p for p in formatted_patterns if p['totalCount'] > 0]}")
        print("=== FOCUS PATTERNS DEBUG END ===")
        
        return jsonify({
            "patterns": formatted_patterns,
            "debug": {
                "course_filter": course_code,
                "aggregated_hours": len(patterns_list),
                "total_filtered_docs": sum(p["totalCount"] for p in patterns_list)
            }
        })

    except Exception as e:
        print(f"Error in get_focus_patterns: {str(e)}")
        import traceback
        print(f"Full traceback: {traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/reports/focus/incidents", methods=["GET"])
def get_focus_incidents():
    try:
        # Get parameters from request (if available)
        session_code = request.args.get("course_code", "all")  # Now it fetches the `course_code` parameter, but it's actually `session_code`
        time_range = request.args.get("timeRange", "month")
        
        # Set the time range based on the selected filter
        now = datetime.datetime.utcnow()
        if time_range == "week":
            start_utc = now - datetime.timedelta(days=7)
        elif time_range == "semester":
            start_utc = now - datetime.timedelta(days=150)
        else:
            start_utc = now - datetime.timedelta(days=31)
        end_utc = now

        # Log the query for debugging
        print(f"Filtering incidents with session_code: {session_code} and time range: {time_range}")

        # Query for fetching incidents based on the time range and session_code (if provided)
        query = {"timestamp": {"$gte": start_utc, "$lt": end_utc}}

        if session_code != "all":
            query["session_code"] = session_code  # Filter by session_code instead of course_code
        
        # Fetch incidents from the focus collection based on the constructed query
        incidents = list(mongo.db.focus.find(query))
        
        # Process incidents data (no need to aggregate by session)
        student_incidents = {}
        for incident in incidents:
            student_id = incident['student_id']
            focus_status = incident['focus']
            timestamp = incident['timestamp']

            # Initialize consecutive_not_focus if not already present
            if student_id not in student_incidents:
                student_incidents[student_id] = {
                    'focus_count': 0,
                    'not_focus_count': 0,
                    'reminders': 0,
                    'final_warnings': 0,
                    'manual_override_count': 0,
                    'consecutive_not_focus': 0  # Initialize it here
                }

            # Update counts based on focus status
            if focus_status == 'focused':
                student_incidents[student_id]['focus_count'] += 1
                student_incidents[student_id]['consecutive_not_focus'] = 0  # Reset streak
            else:
                student_incidents[student_id]['not_focus_count'] += 1
                student_incidents[student_id]['consecutive_not_focus'] += 1  # Increment streak
                if student_incidents[student_id]['consecutive_not_focus'] == 5:
                    student_incidents[student_id]['reminders'] += 1
                elif student_incidents[student_id]['consecutive_not_focus'] == 15:
                    student_incidents[student_id]['final_warnings'] += 1

            if incident.get('manual_override', False):
                student_incidents[student_id]['manual_override_count'] += 1

        # Fetch usernames for students involved in incidents
        student_ids = list(student_incidents.keys())
        users = mongo.db.users.find({"student_id": {"$in": student_ids}}, {"student_id": 1, "username": 1})
        students_dict = {user['student_id']: user['username'] for user in users}

        # Prepare the incidents data for the response
        incidents_data = []
        for student_id, data in student_incidents.items():
            incidents_data.append({
                "studentID": student_id,
                "studentName": students_dict.get(student_id, "Unknown"),
                "focusPct": (data['focus_count'] / (data['focus_count'] + data['not_focus_count']) * 100) if (data['focus_count'] + data['not_focus_count']) else 0,
                "notFocusedPct": (data['not_focus_count'] / (data['focus_count'] + data['not_focus_count']) * 100) if (data['focus_count'] + data['not_focus_count']) else 0,
                "reminders": data['reminders'],
                "manualOverrideCount": data['manual_override_count'],
                "finalWarnings": data['final_warnings']
            })

        return jsonify({"incidents": incidents_data})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/reports/focus/student/<student_id>/pattern", methods=["GET"])
def get_student_focus_pattern(student_id):
    """
    Get detailed focus pattern for a specific student including:
    - Focus log timeline
    - Focus chart data by hour
    - Flagged events (camera off, not focused)
    - Snapshots taken during session (if available)
    """
    try:
        print(f"=== STUDENT FOCUS PATTERN DEBUG START ===")
        print(f"Student ID: {student_id}")
        
        # Get optional filters
        session_code = request.args.get("session_code")
        time_range = request.args.get("timeRange", "month")
        
        print(f"Session code: {session_code}")
        print(f"Time range: {time_range}")
        
        # Set time range
        now = datetime.datetime.utcnow()
        if time_range == "week":
            start_utc = now - datetime.timedelta(days=7)
        elif time_range == "semester":
            start_utc = now - datetime.timedelta(days=150)
        else:
            start_utc = now - datetime.timedelta(days=31)
        end_utc = now
        
        # Base query
        base_query = {
            "student_id": student_id,
            "timestamp": {"$gte": start_utc, "$lt": end_utc}
        }
        
        # Add session filter if provided
        if session_code and session_code != "all":
            base_query["session_code"] = session_code
        
        print(f"Base query: {base_query}")
        
        # 1. Get all focus records for this student
        focus_records = list(mongo.db.focus.find(base_query).sort("timestamp", 1))
        print(f"Found {len(focus_records)} focus records")
        
        if not focus_records:
            return jsonify({
                "student_id": student_id,
                "summary": {
                    "total_records": 0,
                    "focused_count": 0,
                    "not_focused_count": 0,
                    "focused_percentage": 0,
                    "not_focused_percentage": 0,
                    "total_flagged_events": 0,
                    "consecutive_incidents": 0,
                    "max_consecutive_not_focused": 0,
                    "session_codes": []
                },
                "chart_points": [],
                "focus_timeline": [],
                "flagged_events": [],
                "snapshots": []
            })
        
        # 2. Process focus timeline and flagged events
        focus_timeline = []
        flagged_events = []
        focus_by_hour = {}
        
        # Track consecutive not focused incidents
        consecutive_count = 0
        max_consecutive = 0
        consecutive_incidents = 0
        
        for i, record in enumerate(focus_records):
            timestamp = record["timestamp"]
            hour = timestamp.hour
            focus_status = record["focus"]
            
            # Add to timeline (limit for performance)
            if len(focus_timeline) < 100:  # Only keep latest 100 records
                focus_timeline.append({
                    "timestamp": timestamp.isoformat(),
                    "focus": focus_status,
                    "camera_status": record.get("camera_status"),
                    "yaw": record.get("yaw"),
                    "pitch": record.get("pitch"),
                    "session_code": record.get("session_code")
                })
            
            # Group by hour for chart
            if hour not in focus_by_hour:
                focus_by_hour[hour] = {"focused": 0, "not_focused": 0, "total": 0}
            
            if focus_status == "focused":
                focus_by_hour[hour]["focused"] += 1
                consecutive_count = 0  # Reset consecutive counter
            else:
                focus_by_hour[hour]["not_focused"] += 1
                consecutive_count += 1
                max_consecutive = max(max_consecutive, consecutive_count)
                
                # Count as incident if 5+ consecutive not focused
                if consecutive_count == 5:
                    consecutive_incidents += 1
            
            focus_by_hour[hour]["total"] += 1
            
            # Check for flagged events
            if record.get("camera_status") == "off" and len(flagged_events) < 50:
                flagged_events.append({
                    "type": "camera_off",
                    "timestamp": timestamp.isoformat(),
                    "description": "Camera turned off",
                    "session_code": record.get("session_code")
                })
            
            if focus_status == "not_focused" and len(flagged_events) < 50:
                flagged_events.append({
                    "type": "not_focused",
                    "timestamp": timestamp.isoformat(),
                    "description": "Student not focused",
                    "session_code": record.get("session_code")
                })
        
        # 3. Create hourly chart data
        chart_points = []
        for hour in range(24):
            if hour in focus_by_hour:
                data = focus_by_hour[hour]
                focused_pct = (data["focused"] / data["total"]) * 100 if data["total"] > 0 else 0
                not_focused_pct = (data["not_focused"] / data["total"]) * 100 if data["total"] > 0 else 0
                
                chart_points.append({
                    "hour": f"{hour:02d}:00",
                    "focused": round(focused_pct, 2),
                    "not_focused": round(not_focused_pct, 2),
                    "total_records": data["total"]
                })
        
        # 4. Get snapshots from filesystem
        snapshots = []
        try:  
            # Path to focus snapshots directory
            snapshots_dir = os.path.join(app.static_folder, 'focus_snapshots')
            print(f"Looking for snapshots in: {snapshots_dir}")
            
            if os.path.exists(snapshots_dir):
                # Pattern to match files for this student
                if session_code and session_code != "all":
                    # Specific session: {student_id}_{session_code}_*.jpg
                    pattern = os.path.join(snapshots_dir, f"{student_id}_{session_code}_*.jpg")
                else:
                    # All sessions for this student: {student_id}_*_*.jpg
                    pattern = os.path.join(snapshots_dir, f"{student_id}_*_*.jpg")
                
                print(f"Search pattern: {pattern}")
                image_files = glob.glob(pattern)
                print(f"Found {len(image_files)} image files")
                
                # Parse each file and extract info
                for file_path in image_files:
                    try:
                        filename = os.path.basename(file_path)
                        print(f"Processing file: {filename}")
                        
                        # Parse filename: {student_id}_{session_code}_{timestamp}_{reason}.jpg
                        parts = filename.replace('.jpg', '').split('_')
                        if len(parts) >= 4:
                            file_student_id = parts[0]
                            file_session_code = parts[1]
                            file_timestamp_str = parts[2]  # Format: 20250818_154731
                            file_reason = '_'.join(parts[3:])  # Could be 'nofocus' or other reasons
                            
                            # Parse timestamp: 20250818_154731 -> 2025-08-18 15:47:31
                            try:
                                file_datetime = datetime.strptime(file_timestamp_str, '%Y%m%d_%H%M%S')
                                
                                # Check if file is within our time range
                                if start_utc <= file_datetime <= end_utc:
                                    # Generate URL for frontend
                                    image_url = f"/static/focus_snapshots/{filename}"
                                    
                                    snapshots.append({
                                        "timestamp": file_datetime.isoformat(),
                                        "image_url": image_url,
                                        "image_path": file_path,
                                        "reason": file_reason.replace('_', ' ').title(),
                                        "session_code": file_session_code,
                                        "filename": filename
                                    })
                                    print(f"Added snapshot: {filename}")
                                else:
                                    print(f"File {filename} outside time range")
                            except ValueError as ve:
                                print(f"Could not parse timestamp from {filename}: {ve}")
                        else:
                            print(f"Unexpected filename format: {filename}")
                    except Exception as file_error:
                        print(f"Error processing file {file_path}: {file_error}")
                
                # Sort by timestamp (newest first)
                snapshots.sort(key=lambda x: x["timestamp"], reverse=True)
                
                # Limit to 20 most recent
                snapshots = snapshots[:20]
                
            else:
                print(f"Snapshots directory does not exist: {snapshots_dir}")
                
            print(f"Final snapshot count: {len(snapshots)}")
            
        except Exception as e:
            print(f"Error loading snapshots from filesystem: {e}")
            import traceback
            print(f"Traceback: {traceback.format_exc()}")
            snapshots = []
        
        # 5. Calculate summary statistics
        total_records = len(focus_records)
        focused_count = sum(1 for r in focus_records if r["focus"] == "focused")
        not_focused_count = total_records - focused_count
        
        summary = {
            "total_records": total_records,
            "focused_count": focused_count,
            "not_focused_count": not_focused_count,
            "focused_percentage": round((focused_count / total_records) * 100, 2) if total_records > 0 else 0,
            "not_focused_percentage": round((not_focused_count / total_records) * 100, 2) if total_records > 0 else 0,
            "total_flagged_events": len(flagged_events),
            "consecutive_incidents": consecutive_incidents,
            "max_consecutive_not_focused": max_consecutive,
            "session_codes": list(set(r.get("session_code") for r in focus_records if r.get("session_code")))
        }
        
        # Sort timeline by timestamp (newest first)
        focus_timeline.sort(key=lambda x: x["timestamp"], reverse=True)
        
        # Sort flagged events by timestamp (newest first)
        flagged_events.sort(key=lambda x: x["timestamp"], reverse=True)
        
        print(f"Summary: {summary}")
        print(f"Chart points: {len(chart_points)} hours with data")
        print(f"Timeline: {len(focus_timeline)} records")
        print(f"Flagged events: {len(flagged_events)} events")
        print(f"Snapshots: {len(snapshots)} images")
        print(f"=== STUDENT FOCUS PATTERN DEBUG END ===")
        
        return jsonify({
            "student_id": student_id,
            "summary": summary,
            "chart_points": chart_points,
            "focus_timeline": focus_timeline,
            "flagged_events": flagged_events,
            "snapshots": snapshots
        })
        
    except Exception as e:
        print(f"Error in get_student_focus_pattern: {str(e)}")
        import traceback
        print(f"Full traceback: {traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500




# ============================
# Custom Error Pages
# ============================

# Error handler for 404 - Page Not Found
@app.errorhandler(404)
def page_not_found(error):
    """Handle 404 errors - Page not found"""
    return render_template('error.html', error_code=404, error_message="Page Not Found"), 404

# Error handler for 500 - Internal Server Error
@app.errorhandler(500)
def internal_server_error(error):
    """Handle 500 errors - Internal server error"""
    return render_template('error.html', error_code=500, error_message="Internal Server Error"), 500

# Error handler for 401 - Unauthorized
@app.errorhandler(401)
def unauthorized(error):
    """Handle 401 errors - Authentication required"""
    return render_template('error.html', error_code=401, error_message="Authentication Required"), 401

# Error handler for 403 - Forbidden
@app.errorhandler(403)
def forbidden(error):
    """Handle 403 errors - Access forbidden"""
    return render_template('error.html', error_code=403, error_message="Access Forbidden"), 403
# ========================= Run =========================
if __name__ == "__main__":
    socketio.run(app, debug=True)
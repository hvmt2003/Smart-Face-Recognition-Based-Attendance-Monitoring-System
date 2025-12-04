# api/app.py
import os
import queue
import threading
import pickle
import numpy as np
import face_recognition
from datetime import datetime, timedelta
from flask import Flask, request, jsonify
from flask_cors import CORS
from services.recognition import knn
from services.recognition import face_cascade
from services.utils import timestamp_now, date_now
from flask_cors import cross_origin
from flask import send_from_directory




# local imports
from config.settings import FLASK_HOST, FLASK_PORT, FLASK_DEBUG
from models.db import init_db, get_session
from models.models import Attendance, User, Notification  # Notification assumed present
from services.worker import start_worker

from flask_bcrypt import Bcrypt
from flask_jwt_extended import (
    JWTManager,
    create_access_token,
    jwt_required,
    get_jwt_identity,
    get_jwt,
)
from flask_jwt_extended.exceptions import JWTExtendedException

# -------------------------------------------------------------------
# APP INITIALIZATION
# -------------------------------------------------------------------
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})
# CORS(app)  # allow frontend (React) to access API

# --- JWT Config (single place) ---
app.config["JWT_SECRET_KEY"] = "super-secret-key"  # change this to something private for production
app.config["JWT_ACCESS_TOKEN_EXPIRES"] = timedelta(days=7)  
jwt = JWTManager(app)

# bcrypt init
bcrypt = Bcrypt(app)

# init DB
init_db()

# in-memory job queue for background worker
job_queue = queue.Queue()
worker_thread = threading.Thread(target=start_worker, args=(job_queue,), daemon=True)
worker_thread.start()

# Helpful JWT error handler for clearer logs
@app.errorhandler(JWTExtendedException)
def handle_jwt_errors(e):
    # prints server-side for debugging; returns JSON to client
    app.logger.error(f"JWT Error: {e}")
    return jsonify({"error": str(e)}), 422

# -------------------------------------------------------------------
# BASIC ROUTES
# -------------------------------------------------------------------
@app.route("/")
def index():
    return jsonify({"status": "ok", "message": "Face Recognition Microservice"}), 200

@app.route("/trigger_entry", methods=["POST"])
def trigger_entry():
    """
    Called by ESP32 or other IoT device.
    Body: JSON with optional fields:
      - device_id (string)
      - metadata (dict)
    """
    data = request.get_json(silent=True) or {}
    device_id = data.get("device_id", "unknown_device")
    metadata = data.get("metadata", {})
    job = {"type": "recognize_once", "device_id": device_id, "metadata": metadata}
    job_queue.put(job)
    return jsonify({"status": "queued", "job": job}), 202

# -------------------------------------------------------------------
# ATTENDANCE ROUTES (Existing + API for frontend)
# -------------------------------------------------------------------
@app.route("/attendance/today", methods=["GET"])
def attendance_today():
    session = get_session()
    try:
        from services.utils import date_now
        today = date_now("%d-%m-%Y")
        rows = (
            session.query(Attendance)
            .filter(Attendance.date == today)
            .order_by(Attendance.time.desc())
            .all()
        )
        return jsonify([r.to_dict() for r in rows]), 200
    finally:
        session.close()

@app.route("/attendance/all", methods=["GET"])
def attendance_all():
    session = get_session()
    try:
        rows = (
            session.query(Attendance)
            .order_by(Attendance.date.desc(), Attendance.time.desc())
            .limit(1000)
            .all()
        )
        return jsonify([r.to_dict() for r in rows]), 200
    finally:
        session.close()

# --- NEW unified endpoint for React frontend ---
@app.route("/api/attendance", methods=["GET"])
@jwt_required()
def get_attendance():
    """
    ✔ USERS → Only see their own logs
    ✔ MANAGERS → See every log
    ✔ Unknown entries never appear (worker.py filters them)
    """

    user_id = get_jwt_identity()  # stored as string
    claims = get_jwt()
    role = claims.get("role", "user")

    session = get_session()
    try:
        if role == "manager":
            # manager sees all attendance logs
            rows = (
                session.query(Attendance)
                .order_by(Attendance.date.desc(), Attendance.time.desc())
                .limit(500)
                .all()
            )
        else:
            # regular user → only their own logs
            user = session.query(User).filter_by(id=int(user_id)).first()
            if not user:
                return jsonify([]), 200

            rows = (
                session.query(Attendance)
                .filter(Attendance.name == user.name)
                .order_by(Attendance.date.desc(), Attendance.time.desc())
                .limit(200)
                .all()
            )

        return jsonify([r.to_dict() for r in rows]), 200
    finally:
        session.close()

# -------------------------------------------------------------------
# USERS ROUTES
# -------------------------------------------------------------------
@app.route("/users", methods=["GET"])
def users_get():
    session = get_session()
    try:
        users = session.query(User).all()
        return jsonify([u.to_dict() for u in users]), 200
    finally:
        session.close()

@app.route("/users", methods=["POST"])
def users_create():
    data = request.get_json(silent=True) or {}
    name = data.get("name")
    chat_id = data.get("telegram_chat_id")
    if not name:
        return jsonify({"error": "name is required"}), 400

    session = get_session()
    try:
        existing = session.query(User).filter(User.name == name).first()
        if existing:
            return jsonify({"error": "user already exists", "user": existing.to_dict()}), 409
        user = User(name=name, telegram_chat_id=str(chat_id) if chat_id else None)
        session.add(user)
        session.commit()
        return jsonify(user.to_dict()), 201
    finally:
        session.close()

# -------------------------------------------------------------------
# FACE RECOGNITION ENDPOINT
# -------------------------------------------------------------------
def _load_known_faces():
    """Load known encodings and names from pickle files."""
    names_path = os.path.join("data", "names.pkl")
    faces_path = os.path.join("data", "faces_data.pkl")
    names, encs = [], []
    try:
        if os.path.exists(names_path) and os.path.exists(faces_path):
            with open(names_path, "rb") as f:
                names = pickle.load(f)
            with open(faces_path, "rb") as f:
                encs = pickle.load(f)
            encs = [np.array(e) for e in encs]
    except Exception as e:
        app.logger.error(f"Error loading face data: {e}")
    return names, encs

import cv2
import uuid

from services.utils import timestamp_now, date_now
from services.recognition import knn
import uuid
# at top of api/app.py - ensure imports
# import cv2
# import uuid
# from services.recognition import knn  # ensure knn is available
# from services.utils import timestamp_now, date_now
# from flask import send_from_directory

# somewhere near the route definitions, replace /api/recognize with:
@app.route("/api/recognize", methods=["POST"])
@jwt_required()
def api_recognize():
    claims = get_jwt()
    role = claims.get("role")

    if role not in ["manager", "user"]:
        return jsonify({"error": "Forbidden"}), 403

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    frame_bytes = file.read()
    npimg = np.frombuffer(frame_bytes, np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({"error": "Invalid image"}), 400

    small = cv2.resize(frame, (50, 50))
    vector = small.flatten().reshape(1, -1)
    predicted = knn.predict(vector)[0]

    # snapshot save
    os.makedirs("snapshots", exist_ok=True)
    snap_id = f"{uuid.uuid4()}.jpg"
    snap_path = os.path.join("snapshots", snap_id)
    cv2.imwrite(snap_path, frame)

    ts = timestamp_now("%H:%M:%S")
    dt = date_now("%d-%m-%Y")

    session = get_session()
    try:
        att = Attendance(
            name=predicted,
            time=ts,
            date=dt,
            device_id="webapp",
            meta_info="snapshot_web",
            snapshot_path=f"/snapshots/{snap_id}"
        )
        session.add(att)
        session.commit()
    finally:
        session.close()

    # notifications
    session = get_session()
    try:
        user = session.query(User).filter_by(name=predicted).first()
        if user:
            session.add(Notification(
                user_id=user.id,
                message=f"📸 Snapshot Recognized at {ts}",
                seen=False
            ))

        managers = session.query(User).filter_by(role="manager").all()
        for m in managers:
            session.add(Notification(
                user_id=m.id,
                message=f"📸 Snapshot Recognition: {predicted} at {ts}",
                seen=False
            ))

        session.commit()
    finally:
        session.close()

    return jsonify({
        "status": "ok",
        "name": predicted,
        "snapshot_url": f"/snapshots/{snap_id}"
    }), 200


    # """
    # Manager/User uploads an image → system predicts → saves snapshot → adds attendance entry.
    # """
    # user_claims = get_jwt()
    # role = user_claims.get("role")
    # if role not in ("manager", "user"):
    #     return jsonify({"error": "Forbidden"}), 403

    # # Accept either form-data image (from Upload/Camera) or queue trigger
    # if "image" not in request.files:
    #     return jsonify({"error": "No image uploaded"}), 400

    # file = request.files["image"]
    # image_bytes = file.read()

    # # Read image
    # npimg = np.frombuffer(image_bytes, np.uint8)
    # frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    # if frame is None:
    #     return jsonify({"error": "Invalid image"}), 400

    # # Convert incoming snapshot to 50×50 raw pixel format for KNN
    # try:
    #     face_small = cv2.resize(frame, (50, 50))
    #     vector = face_small.flatten().reshape(1, -1)
    # except Exception as e:
    #     app.logger.error("Error resizing uploaded image: %s", e)
    #     return jsonify({"error": "Invalid image resize"}), 400

    # try:
    #     predicted = knn.predict(vector)[0]
    # except Exception as e:
    #     app.logger.error("KNN prediction error: %s", e)
    #     predicted = "unknown"

    # # Save snapshot in /snapshots/
    # os.makedirs("snapshots", exist_ok=True)
    # snapshot_name = f"{uuid.uuid4()}.jpg"
    # save_path = os.path.join("snapshots", snapshot_name)
    # try:
    #     cv2.imwrite(save_path, frame)
    # except Exception as e:
    #     app.logger.error("Failed to save snapshot: %s", e)
    #     # still proceed but without snapshot
    #     save_path = None

    # ts = timestamp_now("%H:%M:%S")
    # dt = date_now("%d-%m-%Y")

    # # Insert into attendance
    # session = get_session()
    # try:
    #     att = Attendance(
    #         name=predicted,
    #         time=ts,
    #         date=dt,
    #         device_id="webapp",
    #         meta_info="Uploaded snapshot",
    #         snapshot_path=f"/snapshots/{snapshot_name}" if save_path else None
    #     )
    #     session.add(att)

    #     # Add notification for user (if user exists) and for managers
    #     user = session.query(User).filter_by(name=predicted).first()
    #     if user:
    #         session.add(Notification(
    #             user_id=user.id,
    #             message=f"✅ You were recognized at {ts} on device webapp.",
    #             seen=False
    #         ))

    #     managers = session.query(User).filter_by(role="manager").all()
    #     for mgr in managers:
    #         session.add(Notification(
    #             user_id=mgr.id,
    #             message=f"🔔 {predicted} recognized on webapp — pending approval.",
    #             seen=False
    #         ))

    #     session.commit()
    # except Exception as e:
    #     session.rollback()
    #     app.logger.error("DB insert error: %s", e)
    #     return jsonify({"error": "DB insert failed"}), 500
    # finally:
    #     session.close()

    # return jsonify({
    #     "status": "ok",
    #     "name": predicted,
    #     "snapshot_url": f"/snapshots/{snapshot_name}" if save_path else None
    # }), 200





# Serve snapshot (unchanged)
@app.route("/snapshots/<path:filename>")
def serve_snapshot(filename):
    return send_from_directory("snapshots", filename)



# ------------------ REGISTER ------------------
@app.route("/api/register", methods=["POST"])
def register_user():
    data = request.get_json() or {}
    name = data.get("name")
    password = data.get("password")
    role = data.get("role", "user")

    if not name or not password:
        return jsonify({"error": "name and password required"}), 400

    session = get_session()
    try:
        if session.query(User).filter_by(name=name).first():
            return jsonify({"error": "User already exists"}), 400
        hashed = bcrypt.generate_password_hash(password).decode("utf-8")
        user = User(name=name, password=hashed, role=role)
        session.add(user)
        session.commit()
        return jsonify({"message": "User registered successfully"}), 201
    finally:
        session.close()

# ------------------ LOGIN ------------------
@app.route("/api/login", methods=["POST"])
def login_user():
    data = request.get_json() or {}
    name = data.get("name")
    password = data.get("password")

    session = get_session()
    try:
        user = session.query(User).filter_by(name=name).first()
        if not user or not bcrypt.check_password_hash(user.password, password):
            return jsonify({"error": "Invalid credentials"}), 401

        # identity must be a string; put role/name into additional_claims
        token = create_access_token(
            identity=str(user.id),
            additional_claims={"role": user.role, "name": user.name}
        )
        return jsonify({"token": token, "role": user.role, "name": user.name}), 200
    finally:
        session.close()

# ------------------ NOTIFICATIONS ------------------
@app.route("/api/notifications", methods=["GET"])
@jwt_required()
def get_notifications():
    # identity is string user id; role and name are in claims
    user_id = get_jwt_identity()
    claims = get_jwt()
    role = claims.get("role", "user")
    name = claims.get("name", "User")

    # If you have Notification model entries, fetch them for the user; otherwise return example notes
    try:
        session = get_session()
        try:
            # if Notification model exists and has user_id field
            notes = session.query(Notification).filter(Notification.user_id == int(user_id)).order_by(Notification.id.desc()).limit(50).all()
            if notes:
                return jsonify([n.to_dict() for n in notes]), 200
        finally:
            session.close()
    except Exception:
        # fallback if Notification model/table missing or query fails
        app.logger.debug("Notifications DB read failed or empty; returning defaults")

    notes = [
        {"message": f"Welcome back, {name} ({role})!"},
        {"message": "Face recognition entry recorded."}
    ]
    return jsonify(notes), 200

@app.route("/api/notifications", methods=["POST"])
def create_notification():
    data = request.get_json() or {}
    user_id = data.get("user_id")
    message = data.get("message")
    session = get_session()
    try:
        note = Notification(user_id=user_id, message=message)
        session.add(note)
        session.commit()
        return jsonify(note.to_dict()), 201
    finally:
        session.close()


from flask_jwt_extended import jwt_required, get_jwt_identity, get_jwt
from flask import jsonify

@app.route("/api/notifications/mark_read", methods=["POST"])
@jwt_required()
def mark_all_as_read():
    """
    Marks all notifications as read for the logged-in user.
    Works whether identity is stored as string or integer.
    """
    try:
        user_id = get_jwt_identity()
        claims = get_jwt()

        # Normalize ID (convert to int if string)
        try:
            user_id = int(user_id)
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid token identity"}), 400

        session = get_session()
        try:
            updated = (
                session.query(Notification)
                .filter_by(user_id=user_id, seen=False)
                .update({"seen": True})
            )
            session.commit()
            return jsonify({
                "message": f"{updated} notifications marked as read",
                "user_id": user_id
            }), 200
        finally:
            session.close()

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ------------------ APPROVE ATTENDANCE (manager only) ----------------
@app.route("/api/attendance/approve", methods=["POST"])
@jwt_required()
def approve_attendance():
    claims = get_jwt()
    if claims.get("role") != "manager":
        return jsonify({"error": "Forbidden"}), 403

    data = request.get_json() or {}
    att_id = data.get("id")

    session = get_session()
    try:
        record = session.query(Attendance).filter_by(id=att_id).first()
        if not record:
            return jsonify({"error": "Attendance not found"}), 404

        record.approved = True
        session.commit()

        # Notify user
        user = session.query(User).filter_by(name=record.name).first()
        if user:
            session.add(Notification(
                user_id=user.id,
                message=f"🟢 Your attendance for {record.date} at {record.time} was approved.",
                seen=False
            ))
            session.commit()

        return jsonify({"success": True}), 200
    finally:
        session.close()





@app.route("/api/admin/create_user", methods=["POST"])
@jwt_required()
def admin_create_user():
    claims = get_jwt()
    if claims.get("role") != "manager":
        return jsonify({"error": "Forbidden"}), 403

    data = request.get_json() or {}
    name = data.get("name")
    password = data.get("password")
    role = data.get("role", "user")

    if not name or not password:
        return jsonify({"error": "Missing name or password"}), 400

    session = get_session()
    try:
        if session.query(User).filter_by(name=name).first():
            return jsonify({"error": "User already exists"}), 400

        hashed = bcrypt.generate_password_hash(password).decode("utf-8")
        user = User(name=name, password=hashed, role=role)
        session.add(user)
        session.commit()
        return jsonify({"message": "User created successfully"}), 201
    finally:
        session.close()



# /api/add_face endpoint (manager-only)
# ------------------ ADD FACE (Manager Only) ------------------
import cv2
import numpy as np
import pickle

@app.route("/api/add_face", methods=["POST"])
@jwt_required()
def api_add_face():
    """
    Manager captures faces via webcam → sends 50x50 face crops.
    Backend stores them into pickle & retrains KNN.
    """
    claims = get_jwt()
    role = claims.get("role", "user")
    if role != "manager":
        return jsonify({"error": "Only managers can add faces"}), 403

    name = request.form.get("name")
    if not name:
        return jsonify({"error": "Name is required"}), 400

    # Accept multiple images (snapshots)
    files = request.files.getlist("images")
    if len(files) == 0:
        return jsonify({"error": "No images uploaded"}), 400

    face_vectors = []

    for f in files:
        img_bytes = f.read()
        npimg = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        if frame is None:
            continue

        resized = cv2.resize(frame, (50, 50)).flatten()
        face_vectors.append(resized)

    if len(face_vectors) == 0:
        return jsonify({"error": "No valid face images"}), 400

    # Load existing data
    names_pkl = "data/names.pkl"
    faces_pkl = "data/faces_data.pkl"

    with open(names_pkl, "rb") as f:
        old_names = pickle.load(f)

    with open(faces_pkl, "rb") as f:
        old_faces = pickle.load(f)

    # Append new samples
    new_names = old_names + [name] * len(face_vectors)
    new_faces = np.append(old_faces, np.array(face_vectors), axis=0)

    # Save updated pickle
    with open(names_pkl, "wb") as f:
        pickle.dump(new_names, f)

    with open(faces_pkl, "wb") as f:
        pickle.dump(new_faces, f)

    # Retrain KNN automatically
    from services.recognition import knn
    knn.fit(new_faces, new_names)

    return jsonify({
        "status": "ok",
        "added_samples": len(face_vectors),
        "message": f"{len(face_vectors)} face samples added for {name}"
    }), 200



# ----------------------------------    ---------------------------------
# MAIN ENTRY
# -------------------------------------------------------------------
if __name__ == "__main__":
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)

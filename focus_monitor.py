import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import cv2
import torch
import torchvision
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from hopenet.hopenet import Hopenet
import socketio
from collections import deque

# -------------------------
# Configs
# -------------------------
FOCUS_YAW_THRESHOLD = 10
FOCUS_PITCH_THRESHOLD = 8
ROLLING_WINDOW = 5
USERNAME = "student1"  # Replace with dynamic value later if needed
ROOM = "demo-room"

# -------------------------
# Model Setup
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Hopenet(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], num_bins=1)
model.fc_yaw = torch.nn.Linear(2048, 1)
model.fc_pitch = torch.nn.Linear(2048, 1)
model.fc_roll = torch.nn.Linear(2048, 1)
model.load_state_dict(torch.load("hopenet/fine-tuned-models/hopenet_aflw2000.pth", map_location=device, weights_only=True))
model = model.to(device)
model.eval()

# -------------------------
# Socket.IO Client Setup
# -------------------------
sio = socketio.Client()
sio.connect("http://localhost:5000")  # adjust port if needed

# -------------------------
# Face Detector + Transforms
# -------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

yaw_buffer = deque(maxlen=ROLLING_WINDOW)
pitch_buffer = deque(maxlen=ROLLING_WINDOW)
last_state = None

# -------------------------
# Webcam Loop
# -------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("🟢 Focus Monitor Started")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        focus_status = "not_detected"
    else:
        x, y, w, h = faces[0]
        face_img = frame[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (224, 224))
        face_img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        img = transform(face_img).unsqueeze(0).to(device)

        with torch.no_grad():
            yaw, pitch, roll = model(img)

        yaw_deg = yaw.item()
        pitch_deg = pitch.item()

        yaw_buffer.append(yaw_deg)
        pitch_buffer.append(pitch_deg)

        avg_yaw = sum(yaw_buffer) / len(yaw_buffer)
        avg_pitch = sum(pitch_buffer) / len(pitch_buffer)

        if abs(avg_yaw) < FOCUS_YAW_THRESHOLD and abs(avg_pitch) < FOCUS_PITCH_THRESHOLD:
            focus_status = "focused"
        else:
            focus_status = "not_focused"

    # Send if changed
    if focus_status != last_state:
        sio.emit("pose-alert", {
            "username": USERNAME,
            "room": ROOM,
            "status": focus_status
        })
        print(f"[POSE] Sent → {focus_status}")
        last_state = focus_status

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
sio.disconnect()
print("🔴 Focus Monitor Ended")

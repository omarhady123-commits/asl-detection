# ASL letter recognition from a webcam (MediaPipe hand points + small neural network)

import urllib.request
from pathlib import Path
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_FILE = MODELS_DIR / "asl_landmark_model.pt"
HAND_MODEL_FILE = MODELS_DIR / "hand_landmarker.task"


def make_detector(model_path=HAND_MODEL_FILE):
    # MediaPipe hand model (finds the hand and 21 points on it). Downloaded once.
    model_path = Path(model_path)
    if not model_path.exists():
        print("Downloading the MediaPipe hand model...")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, str(model_path))
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5)
    return vision.HandLandmarker.create_from_options(options)


def detect_hand(detector, rgb):
    # Returns (points, hand_label) or None.
    # points: array (21, 3) in PIXELS (x, y) and the same scale for z.
    h, w = rgb.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = detector.detect(image)
    if not result.hand_landmarks:
        return None
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in result.hand_landmarks[0]], dtype=np.float32)
    label = result.handedness[0][0].category_name      # "Left" or "Right"
    return pts, label


def normalize_landmarks(pts, label):
    # Turns the 21 points into 63 numbers that do NOT depend on where the hand is,
    # how far it is from the camera, or which hand it is.
    pts = pts.copy()
    pts -= pts[0]                       # 1) wrist becomes the origin (position does not matter)
    if label == "Left":                 # 2) mirror one hand so both hands look the same
        pts[:, 0] *= -1
    size = np.linalg.norm(pts[9, :2]) + 1e-6   # 3) hand size = wrist to middle-finger base
    pts /= size                         # (distance to the camera does not matter)
    return pts.reshape(-1).astype(np.float32)


class LetterMLP(nn.Module):
    # A small neural network: 63 numbers in -> one score per letter out.
    # Inside, it also computes the 210 distances between every pair of the 21 points.
    # Distances (for example "thumb tip to finger base") make look-alike letters such as
    # M, N, S, T, A easier to separate.
    def __init__(self, n_classes, hidden=(256, 128), dropout=0.4):
        super().__init__()
        iu = torch.triu_indices(21, 21, offset=1)
        self.register_buffer("iu0", iu[0])
        self.register_buffer("iu1", iu[1])
        layers, last = [], 63 + 210
        for h in hidden:
            layers += [nn.Linear(last, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            last = h
        layers.append(nn.Linear(last, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        p = x.view(-1, 21, 3)
        dist = (p[:, self.iu0] - p[:, self.iu1]).norm(dim=2)     # (batch, 210)
        return self.net(torch.cat([x, dist], dim=1))


# ---------------------------------------------------------------------
# Webcam app.  Run:  python app/asl_webcam.py
# Needs: pip install mediapipe opencv-python torch numpy
# Files: ../models/asl_landmark_model.pt (from the notebook)
# ---------------------------------------------------------------------
import sys, collections
import cv2

CONF_THRESHOLD = 0.6      # below this the app shows "?"
SMOOTHING = 7             # the letter must win the vote over the last N frames

ckpt = torch.load(str(MODEL_FILE), map_location="cpu", weights_only=False)
classes = ckpt["classes"]
model = LetterMLP(len(classes), hidden=tuple(ckpt["hidden"]))
model.load_state_dict(ckpt["state_dict"])
model.eval()
detector = make_detector()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    sys.exit("Could not open the webcam.")
recent = collections.deque(maxlen=SMOOTHING)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # IMPORTANT: the model sees the ORIGINAL (not mirrored) frame, exactly like in training.
    found = detect_hand(detector, rgb)

    display = cv2.flip(frame, 1)        # mirror only the picture we SHOW, like a mirror
    text, color = "no hand", (0, 0, 255)
    if found is not None:
        pts, label = found
        with torch.no_grad():
            x = torch.from_numpy(normalize_landmarks(pts, label)).unsqueeze(0)
            probs = torch.softmax(model(x), dim=1)[0]
        conf, idx = probs.max(dim=0)
        recent.append(classes[int(idx)] if conf >= CONF_THRESHOLD else "?")
        letter = collections.Counter(recent).most_common(1)[0][0]
        text, color = f"{letter}  {float(conf):.2f}", (0, 200, 0)

        # box around the hand (x is mirrored because the display is mirrored)
        x1, y1 = pts[:, 0].min(), pts[:, 1].min()
        x2, y2 = pts[:, 0].max(), pts[:, 1].max()
        pad = 0.15 * max(x2 - x1, y2 - y1)
        bx1, bx2 = int(w - (x2 + pad)), int(w - (x1 - pad))
        by1, by2 = int(y1 - pad), int(y2 + pad)
        cv2.rectangle(display, (bx1, by1), (bx2, by2), color, 3)
        cv2.putText(display, text, (max(bx1, 5), max(by1 - 12, 40)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 4)
    else:
        recent.clear()
        cv2.putText(display, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    cv2.imshow("ASL letters  (press q to quit)", display)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

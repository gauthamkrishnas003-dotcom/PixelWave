import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "models/hand_landmarker.task"


def create_detector():
    """Load the MediaPipe hand model."""
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        running_mode=vision.RunningMode.VIDEO,
    )
    return vision.HandLandmarker.create_from_options(options)


def normalize_landmarks(landmarks):
    """Turn 21 landmarks into 42 numbers that describe only the hand SHAPE."""
    pts = np.array([[lm.x, lm.y] for lm in landmarks])

    pts = pts - pts[0]                      # wrist becomes (0, 0)
    scale = np.linalg.norm(pts[9])          # wrist -> middle finger base = hand size
    if scale == 0:
        scale = 1
    pts = pts / scale

    return pts.flatten()                    # 21 points x 2 = 42 numbers
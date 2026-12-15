"""
PixelWave (ML edition) - AI-Powered Virtual Drawing System
Your Hands. Your Imagination. Your Canvas.

Gestures are recognised by a model YOU trained (models/gesture_model.pkl).

  draw   (index finger up)     -> DRAW
  select (index + middle up)   -> pick a toolbar button
  erase  (open palm)           -> ERASE under your palm
  idle   (fist)                -> do nothing

  Press 's' to SAVE artwork,  'q' to QUIT

Run from the PixelWave folder:  python pixelwave_ml.py
"""

import os
from collections import Counter, deque
from datetime import datetime

import cv2
import joblib
import numpy as np
import mediapipe as mp

from gesture_utils import create_detector, normalize_landmarks


# ------------------------------------------------------------------
# 1. SETTINGS
# ------------------------------------------------------------------
GESTURE_MODEL_PATH = "models/gesture_model.pkl"
SAVE_FOLDER = "saved_art"

HEADER_HEIGHT = 80
BRUSH_SIZE = 5
ERASER_SIZE = 40
PALM_ERASER_SIZE = 60     # bigger eraser used by the open-palm gesture
SMOOTHING = 0.6           # 0 = none, closer to 1 = smoother but slower
VOTE_FRAMES = 5           # gesture must win a vote over the last N frames

# Toolbar buttons: (name, drawing colour in BGR, box colour in BGR)
BUTTONS = [
    ("Blue",   (255, 0, 0),  (255, 0, 0)),
    ("Green",  (0, 255, 0),  (0, 255, 0)),
    ("Red",    (0, 0, 255),  (0, 0, 255)),
    ("Eraser", (0, 0, 0),    (90, 90, 90)),
    ("Clear",  None,         (200, 200, 200)),
]


# ------------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ------------------------------------------------------------------
def draw_toolbar(output, selected, width):
    """Draw the colour/eraser/clear buttons at the top of the screen."""
    button_w = width // len(BUTTONS)
    for i, (name, _, box_color) in enumerate(BUTTONS):
        x1, x2 = i * button_w, (i + 1) * button_w
        cv2.rectangle(output, (x1, 0), (x2, HEADER_HEIGHT), box_color, -1)
        border = (255, 255, 255) if name == selected else (0, 0, 0)
        cv2.rectangle(output, (x1, 0), (x2, HEADER_HEIGHT), border, 3)
        cv2.putText(output, name, (x1 + 15, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def save_artwork(canvas):
    """Save the drawing on a white background as a PNG file."""
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    mask = gray > 0
    art = np.full_like(canvas, 255)
    art[mask] = canvas[mask]

    filename = datetime.now().strftime(
        f"{SAVE_FOLDER}/pixelwave_%Y%m%d_%H%M%S.png"
    )
    cv2.imwrite(filename, art)
    return filename


# ------------------------------------------------------------------
# 3. MAIN PROGRAM
# ------------------------------------------------------------------
def main():
    os.makedirs(SAVE_FOLDER, exist_ok=True)

    detector = create_detector()
    gesture_model = joblib.load(GESTURE_MODEL_PATH)
    cap = cv2.VideoCapture(0)

    timestamp = 0
    canvas = None
    prev_x, prev_y = 0, 0
    smooth_x, smooth_y = 0, 0
    draw_color = (255, 0, 0)
    selected = "Blue"
    saved_message_frames = 0

    recent_gestures = deque(maxlen=VOTE_FRAMES)   # for stable predictions
    last_mode = "idle"

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        button_w = w // len(BUTTONS)

        if canvas is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # --- Detect the hand ---
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp += 33
        result = detector.detect_for_video(mp_image, timestamp)

        mode = "none"

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]

            # --- Ask the trained model: which gesture is this? ---
            features = normalize_landmarks(lm).reshape(1, -1)
            predicted = gesture_model.predict(features)[0]

            # Majority vote over the last few frames (stops flickering)
            recent_gestures.append(predicted)
            mode = Counter(recent_gestures).most_common(1)[0][0]

            # If the gesture changed, restart the line and smoothing
            if mode != last_mode:
                prev_x, prev_y = 0, 0
                smooth_x, smooth_y = 0, 0
                last_mode = mode

            # Pointer: fingertip (8) normally, palm centre (9) for erasing
            point = lm[9] if mode == "erase" else lm[8]
            raw_x, raw_y = int(point.x * w), int(point.y * h)

            if smooth_x == 0 and smooth_y == 0:
                smooth_x, smooth_y = raw_x, raw_y
            smooth_x = int(SMOOTHING * smooth_x + (1 - SMOOTHING) * raw_x)
            smooth_y = int(SMOOTHING * smooth_y + (1 - SMOOTHING) * raw_y)
            x, y = smooth_x, smooth_y

            if mode == "select":
                # ---- SELECTION MODE ----
                prev_x, prev_y = 0, 0
                cv2.circle(frame, (x, y), 12, (0, 255, 0), 2)

                if y < HEADER_HEIGHT:
                    i = min(x // button_w, len(BUTTONS) - 1)
                    name, color, _ = BUTTONS[i]
                    if name == "Clear":
                        canvas[:] = 0
                    else:
                        draw_color = color
                        selected = name

            elif mode == "draw" and y > HEADER_HEIGHT:
                # ---- DRAW MODE ----
                cv2.circle(frame, (x, y), 12, (0, 255, 255), -1)

                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = x, y

                thickness = ERASER_SIZE if selected == "Eraser" else BRUSH_SIZE
                cv2.line(canvas, (prev_x, prev_y), (x, y), draw_color, thickness)
                prev_x, prev_y = x, y

            elif mode == "erase":
                # ---- PALM ERASER ----
                cv2.circle(frame, (x, y), PALM_ERASER_SIZE // 2, (255, 255, 255), 2)

                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = x, y

                cv2.line(canvas, (prev_x, prev_y), (x, y), (0, 0, 0), PALM_ERASER_SIZE)
                prev_x, prev_y = x, y

            else:
                # idle (fist) or pointer inside the toolbar area
                prev_x, prev_y = 0, 0
        else:
            prev_x, prev_y = 0, 0
            smooth_x, smooth_y = 0, 0
            recent_gestures.clear()
            last_mode = "idle"

        # --- Combine video + drawing + toolbar ---
        output = cv2.add(frame, canvas)
        draw_toolbar(output, selected, w)

        # Show what the model thinks you are doing
        cv2.putText(output, f"Gesture: {mode}", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        if saved_message_frames > 0:
            cv2.putText(output, "Saved!", (w // 2 - 60, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            saved_message_frames -= 1

        cv2.imshow("PixelWave", output)

        # --- Keyboard controls ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            save_artwork(canvas)
            saved_message_frames = 40
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
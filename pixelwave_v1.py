"""
PixelWave - AI-Powered Virtual Drawing System
Your Hands. Your Imagination. Your Canvas.

Controls
--------
  One finger up (index)        -> DRAW
  Two fingers up (index+middle) -> SELECT (touch a toolbar button) / MOVE
  Press 's'                    -> SAVE artwork to saved_art/
  Press 'q'                    -> QUIT

Run from the PixelWave folder:  python pixelwave_final.py
"""

import os
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ------------------------------------------------------------------
# 1. SETTINGS (change these to customise the app)
# ------------------------------------------------------------------
MODEL_PATH = "models/hand_landmarker.task"
SAVE_FOLDER = "saved_art"

HEADER_HEIGHT = 80       # height of the toolbar in pixels
BRUSH_SIZE = 5           # thickness of the pen
ERASER_SIZE = 40         # thickness of the eraser
SMOOTHING = 0.6          # 0 = no smoothing, closer to 1 = smoother but slower to follow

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
def create_detector():
    """Load the MediaPipe hand model."""
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        running_mode=vision.RunningMode.VIDEO,
    )
    return vision.HandLandmarker.create_from_options(options)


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
    mask = gray > 0                       # pixels that were drawn on
    art = np.full_like(canvas, 255)       # white page
    art[mask] = canvas[mask]              # paste the drawing on it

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
    cap = cv2.VideoCapture(0)

    timestamp = 0
    canvas = None                 # the drawing board
    prev_x, prev_y = 0, 0         # finger position in the previous frame
    smooth_x, smooth_y = 0, 0     # smoothed finger position
    draw_color = (255, 0, 0)      # current pen colour
    selected = "Blue"             # current tool name
    saved_message_frames = 0      # how long to show "Saved!"

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)            # mirror view
        h, w, _ = frame.shape
        button_w = w // len(BUTTONS)

        if canvas is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # --- Detect the hand ---
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp += 33
        result = detector.detect_for_video(mp_image, timestamp)

        if result.hand_landmarks:
            lm = result.hand_landmarks[0]
            raw_x, raw_y = int(lm[8].x * w), int(lm[8].y * h)   # raw fingertip

            # First frame with a hand: start exactly at the finger
            if smooth_x == 0 and smooth_y == 0:
                smooth_x, smooth_y = raw_x, raw_y

            # Blend the old position with the new one
            smooth_x = int(SMOOTHING * smooth_x + (1 - SMOOTHING) * raw_x)
            smooth_y = int(SMOOTHING * smooth_y + (1 - SMOOTHING) * raw_y)
            x, y = smooth_x, smooth_y

            # Is each finger up? (tip is higher on screen than its joint)
            index_up = lm[8].y < lm[6].y
            middle_up = lm[12].y < lm[10].y

            if index_up and middle_up:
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

            elif index_up and y > HEADER_HEIGHT:
                # ---- DRAW MODE ----
                cv2.circle(frame, (x, y), 12, (0, 255, 255), -1)

                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = x, y

                thickness = ERASER_SIZE if selected == "Eraser" else BRUSH_SIZE
                cv2.line(canvas, (prev_x, prev_y), (x, y), draw_color, thickness)
                prev_x, prev_y = x, y

            else:
                prev_x, prev_y = 0, 0
        else:
            prev_x, prev_y = 0, 0
            smooth_x, smooth_y = 0, 0

        # --- Combine video + drawing + toolbar ---
        output = cv2.add(frame, canvas)
        draw_toolbar(output, selected, w)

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

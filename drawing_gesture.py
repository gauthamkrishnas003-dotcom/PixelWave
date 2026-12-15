import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path="models/hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO,
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
timestamp = 0

canvas = None
prev_x, prev_y = 0, 0

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp += 33
    result = detector.detect_for_video(mp_image, timestamp)

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]

        # Fingertip position (landmark 8)
        x, y = int(lm[8].x * w), int(lm[8].y * h)

        # Is each finger up? (tip higher on screen than its joint)
        index_up = lm[8].y < lm[6].y
        middle_up = lm[12].y < lm[10].y

        if index_up and not middle_up:
            # DRAW MODE
            cv2.circle(frame, (x, y), 12, (0, 255, 255), -1)  # yellow

            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = x, y

            cv2.line(canvas, (prev_x, prev_y), (x, y), (255, 0, 0), 5)
            prev_x, prev_y = x, y
        else:
            # MOVE MODE (no drawing)
            cv2.circle(frame, (x, y), 12, (0, 255, 0), 2)  # green ring
            prev_x, prev_y = 0, 0
    else:
        prev_x, prev_y = 0, 0

    output = cv2.add(frame, canvas)
    cv2.imshow("PixelWave", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load the hand model
base_options = python.BaseOptions(model_asset_path="models/hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO,
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
timestamp = 0

canvas = None            # our drawing board (created once we know the frame size)
prev_x, prev_y = 0, 0    # where the finger was in the previous frame

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Make the blank canvas once, same size as the webcam frame
    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp += 33
    result = detector.detect_for_video(mp_image, timestamp)

    if result.hand_landmarks:
        tip = result.hand_landmarks[0][8]
        x, y = int(tip.x * w), int(tip.y * h)

        # Show the yellow pointer
        cv2.circle(frame, (x, y), 12, (0, 255, 255), -1)

        # If this is the first point, start the line here
        if prev_x == 0 and prev_y == 0:
            prev_x, prev_y = x, y

        # Draw a blue line on the canvas from old position to new position
        cv2.line(canvas, (prev_x, prev_y), (x, y), (255, 0, 0), 5)

        prev_x, prev_y = x, y
    else:
        # Hand disappeared: reset so we don't draw a line across the screen
        prev_x, prev_y = 0, 0

    # Merge the canvas onto the webcam video
    output = cv2.add(frame, canvas)

    cv2.imshow("PixelWave", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Load the hand model
base_options = python.BaseOptions(model_asset_path="models/hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO,
)
detector = vision.HandLandmarker.create_from_options(options)

# 2. Open the webcam
cap = cv2.VideoCapture(0)
timestamp = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    # 3. Flip so it acts like a mirror
    frame = cv2.flip(frame, 1)

    # 4. MediaPipe wants RGB, OpenCV gives BGR
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # 5. Detect the hand (the timestamp must keep increasing)
    timestamp += 33
    result = detector.detect_for_video(mp_image, timestamp)

    # 6. If a hand is found, get landmark 8 (index fingertip)
    if result.hand_landmarks:
        tip = result.hand_landmarks[0][8]
        h, w, _ = frame.shape
        x, y = int(tip.x * w), int(tip.y * h)

        # 7. Draw a yellow circle (BGR colour order)
        cv2.circle(frame, (x, y), 12, (0, 255, 255), -1)

    cv2.imshow("PixelWave - Finger Tracking", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
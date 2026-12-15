import os
import csv
import cv2
import mediapipe as mp
from gesture_utils import create_detector, normalize_landmarks

DATA_FILE = "data/gesture_data.csv"
LABELS = {
    ord("1"): "draw",
    ord("2"): "select",
    ord("3"): "erase",
    ord("4"): "idle",
}

os.makedirs("data", exist_ok=True)

# Write the header row only if the file is new
if not os.path.exists(DATA_FILE):
    with open(DATA_FILE, "w", newline="") as f:
        header = ["label"] + [f"p{i}" for i in range(42)]
        csv.writer(f).writerow(header)

# Count samples already saved
counts = {name: 0 for name in LABELS.values()}
with open(DATA_FILE, "r") as f:
    next(f)
    for row in csv.reader(f):
        if row and row[0] in counts:
            counts[row[0]] += 1

detector = create_detector()
cap = cv2.VideoCapture(0)
timestamp = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)       # same mirror view as the main app
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp += 33
    result = detector.detect_for_video(mp_image, timestamp)

    key = cv2.waitKey(1) & 0xFF

    if result.hand_landmarks:
        landmarks = result.hand_landmarks[0]
        h, w, _ = frame.shape

        # Draw green dots so you can see the hand is detected
        for lm in landmarks:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)

        # If a label key is held, save one sample
        if key in LABELS:
            label = LABELS[key]
            row = [label] + list(normalize_landmarks(landmarks))
            with open(DATA_FILE, "a", newline="") as f:
                csv.writer(f).writerow(row)
            counts[label] += 1

    # Show instructions and counts
    y = 30
    for k, name in LABELS.items():
        cv2.putText(frame, f"{chr(k)} = {name}: {counts[name]}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y += 30
    cv2.putText(frame, "Hold a key to record. q = quit", (10, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Collect Gesture Data", frame)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
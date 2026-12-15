
import cv2

# Open laptop webcam
cap = cv2.VideoCapture(0)

# Check camera connection
if not cap.isOpened():
    print("Error: Webcam not detected!")
    exit()

print("PixelWave Webcam Started!")

while True:

    # Capture video frame
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture video")
        break

    # Flip camera horizontally
    frame = cv2.flip(frame, 1)

    # Display webcam
    cv2.imshow("PixelWave - Virtual Painter", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam
cap.release()

# Close windows
cv2.destroyAllWindows()

print("PixelWave Closed!")

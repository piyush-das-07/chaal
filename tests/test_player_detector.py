"""Test YOLO player detection on one football video frame."""

import cv2

from src.detection.player_detector import PlayerDetector

# Input video and frame to test.
VIDEO_PATH = r"C:\Users\Piyush\Downloads\psginterclip1.mp4"
FRAME_NUMBER = 275


# Open the video.
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open the video.")

# Jump directly to the selected frame.
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_NUMBER)
success, frame = cap.read()
cap.release()

if not success:
    raise RuntimeError("Could not read the selected frame.")


# Load YOLO and detect players.
detector = PlayerDetector()
detections = detector.detect(frame)


# Draw detected bounding boxes.
for detection in detections:
    x1, y1, x2, y2 = map(int, detection["bbox"])
    confidence = detection["confidence"]

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.putText(
        frame,
        f"Player: {confidence:.2f}",
        (x1, y1 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2,
    )


# Display the results.
print(f"Frame: {FRAME_NUMBER}")
print(f"Players detected: {len(detections)}")

cv2.imshow("Football AI - Player Detection", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
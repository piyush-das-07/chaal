
"""Evaluate YOLO11n detection on three different video frames."""

import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

from src.video.video_reader import VideoReader

MODEL_PATH = "models/yolo11n.pt"
VIDEO_PATH = r"C:\Users\Piyush\Downloads\psginterclip1.mp4"

# Load the model once.
model = YOLO(MODEL_PATH)

# Frames selected from different parts of the video.
frame_numbers = [50, 275, 500]

video = VideoReader(VIDEO_PATH)

for frame_number in frame_numbers:
    # Move to the selected frame.
    video.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    frame = video.read_frame()

    if frame is None:
        print(f"Could not read frame {frame_number}")
        continue

    # Detect objects using the GPU and our provisional threshold.
    results = model.predict(
        source=frame,
        device=0,
        imgsz=960,
        conf=0.15,
        verbose=False
    )

    result = results[0]

    print(
        f"Frame {frame_number}: "
        f"{len(result.boxes)} detections"
    )

    # Convert annotated frame to RGB for display.
    annotated = cv2.cvtColor(
        result.plot(),
        cv2.COLOR_BGR2RGB
    )

    plt.figure(figsize=(14, 8))
    plt.imshow(annotated)
    plt.title(f"Frame {frame_number} — Confidence 0.15")
    plt.axis("off")
    plt.show()

video.release()



"""Run BoT-SORT and save a video with compact tracking labels."""

import os

import cv2
from ultralytics import YOLO

from src.video.video_reader import VideoReader

# Model, input video and output video paths.
MODEL_PATH = "models/yolo11n.pt"
VIDEO_PATH = r"C:\Users\Piyush\Downloads\psginterclip1.mp4"
OUTPUT_PATH = "exports/player_tracking_test.mp4"

# Tracking settings.
START_FRAME = 200
NUMBER_OF_FRAMES = 120
CONFIDENCE = 0.10

# Load the YOLO model.
model = YOLO(MODEL_PATH)

# Open the source video.
video = VideoReader(VIDEO_PATH)
video.capture.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)

# Create the output folder.
os.makedirs("exports", exist_ok=True)

# Configure the MP4 video writer.
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    video.fps,
    (video.width, video.height)
)

if not writer.isOpened():
    video.release()
    raise RuntimeError("Could not create output video.")

all_track_ids = set()
frames_processed = 0

print("Starting BoT-SORT tracking...")

# Process consecutive frames while preserving player IDs.
for frame_index in range(NUMBER_OF_FRAMES):

    frame = video.read_frame()

    if frame is None:
        break

    # Detect and track players.
    results = model.track(
        source=frame,
        persist=True,
        tracker="experiments/botsort_custom.yaml",
        conf=CONFIDENCE,
        classes=[0],
        imgsz=960,
        device=0,
        verbose=False
    )

    result = results[0]

    # Collect unique tracking IDs.
    if result.boxes.id is not None:
        track_ids = result.boxes.id.int().cpu().tolist()
        all_track_ids.update(track_ids)

    # Draw smaller labels and thinner bounding boxes.
    annotated_frame = result.plot(
        font_size=0.4,
        line_width=1
    )

    # Save the annotated frame.
    writer.write(annotated_frame)
    frames_processed += 1

# Release video resources.
video.release()
writer.release()

# Print tracking statistics.
print("\nTracking completed!")
print("Frames processed:", frames_processed)
print("Unique player IDs:", len(all_track_ids))
print("Track IDs:", sorted(all_track_ids))
print("Output video:", OUTPUT_PATH)
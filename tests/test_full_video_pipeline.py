
"""Run full-video player tracking and pitch segmentation together."""

import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.pitch.pitch_segmenter import PitchSegmenter
from src.video.video_reader import VideoReader

# --------------------------------------------------
# 1. Configure models, video and processing settings
# --------------------------------------------------

PLAYER_MODEL_PATH = "models/yolo11n.pt"
PITCH_MODEL_PATH = "models/snapshot.ckpt"

VIDEO_PATH = r"C:\Users\Piyush\Downloads\psginterclip1.mp4"
OUTPUT_PATH = "exports/player_tracking_pitch.mp4"

CONFIDENCE = 0.10
IMAGE_SIZE = 960

# FullField probability thresholds.
INSIDE_THRESHOLD = 0.60
OUTSIDE_THRESHOLD = 0.40


# --------------------------------------------------
# 2. Load the AI models
# --------------------------------------------------

print("Loading player detection model...")
player_model = YOLO(PLAYER_MODEL_PATH)

print("Loading pitch segmentation model...")
pitch_model = PitchSegmenter(PITCH_MODEL_PATH)

print("Both models loaded successfully!")


# --------------------------------------------------
# 3. Open the video and prepare output
# --------------------------------------------------

video = VideoReader(VIDEO_PATH)

os.makedirs("exports", exist_ok=True)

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


# --------------------------------------------------
# 4. Initialise tracking statistics
# --------------------------------------------------

all_track_ids = set()

frames_processed = 0
inside_count = 0
outside_count = 0
uncertain_count = 0

print("\nStarting full-video processing...")


# --------------------------------------------------
# 5. Process every video frame
# --------------------------------------------------

try:

    while True:

        frame = video.read_frame()

        if frame is None:
            break

        # ------------------------------------------
        # A. Generate pitch segmentation
        # ------------------------------------------

        # Convert BGR to RGB and resize to 960 x 540.
        pitch_input = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        pitch_input = cv2.resize(
            pitch_input,
            (960, 540)
        )

        # Convert image values to the model's expected
        # range and channel format.
        pitch_input = pitch_input.astype(
            np.float32
        ) / 255.0

        pitch_input = torch.from_numpy(
            pitch_input.transpose(2, 0, 1)
        ).unsqueeze(0)

        # Predict six independent segmentation maps.
        probabilities = pitch_model.predict(pitch_input)

        # Extract the FullField probability map.
        field_probability = (
            probabilities[0, 0]
            .detach()
            .cpu()
            .numpy()
        )

        # Resize the probability map to original video size.
        field_probability = cv2.resize(
            field_probability,
            (video.width, video.height),
            interpolation=cv2.INTER_LINEAR
        )

        # Create the visible pitch mask.
        pitch_mask = (
            field_probability >= 0.50
        ).astype(np.uint8)

        # ------------------------------------------
        # B. Overlay the detected pitch
        # ------------------------------------------

        annotated_frame = frame.copy()

        pitch_overlay = annotated_frame.copy()

        pitch_overlay[pitch_mask == 1] = (
            0, 180, 0
        )

        annotated_frame = cv2.addWeighted(
            annotated_frame,
            0.82,
            pitch_overlay,
            0.18,
            0
        )

        # Draw the detected pitch boundary.
        contours, _ = cv2.findContours(
            pitch_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            annotated_frame,
            contours,
            -1,
            (0, 255, 0),
            2
        )

        # ------------------------------------------
        # C. Detect and track players using YOLO
        # ------------------------------------------

        results = player_model.track(
            source=frame,
            persist=True,
            tracker="experiments/botsort_custom.yaml",
            conf=CONFIDENCE,
            classes=[0],
            imgsz=IMAGE_SIZE,
            device=0,
            verbose=False
        )

        result = results[0]

        # ------------------------------------------
        # D. Check each player's pitch position
        # ------------------------------------------

        if result.boxes is not None and len(result.boxes) > 0:

            boxes = result.boxes.xyxy.cpu().numpy()

            if result.boxes.id is not None:
                track_ids = (
                    result.boxes.id.int().cpu().tolist()
                )
            else:
                track_ids = [None] * len(boxes)

            for box, track_id in zip(boxes, track_ids):

                x1, y1, x2, y2 = map(int, box)

                # The bottom-centre point approximates
                # where the player's feet touch the ground.
                foot_x = int((x1 + x2) / 2)
                foot_y = y2 - 1

                # Keep the sampling point inside the image.
                foot_x = np.clip(
                    foot_x, 0, video.width - 1
                )

                foot_y = np.clip(
                    foot_y, 0, video.height - 1
                )

                # Read the FullField probability at the feet.
                probability = float(
                    field_probability[foot_y, foot_x]
                )

                # Classify the player's pitch position.
                if probability >= INSIDE_THRESHOLD:

                    status = "INSIDE"
                    colour = (0, 255, 0)
                    inside_count += 1

                elif probability < OUTSIDE_THRESHOLD:

                    status = "OUTSIDE"
                    colour = (0, 0, 255)
                    outside_count += 1

                else:

                    status = "UNCERTAIN"
                    colour = (0, 255, 255)
                    uncertain_count += 1

                # Record persistent tracking IDs.
                if track_id is not None:
                    all_track_ids.add(track_id)
                    player_label = f"ID {track_id}"
                else:
                    player_label = "ID ?"

                # Draw player bounding box.
                cv2.rectangle(
                    annotated_frame,
                    (x1, y1),
                    (x2, y2),
                    colour,
                    2
                )

                # Draw the estimated foot position.
                cv2.circle(
                    annotated_frame,
                    (foot_x, foot_y),
                    4,
                    colour,
                    -1
                )

                # Draw tracking ID and pitch status.
                label = f"{player_label} | {status}"

                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    colour,
                    2
                )

        # ------------------------------------------
        # E. Save the annotated frame
        # ------------------------------------------

        writer.write(annotated_frame)

        frames_processed += 1

        if frames_processed % 50 == 0:
            print(
                f"Processed {frames_processed}/"
                f"{video.frame_count} frames"
            )

finally:

    # Release resources even if processing fails.
    video.release()
    writer.release()


# --------------------------------------------------
# 6. Display final processing statistics
# --------------------------------------------------

print("\nFull-video processing completed!")

print("Frames processed:", frames_processed)
print("Unique player IDs:", len(all_track_ids))

print("\nPlayer position classifications:")
print("Inside:", inside_count)
print("Outside:", outside_count)
print("Uncertain:", uncertain_count)

print("\nTrack IDs:", sorted(all_track_ids))

print("\nOutput video:", OUTPUT_PATH)


"""Run full-video tracking, pitch filtering and team assignment."""

import csv
import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.pitch.pitch_segmenter import PitchSegmenter
from src.teams.jersey_features import JerseyFeatureExtractor
from src.teams.team_assigner import TeamAssigner
from src.video.video_reader import VideoReader

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PLAYER_MODEL_PATH = "models/yolo11n.pt"
PITCH_MODEL_PATH = "models/snapshot.ckpt"

VIDEO_PATH = r"C:\Users\Piyush\Downloads\psginterclip1.mp4"

BASE_VIDEO = "exports/player_tracking_pitch_base.mp4"
OUTPUT_VIDEO = "exports/player_tracking_teams.mp4"

FEATURES_FILE = "exports/player_jersey_features.npz"
ASSIGNMENTS_FILE = "exports/player_team_assignments.csv"

CONFIDENCE = 0.10
IMAGE_SIZE = 960

INSIDE_THRESHOLD = 0.60
OUTSIDE_THRESHOLD = 0.40


# --------------------------------------------------
# 2. Load models and team components
# --------------------------------------------------

print("Loading models...")

player_model = YOLO(PLAYER_MODEL_PATH)
pitch_model = PitchSegmenter(PITCH_MODEL_PATH)

feature_extractor = JerseyFeatureExtractor()
team_assigner = TeamAssigner()

print("Models loaded successfully!")


# --------------------------------------------------
# 3. Open video and prepare first-pass output
# --------------------------------------------------

video = VideoReader(VIDEO_PATH)

os.makedirs("exports", exist_ok=True)

video_fps = video.fps
video_width = video.width
video_height = video.height
total_frames = video.frame_count

writer = cv2.VideoWriter(
    BASE_VIDEO,
    cv2.VideoWriter_fourcc(*"mp4v"),
    video_fps,
    (video_width, video_height)
)

if not writer.isOpened():
    video.release()
    raise RuntimeError("Could not create intermediate video.")

frame_records = []

all_track_ids = set()
frames_processed = 0

inside_count = 0
outside_count = 0
uncertain_count = 0


# --------------------------------------------------
# 4. First pass: tracking and jersey feature extraction
# --------------------------------------------------

print("\nStarting tracking and jersey extraction...")

try:

    while True:

        frame = video.read_frame()

        if frame is None:
            break

        # A. Generate pitch segmentation.
        pitch_input = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        pitch_input = cv2.resize(
            pitch_input,
            (960, 540)
        )

        pitch_input = pitch_input.astype(
            np.float32
        ) / 255.0

        pitch_tensor = torch.from_numpy(
            pitch_input.transpose(2, 0, 1)
        ).unsqueeze(0)

        probabilities = pitch_model.predict(pitch_tensor)

        field_probability = (
            probabilities[0, 0]
            .detach()
            .cpu()
            .numpy()
        )

        field_probability = cv2.resize(
            field_probability,
            (video_width, video_height),
            interpolation=cv2.INTER_LINEAR
        )

        # B. Run YOLO and BoT-SORT.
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

        current_frame_records = []

        if result.boxes is not None and len(result.boxes) > 0:

            boxes = result.boxes.xyxy.cpu().numpy()

            if result.boxes.id is not None:
                track_ids = result.boxes.id.int().cpu().tolist()
            else:
                track_ids = [None] * len(boxes)

            for box, track_id in zip(boxes, track_ids):

                x1, y1, x2, y2 = map(int, box)

                foot_x = int((x1 + x2) / 2)
                foot_y = y2 - 1

                foot_x = int(np.clip(
                    foot_x, 0, video_width - 1
                ))

                foot_y = int(np.clip(
                    foot_y, 0, video_height - 1
                ))

                probability = float(
                    field_probability[foot_y, foot_x]
                )

                if probability >= INSIDE_THRESHOLD:
                    status = "INSIDE"
                    inside_count += 1

                elif probability < OUTSIDE_THRESHOLD:
                    status = "OUTSIDE"
                    outside_count += 1

                else:
                    status = "UNCERTAIN"
                    uncertain_count += 1

                # Extract jersey colours only for inside-pitch players.
                if track_id is not None:

                    all_track_ids.add(track_id)

                    if status == "INSIDE":

                        features = feature_extractor.extract(
                            frame,
                            box
                        )

                        team_assigner.add_player_features(
                            track_id,
                            features
                        )

                current_frame_records.append({
                    "box": box.tolist(),
                    "track_id": track_id,
                    "status": status
                })

        frame_records.append(current_frame_records)

        # C. Save pitch overlay as an intermediate video.
        pitch_mask = (
            field_probability >= 0.50
        ).astype(np.uint8)

        annotated_frame = frame.copy()
        overlay = frame.copy()

        overlay[pitch_mask == 1] = (0, 180, 0)

        annotated_frame = cv2.addWeighted(
            annotated_frame,
            0.82,
            overlay,
            0.18,
            0
        )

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

        writer.write(annotated_frame)

        frames_processed += 1

        if frames_processed % 50 == 0:
            print(
                f"Processed {frames_processed}/"
                f"{total_frames} frames"
            )

finally:
    video.release()
    writer.release()


# --------------------------------------------------
# 5. Fit K-means and export player features
# --------------------------------------------------

print("\nAssigning players to teams...")

try:

    player_teams = team_assigner.fit_teams(
        minimum_samples=5
    )

    print("K-means clustering completed!")

except ValueError as error:

    player_teams = {}

    print("Team clustering could not be completed:", error)


# Return a reliable status for each tracking ID.
def get_player_status(track_id):

    if not team_assigner.classifier.is_fitted:
        return "UNASSIGNED"

    return team_assigner.get_status(track_id)


# Save aggregated jersey features.
feature_ids = list(
    team_assigner.player_average_features.keys()
)

if feature_ids:

    feature_matrix = np.stack([
        team_assigner.player_average_features[track_id]
        for track_id in feature_ids
    ])

    # Labels: 0 = Team 1, 1 = Team 2,
    # -2 = Unknown, -1 = Unassigned.
    status_codes = {
        "TEAM_1": 0,
        "TEAM_2": 1,
        "UNKNOWN": -2,
        "UNASSIGNED": -1
    }

    team_labels = np.array([
        status_codes[get_player_status(track_id)]
        for track_id in feature_ids
    ], dtype=np.int32)

    np.savez_compressed(
        FEATURES_FILE,
        track_ids=np.array(feature_ids, dtype=np.int32),
        features=feature_matrix,
        team_labels=team_labels
    )

    print("\nJersey features saved:", FEATURES_FILE)
    print("Saved player feature records:", len(feature_ids))

else:
    print("\nNo eligible jersey features were available to export.")


# Save a readable CSV of player team assignments.
with open(
    ASSIGNMENTS_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    csv_writer = csv.writer(csv_file)

    csv_writer.writerow(["track_id", "team"])

    for track_id in sorted(all_track_ids):

        player_status = get_player_status(track_id)

        csv_writer.writerow([
            track_id,
            player_status
        ])

print("Team assignments saved:", ASSIGNMENTS_FILE)


# --------------------------------------------------
# 6. Second pass: draw team assignments
# --------------------------------------------------

print("\nCreating final team video...")

base_capture = cv2.VideoCapture(BASE_VIDEO)

if not base_capture.isOpened():
    raise RuntimeError("Could not open intermediate video.")

final_writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*"mp4v"),
    video_fps,
    (video_width, video_height)
)

if not final_writer.isOpened():
    base_capture.release()
    raise RuntimeError("Could not create final output video.")

try:

    for frame_index, records in enumerate(frame_records):

        success, frame = base_capture.read()

        if not success:
            break

        for record in records:

            x1, y1, x2, y2 = map(
                int, record["box"]
            )

            track_id = record["track_id"]
            pitch_status = record["status"]

            player_status = (
                get_player_status(track_id)
                if track_id is not None
                else "UNASSIGNED"
            )

            # Assign colours according to team classification.
            if player_status == "TEAM_1":
                colour = (255, 100, 0)
                team_label = "TEAM 1"

            elif player_status == "TEAM_2":
                colour = (0, 165, 255)
                team_label = "TEAM 2"

            elif player_status == "UNKNOWN":
                colour = (180, 180, 180)
                team_label = "UNKNOWN"

            else:
                colour = (180, 180, 180)
                team_label = "UNASSIGNED"

            # Pitch status takes visual priority.
            if pitch_status == "OUTSIDE":
                colour = (0, 0, 255)

            elif pitch_status == "UNCERTAIN":
                colour = (0, 255, 255)

            player_label = (
                f"ID {track_id}"
                if track_id is not None
                else "ID ?"
            )

            label = (
                f"{player_label} | "
                f"{team_label} | "
                f"{pitch_status}"
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                colour,
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                colour,
                2
            )

        final_writer.write(frame)

finally:
    base_capture.release()
    final_writer.release()


# --------------------------------------------------
# 7. Print results
# --------------------------------------------------

team_1_count = sum(
    status == "TEAM_1"
    for status in (
        get_player_status(track_id)
        for track_id in all_track_ids
    )
)

team_2_count = sum(
    status == "TEAM_2"
    for status in (
        get_player_status(track_id)
        for track_id in all_track_ids
    )
)

unknown_count = sum(
    get_player_status(track_id) == "UNKNOWN"
    for track_id in all_track_ids
)

unassigned_count = sum(
    get_player_status(track_id) == "UNASSIGNED"
    for track_id in all_track_ids
)

print("\nFULL VIDEO TEAM PROCESSING COMPLETED!")

print("Frames processed:", frames_processed)
print("Unique tracking IDs:", len(all_track_ids))

print("\nTeam assignments:")
print("Team 1:", team_1_count)
print("Team 2:", team_2_count)
print("Unknown:", unknown_count)
print("Unassigned:", unassigned_count)

print("\nPitch classifications:")
print("Inside:", inside_count)
print("Outside:", outside_count)
print("Uncertain:", uncertain_count)

print("\nTeam 1 tracking IDs:", [
    track_id for track_id in sorted(all_track_ids)
    if get_player_status(track_id) == "TEAM_1"
])

print("\nTeam 2 tracking IDs:", [
    track_id for track_id in sorted(all_track_ids)
    if get_player_status(track_id) == "TEAM_2"
])

print("\nUnknown tracking IDs:", [
    track_id for track_id in sorted(all_track_ids)
    if get_player_status(track_id) == "UNKNOWN"
])

print("\nOutput video:", OUTPUT_VIDEO)
print("Feature export:", FEATURES_FILE)
print("Assignment export:", ASSIGNMENTS_FILE)

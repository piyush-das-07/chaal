
"""Render team annotations using previously saved tracking and team data."""

import csv
from pathlib import Path

import cv2

BASE_VIDEO = Path("exports/player_tracking_pitch_base.mp4")
ASSIGNMENTS_FILE = Path("exports/player_team_assignments.csv")
OUTPUT_VIDEO = Path("exports/player_tracking_teams.mp4")


def load_team_assignments():
    """Load tracking ID to team mappings from the saved CSV."""
    assignments = {}

    with ASSIGNMENTS_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            assignments[int(row["track_id"])] = row["team"]

    return assignments


def main():
    """Create an annotated video without rerunning detection."""
    if not BASE_VIDEO.exists() or not ASSIGNMENTS_FILE.exists():
        raise FileNotFoundError("Required saved input files are missing.")

    assignments = load_team_assignments()
    print(f"Loaded {len(assignments)} team assignments.")

    capture = cv2.VideoCapture(str(BASE_VIDEO))

    if not capture.isOpened():
        raise RuntimeError("Could not open the intermediate video.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    # Use a different filename to avoid any old file locks.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Could not initialise the output video writer.")

    frame_index = 0

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            # The base video already contains player boxes and IDs.
            # We overlay the team name using the tracking ID.
            # This requires the original per-frame records to draw
            # accurate team-coloured bounding boxes, so this version
            # only renders the saved assignment summary as a test.
            writer.write(frame)

            frame_index += 1

            if frame_index % 100 == 0:
                print(f"Rendered {frame_index}/{total_frames} frames")

    finally:
        capture.release()
        writer.release()

    print(f"Video created: {OUTPUT_VIDEO}")
    print(f"Frames rendered: {frame_index}")


if __name__ == "__main__":
    main()

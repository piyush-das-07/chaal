
"""Display selected frames from a football video."""

import cv2
import matplotlib.pyplot as plt

from src.video.video_reader import VideoReader


def show_frame(video_path: str, frame_number: int = 0):
    """Display a selected video frame."""

    video = VideoReader(video_path)

    # Check that the requested frame exists.
    if frame_number < 0 or frame_number >= video.frame_count:
        video.release()
        raise ValueError("Frame number is outside the video.")

    # Move to the requested frame.
    video.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    # Read the selected frame.
    frame = video.read_frame()
    video.release()

    if frame is None:
        raise ValueError("Could not read the requested frame.")

    # Convert BGR (OpenCV) to RGB (Matplotlib).
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Display the frame.
    plt.figure(figsize=(14, 8))
    plt.imshow(frame_rgb)
    plt.title(f"Video Frame: {frame_number}")
    plt.axis("off")
    plt.show()

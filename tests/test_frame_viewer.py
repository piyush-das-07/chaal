"""Test the frame viewer on our PSG vs Inter clip."""

from src.video.frame_viewer import show_frame

# Path to our development video.
VIDEO_PATH = r"C:\Users\Piyush\Downloads\psginterclip1.mp4"

# Display frame 100.
show_frame(VIDEO_PATH, frame_number=100)
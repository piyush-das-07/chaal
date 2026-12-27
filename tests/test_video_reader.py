
"""Test the VideoReader using our PSG vs Inter clip."""

from src.video.video_reader import VideoReader

# Location of our development video.
VIDEO_PATH = r"C:\Users\Piyush\Downloads\psginterclip1.mp4"

# Open the video and inspect its properties.
video = VideoReader(VIDEO_PATH)

print("Video opened successfully!")
print("Resolution:", video.width, "x", video.height)
print("FPS:", video.fps)
print("Total frames:", video.frame_count)
print("Duration:", round(video.duration_seconds, 2), "seconds")

# Read one frame to verify extraction.
frame = video.read_frame()

if frame is not None:
    print("First frame shape:", frame.shape)
else:
    print("Could not read the first frame.")

# Release video resources.
video.release()

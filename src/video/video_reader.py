
"""Read video files and expose their basic properties."""

import cv2


class VideoReader:
    """Open a video and provide access to its frames and metadata."""

    def __init__(self, video_path: str):
        # Open the video using OpenCV.
        self.video_path = video_path
        self.capture = cv2.VideoCapture(video_path)

        # Reject files that OpenCV cannot open.
        if not self.capture.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        # Read basic video properties.
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(
            self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )
        self.width = int(
            self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )
        self.height = int(
            self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

    @property
    def duration_seconds(self) -> float:
        """Calculate video duration in seconds."""
        if self.fps <= 0:
            return 0.0

        return self.frame_count / self.fps

    def read_frame(self):
        """Read and return the next frame."""
        success, frame = self.capture.read()

        if not success:
            return None

        return frame

    def release(self):
        """Release the video file and its resources."""
        self.capture.release()

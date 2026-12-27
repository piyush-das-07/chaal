
"""Extract robust jersey colour features from player detections."""

import cv2
import numpy as np


class JerseyFeatureExtractor:
    """Extract representative jersey colours from player bounding boxes."""

    def __init__(self):
        # Define the upper-body region inside a player bounding box.
        self.top_ratio = 0.15
        self.bottom_ratio = 0.55
        self.side_ratio = 0.20

    def extract(self, frame, box):
        """Extract HSV and LAB colour features from a player."""

        height, width = frame.shape[:2]

        x1, y1, x2, y2 = map(int, box)

        # Keep the bounding box inside the image.
        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height))

        box_width = x2 - x1
        box_height = y2 - y1

        if box_width < 10 or box_height < 20:
            return None

        # Focus on the central upper-body region.
        torso_y1 = y1 + int(box_height * self.top_ratio)
        torso_y2 = y1 + int(box_height * self.bottom_ratio)

        torso_x1 = x1 + int(box_width * self.side_ratio)
        torso_x2 = x2 - int(box_width * self.side_ratio)

        torso = frame[
            torso_y1:torso_y2,
            torso_x1:torso_x2
        ]

        if torso.size == 0:
            return None

        # Convert the torso crop into HSV and LAB.
        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB)

        # Exclude very dark and very bright pixels.
        # These often represent shadows, highlights or background.
        valid_mask = (
            (hsv[:, :, 2] > 30) &
            (hsv[:, :, 2] < 245)
        )

        if np.count_nonzero(valid_mask) < 20:
            return None

        # Calculate median colour values.
        hsv_median = np.median(
            hsv[valid_mask],
            axis=0
        )

        lab_median = np.median(
            lab[valid_mask],
            axis=0
        )

        # Combine HSV and LAB into one feature vector.
        features = np.concatenate([
            hsv_median,
            lab_median
        ]).astype(np.float32)

        return features

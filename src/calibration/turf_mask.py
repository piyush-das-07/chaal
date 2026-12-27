"""Optional feature mask for testing motion around visible green turf."""

import cv2
import numpy as np


def turf_feature_mask(frame: np.ndarray) -> np.ndarray:
    """Allow ORB keypoints on green turf and nearby painted markings."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (28, 45, 35), (95, 255, 255))
    # Close thin interruptions so white pitch paint remains eligible.
    radius = max(1, round(min(frame.shape[:2]) * 0.006))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)

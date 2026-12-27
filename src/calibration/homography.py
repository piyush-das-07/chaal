
"""Map video image coordinates to real-world football pitch coordinates."""

import cv2
import numpy as np


class HomographyTransformer:
    """Calculate and apply a homography between image and pitch coordinates."""

    def __init__(self):
        # The transformation matrix is calculated when calibration points are supplied.
        self.matrix = None
        self.inverse_matrix = None

    def calibrate(self, image_points, pitch_points):
        """Calculate the transformation using matching image and pitch points."""

        # Convert coordinates into NumPy arrays.
        image_points = np.asarray(image_points, dtype=np.float32)
        pitch_points = np.asarray(pitch_points, dtype=np.float32)

        # Check that both sets contain matching 2D points.
        if image_points.ndim != 2 or image_points.shape[1] != 2:
            raise ValueError("Image points must have shape (N, 2).")

        if pitch_points.ndim != 2 or pitch_points.shape[1] != 2:
            raise ValueError("Pitch points must have shape (N, 2).")

        if len(image_points) != len(pitch_points):
            raise ValueError("Both point sets must contain the same number of points.")

        if len(image_points) < 4:
            raise ValueError("At least four matching points are required.")

        if not np.isfinite(image_points).all() or not np.isfinite(pitch_points).all():
            raise ValueError("Coordinates must contain only finite values.")
        for points in (image_points, pitch_points):
            if len(np.unique(points, axis=0)) != len(points):
                raise ValueError("Calibration points must be distinct.")
            centered = points.astype(np.float64) - points.mean(axis=0)
            if np.linalg.matrix_rank(centered) < 2:
                raise ValueError("Calibration landmarks must span a plane, with non-collinear points.")

        # Estimate the transformation while rejecting inconsistent point matches.
        matrix, inliers = cv2.findHomography(
            image_points,
            pitch_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0
        )

        if matrix is None:
            raise ValueError("Could not calculate a homography.")

        # Store the forward and reverse transformations.
        if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
            raise ValueError("Calibration produced a singular or non-finite homography.")
        inverse = np.linalg.inv(matrix)
        self.matrix = matrix
        self.inverse_matrix = inverse

        return inliers

    def transform_points(self, points):
        """Convert image pixel coordinates into pitch coordinates in metres."""

        if self.matrix is None:
            raise ValueError("Calibrate the transformer before transforming points.")

        points = np.asarray(points, dtype=np.float32)

        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("Points must have shape (N, 2).")

        if not np.isfinite(points).all():
            raise ValueError("Coordinates must contain only finite values.")

        # OpenCV applies the perspective transformation.
        transformed = cv2.perspectiveTransform(
            points.reshape(-1, 1, 2),
            self.matrix
        )

        return transformed.reshape(-1, 2)

    def transform_point(self, point):
        """Convert one image point into pitch coordinates."""

        return self.transform_points([point])[0]

    def inverse_transform_point(self, point):
        """Convert one pitch coordinate back into image pixel coordinates."""

        if self.inverse_matrix is None:
            raise ValueError("Calibrate the transformer before transforming points.")

        point = np.asarray(point, dtype=np.float32)

        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("Point must contain two finite coordinates.")

        transformed = cv2.perspectiveTransform(
            point.reshape(1, 1, 2),
            self.inverse_matrix
        )

        return transformed.reshape(2)

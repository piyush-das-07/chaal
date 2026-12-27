
"""Calibrate a video camera view against known football pitch landmarks."""

import numpy as np

from src.calibration.homography import HomographyTransformer
from src.calibration.pitch_geometry import SoccerPitch


class CameraCalibrator:
    """Connect image landmarks to real-world football pitch coordinates."""

    def __init__(self, pitch=None):
        # Use the standard pitch unless custom dimensions are supplied.
        self.pitch = pitch or SoccerPitch()

        # Create the image-to-pitch transformation.
        self.transformer = HomographyTransformer()

        # Store calibration quality information.
        self.inlier_count = 0
        self.inlier_ratio = 0.0
        self.mean_error = None

    def calibrate(self, image_points, landmark_names):
        """Calculate a homography from named pitch landmarks in an image."""

        # Ensure every image point has a corresponding landmark name.
        if len(image_points) != len(landmark_names):
            raise ValueError(
                "Each image point must have a matching landmark name."
            )

        if len(set(landmark_names)) != len(landmark_names):
            raise ValueError("Landmark names must not be duplicated.")

        # Retrieve the real-world coordinates of the named landmarks.
        try:
            pitch_points = [
                self.pitch.point_dict[name]
                for name in landmark_names
            ]
        except KeyError as error:
            raise ValueError(
                f"Unknown pitch landmark: {error.args[0]}"
            ) from error

        # Calculate the image-to-pitch transformation.
        inliers = self.transformer.calibrate(
            image_points,
            pitch_points
        )

        # Measure how many landmark matches RANSAC accepted.
        inlier_mask = inliers.ravel().astype(bool)
        self.inlier_count = int(inlier_mask.sum())
        self.inlier_ratio = self.inlier_count / len(image_points)

        if self.inlier_count < 4 or self.inlier_ratio < 0.5:
            self.transformer.matrix = None
            self.transformer.inverse_matrix = None

            raise ValueError(
                "Calibration quality is too low. "
                "Check the landmark matches."
            )

        # Calculate the average error for accepted landmark matches.
        projected_points = self.transformer.transform_points(
            image_points
        )

        actual_points = np.asarray(pitch_points, dtype=np.float32)

        errors = np.linalg.norm(
            projected_points - actual_points,
            axis=1
        )

        self.mean_error = float(errors[inlier_mask].mean())

        return {
            "inliers": self.inlier_count,
            "total_points": len(image_points),
            "inlier_ratio": self.inlier_ratio,
            "mean_error_metres": self.mean_error,
        }

    def transform_points(self, image_points):
        """Convert multiple image positions into pitch coordinates."""

        return self.transformer.transform_points(image_points)

    def transform_point(self, image_point):
        """Convert one image position into pitch coordinates."""

        return self.transformer.transform_point(image_point)

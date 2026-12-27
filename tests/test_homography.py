
"""Test image-to-pitch homography transformation."""

import numpy as np

from src.calibration.homography import HomographyTransformer
from src.calibration.pitch_geometry import SoccerPitch

# Create a standard football pitch.
pitch = SoccerPitch()

# Define four image points (pixels).
image_points = np.array([
    [100, 100],
    [900, 100],
    [900, 500],
    [100, 500]
], dtype=np.float32)

# Match them to the four pitch corners (metres).
pitch_points = np.array([
    pitch.point_dict["top_left_corner"],
    pitch.point_dict["top_right_corner"],
    pitch.point_dict["bottom_right_corner"],
    pitch.point_dict["bottom_left_corner"]
], dtype=np.float32)

# Calculate the homography.
transformer = HomographyTransformer()
inliers = transformer.calibrate(image_points, pitch_points)

print("Homography calculated successfully!")
print("Transformation matrix:")
print(transformer.matrix)

# Transform the centre of the image.
image_centre = [500, 300]
pitch_centre = transformer.transform_point(image_centre)

print("\nImage centre:", image_centre)
print("Mapped pitch position:", pitch_centre)

# Convert the result back into image coordinates.
recovered_point = transformer.inverse_transform_point(pitch_centre)

print("\nRecovered image position:", recovered_point)
print("RANSAC inliers:", int(inliers.sum()), "/", len(image_points))

# Verify that the transformation is accurate.
assert np.allclose(pitch_centre, [0, 0], atol=0.01)
assert np.allclose(recovered_point, image_centre, atol=0.01)

print("\nAll homography tests passed!")

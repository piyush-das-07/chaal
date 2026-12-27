
"""Test camera calibration using synthetic football pitch landmarks."""

import numpy as np

from src.calibration.camera_calibrator import CameraCalibrator
from src.calibration.pitch_geometry import SoccerPitch

# Create a standard football pitch and its calibrator.
pitch = SoccerPitch()
calibrator = CameraCalibrator(pitch)

# Simulate four pitch corners in a 1000 x 600 image.
image_points = np.array([
    [100, 100],
    [900, 100],
    [900, 500],
    [100, 500]
], dtype=np.float32)

# Identify what each image point represents on the pitch.
landmark_names = [
    "top_left_corner",
    "top_right_corner",
    "bottom_right_corner",
    "bottom_left_corner"
]

# Calibrate the camera view.
quality = calibrator.calibrate(
    image_points,
    landmark_names
)

print("Camera calibration successful!")
print("\nCalibration quality:")

for name, value in quality.items():
    print(f"{name}: {value}")

# Check that the image centre maps to the pitch centre.
image_centre = [500, 300]
pitch_position = calibrator.transform_point(image_centre)

print("\nImage centre:", image_centre)
print("Mapped pitch position:", pitch_position)

assert np.allclose(pitch_position, [0, 0], atol=0.01)
assert quality["inliers"] == 4

print("\nAll camera calibration tests passed!")

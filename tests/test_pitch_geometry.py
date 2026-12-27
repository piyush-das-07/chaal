
"""Test default and user-configurable football pitch dimensions."""

from src.calibration.pitch_geometry import SoccerPitch

# Test the default pitch dimensions.
default_pitch = SoccerPitch()

print("DEFAULT PITCH")
print("Length:", default_pitch.LENGTH, "m")
print("Width:", default_pitch.WIDTH, "m")
print("Centre:", default_pitch.point_dict["center"])

# Test custom user-provided dimensions.
custom_pitch = SoccerPitch(length=100, width=64)

print("\nCUSTOM PITCH")
print("Length:", custom_pitch.LENGTH, "m")
print("Width:", custom_pitch.WIDTH, "m")
print("Centre:", custom_pitch.point_dict["center"])

# Display the custom pitch corner coordinates.
print("\nCustom pitch corners:")

for name in [
    "top_left_corner",
    "top_right_corner",
    "bottom_left_corner",
    "bottom_right_corner",
]:
    print(name, ":", custom_pitch.point_dict[name])

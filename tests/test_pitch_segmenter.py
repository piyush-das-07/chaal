
"""Test loading the SoccerNet pitch segmentation model."""

from src.pitch.pitch_segmenter import PitchSegmenter

# Load the trained pitch segmentation model.
segmenter = PitchSegmenter()

# Display model information.
print("Pitch segmentation model loaded successfully!")
print("Device:", segmenter.device)
print("Classes:", segmenter.class_names)


"""Test SoccerNet pitch segmentation on a real video frame."""

import cv2
import matplotlib.pyplot as plt
import torch

from src.pitch.pitch_segmenter import PitchSegmenter
from src.video.video_reader import VideoReader

# Load the video and segmentation model.
video = VideoReader(r"C:\Users\Piyush\Downloads\psginterclip1.mp4")
segmenter = PitchSegmenter()

# Read frame 275 for the first segmentation test.
video.capture.set(cv2.CAP_PROP_POS_FRAMES, 275)
frame = video.read_frame()
video.release()

# Resize and convert the frame for model input.
resized = cv2.resize(frame, (960, 540))
rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

# Convert image pixels into a PyTorch tensor.
image_tensor = torch.from_numpy(rgb).float() / 255.0
image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)



# Generate the pitch segmentation probabilities.
probabilities = segmenter.predict(image_tensor)
# Visualise all six SoccerNet segmentation channels.
class_names = segmenter.class_names
probability_maps = probabilities[0].cpu().numpy()

plt.figure(figsize=(16, 9))

for index, class_name in enumerate(class_names):
    plt.subplot(2, 3, index + 1)
    plt.imshow(
        probability_maps[index],
        cmap="viridis",
        vmin=0,
        vmax=1
    )
    plt.title(class_name)
    plt.axis("off")

plt.tight_layout()
plt.show()

# Extract the FullField probability map.
pitch_mask = probabilities[0, 0].cpu().numpy()
pitch_mask = cv2.resize(pitch_mask, (frame.shape[1], frame.shape[0]))

# Create a visual overlay of the predicted pitch.

# Create a visual overlay of the predicted pitch.
overlay = frame.copy()

green = (0, 255, 0)
mask = pitch_mask >= 0.5

overlay[mask] = (
    0.5 * overlay[mask].astype("float32")
    + 0.5 * __import__("numpy").array(green, dtype="float32")
).astype("uint8")


# Display the original frame and segmentation result.
plt.figure(figsize=(15, 7))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
plt.title("Original Frame")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.title("Predicted Pitch Mask")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Pitch prediction completed!")
print("Mean pitch probability:", round(float(pitch_mask.mean()), 3))

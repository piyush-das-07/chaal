
"""Reconstruct SoccerNet DeepLabV3 and test pitch segmentation."""

import cv2
import matplotlib.pyplot as plt
import torch
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.transforms.functional import resize

from src.video.video_reader import VideoReader

CHECKPOINT_PATH = "models/snapshot.ckpt"
VIDEO_PATH = r"C:\Users\Piyush\Downloads\psginterclip1.mp4"

CLASS_NAMES = [
    "FullField",
    "CircleCentral",
    "BigRect",
    "CircleSide",
    "SmallRect",
    "Goal"
]

# Select GPU when available.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the saved checkpoint.
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

# Recreate the original DeepLabV3 architecture.
model = deeplabv3_resnet50(
    weights=None,
    weights_backbone=None,
    num_classes=6
)

# Remove the Lightning wrapper prefix from parameter names.
state_dict = {
    key.removeprefix("model."): value
    for key, value in checkpoint["state_dict"].items()
}

# Restore all learned parameters.
model.load_state_dict(state_dict, strict=True)
model.to(device)
model.eval()

print("Pitch model loaded successfully!")
print("Device:", device)

# Read one football frame.
video = VideoReader(VIDEO_PATH)
video.capture.set(cv2.CAP_PROP_POS_FRAMES, 275)
frame = video.read_frame()
video.release()

if frame is None:
    raise RuntimeError("Could not read the selected frame.")

# Convert BGR to RGB and resize to the training resolution.
frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
image = torch.from_numpy(frame_rgb).permute(2, 0, 1)
image = resize(image, [540, 960])
image = image.float().div(255.0).unsqueeze(0).to(device)

# Predict the six segmentation channels.
with torch.inference_mode():
    output = model(image)["out"]
    probabilities = torch.sigmoid(output)[0].cpu().numpy()

# Display the original image and FullField probability.
pitch_probability = probabilities[0]

print("\nSegmentation output:", tuple(output.shape))
print("FullField average probability:", round(
    float(pitch_probability.mean()), 4
))

plt.figure(figsize=(14, 7))
plt.subplot(1, 2, 1)
plt.imshow(frame_rgb)
plt.title("Original Frame")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(pitch_probability, cmap="viridis", vmin=0, vmax=1)
plt.title("Predicted FullField Probability")
plt.axis("off")

plt.tight_layout()
plt.show()

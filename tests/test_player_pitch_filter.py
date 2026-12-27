
"""Combine YOLO player detection with SoccerNet pitch segmentation."""

import cv2
import matplotlib.pyplot as plt
import torch
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.transforms.functional import resize
from ultralytics import YOLO

from src.video.video_reader import VideoReader

# Model and video paths.
YOLO_PATH = "models/yolo11n.pt"
PITCH_PATH = "models/snapshot.ckpt"
VIDEO_PATH = r"C:\Users\Piyush\Downloads\psginterclip1.mp4"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the player detector.
yolo = YOLO(YOLO_PATH)

# Reconstruct the pitch segmentation model.
checkpoint = torch.load(
    PITCH_PATH,
    map_location="cpu",
    weights_only=False
)

pitch_model = deeplabv3_resnet50(
    weights=None,
    weights_backbone=None,
    num_classes=6
)

state_dict = {
    key.removeprefix("model."): value
    for key, value in checkpoint["state_dict"].items()
}

pitch_model.load_state_dict(state_dict, strict=True)
pitch_model.to(device)
pitch_model.eval()

# Read the test frame.
video = VideoReader(VIDEO_PATH)
video.capture.set(cv2.CAP_PROP_POS_FRAMES, 275)
frame = video.read_frame()
video.release()

if frame is None:
    raise RuntimeError("Could not read frame.")

height, width = frame.shape[:2]

# Run YOLO player detection.
yolo_result = yolo.predict(
    frame,
    device=0,
    imgsz=960,
    conf=0.10,
    classes=[0],
    verbose=False
)[0]

# Prepare the frame for pitch segmentation.
frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
image = torch.from_numpy(frame_rgb).permute(2, 0, 1)
image = resize(image, [540, 960])
image = image.float().div(255.0).unsqueeze(0).to(device)

# Predict pitch probabilities.
with torch.inference_mode():
    output = pitch_model(image)["out"]
    probabilities = torch.sigmoid(output)[0, 0].cpu().numpy()

# Resize the pitch probability map to original frame size.
pitch_probability = cv2.resize(
    probabilities,
    (width, height),
    interpolation=cv2.INTER_LINEAR
)

# Keep only confident pitch pixels.
pitch_mask = pitch_probability >= 0.50

# Draw detections according to their foot positions.
visual = frame.copy()

inside_count = 0
outside_count = 0
uncertain_count = 0

for box in yolo_result.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

    # Estimate foot position using the bottom-centre of the box.
    foot_x = int((x1 + x2) / 2)
    foot_y = min(y2 - 1, height - 1)

    # Check pitch probability at the foot position.
    probability = float(pitch_probability[foot_y, foot_x])

    if probability >= 0.60:
        color = (0, 255, 0)
        inside_count += 1
        status = "Inside"
    elif probability < 0.40:
        color = (0, 0, 255)
        outside_count += 1
        status = "Outside"
    else:
        color = (0, 255, 255)
        uncertain_count += 1
        status = "Uncertain"

    cv2.rectangle(visual, (x1, y1), (x2, y2), color, 2)
    cv2.circle(visual, (foot_x, foot_y), 5, color, -1)

    cv2.putText(
        visual,
        f"{status} ({probability:.2f})",
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )

# Display detection statistics.
print("Total YOLO detections:", len(yolo_result.boxes))
print("Inside pitch:", inside_count)
print("Outside pitch:", outside_count)
print("Uncertain:", uncertain_count)

# Display the combined result.
visual_rgb = cv2.cvtColor(visual, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(16, 9))
plt.imshow(visual_rgb)
plt.title("Player Detection + Pitch Filtering")
plt.axis("off")
plt.show()

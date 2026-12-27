"""Visualise automatically extracted pitch geometry."""

import cv2
import matplotlib.pyplot as plt
import torch

from src.calibration.landmark_detector import PitchLandmarkDetector
from src.pitch.pitch_segmenter import PitchSegmenter


def main():

    # 1. Load the video and extract a reference frame.
    video_path = r"C:\Users\Piyush\Downloads\psginterclip1.mp4"

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 275)

    success, frame = cap.read()
    cap.release()

    if not success:
        raise RuntimeError("Could not read video frame.")

    # 2. Prepare the frame for SoccerNet.
    resized = cv2.resize(frame, (960, 540))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    image_tensor = torch.from_numpy(rgb).float() / 255.0
    image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)

    # 3. Run pitch segmentation.
    segmenter = PitchSegmenter()
    image_tensor = image_tensor.to(segmenter.device)

    with torch.no_grad():
        probabilities = segmenter.predict(image_tensor)

    # 4. Extract geometric candidates.
    detector = PitchLandmarkDetector()
    results = detector.extract(probabilities)

    # 5. Draw geometry on the video frame.
    output = resized.copy()

    if results["boundary"] is not None:
        cv2.drawContours(
            output,
            [results["boundary"]],
            -1,
            (0, 255, 0),
            2,
        )

    for segments in results["line_segments"].values():
        for x1, y1, x2, y2 in segments:
            cv2.line(
                output,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2,
            )

    # 6. Display the results.
    plt.figure(figsize=(16, 9))
    plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
    plt.title("Automatic Pitch Geometry Detection")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
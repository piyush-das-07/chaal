"""Evaluate camera-motion estimation across different frame intervals."""

import cv2

from src.calibration.camera_motion import CameraMotionEstimator

VIDEO_PATH = r"C:\Users\Piyush\Downloads\psginterclip1.mp4"

# Test nearby frames and progressively larger gaps.
FRAME_PAIRS = [
    (50, 55),
    (100, 110),
    (150, 180),
    (200, 230),
    (250, 310),
    (100, 160),
    (200, 260),
]


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError("Could not open video.")

    estimator = CameraMotionEstimator()

    print("\nCAMERA MOTION SEQUENCE TEST")
    print("=" * 75)

    for reference_id, current_id in FRAME_PAIRS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, reference_id)
        ok1, reference = cap.read()

        cap.set(cv2.CAP_PROP_POS_FRAMES, current_id)
        ok2, current = cap.read()

        if not ok1 or not ok2:
            print(f"Frames {reference_id} -> {current_id}: Could not read.")
            continue

        result = estimator.estimate(reference, current)

        print(
            f"{reference_id:3} -> {current_id:3} | "
            f"Matches: {result.matches:4} | "
            f"Inliers: {result.inliers:4} | "
            f"Ratio: {result.inlier_ratio:.3f} | "
            f"Reliable: {result.reliable}"
        )

        if not result.reliable:
            print("    Reason:", result.reason)

    cap.release()


if __name__ == "__main__":
    main()
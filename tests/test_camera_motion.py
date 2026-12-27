"""Test camera-motion estimation using two frames from a video."""

import cv2

from src.calibration.camera_motion import CameraMotionEstimator

VIDEO_PATH = r"C:\Users\Piyush\Downloads\psginterclip1.mp4"


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError("Could not open video.")

    # Read the reference frame.
    cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
    success, reference_frame = cap.read()

    if not success:
        raise RuntimeError("Could not read reference frame.")

    # Read a later frame.
    cap.set(cv2.CAP_PROP_POS_FRAMES, 110)
    success, current_frame = cap.read()

    cap.release()

    if not success:
        raise RuntimeError("Could not read current frame.")

    # Estimate camera movement.
    estimator = CameraMotionEstimator()
    result = estimator.estimate(reference_frame, current_frame)

    print("\nCAMERA MOTION TEST")
    print("------------------")
    print("Matches:", result.matches)
    print("Inliers:", result.inliers)
    print("Inlier ratio:", round(result.inlier_ratio, 3))
    print("Reliable:", result.reliable)
    print("Result:", result.reason)

    if result.homography is not None:
        print("\nHomography:")
        print(result.homography)


if __name__ == "__main__":
    main()
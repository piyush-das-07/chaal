"""
Estimate camera movement between two football video frames.

Uses ORB feature detection, descriptor matching and RANSAC
to calculate a homography between frames.
"""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256

import cv2
import numpy as np

from src.storage.cache import BoundedCache


@dataclass
class CameraMotionResult:
    """Stores camera movement estimation and reliability information."""

    homography: np.ndarray | None
    matches: int
    inliers: int
    inlier_ratio: float
    reliable: bool
    reason: str


class CameraMotionEstimator:
    """Estimate the transformation from the current frame to a reference frame."""

    def __init__(
        self,
        max_features: int = 3000,
        ratio_threshold: float = 0.75,
        min_matches: int = 20,
        min_inliers: int = 15,
        min_inlier_ratio: float = 0.35,
        ransac_threshold: float = 4.0,
        feature_mask: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self.orb = cv2.ORB_create(nfeatures=max_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        self.ratio_threshold = ratio_threshold
        self.min_matches = min_matches
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio
        self.ransac_threshold = ransac_threshold
        self.feature_mask = feature_mask
        self.feature_cache = BoundedCache(max_entries=3, max_bytes=16 * 1024 * 1024)

    def _features(self, gray, mask):
        """Reuse exact pixel/mask/ORB-configuration features across pair matches."""
        parameters = tuple(
            getattr(self.orb, name)()
            for name in (
                "getMaxFeatures",
                "getScaleFactor",
                "getNLevels",
                "getEdgeThreshold",
                "getFirstLevel",
                "getWTA_K",
                "getScoreType",
                "getPatchSize",
                "getFastThreshold",
            )
        )
        image = np.ascontiguousarray(gray)
        mask_key = (
            None
            if mask is None
            else (
                mask.shape,
                str(mask.dtype),
                sha256(memoryview(np.ascontiguousarray(mask))).digest(),
            )
        )
        key = (
            id(self.orb),
            parameters,
            image.shape,
            str(image.dtype),
            sha256(memoryview(image)).digest(),
            mask_key,
        )
        cached = self.feature_cache.get(key)
        if cached is not None:
            return cached
        keypoints, descriptors = self.orb.detectAndCompute(gray, mask)
        cost = len(keypoints) * 128 + (
            descriptors.nbytes if descriptors is not None else 0
        )
        return self.feature_cache.put(key, (keypoints, descriptors), cost)

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        """Convert a colour frame to grayscale."""

        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError("Frame must be a valid NumPy array.")

        if frame.ndim == 2:
            return frame

        if frame.ndim == 3 and frame.shape[2] == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame.ndim == 3 and frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)

        raise ValueError("Unsupported frame dimensions.")

    def estimate(
        self,
        reference_frame: np.ndarray,
        current_frame: np.ndarray,
    ) -> CameraMotionResult:
        """
        Calculate a homography mapping current-frame coordinates
        into reference-frame coordinates.
        """

        reference_gray = self._to_gray(reference_frame)
        current_gray = self._to_gray(current_frame)

        if reference_gray.shape != current_gray.shape:
            raise ValueError("Both frames must have the same dimensions.")

        # Detect visual features in both frames.
        ref_mask = self.feature_mask(reference_frame) if self.feature_mask else None
        cur_mask = self.feature_mask(current_frame) if self.feature_mask else None
        ref_keypoints, ref_descriptors = self._features(reference_gray, ref_mask)
        cur_keypoints, cur_descriptors = self._features(current_gray, cur_mask)

        if ref_descriptors is None or cur_descriptors is None:
            return self._failure("Not enough visual features.")

        # Match current-frame features against reference-frame features.
        raw_matches = self.matcher.knnMatch(cur_descriptors, ref_descriptors, k=2)

        # Keep only distinctive matches using Lowe's ratio test.
        good_matches = []

        for pair in raw_matches:
            if len(pair) < 2:
                continue

            first, second = pair

            if first.distance < self.ratio_threshold * second.distance:
                good_matches.append(first)

        if len(good_matches) < self.min_matches:
            return self._failure(
                "Not enough reliable feature matches.",
                matches=len(good_matches),
            )

        # Extract corresponding coordinates.
        current_points = np.float32(
            [cur_keypoints[m.queryIdx].pt for m in good_matches]
        ).reshape(-1, 1, 2)

        reference_points = np.float32(
            [ref_keypoints[m.trainIdx].pt for m in good_matches]
        ).reshape(-1, 1, 2)

        # Estimate current -> reference transformation using RANSAC.
        homography, mask = cv2.findHomography(
            current_points,
            reference_points,
            cv2.RANSAC,
            self.ransac_threshold,
        )

        if homography is None or mask is None:
            return self._failure(
                "RANSAC could not estimate a homography.",
                matches=len(good_matches),
            )

        inliers = int(mask.sum())
        inlier_ratio = inliers / len(good_matches)

        # Reject invalid transformations.
        if not np.all(np.isfinite(homography)):
            return self._failure("Homography contains invalid values.")

        if abs(np.linalg.det(homography)) < 1e-10:
            return self._failure("Homography is singular.")

        # Check whether enough matches agree with the transformation.
        if inliers < self.min_inliers:
            return self._failure(
                "Too few RANSAC inliers.",
                matches=len(good_matches),
                inliers=inliers,
                ratio=inlier_ratio,
            )

        if inlier_ratio < self.min_inlier_ratio:
            return self._failure(
                "RANSAC inlier ratio is too low.",
                matches=len(good_matches),
                inliers=inliers,
                ratio=inlier_ratio,
            )

        return CameraMotionResult(
            homography=homography,
            matches=len(good_matches),
            inliers=inliers,
            inlier_ratio=inlier_ratio,
            reliable=True,
            reason="Camera movement estimated successfully.",
        )

    @staticmethod
    def _failure(
        reason: str,
        matches: int = 0,
        inliers: int = 0,
        ratio: float = 0.0,
    ) -> CameraMotionResult:
        """Return a consistent result when estimation fails."""

        return CameraMotionResult(
            homography=None,
            matches=matches,
            inliers=inliers,
            inlier_ratio=ratio,
            reliable=False,
            reason=reason,
        )

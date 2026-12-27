"""Experimental semantic anchors with sparse, geometry-checked registration."""

import importlib

import cv2
import numpy as np

from src.calibration.calibration_pipeline import FrameCalibrationResult
from src.calibration.camera_motion import CameraMotionEstimator
from src.calibration.hybrid_registration import registration_candidates, select_geometry
from src.calibration.turf_mask import turf_feature_mask
from src.video.shot_cut_detector import ShotCutDetector


class AdaptivePipeline:
    """Treat model consistency as a runtime gate, with independent accuracy still unverified."""

    reference_calibrated = True

    def __init__(self, area, backend, interval=30, tolerance_metres=3.0,
                 refresh_policy="adaptive", max_anchor_age=120, minimum_refresh_gap=1,
                 registration_maximum_width=None, world_coordinates=None):
        if interval < 1:
            raise ValueError("Semantic interval must be positive.")
        if refresh_policy not in {"fixed", "adaptive", "event"} or max_anchor_age < 1:
            raise ValueError("Use fixed/adaptive/event refresh and a positive maximum anchor age.")
        if minimum_refresh_gap < 1:
            raise ValueError("Minimum refresh gap must be positive.")
        self.minimum_refresh_gap = minimum_refresh_gap
        self.last_refresh_index = -minimum_refresh_gap
        self.registration_maximum_width = registration_maximum_width
        self.world_coordinates = world_coordinates
        self.registration_estimators = {
            "whole_frame": CameraMotionEstimator(),
            "turf": CameraMotionEstimator(feature_mask=turf_feature_mask),
        }
        self.area, self.backend = area, backend
        self.interval, self.tolerance = interval, tolerance_metres
        self.refresh_policy, self.max_anchor_age = refresh_policy, max_anchor_age
        self.anchor = self.matrix = None
        self.index = -1
        self.age = 0
        self.cuts = ShotCutDetector(histogram_threshold=0.18)
        self.last_diagnostics = {}

    def map_frame_points(self, frame, image_points):
        self.index += 1
        self.age += 1
        self.cuts.update(frame)
        if self.cuts.is_boundary:
            self.anchor = self.matrix = None
        candidates = {}
        if self.anchor is not None:
            options = {} if self.registration_maximum_width is None else {"maximum_width": self.registration_maximum_width}
            candidates, _ = registration_candidates(
                self.anchor, frame, self.matrix, estimators=self.registration_estimators, **options)
        reasons = []
        if self.anchor is None:
            reasons.append("cut_or_initialization" if self.cuts.is_boundary else "initialization_or_recovery")
        if self.anchor is not None and self.age >= (
            self.max_anchor_age if self.refresh_policy == "event" else self.interval
        ):
            reasons.append("maximum_anchor_age" if self.refresh_policy == "event" else "interval")
        unsafe = len(candidates) != 2
        if unsafe and self.anchor is not None:
            reasons.append("registration_unavailable")
        if not unsafe:
            # Agreement only permits short propagation. It does not establish accuracy.
            h, w = frame.shape[:2]
            grid = np.float32([[w*.3, h*.55], [w*.7, h*.55], [w*.3, h*.85], [w*.7, h*.85]])
            projections = [
                cv2.perspectiveTransform(grid.reshape(-1, 1, 2), matrix).reshape(-1, 2)
                for matrix in candidates.values()
            ]
            unsafe = not all(np.isfinite(points).all() for points in projections)
            for candidate in candidates.values():
                denominators = grid @ candidate[2, :2] + candidate[2, 2]
                unsafe |= bool(np.any(np.abs(denominators) < 1e-7) or np.any(
                    np.sign(denominators) != np.sign(denominators[0])))
            unsafe |= bool(np.max(np.linalg.norm(projections[0] - projections[1], axis=1)) > 1.0)
            if unsafe:
                reasons.append("registration_disagreement")
        scheduled = any(reason in reasons for reason in
                        ("initialization_or_recovery", "cut_or_initialization", "interval",
                         "maximum_anchor_age"))
        refresh = scheduled or (unsafe and self.refresh_policy != "fixed")
        if unsafe and not refresh:
            # A fixed schedule must withhold unsafe propagation between its refreshes.
            self.last_diagnostics = {"frame": self.index, "semantic_refresh": False,
                                     "refresh_policy": self.refresh_policy,
                                     "refresh_reasons": reasons,
                                     "reason": "Unsafe registration; awaiting fixed refresh."}
            return FrameCalibrationResult(False, None, None, 0,
                                          "Unsafe registration; awaiting fixed refresh.")
        method = "orb_consensus"
        matrix = candidates.get("whole_frame")
        if refresh:
            if self.index - self.last_refresh_index < self.minimum_refresh_gap:
                self.last_diagnostics = {
                    "frame": self.index, "semantic_refresh": False,
                    "reason": "Unreliable registration; awaiting semantic retry interval.",
                }
                return FrameCalibrationResult(False, None, None, 0, self.last_diagnostics["reason"])
            self.last_refresh_index = self.index
            prediction = self.backend.predict(frame)
            fit = prediction.get("calibration")
            if fit is not None:
                candidates["semantic"] = np.asarray(fit["homography"], dtype=np.float64)
            worlds = (self.world_coordinates if self.world_coordinates is not None else
                      importlib.import_module("utils.utils_calib").keypoint_world_coords_2D)
            pixels, targets = [], []
            height, width = frame.shape[:2]
            for key, point in prediction["keypoints_normalized"].items():
                index = int(key)
                if 1 <= index <= len(worlds) and index not in {12, 15, 16, 19}:
                    pixels.append([point["x"] * width, point["y"] * height])
                    targets.append(worlds[index-1])
            decision = select_geometry(candidates, pixels, targets, self.tolerance)
            self.last_diagnostics = {
                "frame": self.index, "semantic_refresh": True,
                "candidate_errors_metres": decision.errors_metres,
                "semantic_point_count": len(pixels), "reason": decision.reason,
                "refresh_policy": self.refresh_policy, "refresh_reasons": reasons,
            }
            matrix, method = decision.matrix, decision.method
            if matrix is None:
                self.anchor = self.matrix = None
                return FrameCalibrationResult(False, None, None, 0, decision.reason)
            self.anchor, self.matrix, self.age = frame.copy(), matrix.copy(), 0
        if matrix is None:
            return FrameCalibrationResult(False, None, None, 0, "No usable automatic calibration.")
        pixels = np.asarray(image_points, dtype=np.float32).reshape(-1, 2)
        denominators = pixels @ matrix[2, :2] + matrix[2, 2]
        if np.any(np.abs(denominators) < 1e-7):
            return FrameCalibrationResult(False, None, None, 0, "Projection near horizon.")
        mapped = (
            cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), matrix).reshape(-1, 2)
            if len(pixels) else pixels
        )
        if not np.isfinite(mapped).all():
            return FrameCalibrationResult(False, None, None, 0, "Non-finite automatic projection.")
        self.last_diagnostics = {
            **(self.last_diagnostics if refresh else {}),
            "frame": self.index, "semantic_refresh": refresh, "method": method,
            "image_to_pitch": matrix.tolist(),
            "refresh_policy": self.refresh_policy, "refresh_reasons": reasons,
        }
        inside = (np.abs(mapped[:, 0]) <= self.area.LENGTH/2) & (
            np.abs(mapped[:, 1]) <= self.area.WIDTH/2
        )
        return FrameCalibrationResult(
            True, mapped, inside, 0,
            "Experimental automatic geometry; independent positional accuracy unverified.", method,
            image_to_pitch=matrix.copy(),
        )

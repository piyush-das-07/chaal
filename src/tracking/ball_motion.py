"""Experimental image-plane motion states; predictions never become detections."""

from dataclasses import asdict
from math import isfinite

import numpy as np


class ImageBallMotion:
    """Constant-velocity Kalman association with explicit ambiguity and gap limits.

    Covariance is conditional on provisional image-noise assumptions, not a
    calibrated probability or physical airborne/ground trajectory estimate.
    Callers must supply temporally supported real detections for initialization.
    """

    def __init__(self, max_gap_seconds=.2, measurement_sigma=6., acceleration_sigma=600.,
                 gate_squared=9.21, ambiguity_margin=1.):
        values = (max_gap_seconds, measurement_sigma, acceleration_sigma, gate_squared, ambiguity_margin)
        if not all(isfinite(value) and value > 0 for value in values):
            raise ValueError("Motion/noise/gating parameters must be positive and finite.")
        self.max_gap = max_gap_seconds
        self.measurement_sigma, self.acceleration_sigma = measurement_sigma, acceleration_sigma
        self.gate, self.margin = gate_squared, ambiguity_margin
        self.reset()

    def reset(self):
        self.mean = self.covariance = None
        self.time = self.last_observed_time = None
        self.ever_observed = False

    def update(self, timestamp, candidates, image_size, *, people=(), cut=False, camera_affine=None):
        if not isfinite(timestamp) or timestamp < 0:
            raise ValueError("Use a finite nonnegative source timestamp.")
        if self.time is not None and timestamp <= self.time:
            raise ValueError("Motion updates require increasing timestamps.")
        width, height = image_size
        if not all(isfinite(value) and value > 0 for value in (width,height)):
            raise ValueError("Image dimensions must be positive.")
        candidates = list(candidates)
        for candidate in candidates:
            if (len(candidate.xyxy) != 4
                    or not all(isfinite(value) for value in (*candidate.xyxy, candidate.confidence))
                    or candidate.xyxy[2] <= candidate.xyxy[0] or candidate.xyxy[3] <= candidate.xyxy[1]
                    or not 0 < candidate.confidence <= 1):
                raise ValueError("Invalid observed ball candidate.")
        warp = None if camera_affine is None else np.asarray(camera_affine, dtype=float)
        if warp is not None and (warp.shape != (2,3) or not np.isfinite(warp).all()
                                 or abs(np.linalg.det(warp[:, :2])) < 1e-9):
            raise ValueError("Camera compensation needs a finite nonsingular 2x3 affine matrix.")
        if cut:
            self.reset()
        dt = timestamp - self.time if self.time is not None else 0
        self.time = timestamp
        expired = self.last_observed_time is not None and timestamp - self.last_observed_time > self.max_gap
        if expired:
            self.mean = self.covariance = None
        if self.mean is not None:
            transition = np.eye(4)
            transition[0, 2] = transition[1, 3] = dt
            noise_map = np.array([[dt*dt/2, 0], [0, dt*dt/2], [dt, 0], [0, dt]])
            self.mean = transition @ self.mean
            self.covariance = transition @ self.covariance @ transition.T + (
                self.acceleration_sigma**2 * noise_map @ noise_map.T)
            if warp is not None:
                linear = warp[:, :2]
                self.mean[:2] = linear @ self.mean[:2] + warp[:, 2]
                self.mean[2:] = linear @ self.mean[2:]
                jacobian = np.zeros((4, 4))
                jacobian[:2, :2] = jacobian[2:, 2:] = linear
                self.covariance = jacobian @ self.covariance @ jacobian.T
        candidates = [item for item in candidates if 0 <= item.center[0] < width and 0 <= item.center[1] < height]
        selected, reason = None, "No supported measurement."
        if self.mean is None:
            if len(candidates) == 1:
                selected = candidates[0]
            elif candidates:
                reason = "Multiple initialization candidates; identity is ambiguous."
        else:
            innovation_covariance = self.covariance[:2, :2] + np.eye(2) * self.measurement_sigma**2
            costs = []
            for index, candidate in enumerate(candidates):
                residual = np.array(candidate.center) - self.mean[:2]
                cost = float(residual @ np.linalg.solve(innovation_covariance, residual))
                if cost <= self.gate:
                    costs.append((cost, index))
            costs.sort()
            if costs and (len(costs) == 1 or costs[1][0] - costs[0][0] >= self.margin):
                selected = candidates[costs[0][1]]
            elif costs:
                reason = "Competing motion-consistent candidates; measurement withheld."
            elif candidates:
                reason = "Candidates outside the motion gate."
        reacquired = self.ever_observed and (expired or self.last_observed_time is not None
                      and timestamp - self.last_observed_time > dt + 1e-6)
        observation = None
        if selected is not None:
            measurement = np.array(selected.center)
            if self.mean is None:
                self.mean = np.r_[measurement, [0., 0.]]
                self.covariance = np.diag([self.measurement_sigma**2]*2 + [400.**2]*2)
            else:
                measurement_noise = np.eye(2) * self.measurement_sigma**2
                innovation_covariance = self.covariance[:2, :2] + measurement_noise
                gain = np.linalg.solve(innovation_covariance, self.covariance[:2]).T
                self.mean += gain @ (measurement - self.mean[:2])
                residual_map = np.eye(4)
                residual_map[:, :2] -= gain
                # Joseph form preserves covariance symmetry/positive semidefiniteness.
                self.covariance = residual_map @ self.covariance @ residual_map.T + gain @ measurement_noise @ gain.T
            self.last_observed_time = timestamp
            self.ever_observed = True
            observation = {"source": "detection", **asdict(selected), "center_pixels": selected.center}
            state, reason = ("reacquired" if reacquired else "observed"), "Associated actual detector measurement."
        else:
            state = "uncertain_candidate" if candidates else "predicted" if self.mean is not None else "lost"
        prediction = None
        if self.mean is not None and selected is None:
            x, y = self.mean[:2]
            in_view = 0 <= x < width and 0 <= y < height
            occluder = any(row.get("bbox_x1") is not None
                           and row["bbox_x1"] <= x <= row["bbox_x2"]
                           and row["bbox_y1"] <= y <= row["bbox_y2"] for row in people)
            if not in_view:
                state, reason = "lost", "Predicted centre left the camera view; no off-screen observation."
            else:
                prediction = {"source": "constant_velocity_prediction", "center_pixels": [float(x), float(y)],
                              "covariance_pixels_squared": self.covariance[:2, :2].tolist(),
                              "uncertainty_status": "model_assumptions_unvalidated"}
                if occluder and not candidates:
                    state, reason = "temporarily_occluded", "Occlusion hypothesis: predicted centre overlaps a person box."
        return {"state": state, "observation": observation, "prediction": prediction, "reason": reason,
                "ground_position": None, "ground_reason": "Image-space motion does not establish ground contact."}


def annotate_motion_states(frames, image_size, candidate_pool=None):
    """Attach an experimental alternative; preserve existing selections and player data."""
    from src.tracking.ball_confirmation import supported_candidates

    supported = supported_candidates(frames) if candidate_pool is None else candidate_pool
    motion = ImageBallMotion()
    for frame in frames:
        candidates = supported[frame["frame"]]
        result = motion.update(frame["timestamp"], candidates, image_size,
                               people=frame.get("players", ()), cut=frame.get("shot_boundary_suspected", False))
        if not candidates and frame.get("raw_ball_candidates"):
            result["association_state"] = result["state"]
            result["state"] = "uncertain_candidate"
            result["reason"] = "Raw candidate(s) lack adjacent measurement support."
        frame["ball_motion"] = result
    return frames

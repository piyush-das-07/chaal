"""Experimental single-ball hypothesis; logical identity is not semantic proof.

No automatic reinitialization after identity expiry. Predictions never become
detections. Camera affines map previous pixels to current pixels and require an
explicit reliability flag; pitch-plane homographies are not airborne motion.
"""

from dataclasses import asdict, dataclass
from math import dist, isfinite, log

import numpy as np


def pitch_evidence(mask, candidates, image_size, *, mask_reliable, grounded=None):
    """Sample a current-frame pitch-support probability map, never a hard mask.

    The SoccerNet six sigmoid maps are not automatically validated ground masks.
    The caller must establish semantics, alignment and reliability separately.
    Unknown height/ground contact deliberately disables the pitch penalty.
    """
    candidates = list(candidates)
    grounded = [None] * len(candidates) if grounded is None else grounded
    if len(grounded) != len(candidates):
        raise ValueError("Ground assumptions must match candidates")
    if not mask_reliable or mask is None:
        return [{} for _ in candidates]
    values = np.asarray(mask)
    width, height = image_size
    if (values.ndim != 2 or not values.size or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > 1)
            or not all(isfinite(v) and v > 0 for v in image_size)):
        raise ValueError("Expected aligned finite pitch-support probabilities")
    rows = []
    for candidate, assumption in zip(candidates, grounded, strict=True):
        x, y = candidate.center
        support = None
        if 0 <= x < width and 0 <= y < height:
            support = float(values[int(y * values.shape[0] / height), int(x * values.shape[1] / width)])
        rows.append({"pitch_support": support, "grounded": assumption})
    return rows


@dataclass(frozen=True)
class PersistentBallConfig:
    measurement_sigma: float = 6.
    acceleration_sigma: float = 600.
    initial_velocity_sigma: float = 400.
    gate_squared: float = 9.21
    ambiguity_margin: float = .5
    confidence_weight: float = 1.
    initial_confidence: float = .5
    tracking_confidence: float = .15
    initial_support: int = 3
    recovery_support: int = 2
    confirmation_radius: float = 50.
    maximum_radius: float = 100.
    prediction_seconds: float = .2
    identity_seconds: float = .8
    pitch_penalty: float = .15
    false_positive_penalty: float = .2
    camera_sigma: float = 2.


class PersistentBallTracker:
    """Adaptive CV Kalman filter plus confirmed, bounded candidate association."""

    def __init__(self, config=None):
        self.config = config or PersistentBallConfig()
        c = self.config
        if (not all(isfinite(v) and v > 0 for v in asdict(c).values())
                or not 0 < c.tracking_confidence <= c.initial_confidence <= 1
                or c.prediction_seconds > c.identity_seconds
                or type(c.initial_support) is not int or c.initial_support < 2
                or type(c.recovery_support) is not int or c.recovery_support < 2):
            raise ValueError("Invalid persistent-ball configuration")
        self.epoch = -1
        self.reset()

    def reset(self):
        self.epoch += 1
        self.mean = self.covariance = None
        self.index = self.time = self.observed_index = self.observed_time = None
        self.pending = []
        self.recovery = None
        self.adaptive_scale = 1.
        self.expired = self.ever = False

    def _predict(self, dt, warp):
        if self.mean is None:
            return
        c = self.config
        transition = np.eye(4)
        transition[0, 2] = transition[1, 3] = dt
        noise = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.mean = transition @ self.mean
        self.covariance = (transition @ self.covariance @ transition.T
                           + c.acceleration_sigma**2 * self.adaptive_scale * noise @ noise.T)
        if warp is not None:
            linear = warp[:, :2]
            self.mean[:2] = linear @ self.mean[:2] + warp[:, 2]
            self.mean[2:] = linear @ self.mean[2:]
            jacobian = np.zeros((4, 4))
            jacobian[:2, :2] = jacobian[2:, 2:] = linear
            self.covariance = jacobian @ self.covariance @ jacobian.T
            self.covariance[:2, :2] += np.eye(2) * c.camera_sigma**2

    def _correct(self, candidate):
        c = self.config
        measurement = np.array(candidate.center)
        variance = c.measurement_sigma**2 / candidate.confidence
        if self.mean is None:
            self.mean = np.r_[measurement, [0., 0.]]
            self.covariance = np.diag([variance] * 2 + [c.initial_velocity_sigma**2] * 2)
            return
        noise = np.eye(2) * variance
        innovation = self.covariance[:2, :2] + noise
        delta = measurement - self.mean[:2]
        normalized = float(delta @ np.linalg.solve(innovation, delta))
        # Bounded innovation adaptation, not a calibrated acceleration estimate.
        self.adaptive_scale = float(np.clip(.8 * self.adaptive_scale + .2 * max(1., normalized / 2), 1, 9))
        gain = np.linalg.solve(innovation, self.covariance[:2]).T
        self.mean += gain @ delta
        residual = np.eye(4)
        residual[:, :2] -= gain
        self.covariance = residual @ self.covariance @ residual.T + gain @ noise @ gain.T
        self.covariance = (self.covariance + self.covariance.T) / 2

    def update(self, index, timestamp, candidates, image_size, *, evidence=None,
               cut=False, camera_affine=None, camera_reliable=False, people=()):
        """Evidence per candidate: pitch_support, grounded, false_positive_risk.

        Unknown/airborne ground state gets no pitch penalty. Supplied masks must
        describe the current frame and be validated by the caller; no mask or
        stationary position alone is proof of paint or a spare ball.
        """
        c = self.config
        if (type(index) is not int or index < 0 or not isfinite(timestamp) or timestamp < 0
                or self.index is not None and (index <= self.index or timestamp <= self.time)):
            raise ValueError("Strictly increasing source indices and timestamps required")
        width, height = image_size
        if not all(isfinite(v) and v > 0 for v in image_size):
            raise ValueError("Invalid image size")
        candidates = list(candidates)
        cues = [{} for _ in candidates] if evidence is None else evidence
        if len(cues) != len(candidates):
            raise ValueError("Evidence/candidate mismatch")
        for candidate, cue in zip(candidates, cues, strict=True):
            if (len(candidate.xyxy) != 4 or not all(isfinite(v) for v in (*candidate.xyxy, candidate.confidence))
                    or candidate.xyxy[2] <= candidate.xyxy[0] or candidate.xyxy[3] <= candidate.xyxy[1]
                    or not 0 < candidate.confidence <= 1):
                raise ValueError("Invalid ball candidate")
            if any(v is not None and (not isfinite(v) or not 0 <= v <= 1)
                   for v in (cue.get("pitch_support"), cue.get("false_positive_risk"))):
                raise ValueError("Evidence risks must be finite fractions")
        warp = None if camera_affine is None else np.asarray(camera_affine, dtype=float)
        if warp is not None and (warp.shape != (2, 3) or not np.isfinite(warp).all()
                                 or abs(np.linalg.det(warp[:, :2])) < 1e-9):
            raise ValueError("Expected nonsingular previous-to-current 2x3 camera affine")
        warp = warp if camera_reliable else None
        if cut:
            self.reset()
        previous_index = self.index
        dt = 0 if self.time is None else timestamp - self.time
        self.index, self.time = index, timestamp
        if self.observed_time is not None and timestamp - self.observed_time > c.identity_seconds:
            self.mean = self.covariance = None
            self.expired = True
        self._predict(dt, warp)
        ranked, diagnostics = [], []
        for i, (candidate, cue) in enumerate(zip(candidates, cues, strict=True)):
            x, y = candidate.center
            reason, d2 = None, 0.
            if not 0 <= x < width or not 0 <= y < height:
                reason = "outside_image"
            elif candidate.confidence < c.tracking_confidence:
                reason = "below_tracking_confidence"
            if self.mean is not None:
                delta = np.array(candidate.center) - self.mean[:2]
                innovation = self.covariance[:2, :2] + np.eye(2) * c.measurement_sigma**2 / candidate.confidence
                d2 = float(delta @ np.linalg.solve(innovation, delta))
                if d2 > c.gate_squared or np.linalg.norm(delta) > c.maximum_radius:
                    reason = "outside_motion_gate"
            penalty = c.false_positive_penalty * (cue.get("false_positive_risk") or 0)
            if cue.get("grounded") is True and cue.get("pitch_support") is not None:
                penalty += c.pitch_penalty * (1 - cue["pitch_support"])
            cost = .5 * d2 - c.confidence_weight * log(candidate.confidence) + penalty
            diagnostics.append({"candidate_index": i, "cost": cost, "mahalanobis_squared": d2,
                                "soft_penalty": penalty, "rejected": reason})
            if reason is None:
                ranked.append((cost, i))
        ranked.sort()
        unique = bool(ranked) and (len(ranked) == 1 or ranked[1][0] - ranked[0][0] >= c.ambiguity_margin)
        selected, reason = None, "No unique motion-consistent measurement"
        missed = self.observed_index is not None and self.observed_index != index - 1
        if self.expired:
            reason = "Identity horizon expired; explicit reset/accepted new initialization required"
        elif self.mean is None:
            viable = [i for _, i in ranked if candidates[i].confidence >= c.initial_confidence]
            pending = []
            for i in viable:
                nearby = []
                if previous_index == index - 1:
                    for old in self.pending:
                        center = np.array(old["candidate"].center)
                        if warp is not None:
                            center = warp[:, :2] @ center + warp[:, 2]
                        if dist(candidates[i].center, center) <= c.confirmation_radius:
                            nearby.append(old)
                # Do not let one old measurement confirm multiple alternatives.
                count = 1
                if len(nearby) == 1:
                    old = nearby[0]
                    center = np.array(old["candidate"].center)
                    if warp is not None:
                        center = warp[:, :2] @ center + warp[:, 2]
                    if sum(dist(candidates[j].center, center) <= c.confirmation_radius for j in viable) == 1:
                        count += old["count"]
                pending.append({"candidate": candidates[i], "index": i, "count": count})
            self.pending = pending
            if unique and candidates[ranked[0][1]].confidence >= c.initial_confidence:
                i = ranked[0][1]
                if next(p["count"] for p in pending if p["index"] == i) >= c.initial_support:
                    selected = i
            reason = "Initialization requires unique consecutive supported measurements"
        elif unique:
            i = ranked[0][1]
            if not missed:
                selected = i
            else:
                count = 1
                if self.recovery is not None and self.recovery["frame"] == index - 1:
                    center = np.array(self.recovery["candidate"].center)
                    if warp is not None:
                        center = warp[:, :2] @ center + warp[:, 2]
                    if dist(candidates[i].center, center) <= c.confirmation_radius:
                        count += self.recovery["count"]
                self.recovery = {"frame": index, "candidate": candidates[i], "count": count}
                if count >= c.recovery_support:
                    selected = i
                reason = "Recovery requires consecutive gated measurements"
        else:
            self.recovery = None
        observation = prediction = None
        state = "lost"
        if selected is not None:
            candidate = candidates[selected]
            self._correct(candidate)
            state = "reacquired" if missed else "detected"
            self.observed_index, self.observed_time = index, timestamp
            self.ever = True
            self.recovery = None
            observation = {**asdict(candidate), "source": "detection", "candidate_index": selected,
                           "center_pixels": list(candidate.center)}
            reason = "Confirmed actual detector measurement"
        elif self.mean is not None and timestamp - self.observed_time <= c.prediction_seconds:
            x, y = self.mean[:2]
            if 0 <= x < width and 0 <= y < height:
                state = "predicted"
                prediction = {"source": "kalman_prediction", "center_pixels": self.mean[:2].tolist(),
                              "covariance_pixels_squared": self.covariance[:2, :2].tolist()}
        occluded = prediction is not None and any(
            p[0] <= prediction["center_pixels"][0] <= p[2]
            and p[1] <= prediction["center_pixels"][1] <= p[3] for p in people)
        return {"frame": index, "timestamp": timestamp, "ball_id": 1 if self.ever else None,
                "identity_epoch": self.epoch, "identity_verified": False,
                "state": state, "observation": observation, "prediction": prediction,
                "occlusion_hypothesis": bool(occluded), "reason": reason,
                "adaptive_process_scale": self.adaptive_scale,
                "camera_compensated": warp is not None, "candidates": diagnostics}

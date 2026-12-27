
"""Describe appearance evidence without claiming it establishes a person role."""

import numpy as np


class RoleClassifier:
    """Flag unusual kits; colour proximity alone cannot verify outfield status."""

    def __init__(self, distance_threshold=2.5):
        self.distance_threshold = distance_threshold

    def classify(self, features, team_classifier):
        """Compare a player's colour features with both team clusters."""

        if not team_classifier.is_fitted:
            raise ValueError("Fit the team classifier first.")

        features = np.asarray(features, dtype=np.float32)

        if features.shape != (6,) or not np.isfinite(features).all():
            raise ValueError("Expected six finite colour features.")

        # Transform features using the existing team scaler.
        scaled_features = team_classifier.scaler.transform(
            features.reshape(1, -1)
        )

        # Compare against the two learned team colour centres.
        distances = np.linalg.norm(
            team_classifier.model.cluster_centers_ - scaled_features,
            axis=1
        )

        closest_team = int(np.argmin(distances))
        closest_distance = float(np.min(distances))

        if closest_distance > self.distance_threshold:
            return {
                "role": "UNKNOWN",
                "appearance_status": "SPECIAL_KIT_CANDIDATE",
                "team": None,
                "distance": closest_distance
            }

        return {
            "role": "UNKNOWN",
            "team": None,
            "appearance_team_candidate": closest_team,
            "distance": closest_distance,
        }


"""Aggregate jersey features and assign consistent team identities."""

from collections import defaultdict

import numpy as np

from src.teams.team_classifier import TeamClassifier


class TeamAssigner:
    """Aggregate player colours and assign teams or UNKNOWN."""

    def __init__(self, distance_threshold=2.5):
        self.player_features = defaultdict(list)
        self.player_teams = {}
        self.player_average_features = {}

        self.classifier = TeamClassifier()
        self.distance_threshold = distance_threshold

    def add_player_features(self, track_id, features):
        """Store a valid jersey-colour observation."""

        if track_id is None or features is None:
            return

        features = np.asarray(features, dtype=np.float32)

        if features.shape != (6,) or not np.isfinite(features).all():
            return

        self.player_features[track_id].append(features)

    def fit_teams(self, minimum_samples=5):
        """Aggregate observations, cluster teams and reject unusual kits."""

        self.player_teams = {}
        self.player_average_features = {}

        # Calculate one median colour vector per eligible player.
        for track_id, observations in self.player_features.items():

            if len(observations) < minimum_samples:
                continue

            self.player_average_features[track_id] = np.median(
                np.asarray(observations, dtype=np.float32),
                axis=0
            )

        if len(self.player_average_features) < 2:
            raise ValueError(
                "Not enough players have sufficient jersey observations."
            )

        player_ids = list(self.player_average_features.keys())

        aggregated_features = np.stack([
            self.player_average_features[track_id]
            for track_id in player_ids
        ])

        # Learn the two dominant team colour groups.
        labels = self.classifier.fit(aggregated_features)

        # Compare each player with both standardised team centres.
        scaled_features = self.classifier.scaler.transform(
            aggregated_features
        )

        distances = np.linalg.norm(
            scaled_features[:, np.newaxis, :]
            - self.classifier.model.cluster_centers_[np.newaxis, :, :],
            axis=2
        )

        # Reject players whose kit differs significantly from both teams.
        for track_id, label, player_distances in zip(
            player_ids, labels, distances
        ):

            closest_distance = float(np.min(player_distances))

            if closest_distance > self.distance_threshold:
                self.player_teams[track_id] = None
            else:
                self.player_teams[track_id] = int(label)

        return self.player_teams

    def get_team(self, track_id):
        """Return cluster index 0/1, or None."""

        return self.player_teams.get(track_id)

    def get_status(self, track_id):
        """Distinguish known teams, unusual kits and insufficient data."""

        if track_id not in self.player_average_features:
            return "UNASSIGNED"

        team = self.player_teams.get(track_id)

        if team is None:
            return "UNKNOWN"

        return f"TEAM_{team + 1}"

    def get_average_features(self, track_id):
        """Return aggregated jersey features."""

        return self.player_average_features.get(track_id)

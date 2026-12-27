
"""Cluster player jersey features into two teams using K-means."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class TeamClassifier:
    """Group player colour features into two automatically discovered teams."""

    def __init__(self, random_state=42):
        # Standardise features before clustering.
        self.scaler = StandardScaler()

        # Create two clusters, one for each outfield team.
        self.model = KMeans(
            n_clusters=2,
            n_init=20,
            random_state=random_state
        )

        self.is_fitted = False

    def fit(self, features):
        """Learn two team colour groups from player feature vectors."""

        features = np.asarray(features, dtype=np.float32)

        if features.ndim != 2 or features.shape[1] != 6:
            raise ValueError("Features must have shape (N, 6).")

        if len(features) < 2:
            raise ValueError("At least two player samples are required.")

        if not np.isfinite(features).all():
            raise ValueError("Features must contain only finite values.")

        # Put all six colour features on comparable scales.
        scaled_features = self.scaler.fit_transform(features)

        # Learn the two dominant colour groups.
        labels = self.model.fit_predict(scaled_features)

        if len(np.unique(labels)) < 2:
            raise ValueError(
                "K-means could not identify two distinct colour groups."
            )

        self.is_fitted = True

        return labels

    def predict(self, features):
        """Assign new player features to the learned team groups."""

        if not self.is_fitted:
            raise ValueError("Fit the classifier before making predictions.")

        features = np.asarray(features, dtype=np.float32)

        if features.ndim != 2 or features.shape[1] != 6:
            raise ValueError("Features must have shape (N, 6).")

        if not np.isfinite(features).all():
            raise ValueError("Features must contain only finite values.")

        scaled_features = self.scaler.transform(features)

        return self.model.predict(scaled_features)

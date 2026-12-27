
"""Test UNKNOWN classification using previously saved jersey features."""

import numpy as np

from src.teams.team_classifier import TeamClassifier

# --------------------------------------------------
# 1. Load previously saved player features
# --------------------------------------------------

FEATURES_FILE = "exports/player_jersey_features.npz"

data = np.load(FEATURES_FILE)

track_ids = data["track_ids"]
features = data["features"]

print("Loaded saved player features.")
print("Players:", len(track_ids))
print("Feature shape:", features.shape)


# --------------------------------------------------
# 2. Fit the team classifier
# --------------------------------------------------

classifier = TeamClassifier()

labels = classifier.fit(features)

scaled_features = classifier.scaler.transform(features)

print("\nK-means fitted successfully.")


# --------------------------------------------------
# 3. Calculate distance from both team centres
# --------------------------------------------------

distances = np.linalg.norm(
    scaled_features[:, np.newaxis, :]
    - classifier.model.cluster_centers_[np.newaxis, :, :],
    axis=2
)

closest_distances = np.min(distances, axis=1)

threshold = 2.5

# --------------------------------------------------
# 4. Classify players
# --------------------------------------------------

team_1 = []
team_2 = []
unknown = []

for track_id, label, distance in zip(
    track_ids, labels, closest_distances
):

    if distance > threshold:
        unknown.append((int(track_id), float(distance)))

    elif label == 0:
        team_1.append(int(track_id))

    else:
        team_2.append(int(track_id))


# --------------------------------------------------
# 5. Print results
# --------------------------------------------------

print("\nClassification results:")

print("Team 1:", len(team_1))
print("Team 2:", len(team_2))
print("Unknown:", len(unknown))

print("\nUnknown players and distances:")

for track_id, distance in unknown:
    print(f"ID {track_id}: distance = {distance:.3f}")

print("\nDistance statistics:")
print("Minimum:", round(float(np.min(closest_distances)), 3))
print("Median:", round(float(np.median(closest_distances)), 3))
print("Maximum:", round(float(np.max(closest_distances)), 3))

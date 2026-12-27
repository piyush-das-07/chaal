
"""Generate individual player heatmaps from mapped pitch coordinates."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.calibration.playing_area import layout, make_playing_area

# Project paths and pitch configuration.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "full_video_mapped_df.csv"
OUTPUT_DIR = PROJECT_ROOT / "exports" / "heatmaps"

MIN_OBSERVATIONS = 20


def draw_pitch(ax, area=None):
    """Draw the selected playing-area markings in metres."""
    area = area or make_playing_area()
    spec = layout(area)
    for line in spec["lines"]:
        ax.plot(*zip(*line, strict=True), color="black", linewidth=1)
    ax.scatter(*zip(*spec["spots"], strict=True), color="black", s=9)
    ax.set_xlim(-area.LENGTH / 2, area.LENGTH / 2)
    ax.set_ylim(area.WIDTH / 2, -area.WIDTH / 2)
    ax.set_aspect("equal")
    ax.set_xlabel("Pitch length (metres)")
    ax.set_ylabel("Pitch width (metres)")
    ax.set_facecolor("#62a8b5" if spec["sport"] == "futsal" else "#78ad78")


def generate_heatmaps():
    """Generate and save a heatmap for each sufficiently observed player."""

    import seaborn as sns

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # Keep valid positions inside the standard pitch.
    df = df[
        df["inside_pitch"].eq(True)
        & df["pitch_x"].notna()
        & df["pitch_y"].notna()
    ].copy()

    # Identify players with enough observations.
    observation_counts = df.groupby("track_id").size()
    eligible_players = observation_counts[
        observation_counts >= MIN_OBSERVATIONS
    ].index

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Valid pitch observations: {len(df)}")
    print(f"Eligible players: {len(eligible_players)}")

    # Create one heatmap per player.
    for player_id in sorted(eligible_players):
        player_df = df[df["track_id"] == player_id]

        fig, ax = plt.subplots(figsize=(12, 8))
        draw_pitch(ax)

        # Draw a smoothed density map of the player's positions.
        sns.kdeplot(
            data=player_df,
            x="pitch_x",
            y="pitch_y",
            fill=True,
            cmap="YlOrRd",
            levels=15,
            thresh=0.05,
            alpha=0.75,
            ax=ax,
        )

        ax.set_title(
            f"Player {player_id} Heatmap "
            f"({len(player_df)} observations)"
        )

        output_path = OUTPUT_DIR / f"player_{player_id}_heatmap.png"

        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved: {output_path.name}")

    print("\nHeatmap generation complete!")


if __name__ == "__main__":
    generate_heatmaps()

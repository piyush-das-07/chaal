"""Render diagnostic occupancy and average positions from a mapped clip."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibration.playing_area import FutsalCourt, make_playing_area
from src.teams.person_roles import NON_PLAYER_ROLES
from src.visualization.player_heatmap import draw_pitch


def occupancy_grid(positions, area=None):
    """Count observations in approximately five-metre pitch or two-metre court bins."""
    area = area or make_playing_area()
    step = 2 if isinstance(area, FutsalCourt) else 5
    return np.histogram2d(
        positions["pitch_x"], positions["pitch_y"],
        bins=(max(1, round(area.LENGTH / step)), max(1, round(area.WIDTH / step))),
        range=((-area.LENGTH / 2, area.LENGTH / 2), (-area.WIDTH / 2, area.WIDTH / 2)),
    )


def plot_occupancy(groups, title, target, area):
    """Draw one pitch per group with a common count scale within the figure."""
    groups = list(groups)
    if len(groups) > 24:
        for offset in range(0, len(groups), 24):
            page = offset // 24 + 1
            filename = target if page == 1 else target.with_name(f"{target.stem}_page_{page:03d}{target.suffix}")
            plot_occupancy(groups[offset:offset + 24], f"{title} / page {page}", filename, area)
        return
    grids = [(label, *occupancy_grid(positions, area)) for label, positions in groups]
    columns = min(4, len(grids))
    rows = (len(grids) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(4.5 * columns, 3.4 * rows),
        squeeze=False, layout="constrained",
    )
    peak = max(grid.max() for _, grid, _, _ in grids)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, (label, grid, x_edges, y_edges) in zip(axes.flat, grids):
        ax.set_visible(True)
        draw_pitch(ax, area)
        counts = np.ma.masked_equal(grid.T, 0)
        mesh = ax.pcolormesh(
            x_edges, y_edges, counts, cmap="YlOrRd", vmin=0, vmax=peak, alpha=0.8
        )
        ax.set_title(str(label))
    fig.colorbar(mesh, ax=list(axes.flat)[:len(grids)], label="Observed ground contacts")
    fig.suptitle(title)
    fig.savefig(target, dpi=150)
    plt.close(fig)


def generate_summary(input_csv, output_dir, minimum_observations, area=None):
    """Write fresh plots and average positions for mapped, on-pitch observations."""
    data = pd.read_csv(input_csv)
    if "role" in data:
        data = data.loc[~data["role"].isin(NON_PLAYER_ROLES)]
    positions = data.loc[
        data["calibration_reliable"].eq(True) & data["inside_pitch"].eq(True)
    ].dropna(subset=["track_id", "pitch_x", "pitch_y"])
    hits = positions.groupby("track_id")["track_id"].transform("size")
    positions = positions.loc[hits >= minimum_observations]
    if positions.empty:
        raise ValueError("No mapped tracks have enough valid positions.")

    averages = positions.groupby(["track_id", "team"], as_index=False).agg(
        observations=("pitch_x", "size"),
        mean_pitch_x=("pitch_x", "mean"),
        mean_pitch_y=("pitch_y", "mean"),
    )
    output_dir.mkdir()
    averages.to_csv(output_dir / "average_positions.csv", index=False)
    plot_occupancy(
        positions.groupby("track_id"), "Player occupancy in the sampled clip",
        output_dir / "player_occupancy.png", area,
    )
    known_teams = positions.loc[positions["team"].isin(("TEAM_1", "TEAM_2"))]
    if not known_teams.empty:
        plot_occupancy(
            known_teams.groupby("team"), "Team occupancy in the sampled clip",
            output_dir / "team_occupancy.png", area,
        )
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    draw_pitch(ax, area)
    for team, group in averages.groupby("team"):
        ax.scatter(group["mean_pitch_x"], group["mean_pitch_y"], label=team)
        for row in group.itertuples(index=False):
            ax.annotate(str(int(row.track_id)), (row.mean_pitch_x, row.mean_pitch_y))
    ax.set_title("Average player positions in the sampled clip")
    ax.legend(loc="upper left")
    fig.savefig(output_dir / "average_positions.png", dpi=150)
    plt.close(fig)
    return len(positions), len(averages)


def main():
    """Generate descriptive outputs from an existing clip CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--minimum-observations", type=int, default=5)
    args = parser.parse_args()
    if args.minimum_observations < 1:
        parser.error("Minimum observations must be positive.")
    observations, tracks = generate_summary(
        args.input_csv, args.output_dir, args.minimum_observations
    )
    print(f"Plotted {observations} observed positions from {tracks} clip-local tracks.")


if __name__ == "__main__":
    main()

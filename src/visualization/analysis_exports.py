"""Write factual reports and cached-observation video overlays."""

import argparse
import json
from pathlib import Path

import cv2


def write_report(run_dir: Path) -> Path:
    """Write a factual clip report from a completed run."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    frames = json.loads((run_dir / "observations.json").read_text(encoding="utf-8"))["frames"]
    first, last = summary["frame_interval"]
    total_players = summary["player_observations"]
    mapped = summary["on_pitch_player_observations"]
    selections = sum(frame["ball"] is not None for frame in frames)
    sport = summary.get("geometry", {}).get("sport", "football")
    report = [
        "# Clip analysis report",
        "",
        f"- Sport {sport}",
        f"- Frames {first}–{last} inclusive ({len(frames)} reviewed frames)",
        f"- Usable mapped player observations {mapped} of {total_players}",
        f"- Frames with a selected image-space ball candidate {selections} of {len(frames)}",
        f"- Spatial summaries {summary['spatial_plots'].replace('_', ' ')}",
        "",
        ("Player identifiers refer to tracking outputs in this clip. Kit groups and ball "
         "candidates are model estimates. The report covers the sampled interval and its "
         "available observations. Possession, identities, speed and tactical events require "
         "independent evaluation."),
        "",
        "[Player CSV](player_positions.csv) · [Frame data](observations.json)",
    ]
    if sport == "futsal":
        report.extend(["", "Futsal detection and tracking are experimental."])
    output = run_dir / "report.md"
    with output.open("x", encoding="utf-8") as file:
        file.write("\n".join(report) + "\n")
    return output


def annotated_video(run_dir: Path, output: Path) -> None:
    """Render original video with observed pixel locations from the cached timeline."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    frames = json.loads((run_dir / "observations.json").read_text(encoding="utf-8"))["frames"]
    if not frames or output.exists():
        raise ValueError("Use a nonempty run and an unused output path.")
    first, last = summary["frame_interval"]
    if [frame["frame"] for frame in frames] != list(range(first, last + 1)):
        raise ValueError("The cached timeline does not contain each frame in its stated interval.")
    capture = cv2.VideoCapture(summary["source_video"])
    writer = None
    try:
        if not capture.isOpened() or not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError("Unable to read the original clip at its first frame.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        palette = {"TEAM_1": (255, 200, 50), "TEAM_2": (55, 165, 255)}
        for observation in frames:
            ok, image = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {observation['frame']}.")
            if writer is None:
                with output.open("xb"):
                    pass
                writer = cv2.VideoWriter(
                    str(output), cv2.VideoWriter_fourcc(*"avc1"), fps, image.shape[1::-1]
                )
                if not writer.isOpened():
                    writer.release()
                    writer = cv2.VideoWriter(
                        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, image.shape[1::-1]
                    )
                if not writer.isOpened():
                    raise OSError("No available MP4 encoder.")
            for row in observation["players"]:
                x, y = round(row["foot_x"]), round(row["foot_y"])
                color = palette.get(row["team"], (230, 230, 230))
                cv2.circle(image, (x, y), 7, color, 2, cv2.LINE_AA)
                if row["track_id"] is not None:
                    cv2.putText(image, str(row["track_id"]), (x+9, y-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
            if observation["ball"] is not None:
                center = tuple(round(value) for value in observation["ball"]["center_pixels"])
                cv2.circle(image, center, 15, (60, 255, 245), 3, cv2.LINE_AA)
            cv2.putText(image, f"Source frame {observation['frame']}", (18, image.shape[0] - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(image)
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()
    if not (args.run_dir / "report.md").exists():
        print(write_report(args.run_dir))
    if args.video:
        annotated_video(args.run_dir, args.video)
        print(args.video)


if __name__ == "__main__":
    main()

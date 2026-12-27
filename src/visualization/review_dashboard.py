"""Create a local interactive review page for a completed fused clip."""

import argparse
import hashlib
import json
from pathlib import Path

from src.calibration.playing_area import layout, make_playing_area
from src.visualization.projected_lines import projected_lines


def review_output_path(run_dir: Path) -> Path:
    """Refresh stale application reviews without overwriting earlier HTML outputs."""
    digest = hashlib.sha256()
    for path in (run_dir / "observations.json", run_dir / "summary.json", Path(__file__),
                 Path(__file__).with_suffix(".html"), Path(__file__).with_name("projected_lines.py")):
        with path.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    return run_dir / f"review_{digest.hexdigest()[:16]}.html"


def render(run_dir: Path, output: Path, frame_range=None) -> None:
    """Embed run data while keeping the video on the local filesystem."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    raw = (run_dir / "observations.json").read_bytes()
    frames = json.loads(raw)["frames"]
    if frame_range is not None:
        first, last = frame_range
        if not 0 <= first <= last:
            raise ValueError("Use an ordered nonnegative review interval.")
        frames = [frame for frame in frames if first <= frame["frame"] <= last]
    if not frames:
        raise ValueError("The run contains no timeline frames.")
    geometry = summary["geometry"] if "geometry" in summary else layout(make_playing_area())
    for frame in frames:
        frame["projected_pitch_lines"] = projected_lines(frame["players"], geometry["lines"])
    artifacts = [{"name": str(path.relative_to(run_dir)), "url": path.resolve().as_uri()}
                 for pattern in ("*.csv", "*.json", "spatial/*.png", "spatial/*.csv")
                 for path in sorted(run_dir.glob(pattern))]
    payload = json.dumps({
        "video": Path(summary["source_video"]).resolve().as_uri(),
        "summary": summary,
        "geometry": geometry,
        "frames": frames,
        "artifacts": artifacts,
        "observations_sha256": hashlib.sha256(raw).hexdigest(),
    }, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    with output.open("x", encoding="utf-8") as file:
        file.write(template.replace("__RUN_DATA__", payload, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.run_dir, args.output)
    print(f"Review page saved to {args.output}")


if __name__ == "__main__":
    main()

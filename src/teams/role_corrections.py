"""Apply frame-scoped reviewed role labels to a fresh cached analysis."""

import argparse
import hashlib
import json
from pathlib import Path

from src.teams.person_roles import NON_PLAYER_ROLES
from src.tracking.map_player_clip import write_positions
from src.visualization.review_dashboard import render

ROLES = {"UNKNOWN", "OUTFIELD_PLAYER", "GOALKEEPER", *NON_PLAYER_ROLES}


def apply_corrections(run_dir, manifest, output):
    """Verify the exact parent cache before any edits or output creation."""
    raw = (run_dir / "observations.json").read_bytes()
    changes = json.loads(manifest.read_text(encoding="utf-8"))
    if changes.get("schema_version") != 1 or changes.get("source_observations_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Correction manifest does not match this exact observations file.")
    data = json.loads(raw)
    lookup = {}
    for frame in data["frames"]:
        for row in frame["players"]:
            lookup.setdefault((frame["frame"], row["track_id"]), []).append(row)
    seen = set()
    entries = changes.get("corrections", [])
    if not entries:
        raise ValueError("No reviewed corrections were supplied.")
    for entry in entries:
        if not isinstance(entry, dict) or any(type(entry.get(key)) is not int for key in ("frame", "track_id")):
            raise ValueError("Correction frame and track ID must be integer identifiers.")
        key = (entry.get("frame"), entry.get("track_id"))
        if (len(lookup.get(key, [])) != 1 or key in seen or not isinstance(entry.get("role"), str)
                or entry["role"] not in ROLES):
            raise ValueError("Each correction needs one unique existing frame/track and a supported role.")
        seen.add(key)
    if output.exists():
        raise FileExistsError(output)
    validation_id = hashlib.sha256(manifest.read_bytes()).hexdigest()
    for entry in entries:
        row = lookup[(entry["frame"], entry["track_id"])][0]
        row["role_before_review"] = row.get("role", "UNKNOWN")
        row.update(role=entry["role"], role_source="user_review", role_validation_id=validation_id,
                   role_detection_confidence=None)
        if row["role"] in NON_PLAYER_ROLES:
            row["appearance_team_before_review"] = row["team"]
            row["team"] = "UNKNOWN"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    summary.update(analysis_id=output.name, role_corrections={"parent": str(run_dir.resolve()),
                   "manifest_sha256": validation_id, "observations_corrected": len(entries),
                   "scope": "Explicit frame/track pairs only; no identity or coordinate changes."})
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "observations.json").write_text(json.dumps(data), encoding="utf-8")
    (output / "role_corrections.json").write_text(json.dumps(changes, indent=2), encoding="utf-8")
    write_positions(output / "player_positions.csv", [row for frame in data["frames"] for row in frame["players"]])
    render(output, output / "review.html")
    return len(entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Applied {apply_corrections(args.run_dir, args.manifest, args.output)} frame-scoped role corrections.")

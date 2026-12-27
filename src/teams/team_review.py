"""Frame-scoped team corrections with immutable-source fingerprints."""

import hashlib
import json
from pathlib import Path

TEAMS = {"TEAM_1", "TEAM_2", "UNKNOWN"}


class TeamReview:
    def __init__(self, root):
        self.root = Path(root).resolve()
        path = self.root / "data/tactical/team_corrections.json"
        self.entries = {}
        self.validation = {}
        self.errors = []
        if not path.exists():
            return
        data = json.loads(path.read_bytes())
        if data.get("schema_version") != 1:
            raise ValueError("Unsupported team correction schema")
        for entry in data["entries"]:
            key = entry["analysis_id"], entry["frame"], entry["track_id"]
            if (
                key in self.entries
                or entry["team"] not in TEAMS
                or not entry.get("evidence")
                or not entry.get("source_sha256")
                or type(entry["frame"]) is not int
            ):
                raise ValueError("Invalid or duplicate team correction")
            source = (self.root / entry["source_file"]).resolve()
            if not source.is_relative_to(self.root):
                raise ValueError("Correction source outside project")
            token = str(source), entry["source_sha256"]
            if token not in self.validation:
                with source.open("rb") as stream:
                    self.validation[token] = (
                        hashlib.file_digest(stream, "sha256").hexdigest() == token[1]
                    )
            if self.validation[token]:
                self.entries[key] = entry
            else:
                self.errors.append(key)

    def apply(self, analysis_id, frame, row):
        identity = row.get("id", row.get("track_id"))
        entry = self.entries.get((analysis_id, frame, identity))
        if (
            entry is None
            or row.get("team") != entry["before"]
            or row.get("shot", row.get("tracking_shot", 0)) != entry["shot"]
            or row.get("role") != "OUTFIELD_PLAYER"
        ):
            return row
        return {
            **row,
            "team": entry["team"],
            "team_before_correction": row["team"],
            "team_correction": entry["evidence"],
        }

"""Atomic incremental player observations before final team assignment."""

import json
import os
from pathlib import Path


class FrameJournal:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def write(self, frame, observations):
        target = self.directory / f"{frame:08d}.json"
        if target.exists():
            raise FileExistsError(target)
        temporary = target.with_suffix(".tmp")
        payload = {
            "frame": frame,
            "stage": "mapped_players_before_final_team_fit",
            "observations": observations,
            "team_assignment": "pending",
        }
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(target)

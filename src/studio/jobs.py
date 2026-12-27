"""One local, explicitly requested clip analysis at a time."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from threading import Lock, Thread

from src.analysis_upload import UploadError


def configuration(source, sport, count):
    football = sport == "football"
    weights = "models/football_roles_yolov8x.pt" if football else "models/yolo11n.pt"
    return {
        "video": str(source),
        "sport": sport,
        "first_frame": 0,
        "last_frame": count - 1,
        "automatic_calibration": football,
        "guard_shots": True,
        "minimum_semantic_refresh_gap": 15,
        "registration_maximum_width": 640,
        "players": {"weights": weights, "tracker": "experiments/botsort_custom.yaml"},
        "shared_role_ball": football,
        "ball": {
            "weights": weights
            if football
            else "models/ball_tracker_200_epoch_92L_25M.pt",
            "image_size": 640 if football else 1280,
            "confidence": 0.10 if football else 0.15,
            "max_jump_per_frame": 50,
            "max_gap_frames": 3,
        },
    }


class Jobs:
    def __init__(self, repo):
        self.repo = repo
        self.root = repo.root / "exports/studio_clips"
        self.lock = Lock()
        self.active = None
        self.states = {}
        for marker in self.root.glob("*/complete.json"):
            try:
                info = json.loads(marker.read_bytes())
                self.register(marker.parent, info)
                self.states[marker.parent.name.removeprefix("clip_")] = {
                    "status": "complete",
                    "analysis_id": marker.parent.name,
                    "title": info["title"],
                }
            except (OSError, ValueError, KeyError):
                continue

    def register(self, folder, info):
        key = folder.name
        summary = json.loads((folder / "summary.json").read_bytes())
        source = Path(summary["source_video"]).resolve(strict=True)
        if (
            not source.is_relative_to(self.repo.root / "data/uploads")
            or not (folder / "observations.json").is_file()
        ):
            raise ValueError("Invalid clip")
        with self.repo.lock:
            self.repo.matches[key] = {
                "folder": folder,
                "blocks": None,
                "video": source,
                "summary": summary,
                "title": info["title"],
            }

    def status(self, uid):
        with self.lock:
            if uid not in self.states:
                raise KeyError(uid)
            return self.states[uid].copy()

    def start(self, uid):
        if not re.fullmatch("[0-9a-f]{32}", uid):
            raise UploadError("Invalid upload")
        folder = self.repo.root / "data/uploads" / uid
        try:
            record = json.loads((folder / "manifest.json").read_bytes())
            source = next(folder.glob("source.*")).resolve(strict=True)
            count = record["preflight"]["metadata"]["frame_count"]
        except (OSError, KeyError, StopIteration, ValueError) as exc:
            raise UploadError("Inspect a clip first") from exc
        if (
            record["status"] != "ready_for_configuration"
            or record["upload_id"] != uid
            or source.parent != folder
            or source.suffix not in {".mp4", ".webm"}
            or source.stat().st_size != record["bytes_received"]
        ):
            raise UploadError("Use an inspected MP4 or WebM clip")
        if type(count) is not int or not 1 <= count <= 9000:
            raise UploadError("Select a shorter clip (maximum 9,000 frames)")
        config = configuration(source, record["sport"], count)
        key = "clip_" + uid
        with self.lock:
            if uid in self.states:
                return self.states[uid].copy()
            if self.active or (self.root / key).exists():
                raise UploadError(
                    "One job at a time. Wait or upload a fresh clip.", 409
                )
            self.active = uid
            self.states[uid] = {"status": "running", "frames": count}
            Thread(
                target=self.run,
                args=(uid, key, config, record["filename"]),
                daemon=True,
            ).start()
            return self.states[uid].copy()

    def run(self, uid, key, config, title):
        folder = self.root / key
        request = self.root / (key + ".json")
        state = {
            "status": "failed",
            "error": "Analysis failed. See exports/studio_clips/" + key + ".log",
        }
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            request.write_text(json.dumps(config), encoding="utf8")
            with (self.root / (key + ".log")).open("xb") as log:
                subprocess.run(
                    [sys.executable, "-m", "src.pipeline", str(request), str(folder)],
                    cwd=self.repo.root,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    env={
                        **os.environ,
                        "YOLO_OFFLINE": "true",
                        "YOLO_AUTOINSTALL": "false",
                        "MPLBACKEND": "Agg",
                    },
                )
            rows = json.loads((folder / "observations.json").read_bytes())["frames"]
            if len(rows) != config["last_frame"] + 1 or any(
                r["frame"] != i for i, r in enumerate(rows)
            ):
                raise ValueError("Incomplete observations")
            info = {"title": title}
            self.register(folder, info)
            (folder / "complete.json").write_text(json.dumps(info), encoding="utf8")
            state = {"status": "complete", "analysis_id": key, "title": title}
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError):
            pass
        finally:
            with self.lock:
                self.states[uid] = state
                self.active = None

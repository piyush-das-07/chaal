"""Authenticated product routes over the existing Studio and tactical services."""

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import cv2

from src.storage.cache import BoundedCache, file_version
from src.studio.product import atomic_json
from src.tactical.exports import csv_text, tables
from src.tactical.render import video_overlay
from src.tactical.reports import build_report

STATIC = Path(__file__).parent / "product_web"
DOCUMENTS = {
    "CHAAL_USER_GUIDE.md",
    "CHAAL_ARCHITECTURE.md",
    "CHAAL_V1_RELEASE_NOTES.md",
    "KNOWN_LIMITATIONS.md",
    "FINAL_VALIDATION_REPORT.md",
    "FEATURE_MATRIX.md",
    "CALIBRATION_VALIDATION_REPORT.md",
    "CALIBRATION_BENCHMARKS.md",
    "BROADCAST_OVERLAY_GUIDE.md",
    "PERFORMANCE_BENCHMARKS.md",
}


class ProductService:
    def __init__(self, library, tactical):
        self.library, self.tactical = library, tactical
        self.root = library.root
        self.reports = self.root / "exports/chaal_reports"
        self.snapshots = BoundedCache(8, max_bytes=32 * 1024**2)

    def source(self, key, frame):
        match = self.library.matches[key]
        return (
            match["blocks"] / f"{frame // 300:04}.json"
            if match["blocks"]
            else match["folder"] / "observations.json"
        )

    def get(self, path, query):
        """Return (body, mime) only for allowlisted local product resources."""
        key = query.get("match", [""])[0]
        if path in ("/app/", "/app/index.html", "/app/app.js", "/app/style.css", "/app/workspace.js", "/app/workspace.css"):
            name = path.rsplit("/", 1)[-1] or "index.html"
            mime = {"html": "text/html", "js": "text/javascript", "css": "text/css"}[
                name.rsplit(".", 1)[-1]
            ]
            return (STATIC / name).read_bytes(), mime + "; charset=utf-8"
        if path == "/api/product/library":
            projects = []
            for row in self.library.listing():
                match = self.library.matches[row["analysis_id"]]
                projects.append(
                    {
                        **row,
                        **self.library.products.details(row["analysis_id"]),
                        "status": "Cached analysis",
                        "cache_available": True,
                        "calibration_sidecar": self.tactical.calibrations.path(
                            row["analysis_id"]
                        ).exists(),
                        "history": [
                            {"type": "registered cached analysis", "schema_version": 1}
                        ],
                        "source_name": match["video"].name,
                    }
                )
            uploads = []
            for manifest_path in sorted((self.root / "data/uploads").glob("*/manifest.json"))[
                -100:
            ]:
                record = json.loads(manifest_path.read_bytes())
                uid = record["upload_id"]
                with self.library.jobs.lock:
                    state = self.library.jobs.states.get(uid, {})
                uploads.append(
                    {
                        k: record.get(k)
                        for k in (
                            "upload_id",
                            "filename",
                            "sport",
                            "status",
                            "created_utc",
                            "preflight",
                        )
                    }
                    | {"job": state}
                )
            return {
                "projects": projects,
                "uploads": uploads,
                "version": "1.0 local preview",
                "privacy": "All local accounts share this computer's library.",
            }, None
        if path == "/api/product/frame":
            return self.tactical.analyze(key, int(query.get("frame", ["0"])[0])), None
        if path == "/api/product/snapshot":
            index = int(query.get("frame", ["0"])[0])
            bundle = self.tactical.analyze(key, index)
            video = self.library.matches[key]["video"]
            token = key, index, self.tactical._version(key, index), file_version(video)
            image = self.snapshots.get(token)
            if image is None:
                capture = cv2.VideoCapture(str(video))
                try:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, source = capture.read()
                    if not ok:
                        raise ValueError(
                            "Could not decode this registered source frame"
                        )
                    ok, encoded = cv2.imencode(
                        ".png", video_overlay(source, bundle, {"markers", "ids"})
                    )
                    if not ok:
                        raise ValueError("Could not encode source-frame preview")
                    image = encoded.tobytes()
                    self.snapshots.put(token, image, len(image))
                finally:
                    capture.release()
            return image, "image/png"
        if path == "/api/product/history":
            if key not in self.library.matches:
                raise ValueError("Select a registered project")
            return self.library.manual_review.history(key), None
        if path == "/api/product/reports":
            return [
                json.loads(p.read_bytes())
                for p in sorted(self.reports.glob("*/manifest.json"))
            ][-100:], None
        if path == "/api/product/report-file":
            identifier = query.get("id", [""])[0]
            name = query.get("name", ["report.html"])[0]
            if not re.fullmatch(r"[0-9a-f]{32}", identifier) or name not in {
                "report.html",
                "metrics.json",
                "player_frames.csv",
                "team_frames.csv",
                "average_positions.csv",
            }:
                raise ValueError("Choose a generated report file")
            mime = (
                "text/html; charset=utf-8"
                if name.endswith("html")
                else "application/json"
                if name.endswith("json")
                else "text/csv; charset=utf-8"
            )
            return (self.reports / identifier / name).read_bytes(), mime
        if path.startswith("/app/docs/"):
            name = path.removeprefix("/app/docs/")
            if name not in DOCUMENTS:
                raise ValueError("Document unavailable")
            return (self.root / "docs" / name).read_bytes(), "text/plain; charset=utf-8"
        if path.startswith("/app/review/"):
            pack = self.root / "exports/calibration_validation_v1/comparison"
            name = path.removeprefix("/app/review/")
            manifest = json.loads((pack / "review_manifest.json").read_bytes())
            allowed = {"review.html"} | {f["image"] for f in manifest["frames"]}
            if name not in allowed:
                raise ValueError("Only prepared review images are available")
            return (
                (pack / name).read_bytes(),
                "text/html; charset=utf-8" if name == "review.html" else "image/jpeg",
            )
        raise ValueError("Unavailable product resource")

    def post(self, path, payload):
        if not isinstance(payload, dict):
            raise TypeError("Use a JSON object")
        key = payload.get("match")
        if not isinstance(key, str) or key not in self.library.matches:
            raise ValueError("Select a registered project")
        if path == "/api/product/project":
            return self.library.products.update(key, payload.get("details"))
        if path == "/api/product/review":
            index = payload.get("frame")
            if type(index) is not int:
                raise ValueError("Choose an integer source frame")
            frame = self.tactical.frame(key, index)
            result = self.library.manual_review.add(
                key, payload, frame, self.source(key, index)
            )
            with self.library.lock:
                self.library.cache.clear()
                self.library.summary_cache.clear()
            return result
        if path == "/api/product/report":
            start, end = payload.get("start"), payload.get("end")
            players = payload.get("players", [])
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= end - start < 300
            ):
                raise ValueError("Choose 1 to 300 source frames for a printable report")
            if not isinstance(players, list) or any(
                type(p) is not int for p in players
            ):
                raise ValueError("Choose integer track IDs")
            html, report = build_report(
                self.tactical,
                key,
                start,
                end,
                team=payload.get("team", ""),
                players=tuple(players),
                direction=payload.get("direction", 0),
            )
            identifier = uuid4().hex
            folder = self.reports / identifier
            folder.mkdir(parents=True, exist_ok=False)
            (folder / "report.html").write_text(html, encoding="utf8")
            atomic_json(folder / "metrics.json", report)
            for name in ("player_frames", "team_frames", "average_positions"):
                (folder / (name + ".csv")).write_text(
                    csv_text(tables(report)[name]), encoding="utf8"
                )
            manifest = {
                "id": identifier,
                "analysis_id": key,
                "start": start,
                "end": end,
                "created_utc": datetime.now(UTC).isoformat(),
                "status": "Experimental visible-player report",
            }
            atomic_json(folder / "manifest.json", manifest)
            return manifest
        if path == "/api/product/calibration":
            from src.calibration.promotion import materialize

            review = payload.get("review")
            if not isinstance(review, dict) or not isinstance(
                review.get("frames"), list
            ):
                raise ValueError("Choose an exported calibration review JSON")
            method = payload.get("method")
            pack = self.root / "exports/calibration_validation_v1/comparison"
            candidates = json.loads((pack / (key + "_candidates.json")).read_bytes())
            if (
                not candidates["frames"]
                or method not in candidates["frames"][0]["candidates"]
            ):
                raise ValueError("Choose a prepared calibration method")
            archive = (
                self.root / "data/studio/calibration_reviews" / (uuid4().hex + ".json")
            )
            atomic_json(archive, review)
            # materialize validates independent errors and refuses existing sidecars.
            return materialize(
                pack, archive, key, method, self.tactical.calibrations.path(key)
            )
        raise ValueError("Unavailable product action")

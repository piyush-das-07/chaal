"""Read registered Studio caches into a versioned tactical contract."""

import json
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from threading import RLock

from src.calibration.frame_contract import transform
from src.calibration.frame_store import CalibrationStore
from src.calibration.playing_area import layout, make_playing_area
from src.storage.cache import BoundedCache, file_version
from src.studio.server import Repository
from src.tactical.metrics import aggregate, frame_metrics
from src.teams.team_review import TeamReview


class TacticalRepository:
    def __init__(self, root, *, library=None):
        self.root = Path(root).resolve()
        self.library = library if library is not None else Repository(root)
        self.team_review = TeamReview(root)
        self.calibrations = CalibrationStore(root)
        self.pages = OrderedDict()
        self.lock = RLock()
        self.documents = BoundedCache(max_entries=2, max_bytes=64 * 1024 * 1024)
        self.metrics_cache = BoundedCache(max_entries=128)
        self.geometry_cache = BoundedCache(max_entries=16)
        self.summary_versions = {}
        self.source_versions = {}
        correction = self.root / "data/tactical/team_corrections.json"
        self.review_version = file_version(correction) if correction.exists() else None
        self.frame_versions = BoundedCache(max_entries=2048)

    def _version(self, key, index):
        match = self.library.matches[key]
        summary_path = match["folder"] / "summary.json"
        summary_version = file_version(summary_path)
        previous = self.summary_versions.get(key)
        if previous is not None and previous != summary_version:
            value = json.loads(summary_path.read_bytes())
            video = Path(value["source_video"])
            if not video.is_absolute():
                video = self.root / video
            if video.resolve() != match["video"]:
                raise ValueError(
                    "Source video changed; restart to register the new media"
                )
            match["summary"] = value
        self.summary_versions[key] = summary_version
        path = (
            match["blocks"] / f"{index // 300:04}.json"
            if match["blocks"]
            else match["folder"] / "observations.json"
        )
        source = file_version(path)
        correction = self.root / "data/tactical/team_corrections.json"
        review = file_version(correction) if correction.exists() else None
        old_source = self.source_versions.get(str(path))
        if (
            review != self.review_version
            or old_source is not None
            and old_source != source
        ):
            self.team_review = TeamReview(self.root)
            self.review_version = review
        self.source_versions[str(path)] = source
        calibration_version = self.calibrations.version(key)
        return (
            source,
            summary_version,
            review,
            calibration_version,
            file_version(match["video"]) if calibration_version is not None else None,
            self.library.manual_review.refresh(),
        )

    def listing(self):
        return self.library.listing()

    def geometry(self, key):
        return deepcopy(self._geometry(key))

    def _geometry(self, key):
        value = self.library.matches[key]["summary"].get("geometry", {})
        sport = value.get("sport", "football")
        defaults = (40, 20) if sport == "futsal" else (105, 68)
        token = (
            sport,
            value.get("length_metres", defaults[0]),
            value.get("width_metres", defaults[1]),
        )
        cached = self.geometry_cache.get(token)
        if cached is not None:
            return cached
        area = make_playing_area(
            sport,
            (
                value.get("length_metres", defaults[0]),
                value.get("width_metres", defaults[1]),
            ),
        )
        result = {
            "sport": sport,
            "length": area.LENGTH,
            "width": area.WIDTH,
            "layout": layout(area),
            "model_status": "Experimental",
        }
        return self.geometry_cache.put(token, result)

    def frame(self, key, index):
        with self.lock:
            return self._frame(key, index)

    def _frame(self, key, index):
        version = self._version(key, index)
        self.frame_versions.put((key, index), version)
        match = self.library.matches[key]
        meta = match["summary"]["video_metadata"]
        if not 0 <= index < meta["frame_count"]:
            raise ValueError("Frame outside source")
        page = index // 300
        token = key, page, version
        if token not in self.pages:
            if match["blocks"]:
                path = match["blocks"] / f"{page:04}.json"
                raw = json.loads(path.read_bytes())
            else:
                path = match["folder"] / "observations.json"
                document = self.documents.get(version[0])
                if document is None:
                    document = json.loads(path.read_bytes())["frames"]
                    # Conservative allowance for decoded Python object overhead.
                    self.documents.put(version[0], document, path.stat().st_size * 8)
                    # Large legacy documents may exceed the byte budget. Retain
                    # the next few frame pages instead of parsing again per page.
                    for neighbor in range(page + 3, page, -1):
                        section = document[neighbor * 300 : (neighbor + 1) * 300]
                        if section:
                            self.pages[key, neighbor, version] = {
                                f["frame"]: f for f in section
                            }
                raw = document[page * 300 : (page + 1) * 300]
            self.pages[token] = {f["frame"]: f for f in raw}
            while len(self.pages) > 4:
                self.pages.popitem(last=False)
        self.pages.move_to_end(token)
        raw = self.pages[token][index]
        cut = raw.get("cut", raw.get("shot_boundary_suspected", False))
        shots = {p.get("shot", p.get("tracking_shot", 0)) for p in raw["players"]}
        calibration_evidence = self.calibrations.get(
            key,
            index,
            match["video"],
            meta,
            self._geometry(key),
            shot=next(iter(shots)) if len(shots) == 1 else None,
        )
        if cut and calibration_evidence is not None:
            calibration_evidence = {
                **calibration_evidence,
                "accepted": False,
                "inverse": None,
                "matrix": None,
                "reason": "Source camera cut; projection withheld",
            }
        people = []
        observation_source = (
            match["blocks"] / f"{page:04}.json"
            if match["blocks"] else match["folder"] / "observations.json"
        )
        manual_events = self.library.manual_review.active(key, index, observation_source)
        for p in raw["players"]:
            p = self.team_review.apply(key, index, p)
            p = self.library.manual_review.apply(key, index, p, observation_source, events=manual_events)
            xy = p.get("xy")
            x, y = xy if xy is not None else (p.get("pitch_x"), p.get("pitch_y"))
            # Compact cached block coordinates were saved from accepted mapping.
            reliable = p.get("calibration_reliable", xy is not None) and not cut
            box = p.get("box") or [p.get("bbox_" + k) for k in ("x1", "y1", "x2", "y2")]
            valid_box = len(box) == 4 and all(isinstance(v, (int, float)) for v in box)
            foot = (
                [p.get("foot_x", (box[0] + box[2]) / 2), p.get("foot_y", box[3] - 1)]
                if valid_box
                else None
            )
            saved_pitch = [x, y]
            inside = p.get("inside", p.get("inside_pitch", xy is not None))
            if calibration_evidence is not None:
                reliable = False
                x = y = None
                inside = False
                if calibration_evidence["accepted"] and not cut and foot is not None:
                    mapped = transform([foot], calibration_evidence["matrix"])
                    if mapped is not None:
                        x, y = map(float, mapped[0])
                        reliable = True
                        g = self._geometry(key)
                        inside = abs(x) <= g["length"] / 2 and abs(y) <= g["width"] / 2
            people.append(
                {
                    "track_id": p.get("id", p.get("track_id")),
                    "shot": p.get("shot", p.get("tracking_shot", 0)),
                    "team": p.get("team", "UNKNOWN"),
                    "role": p.get("role", "UNKNOWN"),
                    "pitch_x": x,
                    "pitch_y": y,
                    "inside_pitch": inside,
                    "saved_pitch": saved_pitch,
                    "mapping_source": "frame-calibration sidecar"
                    if calibration_evidence is not None
                    else "saved experimental coordinates",
                    "calibration_reliable": reliable,
                    "box": box if valid_box else None,
                    "foot": foot,
                    "detection_confidence": p.get("score", p.get("confidence")),
                    "team_confidence": p.get("team_confidence"),
                    "team_before_correction": p.get("team_before_correction"),
                    "team_correction": p.get("team_correction"),
                    "manual_correction": p.get("manual_correction"),
                    "automated_classification": p.get("automated_classification"),
                    "name": p.get("name"),
                    "shirt_number": p.get("shirt_number"),
                    "identity_status": "Original tracker ID; physical identity unverified",
                }
            )
        calibration = raw.get("calibration")
        # Historical flags and fit residuals alone cannot establish validation.
        inv = None
        if calibration_evidence is not None:
            calibration = calibration_evidence.get("record")
            inv = calibration_evidence.get("inverse") if not cut else None
            if inv is not None:
                import numpy as np

                inv = np.asarray(inv)
        return {
            "frame": index,
            "timestamp": raw.get("timestamp", index / meta["fps"]),
            "players": people,
            "cut": bool(cut),
            "manual_groups": [e for e in manual_events if e["kind"] == "group"],
            "calibration": {
                "projection_available": inv is not None,
                "inverse": None if inv is None else inv.tolist(),
                "reason": "Explicit frame-specific calibration"
                if inv is not None
                else (
                    calibration_evidence["reason"]
                    if calibration_evidence is not None
                    else "No validated current-frame homography; video geometry suppressed"
                ),
                "independent_validation": {
                    k: v
                    for k, v in calibration_evidence.items()
                    if k not in {"matrix", "inverse", "record"}
                }
                if calibration_evidence is not None
                else None,
            },
            "source_calibration": calibration,
            "provenance": {
                "analysis_id": key,
                "source_frame": index,
                "identity_version": "unchanged cached tracklets",
                "correction_version": "source",
            },
        }

    def analyze(self, key, index, directions=None, spatial=False):
        with self.lock:
            frame = self._frame(key, index)
            return {
                "geometry": self.geometry(key),
                "source": frame,
                "metrics": self._metrics(key, frame, directions, spatial),
            }

    def _metrics(self, key, frame, directions=None, spatial=True):
        with self.lock:
            token = (
                key,
                frame["frame"],
                self.frame_versions.get((key, frame["frame"]))
                or self._version(key, frame["frame"]),
                tuple(sorted((directions or {}).items())),
                spatial,
            )
            cached = self.metrics_cache.get(token)
            if cached is None:
                cached = frame_metrics(frame, self._geometry(key), directions, spatial)
                cost = (
                    16_384 + len(frame["players"]) * 2048 + (24_576 if spatial else 0)
                )
                self.metrics_cache.put(token, cached, cost)
            # Numeric spatial arrays dominate size and need only shallow element copies.
            result = deepcopy({k: v for k, v in cached.items() if k != "spatial"})
            if "spatial" in cached:
                result["spatial"] = {
                    k: v.copy() if isinstance(v, list) else v
                    for k, v in cached["spatial"].items()
                }
            return result

    def interval(self, key, start, end, **kwargs):
        if start < 0 or end < start or end - start > 1800:
            raise ValueError("Choose an interval of at most 1801 source frames")
        self._version(key, start)
        count = self.library.matches[key]["summary"]["video_metadata"]["frame_count"]
        if not 0 <= start <= end < count or end - start > 1800:
            raise ValueError("Choose an interval of at most 1801 source frames")
        result = aggregate(
            (self.frame(key, i) for i in range(start, end + 1)),
            self.geometry(key),
            self.library.matches[key]["summary"]["video_metadata"]["fps"],
            **kwargs,
            metric_provider=lambda frame: self._metrics(
                key, frame, kwargs.get("directions")
            ),
        )
        result["analysis_id"], result["start_frame"], result["end_frame"] = (
            key,
            start,
            end,
        )
        return result

    def cache_info(self):
        return {
            name: cache.info()
            for name, cache in (
                ("documents", self.documents),
                ("geometry", self.geometry_cache),
                ("metrics", self.metrics_cache),
            )
        }

"""Opt-in atomic recording of actual estimator homographies, never validated labels."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from src.calibration.frame_contract import candidate_record


class CalibrationJournal:
    def __init__(
        self, folder, video, geometry, reference_frame=None, fit_annotation_ids=()
    ):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        with Path(video).open("rb") as stream:
            self.source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        self.geometry = geometry
        self.reference_frame = reference_frame
        self.fit_ids = fit_annotation_ids

    def __call__(self, index, timestamp, image, result, pipeline):
        diagnostics = getattr(pipeline, "last_diagnostics", {})
        if diagnostics.get("semantic_refresh") and result.reliable:
            self.reference_frame = index
        else:
            self.reference_frame = getattr(
                pipeline, "reference_frame_index", self.reference_frame
            )
        record = candidate_record(
            source_sha256=self.source_sha,
            frame=index,
            timestamp=timestamp,
            image_size=image.shape[1::-1],
            geometry=self.geometry,
            matrix=result.image_to_pitch if result.reliable else None,
            method=result.motion_method,
            reference_frame=self.reference_frame,
            shot=getattr(pipeline, "tracking_shot", 0),
            frame_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            provenance={"kind": "runtime_estimator", "independent_validation": False},
            fit_annotation_ids=self.fit_ids,
            cut=getattr(pipeline, "tracking_cut", False),
        )
        record["runtime_reason"] = result.reason
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf8",
                suffix=".partial",
                dir=self.folder,
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump(record, stream, allow_nan=False)
            os.link(temporary, self.folder / f"{index:06}.json")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

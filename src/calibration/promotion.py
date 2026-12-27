"""Validate explicit manual holdouts and write a new calibration sidecar."""

import json
import os
import tempfile
from pathlib import Path

from src.calibration.frame_contract import CONVENTION, validate_record


def materialize(pack, review_path, clip, method, output):
    candidates = json.loads((pack / (clip + "_candidates.json")).read_bytes())
    reviews = json.loads(review_path.read_bytes())
    selected = {str(f["frame"]): f for f in reviews["frames"] if f["clip"] == clip}
    records = {str(f["frame"]): f["candidates"][method] for f in candidates["frames"]}
    decisions = {
        i: validate_record(record, selected.get(i)) for i, record in records.items()
    }
    accepted = [i for i, decision in decisions.items() if decision["accepted"]]
    if not accepted:
        raise ValueError(
            "No independently verified frame passed. No active sidecar written."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf8",
            suffix=".partial",
            dir=output.parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(
                {
                    "schema_version": 2,
                    "coordinate_convention": CONVENTION,
                    "source_sha256": candidates["source_sha256"],
                    "records": records,
                    "reviews": selected,
                    "decisions": decisions,
                },
                stream,
                indent=2,
                allow_nan=False,
            )
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {
        "accepted_frames": accepted,
        "rejected_or_unreviewed": len(records) - len(accepted),
    }

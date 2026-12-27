"""Score a separately exported dense human review without replacing originals."""

import argparse
import hashlib
import json
from pathlib import Path

from src.evaluation.ball_failure_audit import evaluate_failure_audit


def run(audit, labels_path, output):
    if output.exists():
        raise FileExistsError("Use a new results file; preserve previous reviews")
    manifest, records_path = audit / "manifest.json", audit / "frame_records.json"
    envelope = json.loads(labels_path.read_bytes())
    manifest_value = json.loads(manifest.read_bytes())
    records_sha256 = hashlib.sha256(records_path.read_bytes()).hexdigest()
    if (envelope["audit_manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest()
            or envelope["frame_records_sha256"] != records_sha256
            or manifest_value.get("frame_records_sha256") != records_sha256):
        raise ValueError("Foreign or changed audit pack")
    records = json.loads(records_path.read_bytes())
    result = evaluate_failure_audit(records, envelope["items"])
    result["review_sha256"] = hashlib.sha256(labels_path.read_bytes()).hexdigest()
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print({k: result[k] for k in ("frames", "verified_frames", "pending_frames", "complete_windows", "proximate_mechanism_counts")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("audit", "labels", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    run(args.audit, args.labels, args.output)

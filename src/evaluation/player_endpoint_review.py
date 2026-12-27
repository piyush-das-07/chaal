"""Validate source-bound blind endpoint judgements without treating abstention as negative."""

import hashlib
import json


def prediction_digest(predictions):
    """Stable content binding, including original IDs, boxes and guard outcomes."""
    canonical = json.dumps(predictions, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf8")).hexdigest()


def validate_judgements(manifest_bytes, payload, predictions):
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 2 or payload.get("schema_version") != 2:
        raise ValueError("Unsupported review schema")
    if payload.get("manifest_sha256") != hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError("Manifest digest mismatch")
    if payload.get("source_sha256") != manifest["source_sha256"]:
        raise ValueError("Source digest mismatch")
    records = manifest.get("samples", [])
    if not records or any(not s.get("sample_id") or not isinstance(s.get("frames"), list) or len(s["frames"]) != 2 for s in records):
        raise ValueError("Incomplete manifest sample records")
    samples = {s["sample_id"]: s for s in records}
    if len(samples) != len(records):
        raise ValueError("Repeated manifest sample IDs")
    if any(type(p.get("proposal", {}).get("guard_allows")) is not bool for p in predictions):
        raise ValueError("guard_allows must be a strict boolean")
    if manifest.get("frozen_predictions_sha256") != prediction_digest(predictions):
        raise ValueError("Frozen prediction content digest mismatch")
    labels = payload.get("labels", [])
    if len(labels) != len(samples) or {l.get("sample_id") for l in labels} != set(samples):
        raise ValueError("Review requires exactly one judgement per sample")
    for label in labels:
        sample = samples[label["sample_id"]]
        if label.get("frames") != sample["frames"]:
            raise ValueError("Source frames mismatch")
        if label.get("decision") not in {"same", "different", "uncertain"}:
            raise ValueError("Invalid or unreviewed judgement")
    frozen = {p["sample_id"]: p for p in predictions}
    if len(frozen) != len(predictions) or set(frozen) != set(samples):
        raise ValueError("Frozen predictions do not match review samples")
    for key, p in frozen.items():
        if [p["proposal"]["from"][1], p["proposal"]["to"][1]] != samples[key]["frames"]:
            raise ValueError("Frozen prediction source frames mismatch")
    counts = {"allowed": {d: 0 for d in ("same", "different", "uncertain")},
              "withheld": {d: 0 for d in ("same", "different", "uncertain")}}
    for label in labels:
        group = "allowed" if frozen[label["sample_id"]]["proposal"]["guard_allows"] else "withheld"
        counts[group][label["decision"]] += 1
    known = counts["allowed"]["same"] + counts["allowed"]["different"]
    return {"counts": counts, "allowed_agreement": counts["allowed"]["same"] / known if known else None,
            "status": "Selected sparse endpoint judgements; no HOTA/IDF1 or complete identity accuracy"}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    for name in ("manifest", "judgements", "predictions", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    received = args.judgements.read_bytes()
    result = validate_judgements(args.manifest.read_bytes(), json.loads(received),
                                 json.loads(args.predictions.read_bytes()))
    result["received_sha256"] = hashlib.sha256(received).hexdigest()
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))

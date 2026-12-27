"""Verify and score the deferred, enriched development sample without inference."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("exports/broadcast_review_batch_v1")
FROZEN = {
    "manifest.json": "28d5fc2b367d5f98733dc1354782dc484070ce44a13782823aa6ccd7e6e971f1",
    "predictions.json": "9523cc43a8c6d93792e1bcb747e77b335b7e51b55765f7a32ede350d6e2af1a5",
    "kit_comparison.json": "008811389f950a9abde4d0ccf9afe88a6fcce518c41acd70bb3a9cbe27c72b3a",
}
KITS = {
    "broadcast": ["Dark", "Yellow"],
    "project2": ["Light blue", "Dark"],
    "project3": ["Light blue", "Red"],
}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit():
    for name, wanted in FROZEN.items():
        if digest(ROOT / name) != wanted:
            raise ValueError(f"Frozen file changed: {name}")
    manifest, predictions, kits = (
        json.loads((ROOT / name).read_bytes()) for name in FROZEN
    )
    media = {}
    for i, (item, pred) in enumerate(zip(manifest, predictions, strict=True)):
        clip = item["clip"]
        if clip not in media:
            src = (
                Path("exports/integrated_broadcast_full_v1")
                if clip == "broadcast"
                else Path("exports/role_multiclip_v1") / clip
            )
            media[clip] = digest(
                Path(json.loads((src / "summary.json").read_bytes())["source_video"])
            )
        if item["sha256"] != media[clip] or not (ROOT / item["image"]).is_file():
            raise ValueError(i)
        if item["task"] == "shirt":
            if item["choices"][:2] != KITS[clip]:
                raise ValueError("Changed kit names")
            if (
                clip in kits
                and kits[clip]["masked"]["review_predictions"][str(i)] != pred["local"]
            ):
                raise ValueError("Mismatched frozen kit votes")
    return manifest, predictions, kits


def validate(manifest, export):
    if (
        type(export.get("version")) is not int
        or export["version"] != 1
        or not isinstance(export.get("items"), list)
    ):
        raise ValueError("Unknown review version")
    answers = []
    for i, (item, row) in enumerate(zip(manifest, export["items"], strict=True)):
        if not isinstance(row, dict) or row.get("answer") not in item["choices"]:
            raise ValueError(f"Missing or invalid answer at {i}")
        if row != item | {"answer": row["answer"]}:
            raise ValueError(f"Metadata mismatch at {i}")
        answers.append(row["answer"])
    return answers


def score(manifest, answers, predictions, kits):
    result = defaultdict(Counter)
    for i, (item, answer, pred) in enumerate(
        zip(manifest, answers, predictions, strict=True)
    ):
        result["answers"][answer] += 1
        if answer == "Unsure":
            continue
        clip = item["clip"]
        if item["task"] == "ball":
            # Only this boxed candidate was labelled, never the entire frame.
            for method in ("saved", "persistent"):
                selected = pred[method] == pred["index"]
                result["candidate_" + method][
                    answer + (" selected" if selected else " not selected")
                ] += 1
            continue
        role = pred["role"]
        if answer not in KITS[clip]:
            result["other_role"][answer + " predicted " + role] += 1
            continue
        truth = "TEAM_" + str(1 + KITS[clip].index(answer))
        result["outfield_roles"][role] += 1
        variants = {"saved": pred["team"], "local": pred["local"]}
        if clip in kits:
            variants["unmasked"] = kits[clip]["unmasked"]["review_predictions"][str(i)]
        for method, team in variants.items():
            key = (
                "withheld"
                if team not in ("TEAM_1", "TEAM_2")
                else "agree"
                if team == truth
                else "wrong"
            )
            result["kit_" + method][key] += 1
            result[f"{clip}_{method}"][key] += 1
            if pred["overlap"] >= 0.2:
                result["overlap_" + method][key] += 1
    return dict(result)


def main():
    manifest, predictions, kits = audit()
    path = ROOT / "broadcast_review.json"
    if not path.exists():
        print(
            f"Verified {len(manifest)} frozen cases. Review deferred. No scores computed."
        )
        return
    raw = path.read_bytes()
    answers = validate(manifest, json.loads(raw))
    result = score(manifest, answers, predictions, kits)
    name = "development_" + hashlib.sha256(raw).hexdigest()[:16] + ".json"
    target = ROOT / name
    encoded = json.dumps(result, indent=2, sort_keys=True)
    if target.exists():
        if target.read_text() != encoded:
            raise ValueError("Previous score differs")
    else:
        with target.open("x") as f:
            f.write(encoded)
    print(target)


if __name__ == "__main__":
    main()

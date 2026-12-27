"""Prepare model-free raw-image ball labels from the existing validation inventory."""

import argparse
import json
from pathlib import Path

import cv2


def prepare(inventory, video_dir, output):
    manifest = json.loads(inventory.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    items = []
    for clip_index, entry in enumerate(manifest["entries"]):
        source = video_dir / entry["filename"]
        if source.stat().st_size != entry["bytes"]:
            raise ValueError("Source differs from the preserved inventory; verify its digest before labelling.")
        count = entry["decoded_frames"]
        indices = {count//4, count//2, 3*count//4}
        if entry["filename"] == "Video Project 5.mp4":
            indices.update((3,22,45,63,89))
        if entry["filename"] == "Video Project 3.mp4":
            indices.update((61,62,119))
        capture = cv2.VideoCapture(str(source))
        try:
            for index in sorted(indices):
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Cannot read {source.name} frame {index}.")
                filename = f"clip{clip_index}_{index}.jpg"
                if not cv2.imwrite(str(images / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError("Cannot write annotation frame.")
                items.append({"video": entry["filename"], "video_sha256": entry["sha256"],
                              "frame": index, "width": frame.shape[1], "height": frame.shape[0],
                              "image": "images/"+filename, "reviewed": False})
        finally:
            capture.release()
    data = {"schema_version": 1, "status": "unlabelled; no annotations or metrics invented",
            "selection": "Three uniform frames per clip plus known development failures/cuts; not a random prevalence sample.",
            "digest_provenance": "Preserved inventory hashes; size checked here. Original partition/group ledger remains authoritative.",
            "items": items}
    (output / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    (output / "annotate.html").write_text(template.replace("__DATA__", json.dumps(data).replace("<", "\\u003c")), encoding="utf-8")
    print(f"Prepared {len(items)} raw frames across {len(manifest['entries'])} clips; all labels pending.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.inventory, args.video_dir, args.output)

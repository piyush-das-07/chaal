"""Synthetic WASB preprocessing contract checks; no model or external code execution."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def affine_probe():
    # Independently construct the three corresponding points specified by the
    # reviewed zero-rotation/zero-shift upstream helper, not importing its module.
    src = np.float32([[960, 540], [960, -420], [0, -420]])
    dst = np.float32([[256, 144], [256, -112], [0, -112]])
    official = cv2.getAffineTransform(src, dst)
    local = np.float32([[1 / 3.75, 0, 0], [0, 1 / 3.75, 0]])
    inverse = cv2.getAffineTransform(dst, src)
    sample = np.zeros((1080, 1920), np.uint8)
    sample[540, 960] = 255
    a = cv2.warpAffine(sample, official, (512, 288), flags=cv2.INTER_LINEAR)
    b = cv2.warpAffine(sample, local, (512, 288), flags=cv2.INTER_LINEAR)
    points = np.float32([[0, 0], [960, 540], [1919, 1079]])
    roundtrip = cv2.transform(cv2.transform(points[None], official), inverse)[0]
    return {
        "matrix": official.tolist(),
        "local_matrix": local.tolist(),
        "max_coefficient_error": float(np.max(np.abs(official - local))),
        "impulse_max_pixel_difference": int(
            np.max(np.abs(a.astype(int) - b.astype(int)))
        ),
        "impulse_peak_xy": list(map(int, np.unravel_index(a.argmax(), a.shape)[::-1])),
        "inverse_roundtrip_error_px": float(np.max(np.abs(roundtrip - points))),
    }


def tensor_probe():
    # PNG removes lossy-decoder variation: compare independent PIL RGB conversion
    # and OpenCV BGR->RGB, normalization and chronological channel concatenation.
    frames = []
    references = []
    mean = np.float32([0.485, 0.456, 0.406])
    std = np.float32([0.229, 0.224, 0.225])
    for i, bgr in enumerate(([0, 0, 255], [0, 255, 0], [255, 0, 0])):
        image = np.full((2, 3, 3), bgr, np.uint8)
        success, encoded = cv2.imencode(".png", image)
        assert success
        pil_rgb = np.asarray(Image.open(io.BytesIO(encoded.tobytes())).convert("RGB"))
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        local_rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        assert np.array_equal(pil_rgb, local_rgb)
        frames.append(
            ((local_rgb.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)
        )
        reference = np.empty((3, 2, 3), np.float32)
        for channel, value in enumerate(pil_rgb[0, 0]):
            reference[channel, :, :] = (
                float(value) / 255 - float(mean[channel])
            ) / float(std[channel])
        references.append(reference)
    local = np.stack(frames).reshape(1, 9, 2, 3)
    expected = np.concatenate(references, axis=0)[None]
    return {
        "shape": list(local.shape),
        "max_tensor_difference": float(np.max(np.abs(local - expected))),
        "frame_channel_order": ["previous_RGB", "current_RGB", "next_RGB"],
    }


def run(root, output):
    output.mkdir(parents=True, exist_ok=False)
    folder = root / "exports/technical_ball_wasb_upstream_sources_v1"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    for entry in manifest["files"]:
        path = folder / (entry["path"].replace("/", "_") + ".txt")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    report = {
        "upstream_commit": manifest["commit"],
        "manifest_sha256": hashlib.sha256(
            (folder / "manifest.json").read_bytes()
        ).hexdigest(),
        "affine": affine_probe(),
        "tensor": tensor_probe(),
        "limits": "Synthetic PNG and native1080p only; no model execution, historic architecture-byte parity or full postprocessor equivalence established.",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.output)


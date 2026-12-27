"""Pinned local soccer heatmap trial. No downloads or label-dependent selection."""

import hashlib
import json
import time
from importlib.machinery import SourceFileLoader
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path("exports")
PINS = {
    "hrnet.py.txt": "862ce90279a44ad19dd0590e073a8089c1cf4bd79eca0930189dda9106fa83f5",
    "soccer.pth.tar": "d0369572807c2baf751880d6cdf3cce9fc6283fa8d153f18af6baf4e64d2646c",
    "wasb.yaml.txt": "cab434199852e2c6b50aeb9881c0032931d3d2b16492afade6eb8b8866ab07f0",
}


class Config(dict):
    __getattr__ = dict.__getitem__


def load():
    paths = {key: ROOT / ("wasb_" + key) for key in PINS}
    for key, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != PINS[key]:
            raise ValueError(key)
    import types

    module = types.ModuleType("soccer_hrnet")
    SourceFileLoader(module.__name__, str(paths["hrnet.py.txt"])).exec_module(module)
    cfg = json.loads(
        json.dumps(yaml.safe_load(paths["wasb.yaml.txt"].read_text())),
        object_hook=Config,
    )
    model = module.HRNet(cfg)
    state = torch.load(paths["soccer.pth.tar"], map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    return model.eval().cuda()


def peaks(h):
    # Discrete heatmap maxima, not boxes. Keep separated hypotheses.
    ys, xs = np.where((h == cv2.dilate(h, np.ones((7, 7), np.uint8))) & (h >= 0.05))
    return sorted(
        [[float(h[y, x]), float(x * 3.75), float(y * 3.75)] for y, x in zip(ys, xs)],
        reverse=True,
    )[:8]


@torch.inference_mode()
def infer(model, video, start, end, cuts=(), control=False):
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    images = []
    for _ in range(start, end + 1):
        ok, image = capture.read()
        if not ok or image.shape[:2] != (1080, 1920):
            raise ValueError(video)
        small = cv2.warpAffine(
            image, np.float32([[1 / 3.75, 0, 0], [0, 1 / 3.75, 0]]), (512, 288)
        )
        images.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    capture.release()
    data = torch.from_numpy(np.stack(images)).cuda().float() / 255
    data = (
        (data - data.new_tensor([0.485, 0.456, 0.406]))
        / data.new_tensor([0.229, 0.224, 0.225])
    ).permute(0, 3, 1, 2)
    result = []
    for i in range(len(images)):
        # Replicate endpoints at cuts. No context from adjacent shots.
        ids = [
            i if not i or start + i in cuts else i - 1,
            i,
            i if i + 1 == len(images) or start + i + 1 in cuts else i + 1,
        ]
        batch = data[[i] * 3 if control else ids].reshape(1, 9, 288, 512)
        h = model(batch)[0][0, 1].sigmoid().cpu().numpy()
        result.append(
            {"frame": start + i, "maximum": float(h.max()), "peaks": peaks(h)}
        )
    return result


if __name__ == "__main__":
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    model = load()
    folder = ROOT / "wasb_trial_v1"
    folder.mkdir(exist_ok=True)
    for name in ("development", "static_control", "project2", "project3", "psg_inter"):
        target = folder / (name + ".json")
        if target.exists():
            continue
        if name in ("development", "static_control"):
            path = Path("src/video/validation/Video Project 5.mp4")
            first, last, cuts = 78, 85, []
        else:
            source = ROOT / "role_multiclip_v1" / name
            path = Path(
                json.loads((source / "summary.json").read_text())["source_video"]
            )
            frames = json.loads((source / "observations.json").read_text())["frames"]
            first, last, cuts = (
                0,
                len(frames) - 1,
                [f["frame"] for f in frames if f.get("shot_boundary_suspected")],
            )
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        rows = infer(model, path, first, last, cuts, name == "static_control")
        report = {
            "video": path.name,
            "sha": hashlib.sha256(path.read_bytes()).hexdigest(),
            "pins": PINS,
            "seconds": time.perf_counter() - t,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "frames": rows,
        }
        target.write_text(json.dumps(report))
        print(
            name,
            len(rows),
            report["seconds"],
            report["peak_bytes"],
            sum(bool(r["peaks"]) for r in rows),
            flush=True,
        )

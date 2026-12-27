"""Lazy, cached PnLCalib inference using a locally reviewed source snapshot."""

import copy
import hashlib
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import torch
import yaml


class SemanticBackend:
    """Load official models once per processing session, with no runtime downloads."""

    def __init__(self, cache, source=Path("exports/pnlcalib_review"),
                 weights=Path("models/pnlcalib"), device=None):
        self.cache = Path(cache)
        self.source, self.weights = Path(source), Path(weights)
        selected = str(device) if device is not None else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = f"cuda:{selected}" if selected.isdigit() else selected
        self.models = None
        self.identity = None
        # Cached predictions also need the reviewed upstream geometry definitions.
        source_path = str(self.source.resolve())
        if source_path not in sys.path:
            sys.path.insert(0, source_path)

    def _load(self):
        sys.path.insert(0, str(self.source.resolve()))
        self.heatmap = importlib.import_module("utils.utils_heatmap")
        self.camera_type = importlib.import_module("utils.utils_calib").FramebyFrameCalib
        self.models = []
        for module, config, name in (
            ("model.cls_hrnet", "hrnetv2_w48.yaml", "SV_kp"),
            ("model.cls_hrnet_l", "hrnetv2_w48_l.yaml", "SV_lines"),
        ):
            factory = importlib.import_module(module).get_cls_net
            model = factory(yaml.safe_load((self.source / "config" / config).read_text()))
            model.load_state_dict(torch.load(self.weights / name, map_location="cpu", weights_only=True))
            self.models.append(model.eval().to(self.device))

    def predict(self, frame):
        """Return model estimates cached by exact frame bytes and inference protocol."""
        digest = hashlib.sha256(frame.tobytes() + str(frame.shape).encode()).hexdigest()
        if self.identity is None:
            checksums = []
            for name in ("SV_kp", "SV_lines"):
                with (self.weights / name).open("rb") as file:
                    checksums.append(hashlib.file_digest(file, "sha256").hexdigest())
            for name in ("model/cls_hrnet.py", "model/cls_hrnet_l.py", "utils/utils_heatmap.py",
                         "utils/utils_calib.py", "utils/utils_optimize.py",
                         "config/hrnetv2_w48.yaml", "config/hrnetv2_w48_l.yaml"):
                checksums.append(hashlib.sha256((self.source / name).read_bytes()).hexdigest())
            self.identity = hashlib.sha256("".join(checksums).encode()).hexdigest()
        target = self.cache / f"{digest}_{self.identity}_pnl_sv_v1.json"
        if target.exists():
            return json.loads(target.read_text(encoding="utf-8"))
        if self.models is None:
            self._load()
        tensor = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
        tensor = torch.nn.functional.interpolate(
            tensor.float().unsqueeze(0) / 255, (540, 960),
            mode="bilinear", align_corners=False, antialias=True,
        ).to(self.device)
        with torch.inference_mode():
            points = self.heatmap.coords_to_dict(
                self.heatmap.get_keypoints_from_heatmap_batch_maxpool(self.models[0](tensor)[:, :-1]),
                threshold=0.3434,
            )[0]
            lines = self.heatmap.coords_to_dict(
                self.heatmap.get_keypoints_from_heatmap_batch_maxpool_l(self.models[1](tensor)[:, :-1]),
                threshold=0.7867,
            )[0]
        points, lines = self.heatmap.complete_keypoints(points, lines, 960, 540, normalize=True)
        camera = self.camera_type(iwidth=frame.shape[1], iheight=frame.shape[0], denormalize=True)
        camera.update(copy.deepcopy(points), copy.deepcopy(lines))
        fit = camera.heuristic_voting_ground(refine_lines=True)
        result = {
            "image_size": list(frame.shape[1::-1]), "frame_sha256": digest,
            "source_commit": "42088864170f75ea02e76d20e9a9a1db59edb3e3",
            "inference_identity": self.identity,
            "keypoints_normalized": points, "lines_normalized": lines, "calibration": fit,
            "status": "unvalidated_model_estimate",
        }
        encoded = json.dumps(result, default=lambda value: value.tolist(), allow_nan=False)
        self.cache.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.cache, suffix=".partial", delete=False
            ) as file:
                temporary = file.name
                file.write(encoded)
            os.replace(temporary, target)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)
        return result

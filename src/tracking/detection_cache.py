"""Persist real post-NMS detections before tracker callbacks replace result boxes."""

import hashlib
import json
from pathlib import Path


class DetectionRecorder:
    """Register before model.track() installs its own postprocess callback.

    This saves actual scores/classes, not reconstructed scores from tracked rows.
    It supports tracker replay, but cannot recover boxes already removed by NMS.
    """

    def __init__(self, weights, output, tracking_classes=None):
        self.output = Path(output)
        with Path(weights).open("rb") as file:
            self.identity = hashlib.file_digest(file,"sha256").hexdigest()
        self.frame_index = None
        self.tracking_classes = tracking_classes

    def __call__(self, predictor):
        if self.frame_index is None or len(predictor.results) != 1:
            raise ValueError("Raw detection recording expects one explicitly indexed source frame.")
        result = predictor.results[0]
        boxes = result.boxes
        predictions = [] if boxes is None else [
            {"xyxy": box, "confidence": score, "class_id": int(label)}
            for box,score,label in zip(boxes.xyxy.cpu().tolist(),boxes.conf.cpu().tolist(),
                                       boxes.cls.cpu().tolist(),strict=True)]
        image = result.orig_img
        record = {"frame": self.frame_index, "stage": "post_NMS_before_tracking",
                  "weights_sha256": self.identity, "class_names": result.names,
                  "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                  "native_shape": list(image.shape), "predictions": predictions}
        settings = getattr(predictor, "args", None)
        record["inference_settings"] = {name:getattr(settings,name,None)
                                        for name in ("imgsz","conf","iou","classes","agnostic_nms")}
        self.output.mkdir(parents=True, exist_ok=True)
        target = self.output / f"{self.frame_index:06d}.json"
        if target.exists():
            raise FileExistsError("Refusing to overwrite cached detector observations.")
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(record),encoding="utf-8")
        temporary.replace(target)
        if self.tracking_classes is not None and boxes is not None:
            # Retain all detections in the cache while tracking only people.
            mask = boxes.cls == -1
            for label in self.tracking_classes:
                mask |= boxes.cls == label
            result.boxes = boxes[mask]
            features = getattr(result, "feats", None)
            if features is not None:
                if len(features) != len(boxes):
                    raise ValueError("ReID features do not align with shared detections.")
                result.feats = features[mask]

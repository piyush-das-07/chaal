"""Experimental paint-only appearance control; never a detector rejection rule."""

import cv2
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


def context_features(image, center, box=None, *, fixed=True):
    """Compare equal native-pixel support with the old box-dependent support.

    Point-centred windows are oracle-localized appearance inputs, not box labels.
    Border pixels use OpenCV's replicated support, as in the original control.
    """
    point = np.asarray(center, dtype=float)
    if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
            or point.shape != (2,) or not np.isfinite(point).all()
            or np.any(point < 0) or np.any(point >= [image.shape[1], image.shape[0]])):
        raise ValueError("Use a uint8 BGR image and finite in-image centre")
    side, aspect = 24, 1.
    if not fixed:
        bounds = np.asarray(box, dtype=float)
        if (bounds.shape != (4,) or not np.isfinite(bounds).all()
                or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]):
            raise ValueError("Variable support requires a finite positive-area box")
        width, height = bounds[2:] - bounds[:2]
        side = round(2 * max(6, width, height))
        aspect = width / max(1, height)
    patch = cv2.getRectSubPix(image, (side, side), tuple(point.astype(float)))
    patch = cv2.resize(patch, (24, 24))
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(float) / 255
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(float) / 255
    return np.r_[cv2.resize(lab, (6, 6)).ravel(), gray.std(),
                 cv2.Laplacian(gray, cv2.CV_64F).var(), aspect]


def grouped_paint_predictions(examples, feature_rows):
    """Fit only confirmed paint, excluding each test sample's complete match.

    Each example has id, group and kind. Ball kinds define evaluation strata;
    they are never passed as training labels or used to fit standardization.
    """
    features = np.asarray(feature_rows, dtype=float)
    if (features.ndim != 2 or len(features) != len(examples)
            or not np.isfinite(features).all()):
        raise ValueError("Use finite features aligned to examples")
    ids = [e["id"] for e in examples]
    if len(ids) != len(set(ids)) or any(not e.get("group") for e in examples):
        raise ValueError("Examples need unique IDs and explicit match groups")
    if any(e["kind"] not in {"paint", "human_ball", "restart_ball"} for e in examples):
        raise ValueError("Unsupported supervision kind")
    predictions = [None] * len(examples)
    folds = []
    for group in sorted({e["group"] for e in examples}):
        train = [i for i, e in enumerate(examples) if e["kind"] == "paint" and e["group"] != group]
        test = [i for i, e in enumerate(examples) if e["group"] == group]
        folds.append({"held_out_group": group, "training_ids": [ids[i] for i in train],
                      "training_groups": sorted({examples[i]["group"] for i in train}),
                      "training_samples": len(train)})
        if len(train) < 2:
            for i in test:
                predictions[i] = {"id": ids[i], "paint_like": None,
                                  "score": None, "reason": "insufficient_other_match_paint"}
            continue
        model = make_pipeline(StandardScaler(), OneClassSVM(nu=.1, gamma="scale"))
        model.fit(features[train])
        scores = model.decision_function(features[test])
        for i, score in zip(test, scores, strict=True):
            predictions[i] = {"id": ids[i], "paint_like": bool(score >= 0),
                              "score": float(score),
                              "reason": "paint_appearance_inlier" if score >= 0 else "outside_paint_appearance"}
    return {"predictions": predictions, "folds": folds,
            "status": "paint-like appearance is not verified paint identity"}

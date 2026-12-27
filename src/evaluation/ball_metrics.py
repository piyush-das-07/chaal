"""Score ball-centre candidates against independent, per-frame annotations."""

from math import dist, isfinite
from statistics import mean, median

from src.detection.ball_detector import BallCandidate


def compare_reviewed_ball_methods(items, methods, video_sha256, radius_pixels):
    """Force identical processed-frame coverage before comparing detector/tracker methods."""
    if not methods:
        raise ValueError("Supply at least one method's processed-frame candidate map.")
    common = set.intersection(*(set(frames) for frames in methods.values()))
    return {"common_processed_frames": sorted(common),
            "methods": {name: score_reviewed_ball_labels(items, {key:value for key,value in frames.items()
                                                               if key in common}, video_sha256, radius_pixels)
                        for name, frames in methods.items()}}


def score_reviewed_ball_labels(items, candidates, video_sha256, radius_pixels):
    """Score only reviewed, localizable/verified-negative labels with processed frames.

    Occluded and uncertain centres are unknown, not fabricated absences. Missing
    candidate keys mean the frame was not processed and must not become a miss.
    """
    labels, excluded = {}, {}
    for item in items:
        if item.get("video_sha256") != video_sha256 or item.get("reviewed") is not True:
            continue
        frame, visibility = item["frame"], item["visibility"]
        if frame in labels or frame in excluded:
            raise ValueError("Duplicate reviewed source-frame label.")
        if frame not in candidates:
            excluded[frame] = "unprocessed_by_method"
        elif visibility in {"occluded", "uncertain"}:
            excluded[frame] = visibility
        elif visibility == "visible":
            center = item.get("center_pixels")
            if (center is None or len(center) != 2 or not all(isfinite(value) for value in center)
                    or not 0 <= center[0] < item["width"] or not 0 <= center[1] < item["height"]):
                raise ValueError("Visible annotation needs an in-image centre.")
            labels[frame] = center
        elif visibility in {"absent", "out_of_view"}:
            labels[frame] = None
        else:
            raise ValueError("Unsupported visibility state.")
    return {**score_ball_positions(labels, candidates, radius_pixels), "excluded_frames": excluded,
            "source_video_sha256": video_sha256,
            "continuity_recovery_metrics": None,
            "continuity_reason": "Dense reviewed sequences are required; sparse labels do not verify gap recovery."}


def score_ball_positions(
    labels: dict[int, tuple[float, float] | None],
    candidates: dict[int, list[BallCandidate]],
    radius_pixels: float,
) -> dict:
    """Match at most one candidate per visible label. A null label means verified absent."""
    if not isfinite(radius_pixels) or radius_pixels <= 0:
        raise ValueError("Matching radius must be positive.")
    true_positives = false_positives = false_negatives = 0
    outcomes = []
    matched_errors = []
    for frame, label in sorted(labels.items()):
        if label is not None and (len(label) != 2 or not all(isfinite(value) for value in label)):
            raise ValueError("Visible labels require two finite image coordinates.")
        detections = candidates.get(frame, [])
        nearest = (
            min((dist(label, candidate.center) for candidate in detections), default=None)
            if label is not None else None
        )
        matched = nearest is not None and nearest <= radius_pixels
        if matched:
            matched_errors.append(nearest)
        true_positives += int(matched)
        false_positives += len(detections) - int(matched)
        false_negatives += int(label is not None and not matched)
        outcomes.append({
            "frame": frame,
            "visible": label is not None,
            "candidates": len(detections),
            "nearest_error_pixels": nearest,
            "matched": matched,
        })

    predicted = true_positives + false_positives
    visible = true_positives + false_negatives
    return {
        "labelled_frames": len(labels),
        "visible_frames": visible,
        "radius_pixels": radius_pixels,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": true_positives / predicted if predicted else None,
        "recall": true_positives / visible if visible else None,
        "F1": (2 * true_positives / (2 * true_positives + false_positives + false_negatives)
               if 2 * true_positives + false_positives + false_negatives else None),
        "false_positives_per_labelled_frame": false_positives / len(labels) if labels else None,
        "mean_matched_localization_error_pixels": mean(matched_errors) if matched_errors else None,
        "median_matched_localization_error_pixels": median(matched_errors) if matched_errors else None,
        "outcomes": outcomes,
    }

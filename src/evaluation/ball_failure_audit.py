"""Reference-gated ball failure metrics; unknown positions are never fabricated."""

from collections import Counter, defaultdict
from itertools import pairwise
from math import dist, isfinite
from statistics import mean


def _center(observation):
    if observation is None:
        return None
    if "center_pixels" in observation:
        return observation["center_pixels"]
    a, b, c, d = observation["xyxy"]
    return [(a + c) / 2, (b + d) / 2]


def validate_labels(records, labels):
    """Bind review to exact source/frame/image; admit pending labels without scoring."""
    expected = {(r["window_id"], r["frame"]): r for r in records}
    if len(expected) != len(records):
        raise ValueError("Duplicate audit source frame")
    actual = {}
    for label in labels:
        key = (label.get("window_id"), label.get("frame"))
        if key not in expected or key in actual:
            raise ValueError("Foreign or duplicate review frame")
        row = expected[key]
        for field in ("video_sha256", "image_sha256", "width", "height"):
            if label.get(field) != row[field]:
                raise ValueError("Review source/image mismatch")
        status = label.get("review_status")
        if status not in {"pending", "assistant_visual_review", "human_verified"}:
            raise ValueError("Unknown review status")
        if status == "human_verified":
            if not isinstance(label.get("reviewed_by"), str) or not label["reviewed_by"].strip():
                raise ValueError("Verified labels require reviewer provenance")
            visibility, point = label.get("visibility"), label.get("center_pixels")
            if visibility not in {"visible", "occluded", "absent", "out_of_view", "uncertain"}:
                raise ValueError("Unknown visibility")
            if visibility == "visible":
                if (not isinstance(point, list) or len(point) != 2
                        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v) for v in point)
                        or not 0 <= point[0] < row["width"] or not 0 <= point[1] < row["height"]):
                    raise ValueError("Visible reference needs native coordinates")
            elif point is not None:
                raise ValueError("Do not invent coordinates for hidden/unknown balls")
            if label.get("occlusion") not in {"none", "partial", "full", "unknown"}:
                raise ValueError("Explicit occlusion status required")
            if visibility == "occluded" and label["occlusion"] != "full":
                raise ValueError("Fully hidden visibility requires full occlusion")
        actual[key] = label
    if set(actual) != set(expected):
        raise ValueError("Review must preserve every audit frame, including pending")
    return actual


def failure_category(record, label, radius):
    """Proximate policy mechanism, not a causal counterfactual or automatic GT."""
    if label.get("review_status") != "human_verified" or label.get("visibility") != "visible":
        return "unresolved_reference"
    point = label["center_pixels"]
    result = record["methods"]["persistent_raw"]
    selected = _center(result["observation"])
    if selected is not None and dist(selected, point) <= radius:
        return "correct_selection"
    correct = [i for i, c in enumerate(record["candidates"]) if dist(_center(c), point) <= radius]
    if not correct:
        return "detector_recall"
    reason = result["reason"]
    if "Identity horizon expired" in reason:
        return "reacquisition_expired"
    threshold = .5 if "Initialization requires" in reason else .15
    if all(record["candidates"][i]["confidence"] < threshold for i in correct):
        return "confidence_threshold"
    if "Initialization requires" in reason:
        return "initialization_requirements"
    diagnostics = {d["candidate_index"]: d for d in result["candidate_diagnostics"]}
    if all(diagnostics[i]["rejected"] == "outside_motion_gate" for i in correct):
        return "motion_prediction_or_association_gate"
    if "Recovery requires" in reason:
        return "reacquisition_confirmation"
    return "association_wrong_selection" if selected is not None else "association_ambiguity"


def evaluate_failure_audit(records, labels, radius=20):
    """Score detections and predictions separately; require dense truth for runs.

    FPR uses verified absent/out-of-view frames only. Fully occluded/uncertain
    frames cannot establish a coordinate error or a false detection. Fragmentation
    counts correct-visible runs broken by missed visible frames, never ID values.
    Reacquisition episodes are right-censored if no correct return is reviewed.
    """
    if not isfinite(radius) or radius <= 0:
        raise ValueError("Positive finite scoring radius required")
    truth = validate_labels(records, labels)
    windows = defaultdict(list)
    for row in records:
        windows[row["window_id"]].append(row)
    for rows in windows.values():
        rows.sort(key=lambda r: r["frame"])
        if any(b["frame"] != a["frame"] + 1 for a, b in pairwise(rows)):
            raise ValueError("Dense source frames required within each window")
    complete = {name for name, rows in windows.items() if all(
        truth[(name, r["frame"])]["review_status"] == "human_verified"
        and truth[(name, r["frame"])]["visibility"] != "uncertain" for r in rows)}
    methods = set(records[0]["methods"]) if records else set()
    stats = {}
    outcomes = []
    for method in sorted(methods):
        counts = Counter()
        localization, selected_errors, prediction_errors = [], [], []
        for row in records:
            label = truth[(row["window_id"], row["frame"])]
            if label["review_status"] != "human_verified":
                continue
            visibility = label["visibility"]
            result = row["methods"][method]
            observation = _center(result["observation"])
            if visibility == "visible":
                counts["visible"] += 1
                point = label["center_pixels"]
                correct_indices = [i for i, c in enumerate(row["candidates"])
                                   if dist(_center(c), point) <= radius]
                counts["candidate_available"] += bool(correct_indices)
                error = None if observation is None else dist(observation, point)
                matched = error is not None and error <= radius
                counts["correct"] += matched
                counts["wrong_visible_selection"] += error is not None and not matched
                counts["correct_given_available"] += matched and bool(correct_indices)
                if error is not None:
                    selected_errors.append(error)
                if matched:
                    localization.append(error)
                predicted = result.get("prediction")
                if predicted is not None:
                    prediction_errors.append(dist(predicted["center_pixels"], point))
                if method == "persistent_raw":
                    outcomes.append({"window_id": row["window_id"], "frame": row["frame"],
                                     "correct_candidate_indices": correct_indices, "matched": matched,
                                     "selected_error_pixels": error,
                                     "failure_category": failure_category(row, label, radius)})
            elif visibility in {"absent", "out_of_view"}:
                counts["negative"] += 1
                counts["false_positive_negative_frame"] += observation is not None
            elif visibility == "occluded":
                counts["occluded_unknown_coordinate"] += 1
        longest, fragmentation, episodes = 0, 0, []
        for window_id in complete:
            run, had_correct, gap = 0, False, False
            episode, previous_visibility = None, None
            rows = windows[window_id]
            for row in rows:
                label = truth[(window_id, row["frame"])]
                visible = label["visibility"] == "visible"
                position = _center(row["methods"][method]["observation"])
                matched = visible and position is not None and dist(position, label["center_pixels"]) <= radius
                if not visible or row.get("cut"):
                    run, had_correct, gap = 0, False, False
                    if episode is not None:
                        episodes.append(episode | {"latency_frames": None, "right_censored": True})
                        episode = None
                    if row.get("cut"):
                        previous_visibility = None
                if visible:
                    if episode is None and previous_visibility is None and not matched:
                        episode = {"window_id": window_id, "start_frame": row["frame"],
                                   "start_timestamp": row["timestamp"],
                                   "kind": "left_censored_untracked_start", "left_censored": True}
                    if episode is None and (previous_visibility == "occluded" or had_correct and not matched):
                        episode = {"window_id": window_id, "start_frame": row["frame"],
                                   "start_timestamp": row["timestamp"],
                                   "left_censored": False,
                                   "kind": "occlusion_return" if previous_visibility == "occluded" else "visible_tracking_gap"}
                    if matched:
                        run += 1
                        longest = max(longest, run)
                        fragmentation += had_correct and gap
                        had_correct, gap = True, False
                        if episode is not None:
                            elapsed = row["timestamp"] - episode["start_timestamp"]
                            episodes.append(episode | {
                                "latency_frames": None if episode["left_censored"] else row["frame"] - episode["start_frame"],
                                "latency_seconds": None if episode["left_censored"] else elapsed,
                                "latency_lower_bound_seconds": elapsed if episode["left_censored"] else None,
                                "right_censored": False})
                            episode = None
                    else:
                        run = 0
                        gap = had_correct
                previous_visibility = label["visibility"]
            if episode is not None:
                episodes.append(episode | {"latency_frames": None, "right_censored": True})
        uncensored = [e["latency_seconds"] for e in episodes
                      if not e["right_censored"] and not e.get("left_censored")]
        stats[method] = {
            **dict(counts),
            "visible_ball_recall": counts["correct"] / counts["visible"] if counts["visible"] else None,
            "association_accuracy_given_candidate": counts["correct_given_available"] / counts["candidate_available"] if counts["candidate_available"] else None,
            "false_positive_rate_verified_negative": counts["false_positive_negative_frame"] / counts["negative"] if counts["negative"] else None,
            "mean_correct_localization_error_pixels": mean(localization) if localization else None,
            "mean_selected_error_all_visible_pixels": mean(selected_errors) if selected_errors else None,
            "prediction_only_mean_error_pixels": mean(prediction_errors) if prediction_errors else None,
            "prediction_only_scored_frames": len(prediction_errors),
            "visible_fragmentation": fragmentation if complete else None,
            "longest_correct_continuous_frames": longest if complete else None,
            "reacquisition_episodes": episodes,
            "mean_uncensored_reacquisition_seconds": mean(uncensored) if uncensored else None,
        }
    mechanisms = Counter(o["failure_category"] for o in outcomes)
    return {"frames": len(records), "verified_frames": sum(l["review_status"] == "human_verified" for l in labels),
            "pending_frames": sum(l["review_status"] != "human_verified" for l in labels),
            "complete_windows": sorted(complete), "radius_pixels": radius, "methods": stats,
            "persistent_verified_outcomes": outcomes, "proximate_mechanism_counts": dict(mechanisms),
            "limitations": "Sparse labels cannot establish dense runs or recovery; mechanisms are not isolated causal contributions; constant IDs are never scored"}

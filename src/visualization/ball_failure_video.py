"""Local diagnostic overlays; predictions and observed measurements stay distinct."""

import textwrap

import cv2
import numpy as np

METHODS = ("greedy_raw", "existing_kalman_raw", "persistent_raw")


def diagnostic_panel(image, record, method, history):
    panel = np.zeros((680, 960, 3), np.uint8)
    view = cv2.resize(image, (960, 540))
    sx, sy = 960 / image.shape[1], 540 / image.shape[0]

    def point(p):
        return round(p[0] * sx), round(p[1] * sy)

    for i, candidate in enumerate(record["candidates"]):
        a, b, c, d = candidate["xyxy"]
        cv2.rectangle(view, point((a, b)), point((c, d)), (140, 140, 140), 1)
        cv2.putText(view, f'{i}:{candidate["confidence"]:.2f}', point((a, b - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .35, (220, 220, 220), 1, cv2.LINE_AA)
    result = record["methods"][method]
    trail = []
    for old in reversed(history[-15:]):
        selected = old["methods"][method]["observation"]
        if selected is None or old.get("cut"):
            break
        a, b, c, d = selected["xyxy"]
        trail.append(point(((a + c) / 2, (b + d) / 2)))
    if len(trail) > 1:
        cv2.polylines(view, [np.array(trail, np.int32)], False, (60, 230, 80), 2)
    observation, prediction = result["observation"], result.get("prediction")
    if observation is not None:
        a, b, c, d = observation["xyxy"]
        cv2.circle(view, point(((a + c) / 2, (b + d) / 2)), 10, (60, 255, 80), 2)
    if prediction is not None:
        cv2.drawMarker(view, point(prediction["center_pixels"]), (255, 100, 240),
                       cv2.MARKER_TILTED_CROSS, 20, 2)
    panel[130:670] = view
    identity = f'{result.get("ball_id")}/epoch{result.get("identity_epoch")}' if method == "persistent_raw" else "not provided"
    confidence = "n/a" if observation is None else f'{observation["confidence"]:.3f}'
    lines = [method, f'frame {record["frame"]} | ID {identity} | {result["state"]} | conf {confidence}',
             *textwrap.wrap(result["reason"], 100)[:2],
             'Gray=candidates  Green=measurement/trail  Magenta=PREDICTION; ID is unverified']
    for i, line in enumerate(lines):
        cv2.putText(panel, line, (12, 23 + i * 23), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (235, 235, 235), 1, cv2.LINE_AA)
    return panel


def comparison_frame(image, record, history):
    return cv2.hconcat([diagnostic_panel(image, record, method, history) for method in METHODS])

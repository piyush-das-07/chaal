"""Shared OpenCV tactical rendering for snapshots and bounded video exports."""

import json

import cv2
import numpy as np

from src.storage.cache import BoundedCache
from src.tactical.projection import project

COLOURS = {"TEAM_1": (246, 139, 167), "TEAM_2": (153, 211, 52)}
DEFAULT_LAYERS = {"markers", "ids", "hulls", "centroids", "lines"}
PITCH_BACKGROUNDS = BoundedCache(max_entries=8, max_bytes=16 * 1024 * 1024)


def geometry_paths(bundle, layers):
    """Generate metric-space paths once for browser and video renderers."""
    paths = []
    geometry, metrics = bundle["geometry"], bundle["metrics"]
    if "manual" in layers:
        for group in bundle["source"].get("manual_groups", []):
            people = [p for p in metrics["individuals"] if p["track_id"] in group["track_ids"]]
            if len(people) == len(group["track_ids"]) and len(people) > 1:
                paths.append({"team": "", "points": [[p["x"], p["y"]] for p in sorted(people, key=lambda p:p["y"])],
                              "label": "Manual: " + group["label"]})
    for team, shape in metrics["teams"].items():
        if not shape["available"]:
            continue
        x, y = shape["centroid_metres"]
        if "hulls" in layers:
            paths.append(
                {"team": team, "points": shape["hull"], "closed": True, "fill": True}
            )
        if "centroids" in layers:
            paths.append(
                {"team": team, "points": [[x - 1, y], [x + 1, y]], "label": "centroid"}
            )
            paths.append({"team": team, "points": [[x, y - 1], [x, y + 1]]})
        if "dimensions" in layers:
            pts = np.array(shape["points"])
            low, high = pts.min(axis=0), pts.max(axis=0)
            paths.extend(
                [
                    {
                        "team": team,
                        "points": [[x, low[1]], [x, high[1]]],
                        "label": f"width {shape['width_metres']:.1f}m",
                    },
                    {
                        "team": team,
                        "points": [[low[0], y], [high[0], y]],
                        "label": f"depth {shape['depth_metres']:.1f}m",
                    },
                ]
            )
        if "lines" in layers and shape["formation"]["available"]:
            for line in shape["formation"]["lines"]:
                if len(line["points"]) > 1:
                    paths.append({"team": team, "points": line["points"]})
        if "neighbours" in layers:
            pts = np.array(shape["points"])
            # Minimum spanning tree connects nearby teammates without all-to-all clutter.
            seen = {0}
            while len(seen) < len(pts):
                _, a, b = min(
                    (float(np.linalg.norm(pts[i] - pts[j])), i, j)
                    for i in seen
                    for j in range(len(pts))
                    if j not in seen
                )
                paths.append(
                    {
                        "team": team,
                        "points": [pts[a].tolist(), pts[b].tolist()],
                        "label": None,
                    }
                )
                seen.add(b)
    if "zones" in layers:
        length, width = geometry["length"], geometry["width"]
        for fraction in (-0.3, -0.1, 0.1, 0.3):
            paths.append(
                {
                    "team": "",
                    "points": [
                        [-length / 2, width * fraction],
                        [length / 2, width * fraction],
                    ],
                }
            )
        for fraction in (-1 / 6, 1 / 6):
            paths.append(
                {
                    "team": "",
                    "points": [
                        [length * fraction, -width / 2],
                        [length * fraction, width / 2],
                    ],
                }
            )
    return paths


def draw_paths(image, paths, transform):
    for path in paths:
        points = transform(path["points"])
        if (
            points is None
            or not np.isfinite(points).all()
            or np.max(np.abs(points)) > 1e6
        ):
            continue
        points = np.rint(points).astype(np.int32)
        colour = COLOURS.get(path["team"], (180, 180, 180))
        if path.get("fill") and len(points) > 2:
            x, y, width, height = cv2.boundingRect(points)
            left, top = max(0, x), max(0, y)
            right, bottom = (
                min(image.shape[1], x + width),
                min(image.shape[0], y + height),
            )
            if right > left and bottom > top:
                region = image[top:bottom, left:right]
                overlay = region.copy()
                cv2.fillPoly(overlay, [points - [left, top]], colour)
                cv2.addWeighted(overlay, 0.16, region, 0.84, 0, region)
        cv2.polylines(
            image, [points], path.get("closed", False), colour, 2, cv2.LINE_AA
        )
        if path.get("label"):
            cv2.putText(
                image,
                path["label"],
                tuple(points[0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                colour,
                1,
                cv2.LINE_AA,
            )


def video_overlay(image, bundle, layers=None):
    layers = DEFAULT_LAYERS if layers is None else set(layers)
    result = image.copy()
    source = bundle["source"]
    inverse = source["calibration"]["inverse"]
    if inverse is not None:
        draw_paths(
            result,
            geometry_paths(bundle, layers),
            lambda points: project(points, np.array(inverse)),
        )
    for p in source["players"]:
        colour = COLOURS.get(p["team"], (170, 170, 170))
        if p["foot"] is None:
            continue
        x, y = np.rint(p["foot"]).astype(int)
        if "markers" in layers:
            cv2.ellipse(result, (x, y), (15, 5), 0, 0, 360, colour, 2, cv2.LINE_AA)
        if "boxes" in layers and p["box"]:
            a, b, c, d = map(int, p["box"])
            cv2.rectangle(result, (a, b), (c, d), colour, 1)
        if "ids" in layers:
            cv2.putText(
                result,
                str(p["track_id"]),
                (x + 10, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                colour,
                2,
                cv2.LINE_AA,
            )
        if "names" in layers and (p["name"] or p["shirt_number"] is not None):
            cv2.putText(
                result,
                f"{p['name'] or ''} {p['shirt_number'] or ''}",
                (x + 10, y - 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                colour,
                1,
            )
    cv2.putText(
        result,
        f"Frame {source['frame']} | {source['timestamp']:.3f}s | Experimental",
        (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (245, 245, 245),
        1,
    )
    if inverse is None and layers & {
        "hulls",
        "lines",
        "dimensions",
        "zones",
        "centroids",
        "neighbours",
    }:
        cv2.putText(
            result,
            "Projected pitch geometry unavailable",
            (15, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 205, 255),
            1,
        )
    return result


def pitch_image(bundle, layers=None, size=(960, 640)):
    g = bundle["geometry"]
    scale = min((size[0] - 70) / g["length"], (size[1] - 70) / g["width"])

    def transform(points):
        return np.asarray(points) * scale + [size[0] / 2, size[1] / 2]

    token = (size, g["length"], g["width"], json.dumps(g["layout"]["lines"]))
    background = PITCH_BACKGROUNDS.get(token)
    if background is None:
        background = np.full((size[1], size[0], 3), (29, 36, 25), np.uint8)
        draw_paths(
            background,
            [{"team": "", "points": line} for line in g["layout"]["lines"]],
            transform,
        )
        background.flags.writeable = False
        PITCH_BACKGROUNDS.put(token, background, background.nbytes)
    image = background.copy()
    draw_paths(
        image,
        geometry_paths(bundle, DEFAULT_LAYERS if layers is None else layers),
        transform,
    )
    for p in bundle["metrics"]["individuals"]:
        xy = np.rint(transform([[p["x"], p["y"]]])[0]).astype(int)
        cv2.circle(image, tuple(xy), 7, COLOURS[p["team"]], -1, cv2.LINE_AA)
    return image

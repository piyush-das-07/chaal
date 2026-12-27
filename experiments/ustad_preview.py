"""Build a standalone, read-only Ustad preview from local development geometry."""

import hashlib
import json
import math
from pathlib import Path

CLIPS = ("psg_inter", "project2", "project3")
SOURCE = Path("exports/observed_team_shapes_v1")
TEMPLATE = Path("src/ustad/preview.html")


def subset(team):
    count = team["visible_players"]
    if type(count) is not int or count < 0:
        raise ValueError("Invalid player count")
    if count > 10:
        return {
            "reason": "More than ten outfield tracks. Check duplicate or role labels."
        }
    if team["available"] is not True or count < 3:
        return {"reason": "Too few reliable positions or conflicting track IDs."}
    points = team["points"]
    ids = team["track_ids"]
    if len(points) != count or len(ids) != count or len(set(ids)) != count:
        raise ValueError("Inconsistent track set")
    for x, y in points:
        if not (-52.5 <= x <= 52.5 and -34 <= y <= 34):
            raise ValueError("Outside pitch")
    for axis, key in enumerate(("depth_metres", "width_metres")):
        values = [p[axis] for p in points]
        if not math.isclose(max(values) - min(values), team[key], abs_tol=1e-5):
            raise ValueError("Cached span mismatch")
    return {"points": points}


def build():
    pack = {}
    for clip in CLIPS:
        raw = (SOURCE / f"{clip}.json").read_bytes()
        geometry = json.loads(
            (Path("exports/role_multiclip_v1") / clip / "summary.json").read_bytes()
        )["geometry"]
        if (geometry["length_metres"], geometry["width_metres"]) != (105, 68):
            raise ValueError("Unsupported geometry")
        frames = []
        for i, row in enumerate(json.loads(raw)):
            time = row["timestamp"]
            if row["frame"] != i or not math.isfinite(time) or time < 0:
                raise ValueError("Invalid frame reference")
            frames.append(
                {
                    "time": time,
                    "teams": [
                        subset(row["teams"][key]) for key in ("TEAM_1", "TEAM_2")
                    ],
                }
            )
        pack[clip] = {"frames": frames, "sha": hashlib.sha256(raw).hexdigest()}
    return pack


def template():
    engine = Path("src/studio/web_v2/shapeConversation.js").read_text(encoding="utf8")
    return TEMPLATE.read_text(encoding="utf8").replace(
        "__SHAPE_ENGINE__", engine.replace("export {readShape};", "")
    )


if __name__ == "__main__":
    data = json.dumps(build(), allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    output = Path("exports/ustad_preview_v1/index.html")
    output.parent.mkdir(exist_ok=True)
    output.write_text(template().replace("__DATA__", data), encoding="utf8")
    print(output.resolve())

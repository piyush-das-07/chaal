"""Add source-locked comparison lenses to the preserved Match Studio v2 shell."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import cv2

from src.tracking.attached_ball import states

ROOT = Path("exports")
BASE = ROOT / "analyst_showcase_v2"
OUT = ROOT / "analyst_showcase_v3_2"
REPLAY = ROOT / "broadcast_replay_v1"
BROADCAST = ROOT / "integrated_broadcast_full_v1"
ROLES = ROOT / "role_conflicts_v1/broadcast"
NATIVE = ROOT / "native_reid_windows_v1"
MOTION = ROOT / "departure_control_v1"
SCALE = ROOT / "selective_refresh_v1"
DEVELOPMENT = ROOT / "match_ball_frames_v1"
PAINT = ROOT / "role_spot_pipeline_v1"
FILES = [
    ROOT / "gap_refresh_v1/colour_report.json",
    ROOT / "gap_refresh_v1/report.json",
    ROOT / "gap_refresh_v1/ball_comparison.mp4",
    ROOT / "gap_refresh_v1/ball_comparison.json",
    ROOT / "scale_readings_v1/report.json",
    MOTION / "report.json",
    SCALE / "report.json",
    SCALE / "phase_control.json",
    NATIVE / "report.json",
    NATIVE / "links_with_kit.json",
    NATIVE / "replay.json",
    ROLES / "diagnosis.json",
    ROLES / "robust_roles.json",
    ROLES / "report.json",
    ROLES / "context.png",
]
CLIPS = [
    ("project3", "lazio_roma", "Lazio – Roma", 200),
    ("psg_inter", "psg_inter", "PSG – Inter", 0),
    ("project2", None, "Project 2 · free kick", 4),
    ("newcastle", "newcastle_manchester", "Newcastle – Manchester", 225),
]


def read(p):
    return json.loads(p.read_bytes())


def check_video(path, n, digest=None, first=None):
    if digest:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if [cap.get(j) for j in (3, 4, 5, 7)] != [1920, 1080, 30, n]:
            raise ValueError(path)
        if first:
            ok, im = cap.read()
            if not ok or hashlib.sha256(im.tobytes()).hexdigest() != first:
                raise ValueError(path)
    finally:
        cap.release()
    return path.resolve().as_uri()


def ball_arm(layers, path, cuts, penalties=None, size=None):
    if any(v is not None and len(v) != len(path) for v in (layers, penalties, size)):
        raise ValueError("Incomplete path")
    for i, (row, j) in enumerate(zip(layers, path, strict=True)):
        if j is not None and not 0 <= j < len(row):
            raise ValueError("Missing candidate")
        if penalties is not None and len(penalties[i]) != len(row):
            raise ValueError("Missing score")
    return {
        "layers": layers,
        "path": path,
        "states": list(states(path, layers, cuts)),
        "size": size if size is not None else [640] * len(path),
        "penalties": penalties,
    }


def ball_cases():
    labels = read(DEVELOPMENT / "ball_annotations.json")["items"]
    paints = read(PAINT / "candidate_class_annotations.json")["items"]
    full = []
    windows = []
    for key, group, title, focus in CLIPS:
        trial = read(MOTION / f"{key}.json")
        record = read(REPLAY / f"{key}_paths.json")
        if key == "newcastle":
            layers = read(DEVELOPMENT / "newcastle_role_full.json")
        else:
            layers = read(PAINT / f"{key}.json")["layers"]
        n = len(layers)
        refresh = read(SCALE / f"{group}.json") if group else None
        if refresh:
            src = Path("src/video/validation") / refresh["file"]
            url = check_video(src, n, refresh["sha256"])
        else:
            root = ROOT / "role_multiclip_v1" / key
            src = Path(read(root / "summary.json")["source_video"])
            url = check_video(
                src, n, first=read(root / "predictions/000000.json")["image_sha256"]
            )
        reviews = {}
        for p in paints:
            if p["clip"] == key and p["class"] == "paint":
                a, b, c, d = p["box"]
                reviews.setdefault(p["frame"], []).append(
                    ["paint", (a + c) / 2, (b + d) / 2]
                )
        for p in labels:
            if p["match"] == group and p["visibility"] == "visible":
                if p["video_sha256"] != refresh["sha256"]:
                    raise ValueError("Wrong review source")
                reviews.setdefault(p["frame"], []).append(["ball", *p["center_pixels"]])
        cuts = trial["cuts"]
        costs = [
            [(d or {}).get("penalty", 0) for d in row] for row in record["details"]
        ]
        methods = {
            "Raw path": ball_arm(layers, record["paths"]["role_raw"], cuts),
            "Attachment": ball_arm(layers, trial["paths"]["persistent"], cuts, costs),
            "Sustained motion": ball_arm(
                layers, trial["paths"]["sustained"], cuts, trial["costs"]
            ),
        }
        full.append(
            {
                "group": "Ball · complete clips",
                "title": title,
                "url": url,
                "start": 0,
                "end": n - 1,
                "focus": focus,
                "reviews": reviews,
                "cuts": cuts,
                "methods": methods,
                "default": [
                    "Attachment" if key == "project3" else "Raw path",
                    "Sustained motion",
                ],
            }
        )
        if not refresh:
            continue
        arms = {}
        for tag, name in [
            ("low", "640"),
            ("high", "960"),
            ("adaptive", "Adaptive"),
            ("uniform", "Uniform"),
        ]:
            arm = refresh["methods"][tag]
            arms[name] = ball_arm(
                arm["layers"],
                arm["path"],
                refresh["cuts"],
                arm["penalties"],
                arm["size"],
            )
        count = len(arms["640"]["path"])
        gap = read(ROOT / "gap_refresh_v1" / f"{group}.json")
        colour = read(ROOT / "gap_refresh_v1/colour_report.json")["clips"][group]
        for tag, name in [("locked", "Gap refresh"), ("colour", "Gap + colour")]:
            arm = gap["methods"]["locked"]
            arms[name] = ball_arm(
                arm["layers"],
                colour["path"] if tag == "colour" else arm["path"],
                gap["cuts"],
                arm["penalties"],
                arm["size"],
            )
        if arms["640"]["layers"] != layers[:count]:
            raise ValueError("Different source rows")
        windows.append(
            {
                "group": "Ball · resolution windows",
                "title": title,
                "url": url,
                "start": 0,
                "end": count - 1,
                "focus": 225 if key == "newcastle" else 15,
                "reviews": {i: r for i, r in reviews.items() if i < count},
                "methods": arms,
                "cuts": refresh["cuts"],
                "default": ["640", "Gap + colour"],
            }
        )
    return full + windows


def people_cases(url):
    from experiments.crossing_probe import EVENTS

    results = []
    tracks = read(NATIVE / "replay.json")
    windows = read(NATIVE / "report.json")["windows"]
    for index, (a, b, x, y) in enumerate(EVENTS):
        start, end = windows[index]
        arms = {}
        for tag, name in [
            ("original", "Original ReID"),
            ("suppress", "Role suppression"),
            ("protect", "Protected appearance"),
        ]:
            rows = []
            for i in range(start, end):
                # Only show boxes intersecting the common source crop.
                rows.append(
                    [
                        r
                        for r in tracks[tag][str(i)]
                        if r[2] < x + 244
                        and r[4] > x - 44
                        and r[3] < y + 141
                        and r[5] > y - 21
                    ]
                )
            arms[name] = {"people": rows}
        results.append(
            {
                "group": "Identity · local replays",
                "title": f"Crossing {index + 1} · frame {a}",
                "url": url,
                "start": start,
                "end": end - 1,
                "focus": a,
                "crop": [x - 44, y - 21, 288, 162],
                "methods": arms,
                "default": ["Original ReID", "Protected appearance"],
            }
        )
    sample = read(ROLES / "sample.json")
    decisions = read(ROLES / "robust_roles.json")["decisions"]
    for pair, review in zip(
        sample, read(ROLES / "diagnosis.json")["rows"], strict=True
    ):
        i = pair["frame"]
        assert i == review["frame"]
        a, b, c, d = pair["a"]["xyxy"]
        selected = decisions[f"{i}_{pair['winner']}_{pair['secondary']}"]
        crop = [
            max(0, min(1632, round((a + c) / 2) - 144)),
            max(0, min(918, round((b + d) / 2) - 81)),
            288,
            162,
        ]
        results.append(
            {
                "group": "Role · inspected conflicts",
                "title": f"Role conflict · frame {i}",
                "url": url,
                "start": i,
                "end": i,
                "focus": i,
                "crop": crop,
                "role": pair,
                "decision": selected,
                "reviewed": review["reviewed_class"],
                "methods": {"Detector": {}, "Kit prototypes": {}},
                "default": ["Detector", "Kit prototypes"],
            }
        )
    return results


def encode(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")


def build():
    shell = (BASE / "index.html").read_text(encoding="utf8")
    match = re.search(
        r'<script id="data" type="application/json">(.*?)</script>', shell, re.DOTALL
    )
    data = json.loads(match[1])
    for page in data["pages"]:
        if not (BASE / page["file"]).is_file():
            raise FileNotFoundError(page["file"])
        page["file"] = "../" + BASE.name + "/" + page["file"]
    data["artifacts"][:0] = [
        {
            "label": p.relative_to(ROOT).as_posix(),
            "url": p.resolve().as_uri(),
            "bytes": p.stat().st_size,
        }
        for p in FILES
    ]
    shell = shell[: match.start(1)] + encode(data) + shell[match.end(1) :]
    video = Path(read(BROADCAST / "summary.json")["source_video"])
    sha = read(next((ROOT / "broadcast_evidence_v1").glob("extraction_*.json")))[
        "sha256"
    ]
    url = check_video(video, 8932, sha)
    cases = ball_cases() + people_cases(url)
    for case in cases:
        if not case["start"] <= case["focus"] <= case["end"]:
            raise ValueError("Review frame out of bounds")
        for arm in case["methods"].values():
            if (
                arm
                and len(arm.get("path", arm.get("people")))
                != case["end"] - case["start"] + 1
            ):
                raise ValueError("Incomplete comparison")
    panel = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    section, script = panel.split("<!--script-->")
    for key, new in [
        (
            '<button data-tab="quality">',
            '<button data-tab="trials">Comparison lab</button><button data-tab="quality">',
        ),
        (
            '["match","quality","library","exports"]',
            '["match","trials","quality","library","exports"]',
        ),
        ("</main>", section + "</main>"),
        ("</html>", script.replace("__CASES__", encode(cases)) + "</html>"),
    ]:
        if shell.count(key) != 1:
            raise ValueError("Unexpected shell version")
        shell = shell.replace(key, new)
    return shell


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.output.resolve().parent != ROOT.resolve():
        raise ValueError("Keep chapter links at the same depth")
    html = build()
    args.output.mkdir(exist_ok=True)
    dest = args.output / "index.html"
    with dest.open("x", encoding="utf8") as f:
        f.write(html)
    print(dest.resolve(), dest.stat().st_size)


if __name__ == "__main__":
    main()

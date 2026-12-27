"""Opt-in development replay against the local Studio server, no video access."""

import json
import math
import os
import random
import shutil
import statistics
import subprocess
import urllib.request
from pathlib import Path

import pytest


def reference(frames, team):
    rows = []
    for frame in frames:
        rows.append(
            {
                p["original_track_id"]: (p["pitch"]["x"], p["pitch"]["y"])
                for p in frame["players"]
                if p["team"] == team
                and p["role"] == "OUTFIELD_PLAYER"
                and p["original_track_id"] is not None
                and p["pitch"]
                and abs(p["pitch"]["x"]) <= 52.5
                and abs(p["pitch"]["y"]) <= 34
            }
        )
    shared = sorted(set.intersection(*map(set, rows)))
    assert len(shared) >= 3
    result = []
    for row in rows:
        xs, ys = zip(*(row[i] for i in shared), strict=True)
        nearest = [
            min(math.dist(row[i], row[j]) for j in shared if i != j) for i in shared
        ]
        result.append(
            [max(ys) - min(ys), max(xs) - min(xs), statistics.mean(nearest), *nearest]
        )
    return shared, result


@pytest.mark.skipif(
    os.getenv("USTAD_REPLAY") != "1", reason="Requires local Studio development cache"
)
def test_psg_inter_parity(tmp_path):
    chrome = shutil.which("chrome") or shutil.which(
        "chrome.exe", path=r"C:\Program Files\Google\Chrome\Application"
    )
    assert chrome
    url = "http://127.0.0.1:8766/api/frames/psg_inter?page=0"
    with urllib.request.urlopen(url, timeout=10) as response:
        frames = json.load(response)["frames"][:61]
    assert [f["frame"] for f in frames] == list(range(61))
    rng = random.Random(21)
    for f in frames:
        f["players"] = [
            {key: p[key] for key in ("original_track_id", "pitch", "role", "team")}
            for p in f["players"]
        ]
        rng.shuffle(f["players"])
    targets = [reference(frames, team) for team in ("TEAM_1", "TEAM_2")]
    root = Path("src/studio/web_v2")
    scripts = []
    for module in ["sequenceQuestions", "tactical", "ustad"]:
        src = (root / f"{module}.js").read_text(encoding="utf8")
        scripts.extend(
            line.removeprefix("export ")
            for line in src.splitlines()
            if not line.startswith("import ")
        )
    payload = json.dumps([frames, targets], allow_nan=False).replace("<", "\\u003c")
    scripts.append("const [frames,targets]=" + payload + ";")
    scripts.append("""
    let checks=0;
    targets.forEach(([ids,rows],team)=>{
      const requests=[{metric:"width"},{metric:"depth"},{metric:"spacing"},...ids.map(track=>({track}))];
      requests.forEach((request,column)=>{
        const output=[];
        reviewShape(frames,{length:105,width:68},groups,x=>output.push(x),{team,...request});
        if(output.length!==1 || output[0].values.length!==rows.length)throw Error("coverage");
        output[0].values.forEach((value,i)=>{
          if(!Number.isFinite(value)||Math.abs(value-rows[i][column])>1e-8)throw Error("parity");
          checks++;
        });
      });
    });
    document.body.textContent="verified-"+checks;
    """)
    page = tmp_path / "parity.html"
    page.write_text(
        "<!doctype html><meta charset=utf-8><body><script>"
        + "\n".join(scripts)
        + "</script>",
        encoding="utf8",
    )
    run = subprocess.run(
        [
            chrome,
            "--headless",
            "--disable-gpu",
            "--disable-background-networking",
            "--disable-sync",
            "--disable-extensions",
            "--no-first-run",
            f"--user-data-dir={tmp_path / 'profile'}",
            "--dump-dom",
            page.as_uri(),
        ],
        capture_output=True,
        timeout=30,
        check=True,
    )
    total = sum((3 + len(ids)) * len(rows) for ids, rows in targets)
    assert f"<body>verified-{total}</body>".encode() in b"".join(run.stdout.split())
    print(f"{total} saved-frame values agree with Python")

"""Explain independent ball results with raw images and actual model outputs."""

import argparse
import hashlib
import json
from pathlib import Path


def render(evaluation,output):
    results=json.loads((evaluation/"results.json").read_text(encoding="utf-8"))
    raw=(evaluation/"annotations_received.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=results["protocol"]["annotation_sha256"]:
        raise ValueError("Evaluation report and human annotations differ.")
    labels=json.loads(raw.decode("utf-8-sig"))
    predictions=json.loads((evaluation/"target_predictions.json").read_text(encoding="utf-8"))
    lookup={(row["video_sha256"],row["frame"]):row for row in predictions}
    items=[]
    for label in labels["items"]:
        key=(label["video_sha256"],label["frame"])
        row={**label,**lookup[key]}
        row["image_uri"]=(Path("exports/independent_ball_review_v1")/label["image"]).resolve().as_uri()
        window=json.loads((evaluation/"windows"/f"{key[0][:12]}_{key[1]}.json").read_text(encoding="utf-8"))
        row["motion"]=next(frame["ball_motion"] for frame in window if frame["frame"]==key[1])
        items.append(row)
    payload={"items":items,"aggregate":results["aggregate"]["20"],"protocol":results["protocol"]}
    template=Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    with output.open("x",encoding="utf-8") as file:
        file.write(template.replace("__DATA__",json.dumps(payload).replace("<","\\u003c")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    render(args.evaluation,args.output)

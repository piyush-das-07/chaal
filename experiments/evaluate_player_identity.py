"""Fixed identity ablations on partial human foot-point labels, not full MOT GT."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def appearance_replay(source, with_appearance):
    summary = json.loads((source/"summary.json").read_text())
    cap = cv2.VideoCapture(summary["source_video"])
    tracks, frames, highest = {}, [], 0
    for index in range(21):
        ok,image = cap.read()
        if not ok:
            raise ValueError("Video failed decoding")
        record = json.loads((source/"predictions"/f"{index:06d}.json").read_text())
        if record["weights_sha256"] != "a35ca40ea9e728288b86b37f728afbe601dfd7ec58f30d4661900c2d9b308932":
            raise ValueError("Role class definitions are not verified for this weight hash")
        if hashlib.sha256(image.tobytes()).hexdigest() != record["image_sha256"]:
            raise ValueError("Detection/source mismatch")
        # Verified local football role model: 0 ball,1 goalkeeper,2 player,3 referee.
        boxes = [(i,r) for i,r in enumerate(record["predictions"])
                 if r["class_id"] in (1,2,3) and r["confidence"] >= .10]
        features = []
        for _,row in boxes:
            a,b,c,d = map(int,row["xyxy"])
            crop = image[max(0,b):min(image.shape[0],d),max(0,a):min(image.shape[1],c)]
            hist = np.zeros((16,8),dtype=np.float32)
            if crop.size:
                hist = cv2.calcHist([cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)],[0,1],None,[16,8],[0,180,0,256])
                cv2.normalize(hist,hist,alpha=1,norm_type=cv2.NORM_L1)
            features.append(hist)
        keys = [k for k,v in tracks.items() if index-v[0] <= 30]
        costs = np.full((len(keys),len(boxes)),1e6)
        for i,key in enumerate(keys):
            last,position,velocity,hist = tracks[key]
            predicted = position + velocity*(index-last)
            for j,(_,row) in enumerate(boxes):
                a,b,c,d = row["xyxy"]
                center = np.array([(a+c)/2,(b+d)/2])
                distance = np.linalg.norm(center-predicted)
                if distance <= max(50,d-b):
                    costs[i,j] = distance + (60*cv2.compareHist(hist,features[j],cv2.HISTCMP_BHATTACHARYYA)
                                             if with_appearance is True else 0)
        if with_appearance == "selective":
            # New fixed hypothesis: consult colour only when two motion costs
            # differ by <20 pixels. This is exploratory, not tuned on labels.
            for i,key in enumerate(keys):
                finite = sorted(value for value in costs[i] if value < 1e6)
                if len(finite) >= 2 and finite[1]-finite[0] < 20:
                    for j in range(len(boxes)):
                        if costs[i,j] < 1e6:
                            costs[i,j] += 60*cv2.compareHist(tracks[key][3],features[j],cv2.HISTCMP_BHATTACHARYYA)
        assigned = {}
        if costs.size:
            ii,jj = linear_sum_assignment(costs)
            assigned = {j:keys[i] for i,j in zip(ii,jj,strict=True) if costs[i,j] < 1e6}
        rows = []
        for j,(prediction_index,row) in enumerate(boxes):
            a,b,c,d = row["xyxy"]
            center = np.array([(a+c)/2,(b+d)/2])
            key = assigned.get(j)
            if key is None:
                highest += 1
                key = highest
            old = tracks.get(key)
            velocity = np.zeros(2) if old is None else (center-old[1])/(index-old[0])
            tracks[key] = (index,center,velocity,features[j])
            rows.append({"track_id":key,"prediction_index":prediction_index,
                         "bbox_x1":a,"bbox_y1":b,"bbox_x2":c,"bbox_y2":d})
        frames.append({"frame":index,"players":rows})
    cap.release()
    return frames


def score(labels, frames, radius):
    lookup = {f["frame"]:f for f in frames}
    previous, missed, counts, outcomes = {}, set(), Counter(), []
    for frame in labels:
        people = frame["people"]
        rows = lookup[frame["frame"]]["players"]
        costs = np.full((len(people),len(rows)),1e6)
        for i,person in enumerate(people):
            for j,row in enumerate(rows):
                if row.get("bbox_x1") is None:
                    continue
                foot = [(row["bbox_x1"]+row["bbox_x2"])/2,row["bbox_y2"]]
                distance = np.linalg.norm(np.array(person["foot_pixels"])-foot)
                if distance <= radius:
                    costs[i,j] = distance
        matches = {}
        if costs.size:
            ii,jj = linear_sum_assignment(costs)
            matches = {i:j for i,j in zip(ii,jj,strict=True) if costs[i,j] < 1e6}
        for i,person in enumerate(people):
            human = person["human_id"]
            counts["labelled_observations"] += 1
            if i not in matches:
                counts["unmatched_labelled_observations"] += 1
                if human in previous:
                    missed.add(human)
                outcomes.append({"frame":frame["frame"],"human_id":human,"track_id":None})
                continue
            track = rows[matches[i]]["track_id"]
            counts["matched_labelled_observations"] += 1
            counts["identity_switches_on_matched_points"] += int(human in previous and previous[human] != track)
            counts["matched_gap_recoveries"] += int(human in missed)
            previous[human] = track
            missed.discard(human)
            outcomes.append({"frame":frame["frame"],"human_id":human,"track_id":track})
    return {"counts":dict(counts),"assignments":outcomes,
            "limitations":"Partial foot-point labels: no full detection FP, IDF1, HOTA or verified occlusion rate."}


def run():
    root = Path("exports/player_identity_evaluation_v1")
    root.mkdir(exist_ok=False)
    raw = Path("exports/player_identity_review_v1/player_identity_annotations.json").read_bytes()
    annotations = json.loads(raw.decode("utf-8-sig"))
    manifest = json.loads(Path("exports/player_identity_review_v1/manifest.json").read_text())
    if any(annotations.get(k) != manifest[k] for k in ("video_sha256","width","height")):
        raise ValueError("Source metadata mismatch")
    expected = {f["frame"]:f for f in manifest["frames"]}
    if len(annotations["frames"]) != len(expected):
        raise ValueError("Missing frames")
    seen = set()
    for frame in annotations["frames"]:
        index = frame["frame"]
        if index in seen or index not in expected or frame.get("reviewed") is not True or frame["image"] != expected[index]["image"]:
            raise ValueError("Foreign, duplicate or unreviewed frame")
        seen.add(index)
        ids = set()
        for person in frame["people"]:
            point = person["foot_pixels"]
            if (not person["human_id"] or person["human_id"] in ids or len(point) != 2
                    or not np.isfinite(point).all() or not 0 <= point[0] < annotations["width"]
                    or not 0 <= point[1] < annotations["height"]):
                raise ValueError("Invalid point or duplicate human identity")
            ids.add(person["human_id"])
    (root/"annotations_received.json").write_bytes(raw)
    source = Path("exports/project5_roles_hybrid_v1")
    summary = json.loads((source/"summary.json").read_text())
    with Path(summary["source_video"]).open("rb") as file:
        if hashlib.file_digest(file,"sha256").hexdigest() != annotations["video_sha256"]:
            raise ValueError("Video hash mismatch")
    methods = {"existing":json.loads(Path("exports/project5_roles_confirmed_v1/observations.json").read_text())["frames"]}
    for name in ("bytetrack","botsort_motion","botsort_gmc"):
        methods[name] = json.loads((Path("exports/player_tracker_ablation_p5_v1")/f"{name}_observations.json").read_text())
    for name,appearance in (("motion_assignment",False),("colour_assisted_assignment",True)):
        methods[name] = appearance_replay(source,appearance)
        (root/f"{name}.json").write_text(json.dumps(methods[name]))
    results = {name:{str(radius):score(sorted(annotations["frames"],key=lambda f:f["frame"]),frames,radius)
                     for radius in (20,40,60)} for name,frames in methods.items()}
    (root/"results.json").write_text(json.dumps({"annotation_sha256":hashlib.sha256(raw).hexdigest(),
        "protocol":"Fixed20/40/60px point matching; no tuning; different detector baselines explicitly scoped",
        "results":results},indent=2))
    for name,result in results.items():
        print(name,result["40"]["counts"],flush=True)


if __name__ == "__main__":
    run()

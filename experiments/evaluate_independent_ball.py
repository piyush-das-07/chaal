"""Fixed-protocol evaluation of human ball labels; detector caches are reused."""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import torch

from src.detection.ball_detector import BallCandidate, BallDetector
from src.evaluation.ball_metrics import compare_reviewed_ball_methods
from src.teams.temporal_roles import RoleBackend
from src.tracking.ball_confirmation import confirm_observations
from src.tracking.ball_motion import annotate_motion_states
from src.tracking.ball_tracker import BallTracker
from src.video.shot_cut_detector import ShotCutDetector


def validate(items, manifest):
    expected={(row["video_sha256"],row["frame"]):row for row in manifest["items"]}
    seen=set()
    for row in items:
        key=(row.get("video_sha256"),row.get("frame"))
        if key not in expected or key in seen or row.get("reviewed") is not True:
            raise ValueError("Unreviewed, duplicate or foreign sample in annotation export.")
        ref=expected[key]
        if any(row.get(name)!=ref[name] for name in ("video","width","height","image")):
            raise ValueError("Annotation/source manifest mismatch.")
        # Exercise strict scoring validation without consulting any model output.
        compare_reviewed_ball_methods([row],{"validation":{row["frame"]:[]}},key[0],20)
        seen.add(key)
    if seen!=set(expected):
        raise ValueError("The independent annotation set does not cover every frozen sample.")


class Candidates:
    def __init__(self, device):
        self.device=device
        self.primary=None
        self.secondary=RoleBackend("models/football_roles_yolov8x.pt","exports/role_cache",device)
        self.weights=Path("models/ball_tracker_200_epoch_92L_25M.pt")
        with self.weights.open("rb") as file:
            self.identity=hashlib.file_digest(file,"sha256").hexdigest()
        self.cache=Path("exports/ball_detector_cache")
        self.cache.mkdir(exist_ok=True)
        self.hits=self.misses=0

    def detect(self,image):
        digest=hashlib.sha256(image.tobytes()).hexdigest()
        path=self.cache/f"{digest}_{image.shape[1]}x{image.shape[0]}_{self.identity}_1280_015.json"
        if path.exists():
            record=json.loads(path.read_text(encoding="utf-8"))
            if (record["weights_sha256"]!=self.identity or record["native_shape"]!=list(image.shape)
                    or record["image_sha256"]!=digest or record["image_size"]!=1280
                    or record["confidence_threshold"]!=.15):
                raise ValueError("Specialist cache provenance mismatch.")
            self.hits+=1
            primary=[BallCandidate(tuple(row["xyxy"]),row["confidence"],"specialist") for row in record["candidates"]]
        else:
            if self.primary is None:
                self.primary=BallDetector(self.weights,image_size=1280,confidence=.15,device=self.device)
            primary=self.primary.detect(image)
            record={"weights_sha256":self.identity,"native_shape":list(image.shape),
                    "image_sha256":digest,"image_size":1280,"confidence_threshold":.15,
                    "candidates":[asdict(row) for row in primary]}
            temporary=path.with_suffix(".tmp")
            temporary.write_text(json.dumps(record),encoding="utf-8")
            temporary.replace(path)
            self.misses+=1
        secondary=self.secondary.predict(image)
        classes={int(key):name for key,name in secondary["classes"].items()}
        complementary=[BallCandidate(tuple(row["xyxy"]),row["confidence"],"role_model_640_fallback")
                       for row in secondary["predictions"] if classes[row["class_id"]]=="ball"
                       and row["confidence"]>=.15]
        people=[dict(zip(("bbox_x1","bbox_y1","bbox_x2","bbox_y2"),row["xyxy"],strict=True))
                for row in secondary["predictions"] if classes[row["class_id"]] in {"player","referee","goalkeeper"}
                and row["confidence"]>=.5]
        return primary,complementary,people


def evaluate(labels_path,output,device):
    output.mkdir(parents=True,exist_ok=True)
    if (output/"results.json").exists():
        raise FileExistsError("Preserve completed evaluation; choose a fresh output folder.")
    raw=labels_path.read_bytes()
    labels=json.loads(raw.decode("utf-8-sig"))
    manifest=json.loads(Path("exports/independent_ball_review_v1/manifest.json").read_text(encoding="utf-8"))
    validate(labels["items"],manifest)
    protocol={"annotation_sha256":hashlib.sha256(raw).hexdigest(),"primary_radius_pixels":20,
              "sensitivity_radii_pixels":[10,20,30],"context_before":6,"lookahead_after":1,
              "primary":{"size":1280,"confidence":.15},"complementary":{"size":640,"confidence":.15},
              "temporal_support_radius":50,"baseline_max_gap_frames":3,
              "motion":{"max_gap_seconds":.2,"measurement_sigma":6,"acceleration_sigma":600,
                        "gate_squared":9.21,"ambiguity_margin":1},
              "scope":"Fixed configurations. Reset per labelled-frame context window. No tuning on labels.",
              "limitations":"Sparse samples, 5 uncertain and no verified-negative labels; no dense recovery/HOTA claim."}
    protocol_path=output/"protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        raise ValueError("Cannot resume a different evaluation protocol in the same folder.")
    protocol_path.write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    snapshot=output/"annotations_received.json"
    if snapshot.exists() and snapshot.read_bytes()!=raw:
        raise ValueError("Existing label snapshot differs.")
    if not snapshot.exists():
        snapshot.write_bytes(raw)
    cuda=device!="cpu" and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    candidate_source=Candidates(device)
    inventory=json.loads(Path("exports/validation_inventory_v1/manifest.json").read_text(encoding="utf-8"))
    metadata={row["sha256"]:row for row in inventory["entries"]}
    groups=defaultdict(list)
    for row in labels["items"]:
        groups[row["video_sha256"]].append(row)
    all_methods={name:{} for name in ("specialist_candidates","complementary_candidates",
                 "specialist_tracker","hybrid_fallback_candidates","hybrid_confirmed","hybrid_motion")}
    per_clip={}
    start=time.perf_counter()
    for sha,items in groups.items():
        entry=metadata[sha]
        video=Path("src/video/validation")/entry["filename"]
        with video.open("rb") as file:
            if hashlib.file_digest(file,"sha256").hexdigest()!=sha:
                raise ValueError("Evaluation video differs from the frozen source identity.")
        needed=sorted({index for item in items for index in range(max(0,item["frame"]-6),
                      min(entry["decoded_frames"],item["frame"]+2))})
        records={}
        capture=cv2.VideoCapture(str(video))
        try:
            for index in needed:
                capture.set(cv2.CAP_PROP_POS_FRAMES,index)
                ok,image=capture.read()
                if not ok or image.shape[:2]!=(entry["height"],entry["width"]):
                    raise ValueError("Cannot decode evaluation source frame.")
                primary,secondary,people=candidate_source.detect(image)
                records[index]={"primary":primary,"secondary":secondary,"people":people,
                                "thumbnail":cv2.resize(image,(96,54),interpolation=cv2.INTER_AREA)}
        finally:
            capture.release()
        methods={name:{} for name in all_methods}
        windows=output/"windows"
        windows.mkdir(exist_ok=True)
        for item in items:
            target=item["frame"]
            cut_detector=ShotCutDetector(histogram_threshold=.18)
            tracker=BallTracker(50,3)
            timeline=[]
            baseline={}
            for index in range(max(0,target-6),min(entry["decoded_frames"],target+2)):
                row=records[index]
                cut_detector.update(row["thumbnail"])
                if cut_detector.is_boundary:
                    tracker.reset()
                selected=tracker.update(index,row["primary"])
                baseline[index]=[selected] if selected else []
                combined=row["primary"] if row["primary"] else row["secondary"]
                timeline.append({"frame":index,"timestamp":index/entry["fps"],
                                 "players":row["people"],"shot_boundary_suspected":cut_detector.is_boundary,
                                 "candidates":[asdict(candidate) for candidate in combined]})
            confirm_observations(timeline)
            annotate_motion_states(timeline,(entry["width"],entry["height"]))
            selected=next(row for row in timeline if row["frame"]==target)
            methods["specialist_candidates"][target]=records[target]["primary"]
            methods["complementary_candidates"][target]=records[target]["secondary"]
            methods["specialist_tracker"][target]=baseline[target]
            methods["hybrid_fallback_candidates"][target]=records[target]["primary"] or records[target]["secondary"]
            for name,observation in (("hybrid_confirmed",selected["ball"]),
                                     ("hybrid_motion",selected["ball_motion"]["observation"])):
                methods[name][target]=([BallCandidate(tuple(observation["xyxy"]),observation["confidence"],
                                                     observation.get("detector_source","specialist"))]
                                       if observation else [])
            (windows/f"{sha[:12]}_{target}.json").write_text(json.dumps(timeline),encoding="utf-8")
        scores={str(radius):compare_reviewed_ball_methods(items,methods,sha,radius) for radius in (10,20,30)}
        per_clip[entry["filename"]]={"video_sha256":sha,"scores":scores,"unique_context_frames":len(needed)}
        # Synthetic aggregate frame keys are namespaced identifiers, never source-video synchronization.
        for name,frames in methods.items():
            for index,values in frames.items():
                all_methods[name][(sha,index)]=values
        print(entry["filename"],"completed",len(items),"labels;",len(needed),"context frames",flush=True)
    aggregate={}
    for radius in (10,20,30):
        statistics={}
        for name in all_methods:
            tp=fp=fn=0
            errors=[]
            evaluated=0
            for clip in per_clip.values():
                result=clip["scores"][str(radius)]["methods"][name]
                tp+=result["true_positives"];fp+=result["false_positives"];fn+=result["false_negatives"]
                evaluated+=result["labelled_frames"]
                errors.extend(row["nearest_error_pixels"] for row in result["outcomes"] if row["matched"])
            statistics[name]={"labelled_frames":evaluated,"TP":tp,"FP":fp,"FN":fn,
                              "precision":tp/(tp+fp) if tp+fp else None,
                              "recall":tp/(tp+fn) if tp+fn else None,
                              "F1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                              "false_positives_per_frame":fp/evaluated if evaluated else None,
                              "mean_matched_localization_error_pixels":sum(errors)/len(errors) if errors else None}
        aggregate[str(radius)]=statistics
    if cuda:
        torch.cuda.synchronize()
    report={"protocol":protocol,"per_clip":per_clip,"aggregate":aggregate,
            "model_weights_sha256":{"specialist":candidate_source.identity,
                                     "complementary":candidate_source.secondary.identity},
            "resource_measurements":{"total_seconds_including_cache_preparation":time.perf_counter()-start,
             "specialist_cache_hits":candidate_source.hits,"specialist_inference_frames":candidate_source.misses,
             "complementary_requests":candidate_source.secondary.requests,
             "complementary_cache_hits":candidate_source.secondary.cache_hits,
             "torch_peak_allocated_bytes":torch.cuda.max_memory_allocated() if cuda else None,
             "note":"Both detectors prepared for comparison; not an isolated end-to-end hybrid speed benchmark."}}
    (output/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    targets={}
    for method,predictions in all_methods.items():
        for (sha,index),candidates in predictions.items():
            row=targets.setdefault((sha,index),{"video_sha256":sha,"frame":index,"methods":{}})
            row["methods"][method]=[asdict(candidate) for candidate in candidates]
    (output/"target_predictions.json").write_text(json.dumps(list(targets.values()),indent=2),encoding="utf-8")
    print(json.dumps(aggregate["20"],indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    evaluate(args.labels,args.output,args.device)

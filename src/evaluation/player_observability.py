"""Observed short-tracklet diagnostics; quantities are proxies, not error labels."""

from collections import Counter
from math import isfinite
from numbers import Real


def ios(a, b):
    area = min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1]))
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/area if area>0 else 0.


def aggregate_track_observability(frames, fps, width, height):
    if any(not isinstance(v, Real) or isinstance(v, bool) or not isfinite(v) or v <= 0 for v in (fps,width,height)):
        raise ValueError("Positive dimensions and fps required")
    tracks, previous = {}, None
    for frame in frames:
        i = frame["frame"]
        if type(i) is not int or i < 0 or (previous is not None and i<=previous):
            raise ValueError("Frames must be strictly increasing")
        previous=i
        rows=frame["players"]
        for p in rows:
            box = p["box"]
            if len(box) != 4 or any(not isinstance(v,Real) or isinstance(v,bool) or not isfinite(v) for v in box) or box[2]<=box[0] or box[3]<=box[1]:
                raise ValueError("Boxes must have finite coordinates and positive area")
        keys=[(p["shot"],p["id"]) for p in rows]
        if len(keys)!=len(set(keys)):
            raise ValueError("Duplicate scoped observation")
        for pos,(key,p) in enumerate(zip(keys,rows,strict=True)):
            t=tracks.setdefault(key,{"shot":key[0],"local_id":key[1],"first":i,"last":i,"n":0,
                "score_sum":0.,"score_n":0,"score_missing":0,"height_sum":0.,"edge_n":0,
                "severe_overlap_n":0,"overlap_known_n":0,"cross_role_overlap_n":0,"roles":Counter()})
            t["last"]=i;t["n"]+=1;t["roles"][p["role"]]+=1
            score=p.get("score")
            if isinstance(score,Real) and not isinstance(score,bool) and isfinite(score):
                t["score_sum"]+=score;t["score_n"]+=1
            else:
                t["score_missing"]+=1
            box=p["box"]
            t["height_sum"]+=box[3]-box[1]
            t["edge_n"]+=box[0]<=width*.03 or box[1]<=height*.03 or box[2]>=width*.97 or box[3]>=height*.97
            overlap=p.get("overlap")
            if isinstance(overlap,Real) and not isinstance(overlap,bool) and isfinite(overlap):
                t["overlap_known_n"]+=1;t["severe_overlap_n"]+=overlap>=.35
            t["cross_role_overlap_n"]+=any(q["shot"]==p["shot"] and q["role"]!=p["role"] and ios(box,q["box"])>=.8 for j,q in enumerate(rows) if j!=pos)
    result=[]
    for t in tracks.values():
        t["sample_seconds"]=t["n"]/fps
        t["span_frames"]=t["last"]-t["first"]+1
        t["span_seconds"]=t["span_frames"]/fps
        t["observed_span_fraction"]=t["n"]/t["span_frames"]
        t["mean_score"]=t.pop("score_sum")/t["score_n"] if t["score_n"] else None
        t["mean_height_pixels"]=t.pop("height_sum")/t["n"]
        t["roles"]=dict(t["roles"])
        result.append(t)
    return result

"""Descriptive geometry of visible accepted outfield observations, not formations."""

from collections import defaultdict
from math import isfinite

import cv2
import numpy as np


def observed_team_shapes(players, length=105., width=68., minimum_players=3):
    """Summarize centre-origin pitch coordinates with explicit incomplete coverage.

    x spans pitch length; y spans width. No attack direction or identities across
    frames are inferred. Role/team/calibration labels remain unvalidated upstream
    estimates. Radius is RMS distance to observed centroid, not a tactical index.
    """
    if minimum_players < 3 or not all(isfinite(v) and v > 0 for v in (length,width)):
        raise ValueError("Use positive dimensions and at least three players")
    groups = defaultdict(list)
    for row in players:
        if row.get("team") not in {"TEAM_1","TEAM_2"} or row.get("role") != "OUTFIELD_PLAYER":
            continue
        if row.get("calibration_reliable") is not True or row.get("inside_pitch") is not True:
            continue
        x,y = row.get("pitch_x"),row.get("pitch_y")
        if (not all(isinstance(v,(int,float)) and isfinite(v) for v in (x,y))
                or abs(x) > length/2 or abs(y) > width/2 or row.get("track_id") is None):
            continue
        groups[row["team"]].append(row)
    output = {}
    for team in ("TEAM_1","TEAM_2"):
        rows = groups[team]
        ids = [r["track_id"] for r in rows]
        reason = "Duplicate tracker IDs" if len(set(ids)) != len(ids) else "Insufficient accepted visible outfield observations"
        if len(rows) < minimum_players or len(set(ids)) != len(ids):
            output[team] = {"available":False,"visible_players":len(rows),"reason":reason}
            continue
        points = np.array([[r["pitch_x"],r["pitch_y"]] for r in rows],dtype=float)
        centroid = points.mean(axis=0)
        hull = cv2.convexHull(points.astype(np.float32)).reshape(-1,2)
        output[team] = {"available":True,"visible_players":len(rows),"track_ids":ids,
            "points":points.tolist(),"centroid_metres":centroid.tolist(),
            "width_metres":float(np.ptp(points[:,1])),"depth_metres":float(np.ptp(points[:,0])),
            "rms_radius_metres":float(np.sqrt(np.mean(np.sum((points-centroid)**2,axis=1)))),
            "convex_hull_area_square_metres":float(cv2.contourArea(hull)),"hull":hull.tolist(),
            "status":"Experimental visible-subset geometry; not complete team shape or validated formation"}
    return output

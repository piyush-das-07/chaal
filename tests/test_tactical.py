"""Known geometry, missing-data safeguards, projection and export contracts."""

import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from src.tactical.exports import export
from src.tactical.metrics import aggregate, frame_metrics, spatial_grid, tactical_lines
from src.tactical.projection import inverse_calibration, project
from src.tactical.repository import TacticalRepository
from src.tactical.server import handler

GEOMETRY = {"length": 105, "width": 68, "sport": "football"}


def player(identity, x, y, team="TEAM_1"):
    return {
        "track_id": identity,
        "pitch_x": x,
        "pitch_y": y,
        "team": team,
        "role": "OUTFIELD_PLAYER",
        "inside_pitch": True,
        "calibration_reliable": True,
        "shot": 0,
    }


def frame(index=0, rows=None):
    return {
        "frame": index,
        "timestamp": index / 30,
        "players": rows
        or [player(1, -10, -5), player(2, 10, -5), player(3, 10, 5), player(4, -10, 5)],
    }


def test_rectangle_and_pair_distances():
    result = frame_metrics(frame(), GEOMETRY)
    team = result["teams"]["TEAM_1"]
    assert team["width_metres"] == 10
    assert team["depth_metres"] == 20
    assert team["convex_hull_area_square_metres"] == 200
    assert team["centroid_metres"] == [0, 0]
    assert team["coverage_fraction"] == 0.4
    assert result["individuals"][0]["nearest_teammate_metres"] == 10
    assert result["individuals"][0]["nearest_opponent_metres"] is None
    assert not team["formation"]["available"]
    assert not result["physical_performance"]["available"]


def test_duplicate_invalid_and_missing_mapping_excluded():
    rows = [
        player(1, 0, 0),
        player(1, 2, 2),
        player(2, float("nan"), 0),
        player(3, 70, 0),
        player(4, 0, 0),
    ]
    rows[-1]["calibration_reliable"] = False
    result = frame_metrics(frame(rows=rows), GEOMETRY)
    assert result["accepted_players"] == 0
    assert not result["teams"]["TEAM_1"]["available"]


def test_futsal_and_pitch_boundaries():
    g = {"length": 40, "width": 20, "sport": "futsal"}
    rows = [
        player(1, -20, -10),
        player(2, 20, -10),
        player(3, 20, 10),
        player(4, -20, 10),
    ]
    result = frame_metrics(frame(rows=rows), g)
    assert result["teams"]["TEAM_1"]["coverage_fraction"] == 1
    assert result["teams"]["TEAM_1"]["convex_hull_area_square_metres"] == 800


def test_aggregation_duration_shots_and_normalization():
    a, b = frame(), frame(30)
    for p in b["players"]:
        p["shot"] = 1
    b["cut"] = True
    report = aggregate([a, b], GEOMETRY, 30, sigma=0)
    assert len(report["tracks"]) == 8
    assert report["heatmap"]["player_seconds"] == pytest.approx(8 / 30)
    assert sum(report["heatmap"]["probability"]) == pytest.approx(1)
    assert report["observed_duration_seconds"] == pytest.approx(2 / 30)
    assert sum(report["tracks"][0]["zone_seconds"]) == pytest.approx(1 / 30)


def test_spatial_proximity_ties_missing_team():
    assert not spatial_grid([player(1, 0, 0)], 105, 68)["available"]
    result = spatial_grid([player(1, -10, 0), player(2, 10, 0, "TEAM_2")], 40, 20, 3, 1)
    assert result["owners"] == [1, 0, 2]


def test_formation_uncertainty_and_attack_direction():
    rows = [player(i, x, i) for i, x in enumerate([-25] * 4 + [-5] * 4 + [15] * 2)]
    assert not tactical_lines(rows, 0, "football", 105)["available"]
    assert tactical_lines(rows, 1, "football", 105)["candidate"] == "4-4-2"
    assert not tactical_lines(rows[:-1], 1, "football", 105)["available"]
    rows = [player(i, 0, i) for i in range(10)]
    assert not tactical_lines(rows, 1, "football", 105)["available"]


def test_temporal_formation_waits_and_resets_on_camera_cut():
    rows = [player(i, x, i) for i, x in enumerate([-25] * 4 + [-5] * 4 + [15] * 2)]
    frames = [frame(i, rows) for i in range(31)]
    frames[-1]["cut"] = True
    result = aggregate(frames, GEOMETRY, 30, {"TEAM_1": 1})
    assert (
        result["frames"][28]["teams"]["TEAM_1"]["formation"]["stable_candidate"] is None
    )
    assert (
        result["frames"][29]["teams"]["TEAM_1"]["formation"]["stable_candidate"]
        == "4-4-2"
    )
    assert (
        result["frames"][30]["teams"]["TEAM_1"]["formation"]["stable_candidate"] is None
    )


def calibration(**kwargs):
    return {
        "frame": 5,
        "validated": True,
        "reliable": True,
        "provenance": "synthetic",
        "reprojection_error_pixels": 1,
        "image_to_pitch": [[0.1, 0, -50], [0, 0.1, -30], [0, 0, 1]],
        **kwargs,
    }


def test_inverse_projection_roundtrip_frame_and_horizon():
    inv = inverse_calibration(calibration(), 5)
    assert np.allclose(project([[0, 0]], inv), [[500, 300]])
    assert inverse_calibration(calibration(), 6) is None
    assert inverse_calibration(calibration(image_to_pitch="invalid"), 5) is None
    assert inverse_calibration(calibration(validated=False), 5) is None
    assert inverse_calibration(calibration(reprojection_error_pixels=6), 5) is None
    assert (
        inverse_calibration(calibration(image_to_pitch=np.zeros((3, 3)).tolist()), 5)
        is None
    )
    assert (
        project([[0, 0], [2, 0]], np.array([[1, 0, 0], [0, 1, 0], [1, 0, -1]])) is None
    )


def repository(tmp_path):
    folder = tmp_path / "exports/role_multiclip_v1/demo"
    folder.mkdir(parents=True)
    video = tmp_path / "test.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (100, 80))
    for _ in range(3):
        writer.write(np.zeros((80, 100, 3), np.uint8))
    writer.release()
    frames = []
    for i in range(3):
        f = frame(i)
        for p in f["players"]:
            p.update(
                bbox_x1=10, bbox_y1=10, bbox_x2=20, bbox_y2=30, foot_x=15, foot_y=29
            )
        f["calibration"] = calibration(frame=i)
        frames.append(f)
    frames[-1]["shot_boundary_suspected"] = True
    summary = {
        "source_video": str(video),
        "video_metadata": {"fps": 30, "frame_count": 3, "width": 100, "height": 80},
    }
    (folder / "summary.json").write_text(json.dumps(summary))
    (folder / "observations.json").write_text(json.dumps({"frames": frames}))
    return TacticalRepository(tmp_path)


def test_adapter_cut_and_decoded_exports(tmp_path):
    repo = repository(tmp_path)
    assert not repo.frame("demo", 0)["calibration"]["projection_available"]
    assert not repo.frame("demo", 2)["calibration"]["projection_available"]
    assert repo.analyze("demo", 2)["metrics"]["accepted_players"] == 0
    result = export(repo, "demo", 0, 2, tmp_path / "result", videos=True)
    assert all(
        v["decoded_frames"] == 3 and v["fps"] == 30 for v in result["videos"].values()
    )
    assert (tmp_path / "result/player_frames.csv").is_file()
    with pytest.raises(ValueError):
        repo.interval("demo", -1, 0)


def test_http_frame_ranges_and_foreign_origin(tmp_path):
    repo = repository(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(repo))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/frame?match=demo&frame=1") as response:
            assert json.load(response)["source"]["frame"] == 1
        with urlopen(base + "/api/frame?match=demo&frame=1&spatial=0&layers=") as response:
            compact = json.load(response)
            assert "spatial" not in compact["metrics"]
            assert compact["paths"] == {}
        with urlopen(base + "/api/cache") as response:
            assert "metrics" in json.load(response)
        with urlopen(
            Request(base + "/media?match=demo", headers={"Range": "bytes=0-7"})
        ) as response:
            assert response.status == 206 and len(response.read()) == 8
        for path in ("/api/frame?match=../test", "/api/interval?match=demo&start=-1"):
            with pytest.raises(HTTPError):
                urlopen(base + path)
        with pytest.raises(HTTPError) as error:
            urlopen(
                Request(
                    base + "/api/matches", headers={"Origin": "https://foreign.example"}
                )
            )
        assert error.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

"""Product persistence, correction lineage, report evidence and route isolation."""

import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, build_opener

import cv2
import numpy as np
import pytest

from src.studio.product import ProductStore
from src.studio.product_service import ProductService
from src.studio.server import Repository, handler
from src.tactical.render import geometry_paths
from src.tactical.reports import build_report
from src.tactical.repository import TacticalRepository
from tests.test_frame_calibration import example
from tests.test_studio_accounts import signed_in_browser
from tests.test_tactical import repository


def correction(**kwargs):
    return {
        "match": "demo",
        "frame": 0,
        "track_id": 1,
        "reviewer": "Test reviewer",
        "reason": "Synthetic reviewed fixture",
        "changes": {"team": "TEAM_2", "role": "GOALKEEPER"},
        **kwargs,
    }


def test_project_details_archive_restore_and_source_preservation(tmp_path):
    repo = repository(tmp_path)
    service = ProductService(repo.library, repo)
    original = service.source("demo", 0).read_bytes()
    value = service.post(
        "/api/product/project",
        {
            "match": "demo",
            "details": {
                "title": "Reviewed fixture",
                "collection": "Testing",
                "archived": True,
                "team_a": "Home",
                "colour_a": "#112233",
            },
        },
    )
    assert (
        value["archived"]
        and ProductStore(tmp_path).details("demo")["title"] == "Reviewed fixture"
    )
    service.post(
        "/api/product/project", {"match": "demo", "details": {"archived": False}}
    )
    assert not service.get("/api/product/library", {})[0]["projects"][0]["archived"]
    assert service.source("demo", 0).read_bytes() == original
    with pytest.raises(ValueError):
        service.post(
            "/api/product/project",
            {"match": "demo", "details": {"colour_a": "javascript:alert(1)"}},
        )
    with pytest.raises(ValueError):
        service.post(
            "/api/product/project", {"match": "missing", "details": {"title": "No"}}
        )


def test_classification_correction_invalidation_undo_and_source_binding(tmp_path):
    repo = repository(tmp_path)
    service = ProductService(repo.library, repo)
    source = service.source("demo", 0)
    original = source.read_bytes()
    assert repo.analyze("demo", 0)["metrics"]["accepted_players"] == 4
    assert repo.library.frames("demo", 0)["frames"][0]["players"][0]["team"] == "TEAM_1"
    event = service.post("/api/product/review", correction())
    row = repo.frame("demo", 0)["players"][0]
    assert row["team"] == "TEAM_2" and row["role"] == "GOALKEEPER"
    assert row["automated_classification"] == {
        "team": "TEAM_1",
        "role": "OUTFIELD_PLAYER",
    }
    assert repo.analyze("demo", 0)["metrics"]["accepted_players"] == 3
    assert repo.frame("demo", 1)["players"][0]["role"] == "OUTFIELD_PLAYER"
    assert repo.library.frames("demo", 0)["frames"][0]["players"][0]["team"] == "TEAM_2"
    reopened = TacticalRepository(tmp_path, library=Repository(tmp_path))
    assert reopened.frame("demo", 0)["players"][0]["manual_correction"] == event["id"]
    # Changing the prediction source revokes the old source-bound human edit.
    source.write_bytes(original + b"\n")
    assert repo.frame("demo", 0)["players"][0]["team"] == "TEAM_1"
    source.write_bytes(original)
    service.post("/api/product/review", correction(kind="revert", target=event["id"]))
    assert repo.frame("demo", 0)["players"][0]["team"] == "TEAM_1"
    assert repo.analyze("demo", 0)["metrics"]["accepted_players"] == 4
    history = repo.library.manual_review.history("demo")
    assert len(history) == 2 and not history[0]["active"]
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    "changes", [{"role": "STRIKER"}, {"team": "HOME"}, {"pitch_x": 0}, {}, None]
)
def test_invalid_classification_never_writes(tmp_path, changes):
    repo = repository(tmp_path)
    service = ProductService(repo.library, repo)
    with pytest.raises((ValueError, TypeError)):
        service.post("/api/product/review", correction(changes=changes))
    assert not repo.library.manual_review.path.exists()


def test_manual_line_is_separate_and_projection_gate_remains(tmp_path):
    repo = repository(tmp_path)
    service = ProductService(repo.library, repo)
    service.post(
        "/api/product/review",
        correction(kind="group", track_ids=[1, 2], label="Analyst line"),
    )
    bundle = repo.analyze("demo", 0)
    assert not bundle["source"]["calibration"]["projection_available"]
    assert bundle["metrics"]["accepted_players"] == 4
    paths = geometry_paths(bundle, {"manual"})
    assert len(paths) == 1 and paths[0]["label"] == "Manual: Analyst line"
    assert len(paths[0]["points"]) == 2
    assert not repo.frame("demo", 1)["manual_groups"]
    with pytest.raises(ValueError):
        service.post(
            "/api/product/review",
            correction(kind="group", track_ids=[1, 999], label="Invalid"),
        )


def test_report_exports_coverage_escaping_and_source_timing(tmp_path):
    repo = repository(tmp_path)
    service = ProductService(repo.library, repo)
    service.post(
        "/api/product/project",
        {"match": "demo", "details": {"title": "<script>unsafe</script>"}},
    )
    html, report = build_report(repo, "demo", 0, 2)
    assert (
        "&lt;script&gt;unsafe&lt;/script&gt;" in html
        and "<script>unsafe</script>" not in html
    )
    assert report["quality"]["validated_projection_frames"] == 0
    assert report["quality"]["observed_players"] == 12
    assert report["quality"]["accepted_players"] == 8  # final frame is a cut
    assert "data:image/png;base64," in html and "window.print()" in html
    assert "possession" in html and "unavailable" in html
    saved = service.post("/api/product/report", {"match": "demo", "start": 0, "end": 2})
    body, mime = service.get(
        "/api/product/report-file", {"id": [saved["id"]], "name": ["metrics.json"]}
    )
    assert mime == "application/json" and json.loads(body)["frame_count"] == 3
    assert service.get("/api/product/reports", {})[0][0]["start"] == 0
    with pytest.raises(ValueError):
        service.post("/api/product/report", {"match": "demo", "start": 0, "end": 400})
    with pytest.raises(ValueError):
        service.get(
            "/api/product/report-file", {"id": ["../secrets"], "name": ["report.html"]}
        )
    body, mime = service.get(
        "/api/product/snapshot", {"match": ["demo"], "frame": ["0"]}
    )
    image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    assert mime == "image/png" and image.shape[:2] == (80, 100)
    assert service.snapshots.info()["entries"] == 1


def test_futsal_report_uses_configured_geometry_and_experimental_status(tmp_path):
    repo = repository(tmp_path)
    source = repo.library.matches["demo"]["folder"] / "summary.json"
    data = json.loads(source.read_bytes())
    data["geometry"] = {"sport": "futsal", "length_metres": 40, "width_metres": 20}
    source.write_text(json.dumps(data), encoding="utf8")
    repo = TacticalRepository(tmp_path)
    html, report = build_report(repo, "demo", 0, 1)
    assert report["geometry"]["length"] == 40 and report["geometry"]["width"] == 20
    assert "Futsal" in html and "indoor footage" in html


def test_product_routes_authentication_origin_and_persistent_correction(tmp_path):
    repo = repository(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(repo.library))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        guest = build_opener()
        assert "next=%2Fapp%2F" in guest.open(base + "/app/").url
        with pytest.raises(HTTPError) as error:
            guest.open(base + "/api/product/library")
        assert error.value.code == 401
        browser = signed_in_browser(base)
        assert b"YOUR WORKSPACE" in browser.open(base + "/app/").read()
        request = Request(
            base + "/api/product/review",
            data=json.dumps(correction()).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert json.load(browser.open(request))["kind"] == "classification"
        assert (
            json.load(browser.open(base + "/tactical/api/frame?match=demo&frame=0"))[
                "source"
            ]["players"][0]["role"]
            == "GOALKEEPER"
        )
        hostile = Request(
            base + "/api/product/project",
            data=b"{}",
            headers={
                "Content-Type": "application/json",
                "Origin": "https://example.invalid",
            },
        )
        with pytest.raises(HTTPError) as error:
            browser.open(hostile)
        assert error.value.code == 403
        with pytest.raises(HTTPError):
            browser.open(base + "/app/docs/../../.env")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_product_calibration_rejects_pending_and_never_overwrites(tmp_path):
    repo = repository(tmp_path)
    service = ProductService(repo.library, repo)
    record, review = example(repo.library.matches["demo"]["video"])
    review["clip"] = "demo"
    pack = tmp_path / "exports/calibration_validation_v1/comparison"
    pack.mkdir(parents=True)
    (pack / "demo_candidates.json").write_text(
        json.dumps(
            {
                "source_sha256": record["source_sha256"],
                "frames": [{"frame": 0, "candidates": {"synthetic": record}}],
            }
        ),
        encoding="utf8",
    )
    pending = {**review, "confirmed": False}
    with pytest.raises(ValueError, match="No independently verified frame"):
        service.post(
            "/api/product/calibration",
            {"match": "demo", "method": "synthetic", "review": {"frames": [pending]}},
        )
    assert not repo.calibrations.path("demo").exists()
    result = service.post(
        "/api/product/calibration",
        {"match": "demo", "method": "synthetic", "review": {"frames": [review]}},
    )
    assert result["accepted_frames"] == ["0"]
    assert repo.frame("demo", 0)["calibration"]["projection_available"]
    original = repo.calibrations.path("demo").read_bytes()
    with pytest.raises(FileExistsError):
        service.post(
            "/api/product/calibration",
            {"match": "demo", "method": "synthetic", "review": {"frames": [review]}},
        )
    assert repo.calibrations.path("demo").read_bytes() == original

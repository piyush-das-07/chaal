"""Cache bounds, dependency invalidation and caller-isolation regression checks."""

import json

from src.storage.cache import BoundedCache, file_version
from tests.test_tactical import repository


def test_lru_bounds_and_statistics():
    cache = BoundedCache(2, 10)
    cache.put("a", 1, 4)
    cache.put("b", 2, 4)
    assert cache.get("a") == 1
    cache.put("c", 3, 4)
    assert cache.get("b") is None
    assert cache.info()["evictions"] == 1
    cache.put("large", 9, 20)
    assert cache.get("large") is None
    assert cache.info()["cost_bytes"] <= 10


def test_tactical_cache_defensive_copy_and_direction_key(tmp_path):
    repo = repository(tmp_path)
    first = repo.analyze("demo", 0, spatial=True)
    second = repo.analyze("demo", 0, spatial=True)
    assert first == second
    second["metrics"]["teams"]["TEAM_1"]["width_metres"] = 900
    second["geometry"]["length"] = 1
    assert repo.analyze("demo", 0, spatial=True) == first
    hits = repo.cache_info()["metrics"]["hits"]
    repo.analyze("demo", 0, {"TEAM_1": 1}, spatial=True)
    assert repo.cache_info()["metrics"]["hits"] == hits


def test_observation_and_metadata_changes_invalidate(tmp_path):
    repo = repository(tmp_path)
    first = repo.analyze("demo", 0, spatial=True)
    path = tmp_path / "exports/role_multiclip_v1/demo/observations.json"
    prior = file_version(path)
    data = json.loads(path.read_bytes())
    data["frames"][0]["players"][0]["pitch_x"] = -20
    # Atomic replacement gives a distinct file identity even on Windows volumes
    # that coalesce timestamps for same-size in-place writes in the same tick.
    replacement = path.with_suffix(".replacement.json")
    replacement.write_text(json.dumps(data))
    replacement.replace(path)
    assert file_version(path) != prior
    second = repo.analyze("demo", 0, spatial=True)
    assert first["metrics"] != second["metrics"]
    summary = path.with_name("summary.json")
    data = json.loads(summary.read_bytes())
    data["geometry"] = {"sport": "futsal", "length_metres": 40, "width_metres": 20}
    summary.write_text(json.dumps(data))
    assert repo.analyze("demo", 0)["geometry"]["sport"] == "futsal"


def test_interval_reuses_metrics_without_mutating_cached_formation(tmp_path):
    repo = repository(tmp_path)
    original = repo.analyze("demo", 0, spatial=True)
    repo.interval("demo", 0, 1)
    assert repo.analyze("demo", 0, spatial=True) == original
    before = repo.cache_info()["metrics"]["hits"]
    repo.interval("demo", 0, 1, selected_team="TEAM_1", sigma=2)
    assert repo.cache_info()["metrics"]["hits"] > before


def test_correction_manifest_appearing_invalidates_team_cache(tmp_path):
    import hashlib

    repo = repository(tmp_path)
    assert repo.analyze("demo", 0)["source"]["players"][0]["team"] == "TEAM_1"
    path = tmp_path / "exports/role_multiclip_v1/demo/observations.json"
    corrections = tmp_path / "data/tactical/team_corrections.json"
    corrections.parent.mkdir(parents=True)
    corrections.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "entries": [
                    {
                        "analysis_id": "demo",
                        "frame": 0,
                        "track_id": 1,
                        "shot": 0,
                        "before": "TEAM_1",
                        "team": "TEAM_2",
                        "source_file": str(path.relative_to(tmp_path)),
                        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "evidence": {"method": "test"},
                    }
                ],
            }
        )
    )
    assert repo.analyze("demo", 0)["source"]["players"][0]["team"] == "TEAM_2"
    corrections.unlink()
    assert repo.analyze("demo", 0)["source"]["players"][0]["team"] == "TEAM_1"

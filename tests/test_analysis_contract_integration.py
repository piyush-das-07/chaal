"""Validate adapters against real caches when available, without inference."""

from pathlib import Path

import pytest

from src.analysis_contract import validate_page
from src.studio.server import Repository

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    not (ROOT / "exports/broadcast_evidence_v1/blocks/0000.json").exists(),
    reason="Saved broadcast unavailable",
)
def test_real_sources_and_bounded_cache_respect_shared_contract():
    repo = Repository(ROOT)
    assert "broadcast" in repo.matches and "project2" in repo.matches
    for key, page in (("broadcast", 0), ("broadcast", 29), ("project2", 0)):
        data = repo.frames(key, page)
        validate_page(data)
        for frame in data["frames"]:
            for player in frame["players"]:
                assert player["quality"]["identity"] == "original_tracklet_unvalidated"
                assert player["contact"]["state"] == "estimated"
    for page in range(6):
        repo.frames("broadcast", page)
    assert len(repo.cache) <= 4

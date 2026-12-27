import pytest

from src.tracking.tracklet_graph import path_cover


def test_global_paths_keep_chronology_and_traceable_keys():
    nodes = [
        {"key": str(k), "start": k * 10, "end": k * 10 + 5, "shot": 0} for k in range(3)
    ]
    result = path_cover(
        nodes, lambda a, b: 0.1 if int(b["key"]) - int(a["key"]) == 1 else None
    )
    assert len(result["links"]) == 2
    assert len(set(result["components"].values())) == 1
    nodes[2]["shot"] = 1
    assert len(path_cover(nodes, lambda a, b: 0.1)["links"]) == 1
    with pytest.raises(ValueError):
        path_cover([nodes[0], nodes[0]], lambda a, b: 0.1)


def test_ambiguous_same_kit_candidates_stay_unlinked():
    a = {"key": "a", "start": 0, "end": 4, "shot": 0}
    b = {"key": "b", "start": 10, "end": 15, "shot": 0}
    c = b | {"key": "c"}
    assert path_cover([a, b, c], lambda a, b: 0.1)["links"] == []

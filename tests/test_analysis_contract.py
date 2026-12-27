import pytest

from src.analysis_contract import validate_page


def frame():
    return {
        "frame": 0,
        "timestamp": 0.0,
        "players": [
            {
                "original_track_id": 3,
                "team": "UNKNOWN",
                "role": "UNKNOWN",
                "box": [1, 2, 4, 8],
                "contact": {
                    "x": 2.5,
                    "y": 7,
                    "source": "box_foot_proxy",
                    "state": "estimated",
                },
                "pitch": None,
                "confidence": {"detection": 0.5},
                "quality": {"overlap": None},
            }
        ],
        "ball": None,
        "calibration": {"available": False, "reason": "No reference"},
    }


def test_contract_preserves_null_and_source_identity():
    f = frame()
    p = {"schema_version": 1, "analysis_id": "example", "frames": [f]}
    assert validate_page(p) is p and p["frames"][0]["players"][0]["pitch"] is None
    with pytest.raises(ValueError):
        validate_page(p | {"frames": [f, f]})
    with pytest.raises(ValueError):
        validate_page(p | {"schema_version": 9})
    f["ball"] = {
        "point": [float("nan"), 1],
        "state": "observed",
        "provenance": "detector",
    }
    with pytest.raises(ValueError):
        validate_page(p)

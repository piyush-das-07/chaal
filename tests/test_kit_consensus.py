"""Cross-shot safety and selective consent from two colour descriptions."""

from src.teams.kit_consensus import corroborate, gallery, switch_control, vet


def person(i=0, team="TEAM_1", **overrides):
    return {
        "frame": i,
        "id": 4,
        "shot": 0,
        "score": 0.9,
        "overlap": 0.0,
        "team": team,
        "inside": True,
        "raw": [0, 0, 0, 100, 135, 130],
        "kit": [100, 135, 130, 1.0],
        "role": "OUTFIELD_PLAYER",
    } | overrides


def test_gallery_needs_both_teams_and_distinct_ids():
    rows = [person(i, id=j) for i in range(4) for j in range(4)]
    assert gallery(rows) is None
    mixed = rows + [
        person(i, "TEAM_2", id=j + 4, raw=[0, 0, 0, 175, 110, 177])
        for i in range(4)
        for j in range(4)
    ]
    assert gallery(mixed) == [[100, 135, 130], [175, 110, 177]]


def test_single_kit_preserves_original_and_does_not_mutate():
    rows = [person(i, "TEAM_2") for i in range(30)]
    labels, events = switch_control(rows, [[100, 135, 130], [175, 110, 177]])
    assert not events and labels == ["TEAM_2"] * 30 and "local" not in rows[0]
    assert vet(rows, None, 15) == ("TEAM_2", "no_gallery")


def test_cross_check_does_not_backfill_unknown_or_unsupported_kit():
    rows = [person(i) for i in range(7)]
    rows[2]["role"] = "UNKNOWN"
    labels = ["TEAM_1"] * 4 + ["TEAM_2"] * 3
    events = [
        {
            "before": {"first": 0, "last": 3, "team": "TEAM_1"},
            "after": {"first": 4, "last": 6, "team": "TEAM_2"},
        }
    ]
    gallery = [[140, 135, 130], [160, 130, 185]]
    assert corroborate(rows, labels, events, gallery) == ["UNKNOWN"] * 7
    result = corroborate(rows, labels, events, gallery, chroma=True)
    assert result == [
        "TEAM_1",
        "TEAM_1",
        "UNKNOWN",
        "TEAM_1",
        "UNKNOWN",
        "UNKNOWN",
        "UNKNOWN",
    ]
    assert corroborate(rows, labels, events, None, chroma=True) == ["UNKNOWN"] * 7


def test_neutral_kits_retain_lightness():
    rows = [person(i) for i in range(3)]
    event = {"first": 0, "last": 2, "team": "TEAM_1"}
    events = [{"before": event, "after": event}]
    labels = ["TEAM_1"] * 3
    assert (
        corroborate(
            rows, labels, events, [[100, 135, 130], [175, 135, 130]], chroma=True
        )
        == labels
    )

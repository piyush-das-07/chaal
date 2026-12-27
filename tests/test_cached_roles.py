"""Uncertain detections cannot supply roles to unrelated cached tracks."""

from src.teams.cached_roles import match_roles


def row(box):
    return dict(zip(("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"), box, strict=True))


def test_clear_match_and_disjoint_boxes():
    rows = [row([0, 0, 10, 20]), row([30, 0, 40, 20])]
    assert match_roles(rows, [{"xyxy": [0, 0, 10, 20]}]) == {0: (0, 1.0)}
    assert match_roles(rows, [{"xyxy": [100, 100, 110, 120]}]) == {}


def test_ambiguous_duplicate_detection_and_missing_box_withhold():
    rows = [row([0, 0, 10, 20])]
    assert match_roles(rows, [{"xyxy": [0, 0, 10, 20]}, {"xyxy": [0, 0, 10, 20]}]) == {}
    assert match_roles([{}], [{"xyxy": [0, 0, 10, 20]}]) == {}

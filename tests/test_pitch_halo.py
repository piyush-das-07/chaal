from src.visualization.pitch_halo import HaloLayout


def player(x=100, **kw):
    return {
        "id": 3,
        "box": [x, 20, x + 30, 100],
        "team": "TEAM_1",
        "role": "OUTFIELD_PLAYER",
        "score": 0.9,
    } | kw


def test_deadband_is_bounded_and_resets():
    layout = HaloLayout()
    a = layout.frame([player()], 0)[0]
    b = layout.frame([player(101)], 1)[0]
    assert a["x"] == b["x"] and b["correction"] == 1
    c = layout.frame([player(110)], 2)[0]
    assert c["x"] == 125 and c["correction"] == 0
    assert layout.frame([player(111)], 4)[0]["x"] == 126
    assert layout.frame([player(112)], 5, cut=True)[0]["x"] == 127


def test_contact_and_labels_and_uncertainty():
    rows = [player(id=i, overlap=0.6) for i in range(4)]
    records = HaloLayout().frame(rows, 0, selected=2)
    assert records[0]["id"] == 2 and records[0]["selected"]
    assert all(r["uncertain"] and "?" in r["label"] for r in records)
    boxes = [r["rect"] for r in records if r["rect"]]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3]
    assert HaloLayout().frame([player(contact=[9, 12])], 0)[0]["y"] == 12

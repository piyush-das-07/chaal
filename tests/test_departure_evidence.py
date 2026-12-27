from src.tracking.departure_evidence import control, sustained_motion


def run(x, **kw):
    data = [[{"ground": [v, 0.0]}] for v in x]
    data[0][0].update(
        {"departure": True, "penalty": 0.1575, "proximity": 1, "persistence": 1} | kw
    )
    return data


def test_wobble_is_less_protective_than_a_clean_escape():
    shots = [0] * 5
    jitter = run([0, 0.3, 0.71, 0.15, 0.2])
    assert sustained_motion(jitter, shots, 0, 0) is False
    assert 0.1575 < control(jitter, shots, 0, 0) < 1.05
    for key in (1, -1):
        chain = run([0, 0.22, 0.5, 0.73, 0.9])[::key]
        assert sustained_motion(chain, shots, 0 if key == 1 else 4, 0)
    assert control(run([0, 0.22, 0.5, 0.73, 0.9]), shots, 0, 0) == 0.1575


def test_cut_and_interaction_and_missing_evidence_keep_prior():
    data = run([0, 0.1, 0.7, 0.1, 0], interaction=True)
    assert control(data, [0] * 5, 0, 0) == 0.1575
    data[0][0]["interaction"] = False
    assert control(data, [0, 0, 0, 1, 1], 0, 0) == 0.1575
    data[2] = [None]
    assert control(data, [0] * 5, 0, 0) == 0.1575
    assert control(data, [0] * 5, 2, 0) == 0

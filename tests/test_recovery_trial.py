from experiments.recovery_trial import select


def frame(x=None, cut=False):
    candidates = (
        [] if x is None else [{"score": 0.8, "candidate": {"xyxy": [x, 20, x + 4, 24]}}]
    )
    return {
        "players": [],
        "shot_boundary_suspected": cut,
        "active_ball_diagnostics": {"candidates": candidates},
    }


def test_two_sided_reinitialization_after_gap_and_cut_isolation():
    frames = [
        frame(10),
        frame(11),
        frame(),
        frame(),
        frame(150),
        frame(152),
        frame(154, True),
    ]
    assert [bool(p) for p in select(frames, True)] == [
        True,
        True,
        False,
        False,
        True,
        True,
        False,
    ]

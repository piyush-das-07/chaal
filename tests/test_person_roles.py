"""Model class layouts and colour groups must not invent semantic roles."""

from src.teams.person_roles import person_classes, role_prediction


def test_generic_person_is_not_an_outfield_label():
    classes = person_classes({0: "person", 32: "sports ball"})
    assert classes == {0: "UNKNOWN"}
    assert role_prediction(0, .99, classes)["role"] == "UNKNOWN"


def test_football_checkpoint_excludes_class_zero_ball():
    classes = person_classes({0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"})
    assert classes == {1: "GOALKEEPER", 2: "OUTFIELD_PLAYER", 3: "REFEREE"}
    assert role_prediction(3, .9, classes)["role"] == "REFEREE"
    assert role_prediction(3, .2, classes)["role"] == "UNKNOWN"


def test_perfect_kit_colour_match_does_not_establish_outfield_role():
    from types import SimpleNamespace

    import numpy as np

    from src.teams.role_classifier import RoleClassifier

    classifier = SimpleNamespace(is_fitted=True,
        scaler=SimpleNamespace(transform=lambda values: np.zeros_like(values)),
        model=SimpleNamespace(cluster_centers_=np.zeros((2, 6))))
    result = RoleClassifier().classify(np.ones(6), classifier)
    assert result["role"] == "UNKNOWN" and result["team"] is None
    assert result["appearance_team_candidate"] == 0

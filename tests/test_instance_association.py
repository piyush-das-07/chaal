from src.tracking.instance_association import attach_masks, overlap_regions


def test_masks_are_optional_and_never_force_an_ambiguous_merge():
    a = [0, 0, 10, 20]
    b = [20, 0, 30, 20]
    assert attach_masks([a, b], [b, a]) == {0: 1, 1: 0}
    assert attach_masks([a], [a, a]) == {}
    assert attach_masks([a, a], [a]) == {}
    assert attach_masks([a], []) == {}
    assert attach_masks([a], [[99, 99, 100, 100]]) == {}


def test_connected_overlap_trigger_and_clear_person():
    groups = overlap_regions(
        [[0, 0, 10, 20], [5, 0, 15, 20], [10, 0, 20, 20], [50, 0, 60, 20]], padding=2
    )
    assert len(groups) == 1
    assert groups[0]["indices"] == [0, 1, 2]
    assert groups[0]["roi"] == [0, 0, 22.0, 22.0]

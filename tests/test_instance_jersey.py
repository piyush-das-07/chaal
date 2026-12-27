import numpy as np

from src.teams.instance_jersey import silhouette_base, visible_descriptor


def test_mask_excludes_other_person_and_missing_pixels_abstain():
    im = np.zeros((100, 100, 3), np.uint8)
    im[:] = [60, 180, 220]
    box = [10, 10, 90, 90]
    poly = [[10, 10], [90, 10], [90, 90], [10, 90]]
    assert visible_descriptor(im, box, poly) is not None
    assert visible_descriptor(im, box, poly, [poly]) is None
    assert visible_descriptor(im, box, []) is None
    assert silhouette_base(box, poly) == [50.0, 90.0]
    assert silhouette_base(box, [[10, 10], [20, 10], [20, 20]]) is None

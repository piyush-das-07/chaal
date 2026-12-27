import numpy as np

from src.teams.part_histogram import aggregate, describe, distance


def test_body_parts_preserve_visibility_and_appearance():
    image = np.full((80, 40, 3), [20, 150, 220], np.uint8)
    a = describe(image, [0, 0, 40, 80])
    assert all(p is not None for p in a)
    assert distance(a, a) == 0
    other = np.full_like(image, [180, 20, 30])
    b = describe(other, [0, 0, 40, 80])
    assert distance(a, b) > 0.5
    none = describe(image, [0, 0, 40, 80], polygon=[[0, 0], [1, 0], [1, 1]])
    assert distance(a, none) is None
    assert aggregate([a, none]) == a

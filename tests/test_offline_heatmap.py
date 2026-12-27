"""Verify cut isolation and direct image evidence."""

import numpy as np

from src.tracking.offline_heatmap import recover_pixels, solve


def test_future_continuity_breaks_at_cut():
    layers = [[[0.2, 20, 20]], [[0.9, 21, 20]], [[0.9, 22, 20]]]
    assert solve(layers) == [0, 0, 0]
    assert solve(layers, {1}) == [None, 0, 0]
    assert solve([[], [], []]) == [None, None, None]


def test_missing_pixels_and_cut_are_never_filled():
    a = np.random.default_rng(7).integers(0, 255, (160, 160), dtype=np.uint8)
    b = np.roll(a, 5, axis=1)
    pools = [[], [[0.8, 80, 80]], []]
    images = [b, a, np.zeros_like(a)]
    assert recover_pixels(images, pools)[0][0][1:] == [85, 80]
    assert recover_pixels(images, pools, {1}) == [[], pools[1], []]


def test_chroma_breaks_equal_position_tie():
    layers = [[[1, 10, 10]], [[0.9, 10, 10], [0.9, 10, 10]]]
    assert solve(layers, appearance=[[[25, 50]], [[125, 150], [25, 50]]]) == [0, 1]

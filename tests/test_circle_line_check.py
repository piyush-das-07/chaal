"""Circle checks must detect radial scale error without assigning point angles."""

import numpy as np

from experiments.circle_line_check import circle_radial_errors


def test_exact_circle_and_wrong_scale():
    angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    points = np.column_stack((9.15 * np.cos(angles), 9.15 * np.sin(angles)))
    assert np.max(circle_radial_errors(points, np.eye(3))) < 1e-10
    matrix = np.diag([2., 2., 1.])
    np.testing.assert_allclose(circle_radial_errors(points, matrix), 9.15)

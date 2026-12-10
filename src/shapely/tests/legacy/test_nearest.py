import unittest

import numpy as np
import pytest

from shapely.geometry import Point
from shapely.ops import nearest_points


class Nearest(unittest.TestCase):
    def test_nearest(self):
        first, second = nearest_points(
            Point(0, 0).buffer(1.0),
            Point(3, 0).buffer(1.0),
        )
        assert first.x == pytest.approx(1.0)
        assert second.x == pytest.approx(2.0)
        assert first.y == pytest.approx(0.0)
        assert second.y == pytest.approx(0.0)

    def test_nearest_points_array(self):
        # Regression test for #2549: array inputs (e.g. GeoSeries.values)
        # should return arrays of points, as in shapely 2.1.2.
        first, second = nearest_points(
            np.array([Point(1, 1), Point(0, 0)], dtype=object),
            np.array([Point(1, 10), Point(4, 0)], dtype=object),
        )
        assert first.tolist() == [Point(1, 1), Point(0, 0)]
        assert second.tolist() == [Point(1, 10), Point(4, 0)]

    def test_nearest_points_array_scalar_broadcast(self):
        first, second = nearest_points(
            Point(1, 1),
            np.array([Point(1, 10), Point(4, 1)], dtype=object),
        )
        assert first.tolist() == [Point(1, 1), Point(1, 1)]
        assert second.tolist() == [Point(1, 10), Point(4, 1)]

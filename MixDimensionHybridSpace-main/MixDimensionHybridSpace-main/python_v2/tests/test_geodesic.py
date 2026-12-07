"""Unit tests for geodesic distance computation."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Polygon

from mixdim_coverage.geodesic import GeodesicGraph, advance_along_path


class TestGeodesicConvex:
    """Geodesic on a convex polygon equals Euclidean distance."""

    def setup_method(self) -> None:
        poly = Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1)])
        self.g = GeodesicGraph(poly)

    def test_same_point(self) -> None:
        d = self.g.distance([0.0, 0.0], [0.0, 0.0])
        assert d == pytest.approx(0.0)

    def test_visible_pair(self) -> None:
        d = self.g.distance([-0.5, 0.0], [0.5, 0.0])
        assert d == pytest.approx(1.0, rel=1e-6)

    def test_diagonal(self) -> None:
        d = self.g.distance([-0.8, -0.8], [0.8, 0.8])
        expected = float(np.linalg.norm(np.array([1.6, 1.6])))
        assert d == pytest.approx(expected, rel=1e-5)


class TestGeodesicNonConvex:
    """Geodesic on an L-shaped region must go around the corner."""

    def setup_method(self) -> None:
        # L-shape: upper arm and lower arm connected at the corner
        pts = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
        self.poly = Polygon(pts)
        self.g = GeodesicGraph(self.poly)

    def test_straight_line_blocked(self) -> None:
        # Points (0.5, 0.5) → (1.5, 1.5) go through the missing corner
        from mixdim_coverage.geometry import segment_within
        blocked = not segment_within(
            np.array([0.5, 0.5]), np.array([1.5, 1.5]), self.poly
        )
        assert blocked

    def test_geodesic_longer_than_euclidean(self) -> None:
        p1 = np.array([0.5, 0.5])
        p2 = np.array([1.5, 1.5])
        euclid = float(np.linalg.norm(p1 - p2))
        geo = self.g.distance(p1, p2)
        assert geo > euclid - 1e-9  # geodesic ≥ Euclidean

    def test_symmetric(self) -> None:
        p1, p2 = np.array([0.3, 0.3]), np.array([1.5, 1.5])
        assert self.g.distance(p1, p2) == pytest.approx(self.g.distance(p2, p1), rel=1e-9)


class TestAdvanceAlongPath:
    def test_zero_distance(self) -> None:
        path = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        result = advance_along_path(path, 0.0)
        np.testing.assert_allclose(result, [0.0, 0.0])

    def test_midpoint(self) -> None:
        path = np.array([[0.0, 0.0], [2.0, 0.0]])
        result = advance_along_path(path, 1.0)
        np.testing.assert_allclose(result, [1.0, 0.0])

    def test_exceed_total(self) -> None:
        path = np.array([[0.0, 0.0], [1.0, 0.0]])
        result = advance_along_path(path, 100.0)
        np.testing.assert_allclose(result, [1.0, 0.0])

    def test_multisegment(self) -> None:
        path = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        result = advance_along_path(path, 1.5)
        np.testing.assert_allclose(result, [1.0, 0.5])

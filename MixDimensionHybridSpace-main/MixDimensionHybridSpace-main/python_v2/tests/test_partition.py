"""Unit tests for geodesic Voronoi partitioning."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Polygon

from mixdim_coverage.geodesic import GeodesicGraph
from mixdim_coverage.partition import geodesic_voronoi_partition


def make_square_geodesic() -> GeodesicGraph:
    poly = Polygon([(-3, -3), (3, -3), (3, 3), (-3, 3)])
    return GeodesicGraph(poly)


class TestPartitionBasic:
    def setup_method(self) -> None:
        self.g = make_square_geodesic()

    def test_single_agent_gets_all(self) -> None:
        samples = np.array([[0.0, 0.0], [1.0, 1.0], [-1.0, 0.5]], dtype=float)
        robots = np.array([[0.0, 0.0]], dtype=float)
        scales = np.array([1.0])
        parts = geodesic_voronoi_partition(samples, robots, scales, self.g)
        assert len(parts) == 1
        assert parts[0].size == 3

    def test_two_agents_symmetric(self) -> None:
        # Two agents at ±1.5 on x-axis; sample grid along x
        samples = np.array([[-2.0, 0.0], [-0.5, 0.0], [0.5, 0.0], [2.0, 0.0]])
        robots = np.array([[-1.5, 0.0], [1.5, 0.0]], dtype=float)
        scales = np.array([1.0, 1.0])
        parts = geodesic_voronoi_partition(samples, robots, scales, self.g)
        assert len(parts) == 2
        # Left agent gets first two, right agent gets last two
        assert set(parts[0].tolist()) == {0, 1}
        assert set(parts[1].tolist()) == {2, 3}

    def test_speed_scaled(self) -> None:
        # Agent 0 at origin with speed 1; agent 1 at (2, 0) with speed 2
        # Sample at (1, 0): d(sample, agent0)/v0 = 1/1 = 1
        #                    d(sample, agent1)/v1 = 1/2 = 0.5 → assigned to agent 1
        samples = np.array([[1.0, 0.0]], dtype=float)
        robots = np.array([[0.0, 0.0], [2.0, 0.0]], dtype=float)
        scales = np.array([1.0, 2.0])
        parts = geodesic_voronoi_partition(samples, robots, scales, self.g)
        assert parts[0].size == 0
        assert parts[1].size == 1  # fast agent claims this point

    def test_empty_samples(self) -> None:
        samples = np.empty((0, 2), dtype=float)
        robots = np.array([[0.0, 0.0]], dtype=float)
        scales = np.array([1.0])
        parts = geodesic_voronoi_partition(samples, robots, scales, self.g)
        assert all(p.size == 0 for p in parts)

    def test_no_agents(self) -> None:
        samples = np.array([[0.0, 0.0]], dtype=float)
        robots = np.empty((0, 2), dtype=float)
        scales = np.empty(0, dtype=float)
        parts = geodesic_voronoi_partition(samples, robots, scales, self.g)
        assert parts == []

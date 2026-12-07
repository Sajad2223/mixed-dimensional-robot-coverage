"""Smoke tests: verify all scenarios build without error."""

from __future__ import annotations

import pytest

from mixdim_coverage.scenarios import SCENARIOS
from mixdim_coverage.geometry import sample_environment
from mixdim_coverage.geodesic import GeodesicGraph


@pytest.mark.parametrize("name", list(SCENARIOS.keys()))
def test_scenario_builds(name: str) -> None:
    """Each scenario function must return valid Environment, AgentTeam, SimConfig."""
    env, team, config = SCENARIOS[name]()
    assert env.admissible is not None
    assert not env.admissible.is_empty
    assert team.n_agents >= 1
    assert team.positions.shape == (team.n_agents, 2)
    assert config.steps > 0


@pytest.mark.parametrize("name", ["mixeddim", "hybrid"])
def test_scenario_sampling(name: str) -> None:
    """Sampling should return at least some points."""
    env, team, config = SCENARIOS[name]()
    pts, wts = sample_environment(env, spacing=0.2)
    assert pts.shape[0] > 0
    assert pts.shape[1] == 2
    assert wts.shape == (pts.shape[0],)


@pytest.mark.parametrize("name", ["mixeddim", "nonconvex"])
def test_geodesic_graph_builds(name: str) -> None:
    """GeodesicGraph construction must succeed for area-based scenarios."""
    env, _, _ = SCENARIOS[name]()
    g = GeodesicGraph(env.admissible)
    assert g._boundary.ndim == 2

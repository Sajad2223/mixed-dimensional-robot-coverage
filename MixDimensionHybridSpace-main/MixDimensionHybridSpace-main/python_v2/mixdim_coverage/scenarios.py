"""Scenario builders matching the MATLAB main scripts.

Each function returns (Environment, AgentTeam, SimConfig) ready to pass to
CoverageSimulation.  All scenarios preserve the original MATLAB configurations
(initial positions, speeds, grid sizes, iteration counts) unless a clearly
documented bug fix or improvement was needed.

MATLAB script → Python function mapping:
  mixeddim/geodesic_voronoi_coverage_control_mixeddim.m   → mixeddim()
  mixeddim_lim/geodesic_voronoi_coverage_control_mixeddim.m → mixeddim_lim()
  hybrid/geodesic_voronoi_coverage_control_hybrid_1d.m    → hybrid()
  hybrid_lim/geodesic_voronoi_coverage_control_hybrid_1d_lim_vel.m → hybrid_lim()
  hybrid_lim/geodesic_voronoi_coverage_control_hybrid_1d_varying_number.m → hybrid_varying()
  mixeddim/geodesic_voronoi_coverage_control_nonconvex.m  → nonconvex()
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from .environment import AgentTeam, Environment, SimConfig
from .geometry import thin_rectangle


# ---------------------------------------------------------------------------
# Mixed-dimensional scenarios
# ---------------------------------------------------------------------------


def mixeddim() -> tuple[Environment, AgentTeam, SimConfig]:
    """Mixed-dimensional environment (no velocity limit).

    MATLAB: ``mixeddim/geodesic_voronoi_coverage_control_mixeddim.m``

    Environment: square polygon (pg1) + triangular polygon (pg2) connected by
    a horizontal 1-D line segment.  Four robots with unlimited speed (100).

    Note: the MATLAB ``linear_speed_max = 100`` effectively removes the velocity
    constraint in one step (the centroid is always reachable in one move).
    We preserve that by keeping base_speed=100.
    """
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    shift = np.array([1.5, 0.0])
    pg1 = Polygon(square - shift)                        # left square, centred at (-1.5, 0)
    pg2 = Polygon([[0.5, -1], [0.5, 1], [1.7, 0]])       # right triangle
    connector_pts = np.array([[-0.5, 0.0], [0.5, 0.0]], dtype=float)
    connector = LineString(connector_pts)
    admissible = unary_union([pg1, pg2, thin_rectangle(connector_pts)])

    env = Environment(
        name="mixeddim",
        admissible=admissible,
        area_regions=[pg1, pg2],
        line_segments=[connector],
        metadata={
            "source": "src/mixeddim/geodesic_voronoi_coverage_control_mixeddim.m",
            "note": "Connector carries zero area-coverage weight; used for travel only.",
        },
    )
    positions = np.array(
        [[-2.4, -0.9], [-1.8, -0.9], [-2.4, -0.3], [-1.2, -0.9]], dtype=float
    )
    team = AgentTeam(positions=positions, base_speed=100.0)
    config = SimConfig(
        steps=20,
        grid_size=0.05,
        output_dir="results/mixeddim",
    )
    return env, team, config


def mixeddim_lim() -> tuple[Environment, AgentTeam, SimConfig]:
    """Mixed-dimensional environment with velocity limit and heterogeneous speeds.

    MATLAB: ``mixeddim_lim/geodesic_voronoi_coverage_control_mixeddim.m``

    Key changes from mixeddim():
    - base_speed = 0.5 (velocity-limited).
    - speed_scales = [1, 1, 1, 2] (agent 4 is twice as fast).
    - active_schedule: agent 4 (index 3) is removed after step 15.
    """
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    shift = np.array([1.5, 0.0])
    pg1 = Polygon(square - shift)
    pg2 = Polygon([[0.5, -1], [0.5, 1], [1.7, 0]])
    connector_pts = np.array([[-0.5, 0.0], [0.5, 0.0]], dtype=float)
    connector = LineString(connector_pts)
    admissible = unary_union([pg1, pg2, thin_rectangle(connector_pts)])

    env = Environment(
        name="mixeddim_lim",
        admissible=admissible,
        area_regions=[pg1, pg2],
        line_segments=[connector],
        metadata={"source": "src/mixeddim_lim/geodesic_voronoi_coverage_control_mixeddim.m"},
    )
    positions = np.array(
        [[-2.4, -0.9], [-1.8, -0.9], [-2.4, -0.3], [-1.2, -0.9]], dtype=float
    )
    team = AgentTeam(
        positions=positions,
        speed_scales=np.array([1.0, 1.0, 1.0, 2.0]),
        base_speed=0.5,
    )
    config = SimConfig(
        steps=30,
        grid_size=0.05,
        output_dir="results/mixeddim_lim",
        # Remove agent 3 (0-indexed) after step 15
        active_schedule={15: [0, 1, 2]},
    )
    return env, team, config


# ---------------------------------------------------------------------------
# Non-convex scenario
# ---------------------------------------------------------------------------


def nonconvex() -> tuple[Environment, AgentTeam, SimConfig]:
    """Non-convex annular environment (outer square with square hole).

    MATLAB: ``mixeddim/geodesic_voronoi_coverage_control_nonconvex.m``

    Outer: 4x4 square [-2,2]^2.  Hole: 3x3 square [-1.5,1.5]^2 (scaled
    1.5x from [-1,1]^2).  Four agents start in the lower-left quadrant.

    Note: The MATLAB had the outer square as [-2,2]^2 and the hole as
    ``Xin = [-1,-1;1,-1;1,1;-1,1]*1.5`` which gives [-1.5,1.5]^2.
    """
    outer_pts = np.array([[-2, -2], [2, -2], [2, 2], [-2, 2]], dtype=float)
    inner_pts = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float) * 1.5
    polygon = Polygon(outer_pts, holes=[inner_pts])

    env = Environment(
        name="nonconvex",
        admissible=polygon,
        area_regions=[polygon],
        metadata={"source": "src/mixeddim/geodesic_voronoi_coverage_control_nonconvex.m"},
    )
    positions = np.array(
        [[-1.9, -1.8], [-1.2, -1.8], [-1.9, -1.2], [-0.5, -1.8]], dtype=float
    )
    team = AgentTeam(positions=positions, base_speed=0.5)
    config = SimConfig(
        steps=50,
        grid_size=0.1,
        output_dir="results/nonconvex",
    )
    return env, team, config


# ---------------------------------------------------------------------------
# Hybrid graph scenarios
# ---------------------------------------------------------------------------


def _build_hybrid_env(name: str, source: str) -> tuple[Environment, np.ndarray]:
    """Shared environment construction for all hybrid scenarios."""
    nodes = np.array(
        [
            [-3, -1], [-2, -1], [-1, -1],
            [-3,  0], [-2,  0], [-1,  0],
            [-3,  1], [-2,  1], [-1,  1],
            [ 1, -1], [ 2, -1], [ 3, -1],
            [ 1,  0], [ 2,  0], [ 3,  0],
            [ 1,  1], [ 2,  1], [ 3,  1],
        ],
        dtype=float,
    )
    # Edges as 0-indexed pairs (converted from 1-indexed MATLAB)
    edges = [
        (0, 2), (3, 5), (6, 8),   # horizontal rows on the left cluster
        (0, 6), (1, 7), (2, 8),   # vertical columns on the left cluster
        (5, 12),                   # connector between the two clusters (0-indexed: node 5→12)
        (9, 11), (12, 14), (15, 17),  # right cluster
        (9, 15), (10, 16), (11, 17),
    ]

    # Build thin-rectangle polygons for each edge
    edge_polys = [thin_rectangle(nodes[[i, j]]) for i, j in edges]
    admissible = unary_union(edge_polys)

    # The connector is the edge between node 5 ([-1, 0]) and node 12 ([1, 0])
    connector = LineString([nodes[5], nodes[12]])

    env = Environment(
        name=name,
        admissible=admissible,
        line_segments=[connector],
        discrete_points=nodes,
        graph_edges=edges,
        metadata={"source": source},
    )
    return env, nodes


def hybrid() -> tuple[Environment, AgentTeam, SimConfig]:
    """Hybrid graph environment (unlimited speed).

    MATLAB: ``hybrid/geodesic_voronoi_coverage_control_hybrid_1d.m``

    Three robots on a graph with 18 nodes and a 1-D connector segment
    between node 5 ([-1,0]) and node 12 ([1,0]).  Unlimited speed.
    """
    env, nodes = _build_hybrid_env(
        name="hybrid",
        source="src/hybrid/geodesic_voronoi_coverage_control_hybrid_1d.m",
    )
    positions = np.array([[-3, -1], [-2, -1], [-1, -1]], dtype=float)
    team = AgentTeam(positions=positions, base_speed=100.0)
    config = SimConfig(
        steps=15,
        grid_size=0.05,
        output_dir="results/hybrid",
    )
    return env, team, config


def hybrid_lim() -> tuple[Environment, AgentTeam, SimConfig]:
    """Hybrid graph environment with velocity limit and heterogeneous speeds.

    MATLAB: ``hybrid_lim/geodesic_voronoi_coverage_control_hybrid_1d_lim_vel.m``

    Key differences from hybrid():
    - base_speed = 0.5.
    - speed_scales = [1, 1, 2] (agent 3 is twice as fast).
    - active_schedule: agent 3 (index 2) removed after step 15.
    """
    env, nodes = _build_hybrid_env(
        name="hybrid_lim",
        source="src/hybrid_lim/geodesic_voronoi_coverage_control_hybrid_1d_lim_vel.m",
    )
    positions = np.array([[-3, -1], [-2, -1], [-1, -1]], dtype=float)
    team = AgentTeam(
        positions=positions,
        speed_scales=np.array([1.0, 1.0, 2.0]),
        base_speed=0.5,
    )
    config = SimConfig(
        steps=25,
        grid_size=0.05,
        output_dir="results/hybrid_lim",
        active_schedule={15: [0, 1]},
    )
    return env, team, config


def hybrid_varying() -> tuple[Environment, AgentTeam, SimConfig]:
    """Hybrid graph environment with a varying number of active agents.

    MATLAB: ``hybrid_lim/geodesic_voronoi_coverage_control_hybrid_1d_varying_number.m``

    Three agents start; agent 3 is removed after step 15.
    Velocity limited (base_speed = 0.5), homogeneous speeds.
    """
    env, nodes = _build_hybrid_env(
        name="hybrid_varying",
        source="src/hybrid_lim/geodesic_voronoi_coverage_control_hybrid_1d_varying_number.m",
    )
    positions = np.array([[-3, -1], [-2, -1], [-1, -1]], dtype=float)
    team = AgentTeam(positions=positions, base_speed=0.5)
    config = SimConfig(
        steps=25,
        grid_size=0.05,
        output_dir="results/hybrid_varying",
        active_schedule={15: [0, 1]},
    )
    return env, team, config


# ---------------------------------------------------------------------------
# Registry for the command-line runner
# ---------------------------------------------------------------------------


SCENARIOS: dict[str, callable] = {
    "mixeddim": mixeddim,
    "mixeddim_lim": mixeddim_lim,
    "nonconvex": nonconvex,
    "hybrid": hybrid,
    "hybrid_lim": hybrid_lim,
    "hybrid_varying": hybrid_varying,
}

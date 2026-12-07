"""Geodesic Voronoi partitioning.

Assigns each environment sample point to the "nearest" active robot using
the speed-adjusted geodesic distance metric:

    Voronoi_i = { q in Omega : d_w(q, p_i) / v_i ≤ d_w(q, p_j) / v_j  ∀ j ≠ i }

where d_w is the geodesic (intra-workspace shortest path) distance and v_i is
agent i's speed.  This generalises the standard Euclidean Voronoi to:

1. Non-convex and mixed-dimensional workspaces (geodesic replaces Euclidean).
2. Heterogeneous speeds (speed-adjusted partition, equivalent to a weighted
   Voronoi diagram in geodesic space).

Reference: Eqs. (5)-(8) in the paper.
"""

from __future__ import annotations

import numpy as np

from .geodesic import GeodesicGraph


def geodesic_voronoi_partition(
    sample_points: np.ndarray,
    agent_positions: np.ndarray,
    speed_scales: np.ndarray,
    geodesic: GeodesicGraph,
) -> list[np.ndarray]:
    """Partition sample points into geodesic Voronoi cells.

    Parameters
    ----------
    sample_points : (n, 2)
        Points sampled from the workspace.
    agent_positions : (m, 2)
        Positions of the agents to partition around (active agents only).
    speed_scales : (m,)
        Effective speed v_i for each agent.  The assignment criterion is
        d(q, p_i) / v_i < d(q, p_j) / v_j.
    geodesic : GeodesicGraph
        Pre-built geodesic graph for the workspace.

    Returns
    -------
    partitions : list of m integer arrays
        Each array contains the indices of sample_points assigned to that agent.
        An empty array means no sample points were assigned to that agent.

    Notes
    -----
    - Points unreachable from all agents (infinite geodesic distance to every
      robot) are left unassigned.  This matches the MATLAB behavior where
      ``assign_region_flag`` returns 0 for unreachable points.
    - Bug fixed: the MATLAB code checked ``dists(1) ~= Inf`` (only the first
      robot's distance) before assigning.  This incorrectly treats a point as
      unreachable whenever robot 1 cannot reach it, even if other robots can.
      The correct check is ``min(dists) < Inf``.
    """
    n = sample_points.shape[0]
    m = agent_positions.shape[0]

    if m == 0 or n == 0:
        return [np.array([], dtype=int) for _ in range(m)]

    # Compute distance matrix (n, m): distances from each sample to each agent
    D = geodesic.pairwise(sample_points, agent_positions)

    # Speed-adjusted distances: d(q, p_i) / v_i
    safe_scales = np.where(speed_scales > 0, speed_scales, 1.0)
    adjusted = D / safe_scales[None, :]  # (n, m)

    # Assignment: argmin over agents for each sample point
    # Points with all-infinite distances remain unassigned (label = -1)
    reachable = np.isfinite(adjusted).any(axis=1)  # (n,) bool
    assignment = np.full(n, -1, dtype=int)
    assignment[reachable] = np.nanargmin(adjusted[reachable], axis=1)

    partitions = []
    for i in range(m):
        partitions.append(np.flatnonzero(assignment == i))
    return partitions


def partition_cost(
    partition_indices: np.ndarray,
    sample_points: np.ndarray,
    sample_weights: np.ndarray,
    center: np.ndarray,
    speed: float,
    geodesic: GeodesicGraph,
) -> float:
    """Compute coverage cost H_i(c) for an agent at ``center``.

    H_i(c) = sum_q [ (d_w(c, q) / v_i)^2 * phi(q) * w(q) ]

    where the sum approximates the integral over the Voronoi region V_i,
    phi(q) is the coverage density (absorbed into sample_weights), and
    w(q) is the quadrature weight (area element for 2-D regions).

    Parameters
    ----------
    partition_indices : (k,) indices into sample_points for this agent.
    sample_points : (n, 2)
    sample_weights : (n,)  phi(q) * area_element or 0 for connector points.
    center : (2,) candidate center position.
    speed : float, effective speed v_i.
    geodesic : GeodesicGraph

    Returns
    -------
    float : approximated coverage cost H_i.
    """
    if partition_indices.size == 0:
        return 0.0

    service_mask = sample_weights[partition_indices] > 0
    service_idx = partition_indices[service_mask]
    if service_idx.size == 0:
        return 0.0

    pts = sample_points[service_idx]          # (k, 2)
    wts = sample_weights[service_idx]         # (k,)
    center = np.asarray(center, dtype=float)
    safe_speed = max(float(speed), 1e-12)

    dists = np.array([geodesic.distance(center, q) for q in pts], dtype=float)
    return float(np.sum(wts * (dists / safe_speed) ** 2))

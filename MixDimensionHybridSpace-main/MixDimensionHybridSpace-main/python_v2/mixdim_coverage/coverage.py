"""Geodesic centroid computation.

The coverage cost for agent i at position p is (paper Eq. (6)):

    H_i(p) = integral_{V_i} (d_w(p, q) / v_i)^2 * phi(q) dq

The geodesic centroid c_i* is:

    c_i* = argmin_{p in V_i} H_i(p)

We approximate this by evaluating H_i at a finite set of candidate positions
(the sample points in the Voronoi region) and returning the best one.  This
is the same approach as the MATLAB code's ``multi_part_polygon_center`` and
``hybrid_part_center`` functions, but without the two-resolution mesh trick.
One grid is sufficient because we optimise argmin, not the exact cost value.

Paper note: The MATLAB code also adds ``sum(J_list)`` to every candidate's
cost in ``multi_part_polygon_center``.  This is the sum of triangle
second-moments about their vertices—a constant term with respect to p.
Since it is constant, it cannot change the argmin and is therefore irrelevant
for finding c_i*.  It is omitted here.  If absolute cost values are needed
for reporting, use ``triangle_correction_term`` below.
"""

from __future__ import annotations

import numpy as np

from .geodesic import GeodesicGraph
from .partition import partition_cost


def find_geodesic_centroid(
    partition_indices: np.ndarray,
    sample_points: np.ndarray,
    sample_weights: np.ndarray,
    current_pos: np.ndarray,
    speed: float,
    geodesic: GeodesicGraph,
) -> tuple[np.ndarray, float]:
    """Find the sample point in V_i that minimises the coverage cost H_i.

    Parameters
    ----------
    partition_indices : (k,) indices of samples assigned to this agent.
    sample_points : (n, 2) all sample points.
    sample_weights : (n,) quadrature weights (include density phi).
    current_pos : (2,) current agent position (fallback if partition empty).
    speed : effective speed v_i for this agent.
    geodesic : GeodesicGraph for the workspace.

    Returns
    -------
    centroid : (2,) best candidate position (minimiser of H_i).
    min_cost : H_i evaluated at the centroid.

    Notes
    -----
    The search iterates over every sample point in the partition as a
    candidate.  This is O(k^2) geodesic evaluations.  For large k the main
    bottleneck is the geodesic.distance() calls.

    Optimisation note: candidates on line connectors (weight = 0) are still
    considered, because an agent can be optimally positioned on a connector
    even if the connector itself has no area cost.  The cost function measures
    the integral over the service region, with the agent being a candidate
    anywhere in the partition.
    """
    if partition_indices.size == 0:
        return current_pos.copy(), 0.0

    candidate_points = sample_points[partition_indices]  # (k, 2)
    wts = sample_weights[partition_indices]              # (k,)

    # Service points: those with positive weight (2-D area samples)
    service_mask = wts > 0
    if not service_mask.any():
        # Connector-only partition: no coverage cost; best point is closest to
        # current position (so the agent stays put or moves minimally).
        dists = np.linalg.norm(candidate_points - current_pos, axis=1)
        best = int(np.argmin(dists))
        return candidate_points[best].copy(), 0.0

    service_pts = candidate_points[service_mask]  # (ks, 2)
    service_wts = wts[service_mask]               # (ks,)
    safe_speed = max(float(speed), 1e-12)

    best_cost = np.inf
    best_pt = candidate_points[0]

    for candidate in candidate_points:
        dists = np.array(
            [geodesic.distance(candidate, q) for q in service_pts],
            dtype=float,
        )
        cost = float(np.sum(service_wts * (dists / safe_speed) ** 2))
        if cost < best_cost:
            best_cost = cost
            best_pt = candidate

    return best_pt.copy(), best_cost


def find_all_centroids(
    partitions: list[np.ndarray],
    sample_points: np.ndarray,
    sample_weights: np.ndarray,
    active_agents: np.ndarray,
    effective_speeds: np.ndarray,
    current_positions: np.ndarray,
    geodesic: GeodesicGraph,
) -> tuple[np.ndarray, np.ndarray]:
    """Find centroids for all agents in one call.

    Returns
    -------
    centers : (n_agents, 2)  — NaN for inactive agents.
    costs   : (n_agents,)   — 0.0 for inactive agents.
    """
    n_agents = current_positions.shape[0]
    centers = np.full((n_agents, 2), np.nan, dtype=float)
    costs = np.zeros(n_agents, dtype=float)
    active_set = set(active_agents.tolist())

    for i in range(n_agents):
        if i not in active_set:
            continue
        centroid, cost = find_geodesic_centroid(
            partition_indices=partitions[i],
            sample_points=sample_points,
            sample_weights=sample_weights,
            current_pos=current_positions[i],
            speed=float(effective_speeds[i]),
            geodesic=geodesic,
        )
        centers[i] = centroid
        costs[i] = cost

    return centers, costs

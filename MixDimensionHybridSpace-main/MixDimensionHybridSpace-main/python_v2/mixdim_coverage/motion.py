"""Velocity-constrained motion toward geodesic centroids.

This module implements the motion update step of Algorithm 1 in the paper:

    p_i(t+1) = point reached after traveling at most v_i * dt
               along the shortest admissible path from p_i(t) to c_i*

where c_i* is the geodesic centroid of Voronoi region V_i.

MATLAB equivalents:
  - ``update_center_v_concave_constraint``  (mixeddim / nonconvex)
  - ``update_center_v_hybrid_constraint``   (hybrid)

Bugs fixed from MATLAB:
  1. Speed scaling inconsistency: the lim_vel scripts first set ``vs_t = vs*2``
     for agent 3 and then immediately overwrite with ``vs_t = vs*rob.v_scales(ind)``.
     The first assignment is dead code.  We always use ``base_speed * scale``.
  2. The MATLAB hybrid constraint recomputes the border weight graph from scratch
     for every agent every step.  We use the cached GeodesicGraph.
"""

from __future__ import annotations

import numpy as np

from .geodesic import GeodesicGraph, advance_along_path


def apply_velocity_constraints(
    current_positions: np.ndarray,
    targets: np.ndarray,
    effective_speeds: np.ndarray,
    dt: float,
    geodesic: GeodesicGraph,
    active_agents: np.ndarray,
) -> np.ndarray:
    """Compute new positions after one velocity-limited step.

    Each active agent moves at most ``effective_speeds[i] * dt`` along the
    shortest admissible geodesic path from its current position toward its
    centroid target.  Inactive agents stay at their current position.

    Parameters
    ----------
    current_positions : (n_agents, 2)
    targets : (n_agents, 2)  centroid targets; NaN for inactive agents.
    effective_speeds : (n_agents,)  v_i for each agent.
    dt : timestep.
    geodesic : GeodesicGraph for the workspace.
    active_agents : array of active agent indices.

    Returns
    -------
    new_positions : (n_agents, 2)
    """
    new_pos = current_positions.copy()
    active_set = set(active_agents.tolist())
    dist_eps = 1e-3  # below this, agent is considered "at" its target

    for i in range(current_positions.shape[0]):
        if i not in active_set:
            continue
        target = targets[i]
        if np.any(np.isnan(target)):
            continue

        current = current_positions[i]
        if float(np.linalg.norm(current - target)) < dist_eps:
            new_pos[i] = target
            continue

        path = geodesic.shortest_path(current, target)
        max_dist = float(effective_speeds[i]) * float(dt)
        new_pos[i] = advance_along_path(path, max_dist)

    return new_pos


def constrained_targets(
    current_positions: np.ndarray,
    centers: np.ndarray,
    effective_speeds: np.ndarray,
    dt: float,
    geodesic: GeodesicGraph,
    active_agents: np.ndarray,
) -> np.ndarray:
    """Alias for apply_velocity_constraints with clearer semantics.

    Equivalent to the MATLAB ``p_centers_const`` computation.
    """
    return apply_velocity_constraints(
        current_positions=current_positions,
        targets=centers,
        effective_speeds=effective_speeds,
        dt=dt,
        geodesic=geodesic,
        active_agents=active_agents,
    )

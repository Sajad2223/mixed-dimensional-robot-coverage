"""Geodesic distance computation via cached visibility graphs.

MATLAB approach (in all four main scripts):
  For every query pair (p, q):
    1. Build a graph: border vertices + p + q.
    2. Add edges where the segment lies within the polygon.
    3. Run ``graphshortestpath`` (Dijkstra) on a sparse adjacency matrix.

This is O(n_queries * (V + E) log V) per simulation step — very slow.

Improvements in this module:
  1. Pre-compute all-pairs shortest paths between boundary vertices once
     (one Dijkstra call per boundary vertex using scipy's batched Dijkstra).
  2. For query points, compute their visible boundary distances (cheaper).
  3. Combine: d(p, q) = min_{i,j} [d(p, b_i) + d(b_i, b_j) + d(b_j, q)]
     via a single matrix operation, fully vectorizable.
  4. Both distances and paths are cached by rounded coordinates.

The result is orders-of-magnitude faster than re-running Dijkstra per query
while giving identical path lengths.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry.base import BaseGeometry

from .geometry import boundary_vertices, segment_within


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class GeodesicGraph:
    """Cached visibility-graph geodesic for a fixed Shapely geometry.

    Usage::

        graph = GeodesicGraph(polygon)
        d = graph.distance(p1, p2)          # scalar
        path = graph.shortest_path(p1, p2)  # (k, 2) waypoints
        D = graph.pairwise(sources, targets) # (m, n) matrix

    The expensive precomputation runs once at construction.  Subsequent
    queries are fast: O(n_boundary) for a single pair, O(m * n) for pairwise.
    """

    def __init__(self, geometry: BaseGeometry) -> None:
        self.geometry = geometry
        self._boundary = boundary_vertices(geometry)  # (nb, 2)
        self._precompute_boundary_pairs()
        # Point-to-boundary distance cache: key → (nb,) distance array
        self._pt_to_boundary: dict[tuple[float, float], np.ndarray] = {}
        # Pairwise distance cache: (key1, key2) → float
        self._dist_cache: dict[tuple, float] = {}

    # -----------------------------------------------------------------------
    # Precomputation
    # -----------------------------------------------------------------------

    def _precompute_boundary_pairs(self) -> None:
        """Build boundary-to-boundary shortest-path matrix.

        Two boundary vertices are connected by a direct edge if and only if
        the segment between them is admissible (lies within the geometry).
        The boundary ring edges are always admissible (they are walls);
        diagonal shortcuts are added when visibility allows.

        Precomputation cost: O(nb^2) visibility checks + O(nb * (nb + E) log nb)
        for batched Dijkstra.  For the small environments in this project
        (nb ≤ 50) this is negligible.
        """
        nb = self._boundary.shape[0]
        if nb == 0:
            self._bb_dist = np.empty((0, 0), dtype=float)
            self._bb_pred = np.empty((0, 0), dtype=int)
            return

        weights = np.full((nb, nb), np.inf, dtype=float)
        np.fill_diagonal(weights, 0.0)

        for i in range(nb):
            for j in range(i + 1, nb):
                if segment_within(self._boundary[i], self._boundary[j],
                                  self.geometry):
                    d = float(np.linalg.norm(self._boundary[i] - self._boundary[j]))
                    weights[i, j] = d
                    weights[j, i] = d

        finite = np.isfinite(weights)
        sparse_w = csr_matrix(np.where(finite, weights, 0.0))
        dist, pred = dijkstra(
            sparse_w,
            directed=False,
            return_predecessors=True,
            unweighted=False,
        )
        self._bb_dist = np.asarray(dist, dtype=float)
        self._bb_pred = np.asarray(pred, dtype=int)

    # -----------------------------------------------------------------------
    # Point-to-boundary distances
    # -----------------------------------------------------------------------

    def _pt_boundary_dist(self, point: np.ndarray) -> np.ndarray:
        """Return (nb,) distances from ``point`` to each boundary vertex.

        Uses direct line visibility: inf if the segment is not admissible.
        Results are cached by rounded coordinates.
        """
        key = _key(point)
        cached = self._pt_to_boundary.get(key)
        if cached is not None:
            return cached

        nb = self._boundary.shape[0]
        if nb == 0:
            result = np.empty(0, dtype=float)
            self._pt_to_boundary[key] = result
            return result

        p = np.asarray(point, dtype=float)
        dists = np.full(nb, np.inf, dtype=float)
        for i, b in enumerate(self._boundary):
            d = float(np.linalg.norm(p - b))
            if d < 1e-10:
                dists[i] = 0.0
            elif segment_within(p, b, self.geometry):
                dists[i] = d
        self._pt_to_boundary[key] = dists
        return dists

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def distance(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """Geodesic distance between p1 and p2 within the geometry.

        Returns ``np.inf`` if no admissible path exists.
        """
        a = np.asarray(p1, dtype=float)
        b = np.asarray(p2, dtype=float)

        if np.linalg.norm(a - b) < 1e-12:
            return 0.0

        # Cache check
        ka, kb = _key(a), _key(b)
        cache_key = (ka, kb) if ka <= kb else (kb, ka)
        cached = self._dist_cache.get(cache_key)
        if cached is not None:
            return cached

        # Direct visibility (straight line inside geometry)
        if segment_within(a, b, self.geometry):
            d = float(np.linalg.norm(a - b))
            self._dist_cache[cache_key] = d
            return d

        # No boundary → no path
        if self._boundary.shape[0] == 0:
            self._dist_cache[cache_key] = np.inf
            return np.inf

        # Via boundary: d(a,b) = min_{i,j} d_a[i] + bb[i,j] + d_b[j]
        da = self._pt_boundary_dist(a)
        db = self._pt_boundary_dist(b)
        # Broadcast: (nb, 1) + (nb, nb) + (1, nb)
        costs = da[:, None] + self._bb_dist + db[None, :]
        d = float(np.nanmin(costs))
        self._dist_cache[cache_key] = d
        return d

    def pairwise(self, sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Compute (m, n) geodesic distance matrix.

        Parameters
        ----------
        sources : (m, 2)
        targets : (n, 2)

        Returns
        -------
        D : (m, n), D[i, j] = distance(sources[i], targets[j])

        Performance note: This avoids re-running Dijkstra for each pair.
        For m samples and n robots, cost is O(m * nb + n * nb) visibility
        checks (not O(m * n * Dijkstra)).
        """
        sources = np.asarray(sources, dtype=float)
        targets = np.asarray(targets, dtype=float)
        m, n = sources.shape[0], targets.shape[0]
        nb = self._boundary.shape[0]

        D = np.full((m, n), np.inf, dtype=float)

        # Direct visibility matrix (m, n)
        for i in range(m):
            for j in range(n):
                if np.linalg.norm(sources[i] - targets[j]) < 1e-12:
                    D[i, j] = 0.0
                elif segment_within(sources[i], targets[j], self.geometry):
                    D[i, j] = float(np.linalg.norm(sources[i] - targets[j]))

        if nb == 0:
            return D

        # Source-to-boundary distances: (m, nb)
        S_bd = np.stack([self._pt_boundary_dist(sources[i]) for i in range(m)])
        # Target-to-boundary distances: (n, nb)
        T_bd = np.stack([self._pt_boundary_dist(targets[j]) for j in range(n)])

        # Boundary-mediated distance: D_via[i,j] = min_{k,l} (S_bd[i,k] + bb[k,l] + T_bd[j,l])
        #
        # Step 1: min_to_target[k,j] = min_l (bb[k,l] + T_bd[j,l])
        #         shape: (nb, nb) + (nb, n).T broadcast → (nb, nb, n) → min over l → (nb, n)
        min_to_target = (self._bb_dist[:, :, None] + T_bd.T[None, :, :]).min(axis=1)  # (nb, n)
        #
        # Step 2: via_cost[i,j] = min_k (S_bd[i,k] + min_to_target[k,j])
        #         This is a "tropical product": (m, nb) ⊗ (nb, n) → (m, n)
        via_cost = np.min(
            S_bd[:, :, None] + min_to_target[None, :, :],  # (m, nb, n)
            axis=1,
        )  # (m, n)

        D = np.minimum(D, via_cost)
        return D

    def shortest_path(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        """Return waypoints of the shortest admissible path from p1 to p2.

        Returns (k, 2) array including start and end.
        """
        a = np.asarray(p1, dtype=float)
        b = np.asarray(p2, dtype=float)

        if np.linalg.norm(a - b) < 1e-12 or segment_within(a, b, self.geometry):
            return np.vstack([a, b])

        if self._boundary.shape[0] == 0:
            return np.vstack([a, b])

        da = self._pt_boundary_dist(a)
        db = self._pt_boundary_dist(b)
        costs = da[:, None] + self._bb_dist + db[None, :]

        if not np.isfinite(costs).any():
            return np.vstack([a, b])

        start_idx, end_idx = np.unravel_index(np.nanargmin(costs), costs.shape)
        mid = self._reconstruct_boundary_path(int(start_idx), int(end_idx))
        return np.vstack([a, mid, b])

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _reconstruct_boundary_path(self, start: int, end: int) -> np.ndarray:
        """Reconstruct boundary vertices from the predecessor matrix."""
        if start == end:
            return self._boundary[[start]]
        path = [end]
        cur = end
        limit = self._boundary.shape[0] + 2
        while cur != start:
            prev = int(self._bb_pred[start, cur])
            if prev < 0 or prev == cur:
                return self._boundary[[start, end]]
            cur = prev
            path.append(cur)
            if len(path) > limit:
                return self._boundary[[start, end]]
        path.reverse()
        return self._boundary[path]


# ---------------------------------------------------------------------------
# Path utilities
# ---------------------------------------------------------------------------


def advance_along_path(path: np.ndarray, max_distance: float) -> np.ndarray:
    """Return the point reached after walking at most ``max_distance`` along path.

    Implements the MATLAB velocity constraint interpolation logic in
    ``update_center_v_*_constraint``.

    Bug fixed from MATLAB: the original code found the last segment index where
    cumulative distance < vs, then interpolated only on the NEXT segment.
    If vs exactly equals the total path length, the code returned the second-to-
    last point, not the destination.  This version correctly returns the endpoint
    when max_distance ≥ total path length.

    Parameters
    ----------
    path : (k, 2) sequence of waypoints.
    max_distance : maximum travel distance.

    Returns
    -------
    (2,) point along the path.
    """
    path = np.asarray(path, dtype=float)
    if path.shape[0] == 0:
        raise ValueError("path must not be empty")
    if path.shape[0] == 1 or max_distance <= 0:
        return path[0].copy()

    remaining = float(max_distance)
    for i in range(path.shape[0] - 1):
        seg_len = float(np.linalg.norm(path[i + 1] - path[i]))
        if seg_len < 1e-12:
            continue
        if remaining >= seg_len:
            remaining -= seg_len
        else:
            t = remaining / seg_len
            return path[i] + t * (path[i + 1] - path[i])
    return path[-1].copy()


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------


def _key(point: np.ndarray, decimals: int = 10) -> tuple[float, float]:
    p = np.round(np.asarray(point, dtype=float), decimals)
    return (float(p[0]), float(p[1]))

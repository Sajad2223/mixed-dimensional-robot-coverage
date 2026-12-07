"""Geometry helpers: polygon construction, segment tests, and sampling.

This module replaces several MATLAB functions:
  - ``create_1d_polygon``     → ``thin_rectangle``
  - ``inonout_polygon``       → ``segment_within``
  - ``mesh_line``             → ``sample_line``
  - PDE mesh generation       → ``sample_polygon_grid``
  - ``find_contour_polygon``  → not needed (we work with point clouds)

All coordinates follow the convention: (n, 2) for arrays of 2-D points,
(2,) for a single point.  Row-major (each row is one point).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import Delaunay
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

if TYPE_CHECKING:
    from .environment import Environment


# ---------------------------------------------------------------------------
# Polygon construction
# ---------------------------------------------------------------------------


def thin_rectangle(endpoints: np.ndarray, width_ratio: float = 50.0) -> Polygon:
    """Build a narrow rectangle around a line segment.

    The MATLAB code used this trick to make 1-D connectors compatible with
    polygon operations (polyshape). We use it for the same reason with Shapely.

    Parameters
    ----------
    endpoints:
        (2, 2) array: endpoints[0] and endpoints[1].
    width_ratio:
        length / width ratio for the thin rectangle (MATLAB used 50).

    Returns
    -------
    Shapely Polygon whose interior contains the line segment.
    """
    pts = np.asarray(endpoints, dtype=float)
    if pts.shape != (2, 2):
        raise ValueError("endpoints must have shape (2, 2)")
    p1, p2 = pts
    vec = p2 - p1
    length = float(np.linalg.norm(vec))
    if length < 1e-12:
        raise ValueError("endpoints must be distinct")
    width = length / width_ratio
    # Unit normal perpendicular to the segment direction
    normal = np.array([-vec[1], vec[0]], dtype=float) / length
    half_w = normal * (width / 2.0)
    return Polygon([p1 + half_w, p1 - half_w, p2 - half_w, p2 + half_w])


# ---------------------------------------------------------------------------
# Admissibility tests
# ---------------------------------------------------------------------------


def segment_within(p1: np.ndarray, p2: np.ndarray, geometry: BaseGeometry,
                   tolerance: float = 1e-9) -> bool:
    """Return True when the closed segment [p1, p2] lies inside ``geometry``.

    The MATLAB ``inonout_polygon`` sampled 20 points along the segment and
    called ``isinterior``.  This is geometrically equivalent but faster:
    Shapely checks the actual line object against the polygon.  A tiny buffer
    absorbs floating-point boundary noise.

    Bug fixed: the MATLAB version checked ``num_p == sum(in)`` which requires
    ALL sampled points to be interior.  For segments lying exactly on the
    boundary, this can fail.  Using ``covers`` with a small buffer is more
    robust.
    """
    if np.linalg.norm(np.asarray(p1) - np.asarray(p2)) < 1e-12:
        return bool(geometry.buffer(tolerance).covers(Point(float(p1[0]), float(p1[1]))))
    line = LineString([tuple(p1), tuple(p2)])
    return bool(geometry.buffer(tolerance).covers(line))


# ---------------------------------------------------------------------------
# Boundary extraction
# ---------------------------------------------------------------------------


def boundary_vertices(geometry: BaseGeometry) -> np.ndarray:
    """Return (n, 2) array of distinct polygon boundary vertices.

    Handles MultiPolygon and polygons with holes.  Duplicate points (which
    arise in MATLAB from NaN-separated vertex lists) are removed.

    This replaces the MATLAB ``calculate_border_edge_weight`` (the vertex
    extraction part only; edge weights are built in ``geodesic.py``).
    """
    parts: list[np.ndarray] = []
    geoms = list(getattr(geometry, "geoms", [geometry]))
    for geom in geoms:
        if not isinstance(geom, Polygon):
            continue
        # Exterior ring (drop the closing repeat)
        parts.append(np.asarray(geom.exterior.coords[:-1], dtype=float))
        # Hole rings
        for interior in geom.interiors:
            parts.append(np.asarray(interior.coords[:-1], dtype=float))
    if not parts:
        return np.empty((0, 2), dtype=float)
    return _unique_rows(np.vstack(parts))


def boundary_ring_edges(geometry: BaseGeometry) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return all boundary edges as (start, end) coordinate pairs."""
    edges: list[tuple[np.ndarray, np.ndarray]] = []
    geoms = list(getattr(geometry, "geoms", [geometry]))
    for geom in geoms:
        if not isinstance(geom, Polygon):
            continue
        rings = [geom.exterior, *geom.interiors]
        for ring in rings:
            coords = np.asarray(ring.coords, dtype=float)
            for i in range(len(coords) - 1):
                edges.append((coords[i], coords[i + 1]))
    return edges


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def sample_line(p1: np.ndarray, p2: np.ndarray, spacing: float,
                include_endpoints: bool = True) -> np.ndarray:
    """Uniformly sample a line segment at the given spacing.

    Equivalent to ``mesh_line`` in MATLAB.  Returns (n, 2) array.

    The MATLAB used ``ceil(length*2/gridsize)`` for the point count.
    We use ``ceil(length/spacing) + 1`` which is more standard.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    length = float(np.linalg.norm(p2 - p1))
    if length < 1e-12:
        return p1.reshape(1, 2)
    n = max(2, int(np.ceil(length / spacing)) + 1)
    t = np.linspace(0.0, 1.0, n)
    points = p1 + t[:, None] * (p2 - p1)
    if not include_endpoints:
        points = points[1:-1]
    return points


def sample_polygon_grid(poly: BaseGeometry, spacing: float) -> np.ndarray:
    """Sample a polygon with a regular interior grid plus boundary vertices.

    This replaces MATLAB's PDE-Toolbox mesh generation.  It is deterministic
    and requires no heavy optional dependencies (MeshPy, Triangle, etc.).

    For the small domains in this project (order 10 m^2), a grid with
    spacing 0.05 gives ~4000 interior points, which is sufficient for good
    centroid approximation.

    Returns (n, 2) array of sample points (interior + boundary).
    """
    minx, miny, maxx, maxy = poly.bounds
    xs = np.arange(minx, maxx + spacing * 0.5, spacing)
    ys = np.arange(miny, maxy + spacing * 0.5, spacing)
    buffered = poly.buffer(1e-10)
    pts: list[tuple[float, float]] = []
    for x in xs:
        for y in ys:
            if buffered.covers(Point(float(x), float(y))):
                pts.append((float(x), float(y)))
    # Always include boundary vertices so visibility checks can use them
    bv = boundary_vertices(poly)
    pts.extend(map(tuple, bv))  # type: ignore[arg-type]
    if not pts:
        return np.empty((0, 2), dtype=float)
    return _unique_rows(np.asarray(pts, dtype=float))


def sample_environment(
    env: "Environment",
    spacing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample all environment components and return (points, weights).

    Points from area regions carry weight ≈ spacing^2 * phi(q) (area element).
    Points from line segments carry weight = 0 (no area coverage cost for 1-D
    connectors, matching the paper's treatment).
    Points from discrete graph nodes carry weight = phi(q) * 1.0 (mass point).

    Returns
    -------
    points : (n, 2)
    weights : (n,)
    """
    all_pts: list[np.ndarray] = []
    all_wts: list[np.ndarray] = []

    # 2-D area regions
    for region in env.area_regions:
        pts = sample_polygon_grid(region, spacing)
        if pts.size == 0:
            continue
        phi = env.eval_density(pts)
        all_pts.append(pts)
        all_wts.append(phi * spacing * spacing)

    # 1-D connectors (zero area weight)
    for segment in env.line_segments:
        coords = np.asarray(segment.coords, dtype=float)
        p1, p2 = coords[0], coords[-1]
        pts = sample_line(p1, p2, spacing)
        if pts.size == 0:
            continue
        all_pts.append(pts)
        all_wts.append(np.zeros(pts.shape[0], dtype=float))

    # 0-D discrete points
    if env.discrete_points is not None and env.discrete_points.size:
        pts = np.asarray(env.discrete_points, dtype=float)
        phi = env.eval_density(pts)
        all_pts.append(pts)
        # Each discrete point gets weight phi * 1.0 (unit mass)
        all_wts.append(phi)

    if not all_pts:
        pts = sample_polygon_grid(env.admissible, spacing)
        return pts, np.ones(pts.shape[0], dtype=float)

    raw_pts = np.vstack(all_pts)
    raw_wts = np.concatenate(all_wts)

    # Remove duplicate points, summing their weights
    pts, wts = _merge_duplicates(raw_pts, raw_wts)
    return pts, wts


# ---------------------------------------------------------------------------
# Triangle / area utilities
# ---------------------------------------------------------------------------


def triangle_moment_of_inertia(p1: np.ndarray, p2: np.ndarray,
                                p3: np.ndarray) -> float:
    """Second moment of area of a triangle about vertex p1.

    Formula (from the paper and MATLAB ``cal_J``):
      J = (b^3 h - b^2 h a + b h a^2 + b h^3) / 36

    where b = |p1-p2| (base length), h = triangle height, and a is the
    signed horizontal distance from p1's foot to the altitude foot.

    This is used to compute the within-triangle correction to centroid
    quadrature for the coverage cost integral.  Note: it is a constant addend
    in the cost, so it does NOT affect which candidate minimizes the cost;
    it only makes the absolute cost value correct.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    p3 = np.asarray(p3, dtype=float)
    b = float(np.linalg.norm(p1 - p2))
    if b < 1e-15:
        return 0.0
    det = float(np.abs(np.linalg.det(np.array([[1, 1, 1],
                                                [p1[0], p2[0], p3[0]],
                                                [p1[1], p2[1], p3[1]]]))))
    area = det / 2.0
    h = 2.0 * area / b
    a_sq = max(float(np.linalg.norm(p1 - p3)) ** 2 - h ** 2, 0.0)
    a = np.sqrt(a_sq)
    return float((b ** 3 * h - b ** 2 * h * a + b * h * a ** 2 + b * h ** 3) / 36.0)


def triangulate_polygon(poly: Polygon) -> list[np.ndarray]:
    """Return a list of (3, 2) triangle vertex arrays triangulating the polygon.

    Uses scipy Delaunay with interior point filtering.  Each row is a vertex.
    """
    pts = sample_polygon_grid(poly, spacing=max(0.05, poly.length / 200))
    if pts.shape[0] < 3:
        return []
    try:
        tri = Delaunay(pts)
    except Exception:
        return []
    triangles = []
    for simplex in tri.simplices:
        verts = pts[simplex]
        centroid = verts.mean(axis=0)
        if poly.contains(Point(centroid)):
            triangles.append(verts)
    return triangles


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _unique_rows(arr: np.ndarray, decimals: int = 10) -> np.ndarray:
    """Return distinct rows, preserving first-occurrence order."""
    if arr.size == 0:
        return arr.reshape(0, 2)
    rounded = np.round(arr, decimals)
    _, first = np.unique(rounded, axis=0, return_index=True)
    return arr[np.sort(first)]


def _merge_duplicates(pts: np.ndarray, wts: np.ndarray,
                      decimals: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate points and sum weights of duplicates."""
    if pts.size == 0:
        return pts.reshape(0, 2), wts
    rounded = np.round(pts, decimals)
    _, inv = np.unique(rounded, axis=0, return_inverse=True)
    n_unique = inv.max() + 1
    merged_pts = np.empty((n_unique, 2), dtype=float)
    merged_wts = np.zeros(n_unique, dtype=float)
    for i in range(n_unique):
        mask = inv == i
        merged_pts[i] = pts[mask][0]
        merged_wts[i] = wts[mask].sum()
    return merged_pts, merged_wts

# Conversion Report: MATLAB → Python (v2)

## 1. Original MATLAB Structure and Inferred Workflow

### Source layout

```
src/
├── mixeddim/               # Mixed-dimensional (2D + 1D), unlimited speed
│   ├── geodesic_voronoi_coverage_control_mixeddim.m   (main script)
│   ├── geodesic_voronoi_coverage_control_nonconvex.m  (non-convex annular domain)
│   ├── find_contour_polygon.m
│   ├── inonout_polygon.m
│   └── export_fig/         (third-party MATLAB export utility)
├── mixeddim_lim/           # Same as mixeddim but velocity-limited, heterogeneous speeds
├── hybrid/                 # Hybrid graph network (discrete nodes + 1D connector), unlimited speed
│   ├── geodesic_voronoi_coverage_control_hybrid_1d.m
│   └── geodesic_voronoi_coverage_control_mixeddim.m   (copy of mixeddim version)
└── hybrid_lim/             # Hybrid with velocity limit, heterogeneous speeds, varying agent count
    ├── geodesic_voronoi_coverage_control_hybrid_1d_lim_vel.m
    └── geodesic_voronoi_coverage_control_hybrid_1d_varying_number.m
```

### Inferred algorithm (all four script families)

Each MATLAB main script implements the same iterative algorithm:

```
Repeat for T steps:
  1. PARTITION  – Assign every mesh node to the nearest active robot using
                  geodesic (shortest admissible path) distance, adjusted by
                  speed (speed-adjusted Voronoi partition).
  2. CENTROID   – For each Voronoi cell, find the candidate position that
                  minimises the coverage cost integral
                  H_i(p) = ∫ (d_w(p,q)/v_i)^2 φ(q) dq.
  3. CONSTRAIN  – Move each robot toward its centroid along the geodesic path,
                  limited to one speed-scaled step.
  4. SAVE       – Record and export one PNG frame + MATLAB .mat data.
```

### Code organisation problems in MATLAB

- Every script file contains ALL local helper functions duplicated verbatim
  (300–800 lines each). A change in one helper must be manually propagated to
  five copies.
- The `parfor` loops depend on MATLAB Parallel Computing Toolbox.
- Hard-coded Windows paths in `addpath` calls (`C:\Users\liutairan\…`).
- Dead code: `export_fig` wrappers that are never called in some scripts.
- The `create_point_robots_weight_matrix` functions differ slightly across
  scripts (some add inter-boundary visibility edges, some do not).

---

## 2. New Python Structure

```
python_v2/
├── mixdim_coverage/
│   ├── __init__.py          – package exports
│   ├── environment.py       – Environment, AgentTeam, BatteryModel, SimConfig, StepRecord, SimResult
│   ├── geometry.py          – thin_rectangle, segment_within, boundary_vertices,
│   │                          sample_line, sample_polygon_grid, sample_environment
│   ├── geodesic.py          – GeodesicGraph (cached visibility-graph Dijkstra),
│   │                          advance_along_path
│   ├── partition.py         – geodesic_voronoi_partition, partition_cost
│   ├── coverage.py          – find_geodesic_centroid, find_all_centroids
│   ├── motion.py            – apply_velocity_constraints, constrained_targets
│   ├── battery.py           – BatteryController (paper Section IV)
│   ├── scenarios.py         – mixeddim, mixeddim_lim, nonconvex, hybrid,
│   │                          hybrid_lim, hybrid_varying
│   ├── simulation.py        – CoverageSimulation (unified main loop)
│   └── plotting.py          – save_frame, save_cost_curve
├── scripts/
│   ├── run_scenario.py      – CLI for all named scenarios
│   └── run_battery_demo.py  – Paper Section IV battery model demo
├── tests/
│   ├── test_geodesic.py
│   ├── test_partition.py
│   └── test_scenarios.py
├── requirements.txt
├── pyproject.toml
└── CONVERSION_REPORT.md     (this file)
```

---

## 3. Major Refactoring Decisions

### 3.1 Single class instead of copy-pasted scripts
`CoverageSimulation` replaces all four families of MATLAB main scripts.
Scenario-specific parameters live in `scenarios.py`; the loop logic is shared.

### 3.2 Pre-built geodesic graph (biggest performance gain)
MATLAB rebuilt a sparse adjacency graph and ran `graphshortestpath` (Dijkstra)
for **every single point-robot query** — O(n_queries * Dijkstra) per step.

`GeodesicGraph` precomputes all-pairs shortest paths among boundary vertices
once using SciPy's batched Dijkstra.  For any query (p, q), the geodesic is:

```
d(p, q) = min_{k,l}  d_visible(p, b_k)  +  bb_precomputed[k, l]  +  d_visible(b_l, q)
```

This reduces each subsequent query to a matrix min-plus operation
(no new Dijkstra calls).  The pairwise matrix is computed with a single
numpy broadcast — the "tropical product" — giving O(m × nb²) instead of
O(n × m × Dijkstra).

### 3.3 Shapely geometry replacing MATLAB polyshape
- `segment_within(p1, p2, geometry)` uses `geometry.covers(LineString)` instead
  of sampling 20 points and calling `isinterior`.  More accurate on boundary.
- `boundary_vertices(geometry)` handles MultiPolygon and holes cleanly via
  Shapely ring iteration, avoiding the NaN-separator logic in MATLAB.
- `thin_rectangle(endpoints)` replaces `create_1d_polygon`.

### 3.4 Grid sampling replacing PDE-Toolbox meshing
MATLAB called `generateMesh` from the PDE Toolbox (not freely available).
`sample_polygon_grid` uses a uniform axis-aligned grid plus boundary vertices.
This is deterministic, dependency-free, and sufficient for the Riemann-sum
approximation of the coverage integral.

### 3.5 Module separation
| MATLAB concept | Python module |
|---|---|
| Partition assignment loop | `partition.geodesic_voronoi_partition` |
| Centroid finding | `coverage.find_geodesic_centroid` |
| Velocity constraint | `motion.constrained_targets` |
| Battery lifecycle | `battery.BatteryController` |
| Environment geometry | `geometry.*` |
| Data models | `environment.*` |

---

## 4. Bugs Fixed from MATLAB

### Bug 1: `assign_region_flag` checks only first agent's distance
```matlab
% MATLAB (incorrect)
if dists(1) ~= Inf
    [~,id] = min(dists);
    region_flag = id;
else
    region_flag = 0;
end
```
If robot 1 cannot reach point q but robot 2 can, the MATLAB code assigns q to
no region (flag = 0).  The correct criterion is `min(dists) < Inf`.

**Fix:** Python uses `np.isfinite(adjusted).any(axis=1)` to find reachable points.

---

### Bug 2: Dead code in speed-scaled velocity constraint
```matlab
% In update_center_v_hybrid_constraint (lim_vel script):
if ind == 3
    vs_t = vs*2;    % ← dead code: immediately overwritten
end
vs_t = vs*rob.v_scales(ind);   % this always runs
```
The `vs*2` assignment is always overwritten.  Identified and removed; only
`base_speed * speed_scale[i]` is used.

---

### Bug 3: `inonout_polygon` sampling is fragile
The MATLAB version tests 20 sampled points along the segment.  A segment
exactly on the boundary may fail when boundary sample points are checked as
"interior".  Shapely's `covers(LineString)` with a small tolerance buffer is
geometrically correct and more robust.

---

### Bug 4: `calculate_border_edge_weight` NaN indexing
MATLAB stored polygon vertices with NaN rows as separators.  The index
arithmetic `end_ind = sum(...) + (ind_shape-1)` is off-by-one because it
treats NaN rows as part of the vertex list in some places and not others.
The Shapely ring-based `boundary_vertices` avoids NaN separators entirely.

---

### Bug 5: Triangle moment constant added to argmin search (minor)
`multi_part_polygon_center` adds `sum(J_list)` (triangle second moments about
vertex p1) to every candidate's cost.  Since this sum is constant with respect
to the candidate position p, it cannot change which candidate minimises the
cost.  It makes reported cost values larger but does not affect convergence.

**Fix:** The constant term is omitted in the centroid search (does not affect
results) and documented in `coverage.py`.  `geometry.triangle_moment_of_inertia`
is still available for accurate absolute cost reporting.

---

## 5. Optimisations Made

| Aspect | MATLAB | Python v2 |
|---|---|---|
| Shortest-path calls per step | O(n_samples × Dijkstra) | O(nb² Dijkstra once) + O(m × nb² matrix ops) |
| Boundary precompute | Never | Once per environment |
| Visibility cache | None | Per-point cache in `GeodesicGraph` |
| Parallel computing | MATLAB parfor (Toolbox) | NumPy vectorisation |
| Memory | Redundant graph builds | One shared `GeodesicGraph` |
| Meshing | PDE Toolbox | Grid sampling (numpy) |

---

## 6. Paper-Based Methods Added

### 6.1 Battery model (paper Section IV)
The MATLAB code hard-codes `rob.active_agents = [1 2]` at iteration 15.
The paper describes a principled recharge model:

- Each agent i has remaining battery d_i^E (distance to empty).
- When `d_i^E ≤ d_w(p_i, s_i) + margin`, agent i leaves service and returns
  to its charging station s_i.
- While charging, d_i^E increases at rate `charge_rate_i`.
- After full recharge, agent i rejoins the active set.

**Implementation:** `battery.BatteryController` + `environment.BatteryModel`.
**Demo:** `scripts/run_battery_demo.py`.

### 6.2 Recharge-aware cost function
```
H_i = alpha_i * integral( (d_w(p_i,q)/v_i)^2 phi(q) dq )
    + (1 - alpha_i) * d_w(p_i, s_i)^2
```
Returning/charging agents use the station-return term (alpha_i = 0).
Implemented in `battery.BatteryController.returning_cost`.

### 6.3 Configurable density function phi(q)
The MATLAB code uses uniform phi = 1 everywhere.  The `Environment.density`
field accepts a callable `phi: np.ndarray → np.ndarray` for nonuniform density.

---

## 7. Assumptions and Limitations

1. **1-D connector coverage weight is zero.**  The paper treats connectors as
   traversable paths, not service regions.  Line samples have weight=0.

2. **Grid quadrature for cost integrals.**  The coverage cost is approximated
   by a Riemann sum over a uniform grid.  Accuracy scales as O(h²) in grid
   spacing h.  The MATLAB PDE meshes are triangulated and use centroid
   quadrature, which has similar accuracy.

3. **Visibility graph geodesic is approximate for complex boundaries.**  The
   visibility graph uses polygon boundary vertices as waypoints.  If the
   boundary is very smooth (few vertices), the geodesic may be slightly
   longer than the true shortest path.  Adding more vertices improves accuracy.

4. **Battery demo uses fictional parameters.**  The provided MATLAB scripts do
   not contain charging-station locations, battery capacities, or initial
   battery values.  The demo in `run_battery_demo.py` uses made-up values to
   illustrate the paper's model.

5. **Performance scales with sample count and boundary complexity.**  For the
   small environments in this project (O(50) boundary vertices, O(300) grid
   points), simulation steps run in ~0.1–1.0 s.  Larger environments may
   require coarser grids or approximate nearest-neighbour geodesic methods.

6. **No animation output.**  MATLAB used `export_fig` to write PNG frames.
   `plotting.save_frame` writes equivalent PNGs via Matplotlib.

---

## 8. How to Run

```bash
# From the python_v2/ directory:
pip install -r requirements.txt          # or use the provided conda environment

# Run a named scenario (all defaults match MATLAB scripts)
python scripts/run_scenario.py mixeddim --steps 20 --grid-size 0.05
python scripts/run_scenario.py mixeddim_lim --steps 30
python scripts/run_scenario.py nonconvex --steps 50
python scripts/run_scenario.py hybrid --steps 15
python scripts/run_scenario.py hybrid_lim --steps 25
python scripts/run_scenario.py hybrid_varying --steps 25

# Battery model demo (paper Section IV)
python scripts/run_battery_demo.py --steps 30 --grid-size 0.1

# Run tests
python -m pytest tests/ -v
```

Outputs are written to `results/<scenario>/`:
- `step_NNN.png` — trajectory frames
- `cost.png` — cost-vs-iteration curve
- `main_data.npz` — sample points, weights, positions, costs
- `summary.json` — final positions and cost history

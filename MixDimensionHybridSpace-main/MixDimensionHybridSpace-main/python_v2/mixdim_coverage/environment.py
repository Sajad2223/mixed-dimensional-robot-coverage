"""Data models for the mixed-dimensional coverage-control framework.

All data flowing through the simulation is expressed in these dataclasses.
No algorithm logic lives here; this module is purely data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, ClassVar

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


@dataclass
class Environment:
    """Multi-dimensional admissible workspace.

    The workspace can be a union of 2-D polygonal regions, 1-D line segments
    (connectors), and isolated 0-D graph nodes (hybrid graph environments).
    The union of all components gives the admissible set through which agents
    may travel.

    Attributes
    ----------
    name:
        Human-readable label used in log output and plot titles.
    admissible:
        Shapely geometry encoding the complete admissible workspace.  Used for
        segment-within-workspace tests and shortest-path boundary extraction.
        Line regions must be represented as narrow-rectangle polygons so that
        Shapely can reason about containment.
    area_regions:
        Two-dimensional service regions.  These are the regions that require
        area coverage; they carry the density-weighted cost integral.
    line_segments:
        One-dimensional connectors.  Agents may travel along them and use them
        as candidate service locations, but they carry zero area-coverage cost
        by default (the paper treats them as traversable paths, not service
        areas).
    discrete_points:
        Optional (n, 2) array of graph node positions for hybrid environments.
    graph_edges:
        Optional list of (i, j) index pairs into ``discrete_points`` that
        define the graph topology.  Used only for plotting.
    density:
        Density function phi(q) appearing in the coverage cost.  May be a
        callable that accepts an (n, 2) point array and returns (n,) values,
        or a scalar (uniform density, default 1.0).
    metadata:
        Arbitrary key-value store for provenance notes.
    """

    name: str
    admissible: BaseGeometry
    area_regions: list[Polygon] = field(default_factory=list)
    line_segments: list[LineString] = field(default_factory=list)
    discrete_points: np.ndarray | None = None
    graph_edges: list[tuple[int, int]] = field(default_factory=list)
    density: Callable[[np.ndarray], np.ndarray] | float = 1.0
    metadata: dict = field(default_factory=dict)

    def eval_density(self, points: np.ndarray) -> np.ndarray:
        """Evaluate phi(q) at an (n, 2) array of query points.

        Returns an (n,) array of density values.
        """
        pts = np.asarray(points, dtype=float)
        if callable(self.density):
            vals = np.asarray(self.density(pts), dtype=float)
        else:
            vals = np.full(pts.shape[0], float(self.density), dtype=float)
        if vals.shape != (pts.shape[0],):
            raise ValueError(
                "density callable must return one value per input point"
            )
        return vals


# ---------------------------------------------------------------------------
# Agent team
# ---------------------------------------------------------------------------


@dataclass
class AgentTeam:
    """Positions and kinematics of the multi-agent team.

    Coordinates are always (n_agents, 2) row-per-agent arrays.  Speed scales
    allow heterogeneous speeds: effective speed of agent i is
    ``base_speed * speed_scales[i]``.

    Parameters
    ----------
    positions:
        (n_agents, 2) initial positions.
    speed_scales:
        Per-agent speed multipliers.  Default: all ones (homogeneous).
    active_agents:
        Indices of agents currently in service.  Default: all agents.
    base_speed:
        Maximum travel speed used uniformly (or as base) in the MATLAB code.
    position_history:
        Accumulated (n_agents, 2) snapshots, one per step plus the initial.
    """

    positions: np.ndarray
    speed_scales: np.ndarray | None = None
    active_agents: np.ndarray | None = None
    base_speed: float = 0.5
    position_history: list[np.ndarray] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float)
        if self.positions.ndim != 2 or self.positions.shape[1] != 2:
            raise ValueError("positions must have shape (n_agents, 2)")
        n = self.n_agents
        if self.speed_scales is None:
            self.speed_scales = np.ones(n, dtype=float)
        else:
            self.speed_scales = np.asarray(self.speed_scales, dtype=float)
            if self.speed_scales.shape != (n,):
                raise ValueError("speed_scales must have length n_agents")
        if self.active_agents is None:
            self.active_agents = np.arange(n, dtype=int)
        else:
            self.active_agents = np.asarray(self.active_agents, dtype=int)
        if not self.position_history:
            self.position_history.append(self.positions.copy())

    @property
    def n_agents(self) -> int:
        return int(self.positions.shape[0])

    def effective_speeds(self) -> np.ndarray:
        """Return per-agent effective speed = base_speed * speed_scale[i]."""
        return self.base_speed * self.speed_scales  # type: ignore[return-value]

    def active_positions(self) -> np.ndarray:
        """Return (n_active, 2) array of positions for active agents."""
        return self.positions[self.active_agents]

    def active_speeds(self) -> np.ndarray:
        """Return (n_active,) effective speeds for active agents."""
        return self.effective_speeds()[self.active_agents]


# ---------------------------------------------------------------------------
# Battery model (paper Section IV)
# ---------------------------------------------------------------------------


@dataclass
class BatteryModel:
    """Recharge-aware operating model from the paper.

    The MATLAB files hard-code discrete active-agent changes.  This class
    implements the paper's continuous battery model: each agent tracks its
    remaining range d_i^E, returns to a charging station when the battery is
    about to run out, recharges, and rejoins the active set.

    States
    ------
    SERVING:   Agent is in service, consuming battery while moving.
    RETURNING: Battery too low to complete another service cycle; agent heads
               to its charging station s_i.
    CHARGING:  Agent is at the charging station being recharged.

    The coverage cost contribution for returning/charging agents is replaced
    by the station-return term (1 - alpha_i) * d_w(p_i, s_i)^2 per the paper.
    """

    # Agent state constants — ClassVar so they don't become __init__ parameters
    SERVING: ClassVar[int] = 0
    RETURNING: ClassVar[int] = 1
    CHARGING: ClassVar[int] = 2

    stations: np.ndarray        # (n_agents, 2) charging station positions
    capacities: np.ndarray      # (n_agents,)   maximum battery in distance units
    remaining: np.ndarray       # (n_agents,)   current remaining battery
    charge_rates: np.ndarray | None = None  # (n_agents,) distance/step
    status: np.ndarray | None = None        # (n_agents,) int state
    return_margin: float = 1e-6

    def __post_init__(self) -> None:
        self.stations = np.asarray(self.stations, dtype=float)
        self.capacities = np.asarray(self.capacities, dtype=float)
        self.remaining = np.asarray(self.remaining, dtype=float)
        n = self.capacities.size
        if self.stations.shape != (n, 2):
            raise ValueError("stations must have shape (n_agents, 2)")
        if self.charge_rates is None:
            self.charge_rates = self.capacities.copy()
        else:
            self.charge_rates = np.asarray(self.charge_rates, dtype=float)
        if self.status is None:
            self.status = np.zeros(n, dtype=int)
        else:
            self.status = np.asarray(self.status, dtype=int)


# ---------------------------------------------------------------------------
# Simulation configuration
# ---------------------------------------------------------------------------


@dataclass
class SimConfig:
    """Top-level simulation parameters.

    Attributes
    ----------
    steps:
        Number of Voronoi-centroid update iterations.
    grid_size:
        Spacing of the uniform sampling grid used for partitioning and the
        centroid search.  Smaller values give better accuracy at higher cost.
    dt:
        Timestep (in the MATLAB code this is effectively 1.0, because the
        velocity limit is given in distance-per-step).
    output_dir:
        Directory for PNG frames, NPZ data, and JSON summaries.  Pass None to
        skip all file output.
    save_frames:
        Whether to write a PNG for each iteration.
    active_schedule:
        Optional step → active-agent-list mapping for hard-coded agent removal.
        Keys are step numbers (1-indexed, matching the MATLAB loops).
    """

    steps: int = 20
    grid_size: float = 0.05
    dt: float = 1.0
    output_dir: Path | str | None = None
    save_frames: bool = True
    active_schedule: dict[int, list[int]] = field(default_factory=dict)

    def resolved_output_dir(self) -> Path | None:
        if self.output_dir is None:
            return None
        return Path(self.output_dir)


# ---------------------------------------------------------------------------
# Simulation outputs
# ---------------------------------------------------------------------------


@dataclass
class StepRecord:
    """Snapshot of one simulation iteration, suitable for serialization."""

    step: int
    positions: np.ndarray           # (n_agents, 2) after motion
    active_agents: np.ndarray       # indices of active agents this step
    partitions: list[np.ndarray]    # list of index arrays into sample grid
    centers: np.ndarray             # (n_agents, 2) unconstrained centroids
    targets: np.ndarray             # (n_agents, 2) after velocity constraint
    costs: np.ndarray               # (n_agents,) H_i values
    total_cost: float               # sum of costs
    elapsed_seconds: float
    battery_remaining: np.ndarray | None = None
    battery_status: np.ndarray | None = None


@dataclass
class SimResult:
    """Full simulation output."""

    environment: Environment
    config: SimConfig
    steps: list[StepRecord]
    position_history: list[np.ndarray]
    sample_points: np.ndarray
    sample_weights: np.ndarray

    @property
    def total_costs(self) -> np.ndarray:
        return np.array([s.total_cost for s in self.steps], dtype=float)

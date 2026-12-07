"""Mixed-dimensional and hybrid geodesic Voronoi coverage control.

Clean Python implementation of the MATLAB codebase in src/.

Modules
-------
environment  — data models (Environment, AgentTeam, BatteryModel, …)
geometry     — Shapely helpers and environment sampling
geodesic     — cached visibility-graph geodesic distance (GeodesicGraph)
partition    — speed-adjusted geodesic Voronoi partitioning
coverage     — geodesic centroid computation (coverage cost minimisation)
motion       — velocity-constrained motion toward centroids
battery      — recharge-aware lifecycle model (paper Section IV)
scenarios    — pre-built scenarios matching each MATLAB script
simulation   — CoverageSimulation main loop
plotting     — Matplotlib frame and cost-curve output
"""

from .environment import AgentTeam, BatteryModel, Environment, SimConfig, SimResult
from .geodesic import GeodesicGraph
from .scenarios import SCENARIOS
from .simulation import CoverageSimulation

__all__ = [
    "AgentTeam",
    "BatteryModel",
    "CoverageSimulation",
    "Environment",
    "GeodesicGraph",
    "SCENARIOS",
    "SimConfig",
    "SimResult",
]

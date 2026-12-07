"""Matplotlib-based plotting for simulation frames and cost curves.

Replaces MATLAB's ``export_fig`` and the per-script ``figure_plot``
functions.  All output is written to PNG files; no interactive figures.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Polygon,
)

from .environment import AgentTeam, Environment, SimResult

# A colourblind-friendly palette (Matplotlib tab10 first 7 colours)
AGENT_COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd",
                "#8c564b", "#e377c2", "#17becf"]


def _draw_geometry(ax: plt.Axes, geom, *, facecolor: str = "#eeeeee",
                   edgecolor: str = "#333333", lw: float = 1.0,
                   alpha: float = 1.0) -> None:
    """Recursively draw any Shapely geometry on an axes."""
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        x, y = geom.exterior.xy
        ax.fill(x, y, facecolor=facecolor, edgecolor=edgecolor,
                linewidth=lw, alpha=alpha)
        for hole in geom.interiors:
            hx, hy = hole.xy
            ax.fill(hx, hy, facecolor="white", edgecolor=edgecolor,
                    linewidth=lw)
    elif isinstance(geom, (MultiPolygon, GeometryCollection)):
        for part in geom.geoms:
            _draw_geometry(ax, part, facecolor=facecolor, edgecolor=edgecolor,
                           lw=lw, alpha=alpha)
    elif isinstance(geom, LineString):
        x, y = geom.xy
        ax.plot(x, y, color=edgecolor, linewidth=lw, alpha=alpha)
    elif isinstance(geom, MultiLineString):
        for part in geom.geoms:
            _draw_geometry(ax, part, facecolor=facecolor, edgecolor=edgecolor,
                           lw=lw, alpha=alpha)


def save_frame(
    env: Environment,
    team: AgentTeam,
    sample_points: np.ndarray,
    partitions: list[np.ndarray],
    step: int,
    output_path: Path | str,
) -> None:
    """Save a single simulation frame as a PNG.

    The frame shows:
    - The admissible workspace (grey fill).
    - Sample points coloured by assigned agent.
    - The trajectory of each agent up to the current step.
    - Current agent positions (red dots).
    - Initial positions (hollow black circles).
    - Graph edges (if the environment has discrete_points).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)

    # Workspace background
    _draw_geometry(ax, env.admissible, facecolor="#f0f0f0", edgecolor="#555555", lw=1.2)

    # Graph edges for hybrid environments
    if env.discrete_points is not None and env.graph_edges:
        pts = env.discrete_points
        for i, j in env.graph_edges:
            ax.plot(
                [pts[i, 0], pts[j, 0]],
                [pts[i, 1], pts[j, 1]],
                color="#aaaaaa", lw=0.8, zorder=1,
            )

    # Coloured sample points per partition
    for agent_idx, indices in enumerate(partitions):
        if indices.size == 0:
            continue
        pts = sample_points[indices]
        color = AGENT_COLORS[agent_idx % len(AGENT_COLORS)]
        ax.scatter(pts[:, 0], pts[:, 1], s=4, color=color,
                   alpha=0.45, linewidths=0, zorder=2)

    # Agent trajectories
    history = team.position_history
    if len(history) >= 1:
        initial = history[0]
        ax.scatter(initial[:, 0], initial[:, 1], s=40,
                   facecolors="none", edgecolors="black", linewidths=1.2, zorder=4)

    for agent_idx in range(team.n_agents):
        path_xy = np.array(
            [pos[agent_idx] for pos in history if not np.any(np.isnan(pos[agent_idx]))],
            dtype=float,
        )
        if path_xy.shape[0] >= 2:
            color = AGENT_COLORS[agent_idx % len(AGENT_COLORS)]
            ax.plot(path_xy[:, 0], path_xy[:, 1], color=color,
                    lw=1.3, alpha=0.75, zorder=3)

    # Current positions
    ax.scatter(
        team.positions[:, 0], team.positions[:, 1],
        s=55, color="red", edgecolors="black", linewidths=0.5, zorder=5,
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{env.name}  step {step}", fontsize=10)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def save_cost_curve(result: SimResult, output_path: Path | str) -> None:
    """Save a cost-vs-iteration plot."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=150)
    costs = result.total_costs
    ax.plot(np.arange(1, len(costs) + 1), costs, linewidth=2.0, color="#1f77b4")
    ax.set_xlabel("Iteration", fontsize=11)
    ax.set_ylabel("Total cost  H", fontsize=11)
    ax.set_title(f"{result.environment.name} — coverage cost", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

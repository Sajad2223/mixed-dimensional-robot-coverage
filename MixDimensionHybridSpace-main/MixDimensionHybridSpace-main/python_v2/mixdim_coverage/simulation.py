"""Main simulation loop for geodesic Voronoi coverage control.

This module implements the iterative multi-agent coverage-control algorithm:

    Repeat for T steps:
      1. Partition: assign samples to nearest agent (geodesic Voronoi).
      2. Centroid: find cost-minimising position in each Voronoi region.
      3. Motion: move each agent toward its centroid, bounded by its speed.
      4. Record: save positions, costs, and optional frames.

This replaces all four MATLAB main scripts
  ``geodesic_voronoi_coverage_control_mixeddim.m``
  ``geodesic_voronoi_coverage_control_hybrid_1d.m``
  etc.

in a single, unified, reusable class.

Usage::

    env, team, cfg = mixeddim_scenario()
    sim = CoverageSimulation(env, team, cfg)
    result = sim.run()
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .battery import BatteryController
from .coverage import find_all_centroids
from .environment import (
    AgentTeam,
    BatteryModel,
    Environment,
    SimConfig,
    SimResult,
    StepRecord,
)
from .geodesic import GeodesicGraph
from .geometry import sample_environment
from .motion import constrained_targets
from .partition import geodesic_voronoi_partition


class CoverageSimulation:
    """Geodesic Voronoi coverage-control simulator.

    Parameters
    ----------
    env : Environment
        Workspace description with admissible geometry, area regions, and
        optional line connectors / graph nodes.
    team : AgentTeam
        Initial agent positions, speeds, and active set.
    config : SimConfig
        Simulation parameters (number of steps, grid size, output directory).
    battery : BatteryModel, optional
        If provided, enables the paper's recharge-aware lifecycle model.
        The MATLAB code did not implement this; it is provided here based on
        paper Section IV.
    """

    def __init__(
        self,
        env: Environment,
        team: AgentTeam,
        config: SimConfig,
        battery: BatteryModel | None = None,
    ) -> None:
        self.env = env
        self.team = team
        self.config = config
        self.battery = battery

        # Build geodesic graph (expensive precomputation, done once)
        print("Building geodesic graph …")
        self.geodesic = GeodesicGraph(env.admissible)

        # Sample environment (also done once)
        print("Sampling environment …")
        self.sample_pts, self.sample_wts = sample_environment(env, config.grid_size)
        print(f"  {self.sample_pts.shape[0]} sample points, "
              f"{(self.sample_wts > 0).sum()} with positive weight.")

        # Battery controller (optional)
        self._battery_ctrl: BatteryController | None = None
        if battery is not None:
            self._battery_ctrl = BatteryController(team, battery, self.geodesic)

    def run(self) -> SimResult:
        """Execute the full simulation and return a structured result."""
        out_dir = self.config.resolved_output_dir()
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)

        step_records: list[StepRecord] = []

        for step in range(1, self.config.steps + 1):
            t0 = time.perf_counter()

            # --- Step 0: apply hard-coded active-agent schedule (MATLAB behaviour) ---
            self._apply_active_schedule(step)

            # --- Step 0b: battery lifecycle update ---
            if self._battery_ctrl is not None:
                self._battery_ctrl.update_before_partition(self.config.dt)

            # --- Step 1: Geodesic Voronoi partition ---
            partitions = geodesic_voronoi_partition(
                sample_points=self.sample_pts,
                agent_positions=self.team.active_positions(),
                speed_scales=self.team.active_speeds(),
                geodesic=self.geodesic,
            )
            # partitions[j] are indices relative to active agents; expand to full team
            full_partitions = self._expand_partitions(partitions)

            # --- Step 2: Find geodesic centroids ---
            centers, costs = find_all_centroids(
                partitions=full_partitions,
                sample_points=self.sample_pts,
                sample_weights=self.sample_wts,
                active_agents=self.team.active_agents,
                effective_speeds=self.team.effective_speeds(),
                current_positions=self.team.positions,
                geodesic=self.geodesic,
            )

            # --- Step 3: Determine targets (with optional battery override) ---
            targets = centers.copy()
            if self._battery_ctrl is not None:
                targets = self._battery_ctrl.override_targets_for_returning(targets)

            # --- Step 4: Velocity-constrained motion ---
            prev_positions = self.team.positions.copy()
            new_positions = constrained_targets(
                current_positions=self.team.positions,
                centers=targets,
                effective_speeds=self.team.effective_speeds(),
                dt=self.config.dt,
                geodesic=self.geodesic,
                active_agents=self.team.active_agents,
            )

            # --- Update state ---
            self.team.positions = new_positions
            self.team.position_history.append(new_positions.copy())
            if self._battery_ctrl is not None:
                self._battery_ctrl.update_after_motion(prev_positions)

            elapsed = time.perf_counter() - t0
            total_cost = float(np.nansum(costs))
            print(f"  Step {step:3d}/{self.config.steps}  H={total_cost:.4f}  t={elapsed:.2f}s")

            record = StepRecord(
                step=step,
                positions=new_positions.copy(),
                active_agents=self.team.active_agents.copy(),
                partitions=full_partitions,
                centers=centers.copy(),
                targets=new_positions.copy(),
                costs=costs.copy(),
                total_cost=total_cost,
                elapsed_seconds=float(elapsed),
                battery_remaining=(
                    None if self.battery is None else self.battery.remaining.copy()
                ),
                battery_status=(
                    None if self.battery is None else self.battery.status.copy()
                ),
            )
            step_records.append(record)

            # --- Optional: save frame ---
            if out_dir is not None and self.config.save_frames:
                from .plotting import save_frame
                save_frame(
                    env=self.env,
                    team=self.team,
                    sample_points=self.sample_pts,
                    partitions=full_partitions,
                    step=step,
                    output_path=out_dir / f"step_{step:03d}.png",
                )

        result = SimResult(
            environment=self.env,
            config=self.config,
            steps=step_records,
            position_history=[p.copy() for p in self.team.position_history],
            sample_points=self.sample_pts.copy(),
            sample_weights=self.sample_wts.copy(),
        )

        if out_dir is not None:
            _save_result(result, out_dir)

        return result

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _apply_active_schedule(self, step: int) -> None:
        """Apply hard-coded active-agent changes (MATLAB compatible)."""
        if not self.config.active_schedule:
            return
        active = self.team.active_agents
        for threshold, agents in sorted(self.config.active_schedule.items()):
            if step >= int(threshold):
                active = np.asarray(agents, dtype=int)
        self.team.active_agents = active

    def _expand_partitions(self, partitions: list[np.ndarray]) -> list[np.ndarray]:
        """Map active-agent local partitions back to full-team indexing.

        ``geodesic_voronoi_partition`` returns m arrays (m = n_active_agents).
        This function returns n_agents arrays, with empty arrays for inactive
        agents and the computed partition for active ones.
        """
        n_agents = self.team.n_agents
        full = [np.array([], dtype=int) for _ in range(n_agents)]
        for local_idx, agent_idx in enumerate(self.team.active_agents):
            if local_idx < len(partitions):
                full[int(agent_idx)] = partitions[local_idx]
        return full


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _save_result(result: SimResult, output_dir: Path) -> None:
    """Save simulation results to NPZ and JSON files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_dir / "main_data.npz",
        sample_points=result.sample_points,
        sample_weights=result.sample_weights,
        total_costs=result.total_costs,
        position_history=np.asarray(result.position_history),
    )

    summary = {
        "environment": result.environment.name,
        "steps": len(result.steps),
        "grid_size": result.config.grid_size,
        "total_costs": result.total_costs.tolist(),
        "final_positions": result.position_history[-1].tolist(),
        "metadata": result.environment.metadata,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Results saved to {output_dir}/")

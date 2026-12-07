#!/usr/bin/env python3
"""Demonstration of the paper's recharge-aware battery model (Section IV).

This scenario uses the mixed-dimensional environment with four agents.  One
agent has a limited battery that forces it to return to its charging station
mid-simulation, recharge, and then rejoin service.

This functionality is NOT present in the MATLAB codebase; it is added here
based on the paper's formulation.

Usage
-----
python scripts/run_battery_demo.py [--steps N] [--grid-size G]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mixdim_coverage.environment import AgentTeam, BatteryModel, SimConfig
from mixdim_coverage.plotting import save_cost_curve
from mixdim_coverage.scenarios import mixeddim_lim
from mixdim_coverage.simulation import CoverageSimulation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Battery-aware coverage-control demo."
    )
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--grid-size", type=float, default=0.1)
    args = parser.parse_args()

    env, team, config = mixeddim_lim()
    config.steps = args.steps
    config.grid_size = args.grid_size
    config.output_dir = "results/battery_demo"
    config.active_schedule = {}  # Let battery model drive agent lifecycle

    # Battery model: agent 3 (index 3) has a short battery
    stations = np.array(
        [[-2.4, -0.9], [-1.8, -0.9], [-2.4, -0.3], [-1.2, -0.9]], dtype=float
    )
    capacities = np.array([100.0, 100.0, 100.0, 3.0])  # agent 3 small battery
    remaining = capacities.copy()
    charge_rates = np.array([100.0, 100.0, 100.0, 1.5])  # agent 3 recharges at 1.5/step

    battery = BatteryModel(
        stations=stations,
        capacities=capacities,
        remaining=remaining,
        charge_rates=charge_rates,
    )

    print("\nRunning battery-aware coverage demo …")
    sim = CoverageSimulation(env, team, config, battery=battery)
    result = sim.run()

    out = Path("results/battery_demo")
    save_cost_curve(result, out / "cost.png")
    print(f"\nDone.  Results saved to {out}/")


if __name__ == "__main__":
    main()

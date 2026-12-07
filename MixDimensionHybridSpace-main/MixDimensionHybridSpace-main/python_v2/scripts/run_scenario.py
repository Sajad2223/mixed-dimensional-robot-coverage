#!/usr/bin/env python3
"""Unified command-line runner for all coverage-control scenarios.

Usage
-----
python scripts/run_scenario.py <scenario> [--steps N] [--grid-size G]
                                          [--output-dir DIR] [--no-frames]

Available scenarios: mixeddim, mixeddim_lim, nonconvex,
                     hybrid, hybrid_lim, hybrid_varying

Examples
--------
python scripts/run_scenario.py mixeddim --steps 20 --grid-size 0.05
python scripts/run_scenario.py hybrid_lim --steps 10 --no-frames
python scripts/run_scenario.py nonconvex --steps 15 --output-dir /tmp/out
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from the project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mixdim_coverage.plotting import save_cost_curve
from mixdim_coverage.scenarios import SCENARIOS
from mixdim_coverage.simulation import CoverageSimulation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a geodesic Voronoi coverage-control scenario."
    )
    parser.add_argument(
        "scenario",
        choices=list(SCENARIOS.keys()),
        help="Name of the scenario to run.",
    )
    parser.add_argument("--steps", type=int, default=None,
                        help="Number of simulation steps (overrides scenario default).")
    parser.add_argument("--grid-size", type=float, default=None,
                        help="Sample grid spacing (overrides scenario default).")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for results (overrides scenario default).")
    parser.add_argument("--no-frames", action="store_true",
                        help="Skip saving PNG frames (faster).")
    args = parser.parse_args()

    # Build scenario
    env, team, config = SCENARIOS[args.scenario]()

    # Apply command-line overrides
    if args.steps is not None:
        config.steps = args.steps
    if args.grid_size is not None:
        config.grid_size = args.grid_size
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    if args.no_frames:
        config.save_frames = False

    print(f"\n{'='*60}")
    print(f"  Scenario : {args.scenario}")
    print(f"  Steps    : {config.steps}")
    print(f"  Grid     : {config.grid_size}")
    print(f"  Agents   : {team.n_agents}")
    print(f"  Output   : {config.output_dir or '(none)'}")
    print(f"{'='*60}\n")

    sim = CoverageSimulation(env, team, config)
    result = sim.run()

    if config.output_dir:
        from pathlib import Path
        out = Path(config.output_dir)
        save_cost_curve(result, out / "cost.png")

    print(f"\nDone.  Final cost: {result.total_costs[-1]:.4f}")


if __name__ == "__main__":
    main()

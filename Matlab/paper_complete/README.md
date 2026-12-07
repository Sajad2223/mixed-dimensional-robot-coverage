# Completed Mixed-Dimensional/Hybrid Deployment Code

This folder contains a generalized implementation for the paper-style simulations:

- mixed-dimensional and hybrid environments
- heterogeneous maximum speeds in `m/s`
- reserve-aware battery consumption based on travel distance, service load, idle load, and vehicle type
- finite charging rates with efficiency and high-state-of-charge tapering
- time-varying active-agent set
- mixed ground/aerial teams with different routing, endurance, service efficiencies, and communication radii
- preset-aware service/task weighting over the workspace
- physical simulation and plotting scale in meters through `opts.metersPerUnit`
- arbitrary number of agents, with `N = 6` by default
- selectable environment presets: `paper`, `large`, and `complex`
- cached all-pairs geodesic distances for faster iterations
- scalability sweeps over vehicle count, task count, service-area discretization, and reserve constraints

## Usage

From MATLAB:

```matlab
addpath('/Users/sajadahmadi/Documents/My_Mixed_dimensional/Matlab/paper_complete')

% Default: large environments, both environment types, six agents.
results = run_paper_simulation();

% Only the mixed-dimensional environment with 10 agents on the complex map.
opts = struct();
opts.environmentPreset = 'complex';
results = run_paper_simulation('mixed', 10, opts);

% Reproduce the smaller paper-sized map.
opts = struct();
opts.environmentPreset = 'paper';
results = run_paper_simulation('both', 6, opts);

% Generate plots and save result MAT files.
opts = struct();
opts.makePlots = true;
opts.saveResults = true;
opts.environmentPreset = 'large';
opts.outputDir = '/Users/sajadahmadi/Documents/My_Mixed_dimensional/Matlab/paper_complete/results';
results = run_paper_simulation('both', 6, opts);

% Ground/aerial vehicle mix and task-weighted service demand.
opts = struct();
opts.environmentPreset = 'complex';
opts.vehicleTypePattern = {'ground', 'ground', 'ground', 'aerial', 'aerial', 'aerial'};
opts.taskCount = 140;
opts.taskWeight = 6;
results = run_paper_simulation('mixed', 6, opts);

% Plot an already returned result.
plot_paper_results(results);

% Scalability analysis.
scaleOpts = struct();
scaleOpts.agentCounts = [3 4 5 6 8 10 12 14 16 20 24 28 32 36 40 45 50];
scaleOpts.taskCounts = [80 160 240 320 400 520];
scaleOpts.environmentPreset = 'complex';
analysis = run_scalability_analysis('mixed', scaleOpts);
```

If your current MATLAB folder is `/Users/sajadahmadi/Documents/My_Mixed_dimensional/Matlab`, you can also use the root wrapper:

```matlab
results = run_completed_paper_code();
```

## Baseline Comparison

`run_baseline_comparison` compares the proposed supervisor with existing methods on 30 paired demand layouts, where seed 1 is the detailed run. Only the decision layer differs; every method uses the same graph, motion layer, service crediting, return rule, battery, payload, and charging updates. Set `opts.supervisorPolicy` in `run_paper_simulation` to choose a decision layer:

- `'proposed'`: the supervisor in the paper (default).
- `'nearestGreedy'`, `'hungarian'`: instantaneous assignment. Not in the paper's comparison.
- `'bundleAuction'`: consensus-based bundle auction with payload, energy, and sortie limits. Not in the paper's comparison.
- `'offlineVRP'`: heterogeneous multi-trip routing planned in advance. Not in the paper's comparison.
- `'blockSweep'`: block-by-block boustrophedon coverage.

The proposed supervisor uses a work-conserving fallback by default: a robot with no unclaimed pending node in its partition may take any feasible pending node. The fallback is part of the proposed method; `opts.workConservingFallback = false` is used only by the energy-blind Voronoi baseline. Ablation options, all off by default: `disableEnergyScreen`, `disablePayloadScreen`, and `speedBlindPartition`. Disturbance options: `robotFailureIdx`, `robotFailureTimeSeconds`, `lateDemandFraction`, `lateDemandTimeSeconds`, and `actualEnergyFactor`. Results are written to `results/10_baseline_comparison`. The `*_all_methods` files there keep the earlier run that also included nearest greedy, Hungarian assignment, the bundle auction, offline VRP, and the no-fallback ablation; pass `opts.reuseStudyFile` to rebuild the outputs from saved runs. See `baseline_comparison_brief.md`.

## Mission Illustration for Fig. 1

`python3 diagrams/concept_illustration.py` draws the illustrative mission setting in Fig. 1 and writes `figures/concept_illustration.pdf` and `.png`. It needs only Python with NumPy and Matplotlib; the scene is drawn, not computed from simulation results.

`python3 diagrams/concept_illustration_photo.py` draws the same scene with a photorealistic environment, `figures/concept_illustration_photo.pdf` and `.png`: procedural grass, dirt lanes, lit crop rows, trees, sky, shadows, and spray, with the graph, robots, and text kept as vector overlays. It reuses the robot placements, routes, and labels in `concept_illustration.py` and needs SciPy and Pillow.

`python3 diagrams/concept_illustration_realistic.py` draws a satellite-based version, `figures/concept_illustration_realistic.pdf` and `.png`. It warps `figures/source/satellite_background.png` into the same perspective and overlays the detailed run's graph, demand, chargers, and robot positions at sample 127, read from `results/05_fallback_nmpc_4_ground_2_aerial/mixed_Main_Data.mat`. It also needs SciPy and Pillow.

## Satellite Background for Fig. 3

`figures/source/satellite_background.png` is drawn pixel for pixel over the initial-deployment panel. `georeference_satellite_background` maps it to field coordinates using that panel's axis ticks, and `plot_paper_results(result, outputDir, saveEps, background)` draws it under the trajectory panel with white trajectory outlines and a white graph mesh. Section 5 of `main.m` writes that panel to `results/05_fallback_nmpc_4_ground_2_aerial/satellite/`. Without the background argument, the panels are drawn on white. A fifth argument redraws only selected panels, for example `plot_paper_results(result, outputDir, true, [], {'history'})`, which takes seconds instead of minutes.

## Agent Status Codes

- `0`: serving the field
- `1`: returning to the charging station
- `2`: charging
- `3`: failed (disturbance runs only)

## Main Outputs

Each result has:

- `result.environment`: environment graph, nodes, edges, task/service indices, and cached geodesic distances
- `result.agents`: final agent states, vehicle types, energy parameters, and communication limits
- `result.history(k)`: iteration snapshots, including positions, battery levels, status, partitions, centers, service completion, assignment completeness, and cost
- `result.history(k).communicationAdjacency`: vehicle-to-vehicle communication graph at iteration `k`

## Vehicle Model

The default team is a three-ground/three-aerial fleet. Speeds are physical (`1.2 m/s` ground, `6.0 m/s` aerial by default). Ground vehicles use graph geodesic routing, lower movement energy, lower service power, smaller communication radius, and better connector/discrete-node efficiency. Aerial vehicles use graph-constrained motion by default, higher movement/service energy, shorter sortie limits, larger communication radius, and better continuous-area service efficiency.

Battery and power values are also physical. Defaults use `1024 Wh` ground batteries and `1567 Wh` aerial batteries; motion consumes `Wh/m`, service and idle loads are in `W`, charging times are in seconds, and the history battery plot is in `Wh`. Charging replenishes energy according to charge rate, charge efficiency, and a taper factor near full charge. Return-to-charge decisions enforce a reserve-energy margin and sortie-time limit.

`unassignedCount` is a partition metric, not a service-progress metric. It can be zero at iteration 0 because every reachable node is assigned to an active vehicle's coverage region. Use `remainingServiceNodes`, `servicedDemandCount`, and `serviceCompletionFraction` to measure physical service progress over demand nodes.

## Environment Presets

- `paper`: compact environment similar to the original paper examples, 60 one-minute iterations, 40 m per geometry unit, and no default task boost.
- `large`: default farm-scale environment with wider continuous regions, 90 one-minute iterations, 50 m per geometry unit, 80 default high-priority service nodes, and fields on the order of hundreds of meters.
- `complex`: larger stress-test environment with nine mixed-dimensional service regions or a 3-by-3 hybrid cluster network, 120 one-minute iterations, 50 m per geometry unit, and 160 default high-priority service nodes.

## Scalability Analysis

`run_scalability_analysis` records runtime, node/edge count, initial/final/best cost, best complete cost, active-agent counts, return/charge events, battery margins, service completion, assignment completeness, unassigned nodes, and partition imbalance for each scenario. The current paper driver calls it for the mixed-dimensional scenario only, sweeps vehicle counts up to 50 agents, and writes Section 9 outputs under `results/09_scalability_analysis_mixed`. The summary plot uses the best complete cost ratio instead of the final cost ratio because the last iteration may occur while vehicles are returning to charge. Results are saved as:

- `scalability_analysis.mat`
- `scalability_analysis.csv`
- `scalability_analysis_mixed.csv`
- `scalability_summary.png`
- `scalability_summary_mixed.png`

Service-demand options:

- `opts.taskCount`: number of high-priority service nodes. Defaults are `0` for `paper`, `80` for `large`, and `160` for `complex`.
- `opts.taskWeight`: extra coverage weight added to selected service nodes.
- `opts.taskNodeMode`: use `'service'` for continuous regions in mixed maps and all graph nodes in hybrid maps, or `'all'` to allow tasks anywhere.
- `opts.groundServiceRadius` and `opts.aerialServiceRadius`: physical service radius in meters.
- `opts.servicePriority`: when `true` by default, active vehicles route to unserviced demand nodes in their partition before returning to coverage-center motion.
- `opts.metersPerUnit`: physical scale for the field geometry. Preset defaults are `40` for `paper` and `50` for `large`/`complex`. Deployment plot axes and field size are displayed in meters.

History plots use physical time from:

```matlab
time = [result.history.iteration] * result.options.dt;
```

The plotting code displays seconds for short runs and minutes for longer runs.

By default, result files are saved to `paper_complete/results` as:

- `hybrid_Main_Data.mat`
- `mixed_Main_Data.mat`

## Notes

The old folders (`hybrid`, `mixeddim`, `hybrid_lim`, `mixeddim_lim`) were left unchanged. This implementation replaces repeated visibility-graph/path calculations with one cached geodesic distance matrix per environment, which is the main performance improvement.

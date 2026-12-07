# Baseline Comparison Brief

## Refined prompt

Working in `Matlab/paper_complete`, make the folder match the attached TVT
manuscript (`main.tex`, `references.bib`, PDF, figures), archiving whatever it
replaces. Then add a quantitative comparison to Section V answering: on
identical missions, how does the proposed supervisor compare with the method
families the Introduction argues against, and what does each of its components
contribute?

- **Baselines:** one representative each from instantaneous task allocation,
  market-based allocation, coverage control, offline vehicle routing, and
  agricultural block coverage, each cited with its adaptation stated, plus
  ablations of the proposed supervisor.
- **Fairness:** same simulator, graph, and vehicle parameters; only the decision
  layer differs. Handicap no method. Tune baseline parameters only on validation
  layouts excluded from evaluation.
- **Evaluation:** 30 paired demand layouts including the paper's instance, MPC in
  the loop for the nominal mission, plus workload and disturbance scenarios.
  Report completion, energy, returns, utilization, safety, and decision time,
  with paired statistics and a rigorous lower bound.
- **Integrity:** the default run must still reproduce the published numbers.
  Report results as found, including where the proposed method loses, and explain
  why. Do not change the proposed method without asking.
- **Deliverables:** reproducible driver, tables, figure, LaTeX subsection,
  verified references, compiled PDF, and a list of any paper claims the results
  contradict.

## How to run it

From MATLAB, run Section 10 of `main.m`, or:

```matlab
study = run_baseline_comparison();                 % full study, about 55 min on 10 workers
plot_baseline_comparison(study, study.options.outputDir, 'figures');
```

Outputs go to `results/10_baseline_comparison/`. Tables are written there as
`.tex` files, and the figure goes to `figures/baseline_comparison.pdf`.

## Findings (paper version: 1,080 runs, two baselines)

On 2026-11-02, at the author's request, the paper's comparison was cut to block
sweep and energy-blind Voronoi. Nearest greedy, Hungarian assignment, the bundle
auction, offline VRP, and the no-fallback ablation were removed. All of their runs are
kept in `results/10_baseline_comparison/*_all_methods.*`, and the remaining numbers
are identical.

- **In the paper.** The proposed method is faster than Voronoi on every mission
  (9.8-12.5%) and faster than block sweep on every mission (2.1-9.6%) except the
  160-node tie (0.4%, not significant). Nominal: 278.5 min against 294.5 and 311.0.
- **Not in the paper, but in the kept data.** Nearest greedy (280.5 min) and
  Hungarian (281.5 min) tie the proposed method on the nominal mission. The proposed
  method beats them only when energy limits the sorties. Offline VRP is 4.3% faster
  on the nominal mission, and bundle auction ties. A reviewer asking for a standard
  task-allocation baseline would see these results.

## Open items

- Fig. 2(c) now uses the satellite background supplied on 2026-11-02, drawn by the
  code (see README). Panels (a) and (b) are the author's earlier composites, which
  are still accurate because the start and end states did not change.
- Fourteen earlier result files were OneDrive online-only and were not archived. See
  `paper_complete_versions/version_10_before_fallback_adoption/ARCHIVE_NOTE.md`.

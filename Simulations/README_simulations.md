# Simulation replication code

This folder corresponds to the four designs in Section 6 of the December 24, 2026 manuscript.

| Design | Data-generating process | Parameter grid |
|---|---|---|
| DGP 1 | Hall-type null; beta = 1, alpha = 2 | Null |
| DGP 2 | Linear scalar local alternatives | c = 0, 1, 2, 4 |
| DGP 3 | Smooth bivariate heterogeneity (formerly 3a) | theta = 0, 0.15, 0.30, 0.45 |
| DGP 4 | Cubic-perturbed nonlinear heterogeneity (formerly 3c) | theta = 0, 0.5, 1, 1.5 |

For each DGP, the active drivers have the same six suffixes:

- `_adaptive_probit_30_075.m`: adaptive two-group dCov test.
- `_global.m`: global top-k dCov test.
- `_KF_Ltest.m`: Kinsvater-Fried L-test.
- `_WangLi2013.m`: Wang-Li test.
- `_shallow_tree.m`: Appendix A.3 sensitivity check.
- `_score_enhanced_30_075.m`: Appendix B combined test, original dCov component, and score correlation.

The older `simulate_DGP3_local_J23.m` is retained for historical purposes but is excluded from the current study.

## Run

From this folder in MATLAB:

```matlab
check_simulation_package
main_to_run
```

The first command is a fast check of the entry points, shallow-tree self-tests, and paired baseline/enhanced permutation p-values. The second runs all 24 drivers. Defaults: 1,000 Monte Carlo replications, 299 permutations for the dCov procedures, 5% level, and eight parallel workers (subject to the available MATLAB worker limit). Each run uses the original sample sizes, tail counts, parameter grids, training fractions and per-replication seeds.

For a small integration test, or to rerun only selected parts:

```matlab
main_to_run('MC',2,'Rperm',19,'NumWorkers',0)
main_to_run('DGPs',[3 4],'Methods',{'adaptive','enhanced'},'NumWorkers',8)
main_to_run('DGPs',2,'Methods',{'global','KF','WL'})
```

A full run contains 312,000 driver-replications; the first command above is just a smoke test and not for reporting. The master runner writes summary workbooks, CSVs, and MAT replication data to a timestamped folder under `results`, plus `run_summary.csv` (updated after each driver) and `run_summary.mat`. It continues after driver-level failures, reports them at the end, and avoids overwriting prior runs. An alternate new directory can be supplied with `'OutputDir',path`. Plots are off by default in the master runner; set `'MakePlots',true` to enable existing plotting routines.

The probit-based tests require the Statistics and Machine Learning Toolbox (FITGLM); parallel execution uses the Parallel Computing Toolbox. Setting NumWorkers to zero runs on the MATLAB client. A pre-existing pool is reused without deleting it.

For NCI/PBS, the job requests eight CPUs; submit `pl14_all_DGPs.pbs` after confirming the original deployment directory and job resource allocation. Its full run may take longer than the existing 48-hour allocation; submit selected DGPs/methods separately if necessary.

# Figure manifest

All figures are generated directly by this run. No plotted value or label requires manual editing.
In descriptive plots, `MILP incumbent` denotes the feasible Gurobi incumbent returned within the time limit; it is not asserted to be optimal.
Only `fig02_optimality_gap` uses certified full-horizon MILP optima, and no time-limited incumbent enters an exact-gap calculation.

## Main manuscript figures

1. `fig01_performance`: extended-outage MTR distribution (n=136) and all-scenario empirical threshold distribution (n=400); MILP is an incumbent.
2. `fig02_optimality_gap`: mean gap to the certified MILP optimum (326/400 certified full-horizon cases).
3. `fig03_mechanism`: reassociated traffic, BS-side V2G energy use, and anchor-count sensitivity on extended outages (n=136); MILP is an incumbent.
4. `fig04_severe_outage_gain`: disjoint organic-extended (n=96) versus injected-stress (n=40) gains over battery-only; MILP is an incumbent.
5. `fig05_temporal_operation`: median-Proposed-MTR injected-stress event dynamics.

## Supplementary / diagnostic figures

- `figS01_recovery_fairness`: recovered traffic and mean minimum per-BS MTR on extended outages (n=136); MILP is an incumbent (filename retained for compatibility).
- `figS03_extended_outage_mtr_envelope`: conditional mean over outages still active at each elapsed time; initial extended-outage cohort (n=136). A late rise is survivor composition, not recovery.
- `figS04_time_of_day`: descriptive organic-extended (n=96), duration-unadjusted start-window comparison with each window's n shown; MILP is an incumbent.
- `figS05_sensitivity_heatmap`: cropped absolute MTR heatmaps; bins with n<3 are masked.
- `figS06_incremental_gain_heatmap`: cropped Proposed-minus-Static heatmap; bins with n<3 are masked.
- `fig09_lyapunov_tradeoff`: empirical robustness/trade-off sweep; the vertical line marks the pre-specified default V and does not claim that it is optimal.
- `fig12_ablation_study`: component ablation on extended outages; interpret near-equal bars as negligible measured contribution in this testbed.
- Additional sensitivity figures are exported only when requested.

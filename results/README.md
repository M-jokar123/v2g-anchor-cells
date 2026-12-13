# Results

`run_B_main/` is the run reported in the paper. `run_A_no_power_limits/` is the same run without battery power limits (online policies only), used for the battery-rate comparison. `logs/` contains the console output of both runs.

| Paper | File in `run_B_main/` |
|---|---|
| Table 4 | `policy_summary.csv`, `latex/tab_policy_summary.tex` |
| Table 5 | `results_by_scenario_class.csv` |
| Table 6 | `gap_by_certification_subset.csv` |
| Table 7 | `ablation_study.csv` |
| Fig. 3 | `figures/fig01_performance.pdf` |
| Fig. 4 | `figures/fig03_mechanism.pdf` |
| Fig. 5 | `figures/fig04_severe_outage_gain.pdf` |
| Fig. 6 | `figures/fig02_optimality_gap.pdf` |
| Fig. 7 | `figures/fig05_temporal_operation.pdf` |
| Statistical tests | `wilcoxon_details.csv`, `proposed_vs_myopic_paired.csv` |
| Sensitivity analyses (Sec. 7.4) | `*_sensitivity.csv`, `lyapunov_v_sweep.csv`, `anchor_count_sweep.csv` |
| Runtime | `computational_performance.csv`, `computational_environment.csv` |
| Supplementary S1 | `constraint_audit_summary.csv` |
| Supplementary S2 | `battery_rate_summary.csv` (also in `run_A_no_power_limits/`) |
| Supplementary S3 | `tables/ev_state_transition_example.csv` |
| Supplementary S4 | `milp_uncertified_details.csv` |

Scenario-level results: `scenario_results.csv` (all policies, 400 scenarios), `milp_certification_audit.csv` (solver status, incumbent, bound and gap per scenario), `outage_scenarios.csv` (scenario definitions), `scenario_timeseries.csv` (interval-level traces).

Absolute traffic volumes and costs derived from them were removed from these files because the traffic data cannot be redistributed. All metrics reported in the paper are ratios and are included.

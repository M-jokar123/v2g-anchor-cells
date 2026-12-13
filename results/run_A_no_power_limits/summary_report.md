# V2G RAN Resilience Report (v2gran-4.4.0-revision1)

## Physical model (now consistent with the paper)
- **Whole-cluster outage** (paper Eq. 25): every BS loses grid power.
- Anchors extend operation through local V2G load support and bounded opportunistic battery recharge.
- **Primary metric**: managed traffic ratio; `qos` is retained only as a backward-compatible column alias.
- **Offline MILP benchmark**: clairvoyant Gurobi model with actual load-dependent energy and a service-first lexicographic objective. `Optimal` full-horizon solves are certified optima; all other reported MILP values are feasible incumbents only.
- **Proposed controller**: distribution-free drift-plus-penalty with `fixed_autonomy` energy budgeting. Prior-based variants are sensitivity checks.
- Residual demand from offline source cells can migrate to active anchors.

## Headline result: gap to certified full-horizon MILP optimum

## Canonical manuscript numbers
| metric                                               | policy               |   value | unit   | source_table       | claim_scope                     |
|:-----------------------------------------------------|:---------------------|--------:|:-------|:-------------------|:--------------------------------|
| mean MTR, all scenarios                              | independent          | 85.8819 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean MTR, extended outages                           | independent          | 59.0491 | %      | policy_summary.csv | descriptive evaluated scenarios |
| empirical share MTR < 80%, all scenarios             | independent          | 20.5000 | %      | policy_summary.csv | descriptive evaluated scenarios |
| empirical share MTR < 80%, extended outages          | independent          | 60.2941 | %      | policy_summary.csv | descriptive evaluated scenarios |
| reassociated demand share, all scenarios             | independent          |  0.0000 | %      | policy_summary.csv | descriptive evaluated scenarios |
| reassociated traffic share, extended outages         | independent          |  0.0000 | %      | policy_summary.csv | descriptive evaluated scenarios |
| off-source recovered traffic share, extended outages | independent          |  0.0000 | %      | policy_summary.csv | descriptive evaluated scenarios |
| V2G energy, extended outages                         | independent          |  0.0000 | kWh    | policy_summary.csv | descriptive evaluated scenarios |
| radio-active designated anchors, extended outages    | independent          |  1.9967 | count  | policy_summary.csv | descriptive evaluated scenarios |
| time above 80% cumulative MTR, extended outages      | independent          |  2.3686 | h      | policy_summary.csv | descriptive evaluated scenarios |
| unavailable/off non-anchor BSs, extended outages     | independent          |  2.8669 | count  | policy_summary.csv | descriptive evaluated scenarios |
| mean worst-BS MTR, extended outages                  | independent          | 52.0741 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean Jain fairness of per-BS MTR, extended outages   | independent          |  0.9900 | index  | policy_summary.csv | descriptive evaluated scenarios |
| 10th-percentile MTR, extended outages                | independent          | 15.8277 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean MTR, all scenarios                              | local_v2g_only       | 89.0805 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean MTR, extended outages                           | local_v2g_only       | 68.3031 | %      | policy_summary.csv | descriptive evaluated scenarios |
| empirical share MTR < 80%, all scenarios             | local_v2g_only       | 17.7500 | %      | policy_summary.csv | descriptive evaluated scenarios |
| empirical share MTR < 80%, extended outages          | local_v2g_only       | 52.2059 | %      | policy_summary.csv | descriptive evaluated scenarios |
| reassociated demand share, all scenarios             | local_v2g_only       |  0.0000 | %      | policy_summary.csv | descriptive evaluated scenarios |
| reassociated traffic share, extended outages         | local_v2g_only       |  0.0000 | %      | policy_summary.csv | descriptive evaluated scenarios |
| off-source recovered traffic share, extended outages | local_v2g_only       |  0.0000 | %      | policy_summary.csv | descriptive evaluated scenarios |
| V2G energy, extended outages                         | local_v2g_only       | 20.3737 | kWh    | policy_summary.csv | descriptive evaluated scenarios |
| radio-active designated anchors, extended outages    | local_v2g_only       |  2.8605 | count  | policy_summary.csv | descriptive evaluated scenarios |
| time above 80% cumulative MTR, extended outages      | local_v2g_only       |  2.5788 | h      | policy_summary.csv | descriptive evaluated scenarios |
| unavailable/off non-anchor BSs, extended outages     | local_v2g_only       |  2.8669 | count  | policy_summary.csv | descriptive evaluated scenarios |
| mean worst-BS MTR, extended outages                  | local_v2g_only       | 52.4647 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean Jain fairness of per-BS MTR, extended outages   | local_v2g_only       |  0.8472 | index  | policy_summary.csv | descriptive evaluated scenarios |
| 10th-percentile MTR, extended outages                | local_v2g_only       | 33.3435 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean MTR, all scenarios                              | static_single_anchor | 89.4730 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean MTR, extended outages                           | static_single_anchor | 69.3553 | %      | policy_summary.csv | descriptive evaluated scenarios |
| empirical share MTR < 80%, all scenarios             | static_single_anchor | 17.5000 | %      | policy_summary.csv | descriptive evaluated scenarios |
| empirical share MTR < 80%, extended outages          | static_single_anchor | 51.4706 | %      | policy_summary.csv | descriptive evaluated scenarios |
| reassociated demand share, all scenarios             | static_single_anchor |  0.4041 | %      | policy_summary.csv | descriptive evaluated scenarios |
| reassociated traffic share, extended outages         | static_single_anchor |  1.0861 | %      | policy_summary.csv | descriptive evaluated scenarios |
| off-source recovered traffic share, extended outages | static_single_anchor |  0.6942 | %      | policy_summary.csv | descriptive evaluated scenarios |
| V2G energy, extended outages                         | static_single_anchor | 20.7232 | kWh    | policy_summary.csv | descriptive evaluated scenarios |
| radio-active designated anchors, extended outages    | static_single_anchor |  2.8598 | count  | policy_summary.csv | descriptive evaluated scenarios |
| time above 80% cumulative MTR, extended outages      | static_single_anchor |  2.6251 | h      | policy_summary.csv | descriptive evaluated scenarios |
| unavailable/off non-anchor BSs, extended outages     | static_single_anchor |  2.8669 | count  | policy_summary.csv | descriptive evaluated scenarios |
| mean worst-BS MTR, extended outages                  | static_single_anchor | 55.7027 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean Jain fairness of per-BS MTR, extended outages   | static_single_anchor |  0.8600 | index  | policy_summary.csv | descriptive evaluated scenarios |
| 10th-percentile MTR, extended outages                | static_single_anchor | 34.7884 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean MTR, all scenarios                              | static_anchor        | 90.1946 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean MTR, extended outages                           | static_anchor        | 71.4002 | %      | policy_summary.csv | descriptive evaluated scenarios |
| empirical share MTR < 80%, all scenarios             | static_anchor        | 17.0000 | %      | policy_summary.csv | descriptive evaluated scenarios |
| empirical share MTR < 80%, extended outages          | static_anchor        | 50.0000 | %      | policy_summary.csv | descriptive evaluated scenarios |
| reassociated demand share, all scenarios             | static_anchor        |  1.1457 | %      | policy_summary.csv | descriptive evaluated scenarios |
| reassociated traffic share, extended outages         | static_anchor        |  3.1898 | %      | policy_summary.csv | descriptive evaluated scenarios |
| off-source recovered traffic share, extended outages | static_anchor        |  2.0863 | %      | policy_summary.csv | descriptive evaluated scenarios |
| V2G energy, extended outages                         | static_anchor        | 21.4840 | kWh    | policy_summary.csv | descriptive evaluated scenarios |
| radio-active designated anchors, extended outages    | static_anchor        |  2.8568 | count  | policy_summary.csv | descriptive evaluated scenarios |
| time above 80% cumulative MTR, extended outages      | static_anchor        |  2.6889 | h      | policy_summary.csv | descriptive evaluated scenarios |
| unavailable/off non-anchor BSs, extended outages     | static_anchor        |  2.8669 | count  | policy_summary.csv | descriptive evaluated scenarios |
| mean worst-BS MTR, extended outages                  | static_anchor        | 58.4138 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean Jain fairness of per-BS MTR, extended outages   | static_anchor        |  0.8825 | index  | policy_summary.csv | descriptive evaluated scenarios |
| 10th-percentile MTR, extended outages                | static_anchor        | 36.5998 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean MTR, all scenarios                              | myopic_anchor        | 90.8671 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean MTR, extended outages                           | myopic_anchor        | 73.1385 | %      | policy_summary.csv | descriptive evaluated scenarios |
| empirical share MTR < 80%, all scenarios             | myopic_anchor        | 16.7500 | %      | policy_summary.csv | descriptive evaluated scenarios |
| empirical share MTR < 80%, extended outages          | myopic_anchor        | 49.2647 | %      | policy_summary.csv | descriptive evaluated scenarios |
| reassociated demand share, all scenarios             | myopic_anchor        |  0.6262 | %      | policy_summary.csv | descriptive evaluated scenarios |
| reassociated traffic share, extended outages         | myopic_anchor        |  1.8419 | %      | policy_summary.csv | descriptive evaluated scenarios |
| off-source recovered traffic share, extended outages | myopic_anchor        |  1.7737 | %      | policy_summary.csv | descriptive evaluated scenarios |
| V2G energy, extended outages                         | myopic_anchor        | 19.5886 | kWh    | policy_summary.csv | descriptive evaluated scenarios |
| radio-active designated anchors, extended outages    | myopic_anchor        |  2.8181 | count  | policy_summary.csv | descriptive evaluated scenarios |
| time above 80% cumulative MTR, extended outages      | myopic_anchor        |  2.7798 | h      | policy_summary.csv | descriptive evaluated scenarios |
| unavailable/off non-anchor BSs, extended outages     | myopic_anchor        |  3.3106 | count  | policy_summary.csv | descriptive evaluated scenarios |
| mean worst-BS MTR, extended outages                  | myopic_anchor        | 59.0768 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean Jain fairness of per-BS MTR, extended outages   | myopic_anchor        |  0.8777 | index  | policy_summary.csv | descriptive evaluated scenarios |
| 10th-percentile MTR, extended outages                | myopic_anchor        | 38.3889 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean MTR, all scenarios                              | lyapunov_anchor      | 91.0523 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean MTR, extended outages                           | lyapunov_anchor      | 73.6845 | %      | policy_summary.csv | descriptive evaluated scenarios |
| empirical share MTR < 80%, all scenarios             | lyapunov_anchor      | 16.2500 | %      | policy_summary.csv | descriptive evaluated scenarios |
| empirical share MTR < 80%, extended outages          | lyapunov_anchor      | 47.7941 | %      | policy_summary.csv | descriptive evaluated scenarios |
| reassociated demand share, all scenarios             | lyapunov_anchor      |  0.9126 | %      | policy_summary.csv | descriptive evaluated scenarios |
| reassociated traffic share, extended outages         | lyapunov_anchor      |  2.6820 | %      | policy_summary.csv | descriptive evaluated scenarios |
| off-source recovered traffic share, extended outages | lyapunov_anchor      |  2.5754 | %      | policy_summary.csv | descriptive evaluated scenarios |
| V2G energy, extended outages                         | lyapunov_anchor      | 21.8666 | kWh    | policy_summary.csv | descriptive evaluated scenarios |
| radio-active designated anchors, extended outages    | lyapunov_anchor      |  2.8110 | count  | policy_summary.csv | descriptive evaluated scenarios |
| time above 80% cumulative MTR, extended outages      | lyapunov_anchor      |  2.7848 | h      | policy_summary.csv | descriptive evaluated scenarios |
| unavailable/off non-anchor BSs, extended outages     | lyapunov_anchor      |  3.3298 | count  | policy_summary.csv | descriptive evaluated scenarios |
| mean worst-BS MTR, extended outages                  | lyapunov_anchor      | 59.6691 | %      | policy_summary.csv | descriptive evaluated scenarios |
| mean Jain fairness of per-BS MTR, extended outages   | lyapunov_anchor      |  0.8865 | index  | policy_summary.csv | descriptive evaluated scenarios |
| 10th-percentile MTR, extended outages                | lyapunov_anchor      | 39.2903 | %      | policy_summary.csv | descriptive evaluated scenarios |

## Policy performance summary
| policy               |   mean_qos |   mean_qos_ci_lo |   mean_qos_ci_hi |   mean_qos_hilf |   cvar95_loss |   prob_below_critical |   mean_migration_share |   mean_migration_from_off_share |   mean_v2g_kwh_hilf |   mean_survival_crit_h |   mean_runtime_s |   median_runtime_s |   wilcoxon_pval |   wilcoxon_effective_n |   wilcoxon_hilf_pval |   wilcoxon_hilf_effective_n |
|:---------------------|-----------:|-----------------:|-----------------:|----------------:|--------------:|----------------------:|-----------------------:|--------------------------------:|--------------------:|-----------------------:|-----------------:|-------------------:|----------------:|-----------------------:|---------------------:|----------------------------:|
| independent          |     0.8588 |           0.8293 |           0.8829 |          0.5905 |        0.8539 |                0.2050 |                 0.0000 |                          0.0000 |              0.0000 |                 2.3686 |           0.3858 |             0.2530 |        nan      |               nan      |             nan      |                    nan      |
| local_v2g_only       |     0.8908 |           0.8699 |           0.9099 |          0.6830 |        0.6793 |                0.1775 |                 0.0000 |                          0.0000 |             20.3737 |                 2.5788 |           0.4735 |             0.2833 |          0.0000 |               172.0000 |               0.0000 |                    124.0000 |
| static_single_anchor |     0.8947 |           0.8748 |           0.9141 |          0.6936 |        0.6667 |                0.1750 |                 0.0040 |                          0.1432 |             20.7232 |                 2.6251 |           0.4383 |             0.2272 |          0.0000 |               172.0000 |               0.0000 |                    124.0000 |
| static_anchor        |     0.9019 |           0.8819 |           0.9194 |          0.7140 |        0.6430 |                0.1700 |                 0.0115 |                          0.1453 |             21.4840 |                 2.6889 |           0.1035 |             0.0228 |          0.0000 |               173.0000 |               0.0000 |                    124.0000 |
| myopic_anchor        |     0.9087 |           0.8877 |           0.9263 |          0.7314 |        0.6300 |                0.1675 |                 0.0063 |                          0.2622 |             19.5886 |                 2.7798 |           0.0532 |             0.0240 |          0.0000 |               173.0000 |               0.0000 |                    124.0000 |
| lyapunov_anchor      |     0.9105 |           0.8887 |           0.9283 |          0.7368 |        0.6221 |                0.1625 |                 0.0091 |                          0.2603 |             21.8666 |                 2.7848 |           0.0500 |             0.0241 |          0.0000 |               182.0000 |               0.0000 |                    124.0000 |

## Computational performance
| method   | role                     |   n_scenarios | runtime_basis               |   median_end_to_end_s |   p95_end_to_end_s |   median_solver_s |   p95_solver_s |   median_decision_ms_per_interval |   p95_decision_ms_per_interval |   control_interval_s |   p95_decision_fraction_of_interval |   certified_fraction |   time_limit_fraction |   nonoptimal_fraction |
|:---------|:-------------------------|--------------:|:----------------------------|----------------------:|-------------------:|------------------:|---------------:|----------------------------------:|-------------------------------:|---------------------:|------------------------------------:|---------------------:|----------------------:|----------------------:|
| Proposed | Causal online controller |           400 | End-to-end policy execution |              0.024086 |           0.206514 |               nan |            nan |                          5.750250 |                       8.685249 |           900.000000 |                            0.000010 |                  nan |                   nan |                   nan |

## Sanity checks
| check                            | passed   | value                       | expected   |
|:---------------------------------|:---------|:----------------------------|:-----------|
| lyapunov_ge_independent_hilf     | True     | 0.1464                      | >= 0       |
| independent_zero_migration       | True     | 0.0                         | 0          |
| local_v2g_only_zero_migration    | True     | 0.0                         | 0          |
| independent_zero_v2g             | True     | 0.0                         | 0          |
| qos_in_[0,1]                     | True     | [0.109,1.000]               | [0,1]      |
| lyapunov_vs_ind_hilf_significant | True     | p=4.33e-22, effective_n=124 | < 0.05     |
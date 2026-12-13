# Canonical paper numbers

Use this file, not old figure labels or manually copied values, when updating the manuscript.

## Main abstract/results candidates
- Battery-only mean MTR, all scenarios: 85.9%.
- Proposed mean MTR, all scenarios: 91.1%.
- Battery-only mean MTR, extended outages: 59.0%.
- Proposed mean MTR, extended outages: 73.7%.
- Battery-only gap to certified MILP optimum: 1.9pp.
- Proposed gap to certified MILP optimum: 0.4pp.
- Certified absolute-gap reduction: 77.8%.
- Proposed share within 5 pp of the certified MILP optimum: 96.6%.
- Proposed reassociated demand share, all scenarios: 0.9%.
- Proposed reassociated traffic share, extended outages: 2.7%.

## Full canonical table
| metric                                               | policy               |    value | unit   | source_table       | claim_scope                                                                        |
|:-----------------------------------------------------|:---------------------|---------:|:-------|:-------------------|:-----------------------------------------------------------------------------------|
| mean MTR, all scenarios                              | independent          |  85.8819 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean MTR, extended outages                           | independent          |  59.0491 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| empirical share MTR < 80%, all scenarios             | independent          |  20.5000 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| empirical share MTR < 80%, extended outages          | independent          |  60.2941 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| reassociated demand share, all scenarios             | independent          |   0.0000 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| reassociated traffic share, extended outages         | independent          |   0.0000 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| off-source recovered traffic share, extended outages | independent          |   0.0000 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| V2G energy, extended outages                         | independent          |   0.0000 | kWh    | policy_summary.csv | descriptive evaluated scenarios                                                    |
| radio-active designated anchors, extended outages    | independent          |   1.9967 | count  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| time above 80% cumulative MTR, extended outages      | independent          |   2.3686 | h      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| unavailable/off non-anchor BSs, extended outages     | independent          |   2.8669 | count  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean worst-BS MTR, extended outages                  | independent          |  52.0741 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean Jain fairness of per-BS MTR, extended outages   | independent          |   0.9900 | index  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| 10th-percentile MTR, extended outages                | independent          |  15.8277 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean MTR, all scenarios                              | local_v2g_only       |  89.0729 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean MTR, extended outages                           | local_v2g_only       |  68.2808 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| empirical share MTR < 80%, all scenarios             | local_v2g_only       |  17.7500 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| empirical share MTR < 80%, extended outages          | local_v2g_only       |  52.2059 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| reassociated demand share, all scenarios             | local_v2g_only       |   0.0000 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| reassociated traffic share, extended outages         | local_v2g_only       |   0.0000 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| off-source recovered traffic share, extended outages | local_v2g_only       |   0.0000 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| V2G energy, extended outages                         | local_v2g_only       |  20.2595 | kWh    | policy_summary.csv | descriptive evaluated scenarios                                                    |
| radio-active designated anchors, extended outages    | local_v2g_only       |   2.8605 | count  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| time above 80% cumulative MTR, extended outages      | local_v2g_only       |   2.5788 | h      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| unavailable/off non-anchor BSs, extended outages     | local_v2g_only       |   2.8669 | count  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean worst-BS MTR, extended outages                  | local_v2g_only       |  52.4647 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean Jain fairness of per-BS MTR, extended outages   | local_v2g_only       |   0.8474 | index  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| 10th-percentile MTR, extended outages                | local_v2g_only       |  33.2044 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean MTR, all scenarios                              | static_single_anchor |  89.4627 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean MTR, extended outages                           | static_single_anchor |  69.3249 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| empirical share MTR < 80%, all scenarios             | static_single_anchor |  17.5000 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| empirical share MTR < 80%, extended outages          | static_single_anchor |  51.4706 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| reassociated demand share, all scenarios             | static_single_anchor |   0.4013 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| reassociated traffic share, extended outages         | static_single_anchor |   1.0780 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| off-source recovered traffic share, extended outages | static_single_anchor |   0.6862 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| V2G energy, extended outages                         | static_single_anchor |  20.6009 | kWh    | policy_summary.csv | descriptive evaluated scenarios                                                    |
| radio-active designated anchors, extended outages    | static_single_anchor |   2.8598 | count  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| time above 80% cumulative MTR, extended outages      | static_single_anchor |   2.6251 | h      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| unavailable/off non-anchor BSs, extended outages     | static_single_anchor |   2.8669 | count  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean worst-BS MTR, extended outages                  | static_single_anchor |  55.6988 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean Jain fairness of per-BS MTR, extended outages   | static_single_anchor |   0.8600 | index  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| 10th-percentile MTR, extended outages                | static_single_anchor |  34.6850 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean MTR, all scenarios                              | static_anchor        |  90.1792 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean MTR, extended outages                           | static_anchor        |  71.3549 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| empirical share MTR < 80%, all scenarios             | static_anchor        |  17.0000 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| empirical share MTR < 80%, extended outages          | static_anchor        |  50.0000 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| reassociated demand share, all scenarios             | static_anchor        |   1.1382 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| reassociated traffic share, extended outages         | static_anchor        |   3.1677 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| off-source recovered traffic share, extended outages | static_anchor        |   2.0660 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| V2G energy, extended outages                         | static_anchor        |  21.3490 | kWh    | policy_summary.csv | descriptive evaluated scenarios                                                    |
| radio-active designated anchors, extended outages    | static_anchor        |   2.8568 | count  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| time above 80% cumulative MTR, extended outages      | static_anchor        |   2.6889 | h      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| unavailable/off non-anchor BSs, extended outages     | static_anchor        |   2.8669 | count  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean worst-BS MTR, extended outages                  | static_anchor        |  58.3826 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean Jain fairness of per-BS MTR, extended outages   | static_anchor        |   0.8825 | index  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| 10th-percentile MTR, extended outages                | static_anchor        |  36.5153 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean MTR, all scenarios                              | myopic_anchor        |  90.8671 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean MTR, extended outages                           | myopic_anchor        |  73.1385 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| empirical share MTR < 80%, all scenarios             | myopic_anchor        |  16.7500 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| empirical share MTR < 80%, extended outages          | myopic_anchor        |  49.2647 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| reassociated demand share, all scenarios             | myopic_anchor        |   0.6262 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| reassociated traffic share, extended outages         | myopic_anchor        |   1.8419 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| off-source recovered traffic share, extended outages | myopic_anchor        |   1.7737 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| V2G energy, extended outages                         | myopic_anchor        |  19.5438 | kWh    | policy_summary.csv | descriptive evaluated scenarios                                                    |
| radio-active designated anchors, extended outages    | myopic_anchor        |   2.8181 | count  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| time above 80% cumulative MTR, extended outages      | myopic_anchor        |   2.7798 | h      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| unavailable/off non-anchor BSs, extended outages     | myopic_anchor        |   3.3106 | count  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean worst-BS MTR, extended outages                  | myopic_anchor        |  59.0768 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean Jain fairness of per-BS MTR, extended outages   | myopic_anchor        |   0.8777 | index  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| 10th-percentile MTR, extended outages                | myopic_anchor        |  38.3889 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean MTR, all scenarios                              | lyapunov_anchor      |  91.0523 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean MTR, extended outages                           | lyapunov_anchor      |  73.6845 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| empirical share MTR < 80%, all scenarios             | lyapunov_anchor      |  16.2500 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| empirical share MTR < 80%, extended outages          | lyapunov_anchor      |  47.7941 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| reassociated demand share, all scenarios             | lyapunov_anchor      |   0.9126 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| reassociated traffic share, extended outages         | lyapunov_anchor      |   2.6820 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| off-source recovered traffic share, extended outages | lyapunov_anchor      |   2.5754 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| V2G energy, extended outages                         | lyapunov_anchor      |  21.8237 | kWh    | policy_summary.csv | descriptive evaluated scenarios                                                    |
| radio-active designated anchors, extended outages    | lyapunov_anchor      |   2.8110 | count  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| time above 80% cumulative MTR, extended outages      | lyapunov_anchor      |   2.7848 | h      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| unavailable/off non-anchor BSs, extended outages     | lyapunov_anchor      |   3.3298 | count  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean worst-BS MTR, extended outages                  | lyapunov_anchor      |  59.6691 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean Jain fairness of per-BS MTR, extended outages   | lyapunov_anchor      |   0.8865 | index  | policy_summary.csv | descriptive evaluated scenarios                                                    |
| 10th-percentile MTR, extended outages                | lyapunov_anchor      |  39.2903 | %      | policy_summary.csv | descriptive evaluated scenarios                                                    |
| mean MTR, all scenarios                              | milp_clairvoyant     |  92.6165 | %      | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| mean MTR, extended outages                           | milp_clairvoyant     |  78.2841 | %      | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| empirical share MTR < 80%, all scenarios             | milp_clairvoyant     |  15.0000 | %      | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| empirical share MTR < 80%, extended outages          | milp_clairvoyant     |  44.1176 | %      | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| reassociated demand share, all scenarios             | milp_clairvoyant     |   2.8145 | %      | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| reassociated traffic share, extended outages         | milp_clairvoyant     |   8.2780 | %      | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| off-source recovered traffic share, extended outages | milp_clairvoyant     | nan      | %      | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| V2G energy, extended outages                         | milp_clairvoyant     |  17.9775 | kWh    | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| radio-active designated anchors, extended outages    | milp_clairvoyant     |   2.8556 | count  | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| time above 80% cumulative MTR, extended outages      | milp_clairvoyant     |   1.3566 | h      | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| unavailable/off non-anchor BSs, extended outages     | milp_clairvoyant     | nan      | count  | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| mean worst-BS MTR, extended outages                  | milp_clairvoyant     |  69.4257 | %      | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| mean Jain fairness of per-BS MTR, extended outages   | milp_clairvoyant     |   0.9703 | index  | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| 10th-percentile MTR, extended outages                | milp_clairvoyant     |  43.9282 | %      | policy_summary.csv | feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim |
| mean gap to certified MILP optimum                   | independent          |   1.9221 | pp     | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| mean relative gap to certified MILP optimum          | independent          |   1.9327 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| share within 5 pp of certified MILP optimum          | independent          |  87.1166 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| share within 1 pp of certified MILP optimum          | independent          |  76.0736 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| certified MILP coverage                              | independent          |  81.5000 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| mean gap to certified MILP optimum                   | local_v2g_only       |   1.3950 | pp     | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| mean relative gap to certified MILP optimum          | local_v2g_only       |   1.4026 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| share within 5 pp of certified MILP optimum          | local_v2g_only       |  89.2638 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| share within 1 pp of certified MILP optimum          | local_v2g_only       |  80.6748 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| certified MILP coverage                              | local_v2g_only       |  81.5000 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| mean gap to certified MILP optimum                   | static_single_anchor |   1.2475 | pp     | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| mean relative gap to certified MILP optimum          | static_single_anchor |   1.2544 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| share within 5 pp of certified MILP optimum          | static_single_anchor |  90.1840 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| share within 1 pp of certified MILP optimum          | static_single_anchor |  81.5951 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| certified MILP coverage                              | static_single_anchor |  81.5000 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| mean gap to certified MILP optimum                   | static_anchor        |   1.0119 | pp     | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| mean relative gap to certified MILP optimum          | static_anchor        |   1.0178 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| share within 5 pp of certified MILP optimum          | static_anchor        |  91.7178 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| share within 1 pp of certified MILP optimum          | static_anchor        |  83.4356 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| certified MILP coverage                              | static_anchor        |  81.5000 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| mean gap to certified MILP optimum                   | myopic_anchor        |   0.4354 | pp     | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| mean relative gap to certified MILP optimum          | myopic_anchor        |   0.4397 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| share within 5 pp of certified MILP optimum          | myopic_anchor        |  96.9325 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| share within 1 pp of certified MILP optimum          | myopic_anchor        |  91.7178 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| certified MILP coverage                              | myopic_anchor        |  81.5000 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| mean gap to certified MILP optimum                   | lyapunov_anchor      |   0.4261 | pp     | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| mean relative gap to certified MILP optimum          | lyapunov_anchor      |   0.4303 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| share within 5 pp of certified MILP optimum          | lyapunov_anchor      |  96.6258 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| share within 1 pp of certified MILP optimum          | lyapunov_anchor      |  92.0245 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| certified MILP coverage                              | lyapunov_anchor      |  81.5000 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| certified MILP scenario count                        | milp_clairvoyant     | 326.0000 | count  | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
| total MILP scenario count                            | milp_clairvoyant     | 400.0000 | count  | optimality_gap.csv | all MILP attempts                                                                  |
| absolute-gap reduction vs battery-only               | lyapunov_anchor      |  77.8300 | %      | optimality_gap.csv | certified Optimal full-horizon scenarios only                                      |
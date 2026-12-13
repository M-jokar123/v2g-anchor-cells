# Input data

`python check_inputs.py` checks the files in this folder against `SHA256SUMS.txt`.

| File | Content |
|---|---|
| `01_bs_sites_1km_cluster.csv` | BS sites, anchor flags and battery capacities |
| `02_distance_matrix.csv` | Distances between sites |
| `03_transfer_feasibility_matrix.csv` | Reassociation limits between BS pairs |
| `04_bs_mode_parameters.csv` | Radio-mode capacity and power factors |
| `07_bs_hourly_traffic_profiles.csv` | Hourly traffic per BS (**not included**, see below) |
| `08_anchor_ev_availability_stochastic_scenarios.csv` | Stochastic EV availability at the anchors |
| `08b_anchor_ev_availability_stochastic_summary.csv` | Summary of the EV availability |

Site locations come from the LTE Italy map, cited in the paper.

## Traffic profiles

The hourly traffic profiles are derived from data that we are not allowed to redistribute, so `07_bs_hourly_traffic_profiles.csv` is not part of this repository. For the same reason, absolute traffic volumes were removed from the files in `results/`; all reported metrics are ratios (MTR, gaps, bounds) and are unaffected.

Users with their own traffic data can add the file in this format:

```
bs_id,hour,dl_volume,ul_volume,nominal_power_kw
BS01,0,...,...,...
```

one row per BS (`BS01`–`BS12`) and hour (`0`–`23`). `nominal_power_kw` is optional. Without the file, the pipeline can be run on the built-in synthetic dataset with `--synth`.

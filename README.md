# V2G Anchor Cells for RAN Survivability During Prolonged Power Outages

Code, input data and results for:

M. R. Jokar, G. Vallero, D. Renga, M. Meo, "Vehicle-to-Grid Anchor Cells for Radio Access Network Survivability During Prolonged Power Outages," *Computer Networks* (under review).

## Contents

| Path | Description |
|---|---|
| `v2g_ran_resilience.py` | Scenario generator, MILP benchmark, causal controller, baselines, analysis, tables and figures |
| `data/` | Input files of the Turin case study (traffic profiles not included, see `data/README.md`) |
| `check_inputs.py` | Checks the input files against `data/SHA256SUMS.txt` |
| `results/` | Outputs of the run reported in the paper |

## Requirements

Python 3.12, the packages in `requirements.txt`, and Gurobi 11 with a valid license for the MILP (free for academic use). Without Gurobi, use `--no-milp`.

```bash
pip install -r requirements.txt
```

## Reproducing the results

The traffic profiles of the case study cannot be redistributed (see `data/README.md`). With the traffic file in `data/`:

```bash
python check_inputs.py
python v2g_ran_resilience.py
```

The second command runs all policies, the MILP benchmark, the constraint check and the sensitivity analyses, and writes all outputs to `results_v2gran/`. It also runs a reference pass without battery power limits (`run_A_no_power_limits`). Workers are set from the available cores; the main pass took about 1.7 h on 12 cores / 16 threads.

Results should match `results/run_B_main`. MILP incumbents of time-limited scenarios can differ slightly on other hardware.

Without the traffic file, the full pipeline runs on a synthetic dataset with `--synth`.

Other options:

```bash
python v2g_ran_resilience.py --no-milp       # without Gurobi
python v2g_ran_resilience.py --quick         # 60 scenarios
python v2g_ran_resilience.py --single-run    # main pass only
python v2g_ran_resilience.py --synth --quick --no-milp --single-run   # quick test, synthetic data
```

## Main settings

400 outage scenarios (264 regular short, 96 regular extended, 40 injected stress), seed 42, 15-min intervals, 12 BSs with three V2G anchors, 30% V2G participation, 1 C battery limits, MILP time limit 300 s, MIP gap 1e-6. The full list is in `results/run_B_main/simulation_parameters.csv`.

## License

Code: MIT (see `LICENSE`). Input data: see `data/README.md`.

## Contact

Mohammad Reza Jokar, Politecnico di Torino, mohammadreza.jokar@polito.it

# V2G Anchor Cells for RAN Survivability During Prolonged Power Outages

M. R. Jokar, G. Vallero, D. Renga, and M. Meo. *Computer Networks* (manuscript under review).

## Reproducibility package (V4.6)

The single current reference run is `v2gran-4.6.0-full-from-scratch`, using seed 42, 400 scenarios, and the original Turin case-study inputs. The executed code is preserved byte for byte in `v2g_ran_resilience.py` (SHA-256 recorded in `results/run_signature.json`). The published evidence is a selected, normalized subset of the successful run, not another simulation. No previous results ZIP is required to run V4.6.

## 1. Set up (from the repository root)

Python 3.12.3 was used in the original run. Install dependencies into a virtual environment. For the full benchmark, Gurobi 11.0.2 and a valid license are required. The optional `psutil` package supports hardware detection; its original version was not recorded.

```powershell
python -m pip install -r requirements.txt
# For MILP as well:
python -m pip install -r requirements-milp.txt
```

## 2. Verify archived results without running a simulation

```powershell
python verify_results.py
```

This checks the archived file hashes, the exact source hash, scenario counts, main MTR means, matched-pacing gain, verified bounds and audit counts. It does not constitute independent physical or field validation or a new solver run.

## 3. Reproduce the original Turin evaluation (authorized inputs only)

The `data/` directory contains previously released case-study inputs, if retained from the existing repository. It does not include the restricted traffic file. Obtain authorized copies of the input files; **do not commit restricted inputs**. For a strict comparison, all seven fingerprints (including the optional EV scenario file present in the reference run) should match:

```powershell
python check_inputs.py --data-dir data
python v2g_ran_resilience.py --data-dir data --outdir reproduced_v46 --n-scenarios 400 --seed 42 --jobs 15 --milp-jobs 4 --gurobi-threads 3
```

Adjust the worker counts for your hardware; time-limited MILP incumbents and timing may vary. The default experiment settings are recorded in `results/run_signature.json` and `results/run_B_main/simulation_parameters.csv`. Use a fresh output directory for changed settings. Reusing the same directory and configuration supports the runner's checkpoint/resume mechanism. Do not overwrite `results/` with a fresh run.

## 4. Synthetic demonstration (without confidential traffic or Gurobi)

```powershell
python v2g_ran_resilience.py --synth --n-scenarios 20 --seed 42 --jobs 2 --no-milp --outdir smoke_v46
```

This exercises the synthetic pipeline with fewer scenarios and no MILP. It does not reproduce the Turin values, and is not the final manuscript experiment. Use `--help` to inspect additional options.

## 5. Find the evidence

The three run directories are experimental stages of the same V4.6 execution, not previous software releases.

| Stage | Use |
|---|---|
| `results/run_A_no_power_limits/` | Reference without stationary-battery C-rate limits |
| `results/run_B_main/` | Main results, solver status, sensitivity analyses, original plots |
| `results/run_C_final_validation/` | Full audit, matched no-pacing comparison, paired vehicle-level model, final verified bounds |
| `results/review_figures/` | Battery-rate and additional sensitivity visualizations |
| `results/CSV_MANIFEST.csv` | Released tables and intentionally omitted columns |
| `results/FINAL_REVIEW_STATUS.json` | Completed-run status |

For final upper-bound results use the validation stage `milp_bounds_verified.csv` and `milp_gap_summary_verified.csv`, not legacy bound columns. For the matched pacing experiment use the validation stage `paired_statistics.csv`, filtering to `original_aggregate` and `kind=pacing`; The main-stage `no_virtual_queue` diagnostic is not a matched ablation. The vehicle model is a controlled synthetic-fleet sensitivity, not measured EV behavior. The 36-class main audit checks modeled constraints within numerical tolerance; zero detected violations does not establish real-world electrical feasibility. For full context read [the evidence notes](results/README.md) and [the validation methodology](results/run_C_final_validation/METHOD_AND_INTERPRETATION.md).

## 6. Data access and scope

No original restricted traffic file, private logs, Gurobi license or manuscript/reviewer correspondence is included in this update. The archive is a subset of the final run and does not include every private intermediate. Scenario-level normalized metrics and energy outputs support verification of the reported statistical comparisons. Redistribution of derived results remains subject to the data owner's approval. See `data/README.md` in the repository root where available. Do not use the code license as a license to redistribute restricted input data.

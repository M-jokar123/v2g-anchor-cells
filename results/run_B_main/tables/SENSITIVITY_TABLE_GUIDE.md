# Sensitivity-table guide

Build: `v2gran-4.4.0-revision1`; main scenarios: 400; seed: 42.

- `sensitivity_results_master.csv` is the harmonized long-form table for writing the Results section.
- `sensitivity_<analysis>.csv` contains every column returned by that analysis.
- `sensitivity_<analysis>_paper.csv` contains the compact common metrics in paper units.
- Corresponding LaTeX tables are stored in `../latex/` when the result is compact enough to typeset.
- `sensitivity_table_manifest.csv` records exactly which analyses were executed; absent analyses were not silently treated as results.

MTR, confidence bounds, tail loss, and migration are expressed in percent in the paper/master tables. V2G energy is in kWh per evaluated scenario and survival is in hours.
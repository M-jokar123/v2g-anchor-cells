# Calibration report

The central result requires that **typical outages are survivable on
battery alone, but extended-outage events force radio degradation and make
cluster coordination valuable.** This report checks that on the data
actually loaded.

- Median outage duration: **0.88 h**  (p95: 11.92 h)
- Extended-outage fraction in evaluation set: **34.0%** (organic heavy-tail: 24.0%, injected stress stratum: 10.0%)
- Median per-BS battery autonomy at nominal power: **2.37 h**
  (range 1.89-2.95 h across BSs)
- Global battery capacity scale: **1.00**

## Verdict
- Median outage survivable on battery (autonomy >= median dur): **YES**
- extended-outage events overwhelm battery (autonomy < p95 dur): **YES**
- Extended-outage subset has at least 20 scenarios: **YES**

> Note: the evaluation intentionally enriches long events and injects
> a separate stress stratum to guarantee severe-outage coverage.
> Report the non-injected and injected-stress shares as evaluation-design
> quantities, not field-incidence estimates. Extended-outage results are
> computed over the full duration-based subset, including injected stress cases.

### CALIBRATION OK — the result rests on solid ground.
# Validation methodology and interpretation

The aggregate benchmark, all original sensitivities and the lexicographic MILP are generated afresh in run_B_main. The fresh lexicographic incumbent remains the comparator for secondary metrics. Additional primary-only solves are solely for verifying a service bound when a usable primary bound was not captured; never mix secondary metrics from these solves. The analytical MTR <= 1 bound is used for near-unity incumbents (within 0.001 pp) and as a conservative fallback. Vehicle-resolved sensitivity is a hypothetical fleet experiment, not measured validation.

Matched no-pacing keeps Proposed mode selection, degradation penalty, tie-breaking, receiver-ranking weights, and dispatch, but forces the queue to zero in both decision functions.

Vehicle experiments preserve the original hourly participant counts and generate a persistent synthetic fleet with independent entry surplus, retained identity, and hourly turnover fractions 0 and 0.5. Both paired models see the same exogenous no-dispatch envelope. The physical model retains actual surplus of continuing vehicles, removes departing vehicles, and constrains individual discharge by remaining energy and charger power. The equivalent cap is conservative for truncated final slots. The 0 and 0.5 turnover fractions are design sensitivities, not empirical dwell-time estimates. Paired fleet tests use new synthetic realizations; do not attribute differences from the original snapshots solely to the physical model. Only within-pair differences isolate the change in EV abstraction. No vehicle-resolved MILP bound is claimed.

For manuscript upper-bound results use run_C_final_validation/milp_gap_summary_verified.csv and milp_bounds_verified.csv (the final verification can improve bounds from run_B_main). Legacy exact_gap column names denote solver-certified incumbent comparisons, not mathematical exactness.

Bootstrap intervals quantify scenario sampling variation conditional on this scenario generation design, not uncertainty in real outage or parking populations. Stress-minus-regular contrast is descriptive; subsets differ in duration and sampling design.

Audit counts are counts of computational checks, not independent samples or proof of field feasibility. Constraint classes have different units. Zero violations is conditional on numerical tolerances.

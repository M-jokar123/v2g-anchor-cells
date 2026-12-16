#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v2g_ran_resilience_ONE_RUN_FINAL_V4_4.py — V2G-Enabled Anchor-Cell RAN Resilience
==============================================================================
FINAL REVIEW ONE-COMMAND RUNNER: run this file directly with Python.
See --help for the actual launcher options. Original input CSVs and the supplied
FOR_REVIEW ZIP are required. The former audit-only launcher and usage examples
below are retained for source history, but the entry point is fr_main().
Final output: FOR_REVIEWER_FINAL_AUDIT.zip. Checkpoints allow resuming.

Cluster-level blackout-resilience simulation for local 5G RANs.

This single-file build contains the full advanced pipeline:

  * WHOLE-CLUSTER outage consistent with the paper (I_out = I, Eq. 25):
    every BS loses grid power; anchors survive longer ONLY because V2G
    energy recharges their batteries (Eq. 6).  Single primary metric:
    Managed Traffic Ratio (MTR), i.e., served traffic divided by requested traffic.

  * Per-scenario clairvoyant MILP benchmark solved with Gurobi.  The MILP
    contains mode-specific served-load variables, so both dynamic BS energy and
    interference-limited capacity depend on the actual local plus reassociated
    traffic.  Only proven-optimal, full-horizon solves are certified.

  * Proposed online controller: drift-plus-penalty energy control with a per-BS
    virtual battery-deficit queue.  The default budget is distribution-free
    (fixed backup-autonomy target); prior-based residual-duration budgets are
    available only as sensitivity variants, not as the headline controller.

It reads the SAME CSV files as the original pipeline (see REQUIRED_FILES).
If no dataset is found it can synthesise a Turin-like 12-BS cluster
(--synth), but by default it uses your data.

USAGE
-----
    python v2g_ran_resilience_ONE_RUN_FINAL_V4_4.py --data-dir ./data --outdir results --jobs 8
        # FINAL PAPER RUN: all main policies, MILP audit, 14 sensitivities,
        # paper tables/figures, completion checklist, and one upload ZIP.
    python v2g_ran_resilience_ONE_RUN_FINAL_V4_4.py --figures-only --outdir results
        # Regenerate figures from an existing completed run without rerunning
        # scenarios, sensitivities, or the MILP.
    python v2g_ran_resilience_ONE_RUN_FINAL_V4_4.py --quick
    python v2g_ran_resilience_ONE_RUN_FINAL_V4_4.py --no-milp
    python v2g_ran_resilience_ONE_RUN_FINAL_V4_4.py --synth
    python v2g_ran_resilience_ONE_RUN_FINAL_V4_4.py --no-paper-sensitivity

REVISION UPDATE IN v4.4.0 (COMNET-D-26-07429, first revision)
--------------------------------------------------------------
    * Stationary-battery power limits.  Charge (V2G recharge) and discharge
      power of every BS battery are bounded by C-rate limits
      (``--batt-charge-c-rate``, ``--batt-discharge-c-rate``; 0 = unlimited,
      which reproduces v4.3).  The same limits are imposed in the online
      controllers (mode feasibility, dispatch) and in the MILP.
    * Constraint-by-constraint audit of every online policy in every scenario
      (Reviewer 1, comment 2.3).  Each interval is checked against the same
      constraint classes as the MILP; counts and maximum violation magnitudes
      are exported to ``constraint_audit_summary.csv``.
    * Observed battery C-rates, EV-state transitions and a two-period worked
      EV-energy example are exported (comments 2.3 and 2.4).
    * MILP primary-objective bound.  A callback records the incumbent and best
      bound of the served-traffic objective during the first lexicographic
      pass, so every time-limited scenario reports status, incumbent, best
      bound, relative gap and termination reason, and a valid MTR upper bound
      (comment 2.6).  Gaps are reported per certification subset.
    * Wilcoxon outputs report the number of pairs and of zero differences
      removed before ranking (comment N4).
    * New sensitivity analyses: receiver-score weights and lambda_delta
      (comment 4.3), source processing order of the greedy reassociation
      (comment 4.4), battery charge C-rate, and alternative anchor placements
      (comment 2.5).
    * lambda_delta is an explicit configuration parameter (was hard-coded).

PAPER-LABEL UPDATE IN v4.3.0
----------------------------
    * The paper-facing baseline label is ``Battery-only`` in every plot,
      legend, generated table, and narrative summary.  The internal policy key
      remains ``independent`` so saved data schemas and computational results
      remain fully compatible with v4.2.0.

LOGIC FIXES IN v4.2.0
---------------------
    * Energy-limited partial traffic remains serviceable in all online modes.
    * Aggregate EV energy is carried across hourly availability envelopes.
    * The MILP uses the same EV-continuity rule and a tight recharge big-M.
    * Online actions are chosen for the full control interval and never use the
      realised outage endpoint; only KPI/energy integration is truncated when
      grid power returns inside the final interval.
    * Parked-EV counts use an explicit demand-conditioned Negative-Binomial
      mean with preserved daily expected occupancy, replacing the former
      non-marginal latent-quantile construction.
    * Organic extended outages and injected stress are reported as disjoint
      subsets, and the temporal example is selected by median proposed MTR.
    * Regression tests cover partial service, EV-energy continuity,
      demand-conditioned occupancy, and causal endpoint invariance.
    * Publication outputs distinguish time-limited MILP incumbents from
      certified full-horizon MILP optima.  Exact gaps are reported only on
      the certified set, whose coverage is printed on the gap figure.
    * Receiver ranking uses the fraction of usable stationary-battery energy
      above the protected reserve, rather than raw SoC.
    * The former copula_rho label is replaced by the accurate
      ev_demand_conditioning name; the implemented process is a
      mean-preserving demand-conditioned Negative-Binomial model, not a
      Gaussian copula.
    * Receiver-score normalisation constants and static-ranking weights are
      explicit configuration parameters and are exported with the run.

DEPENDENCIES
------------
    pip install numpy pandas scipy matplotlib gurobipy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
import warnings
import zipfile
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from statistics import NormalDist
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple

for _thread_var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import numpy as np
import pandas as pd

try:
    from scipy import stats as sp_stats
    _HAVE_SCIPY = True
except Exception:
    sp_stats = None
    _HAVE_SCIPY = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    _HAVE_MPL = True
except Exception:
    matplotlib = None
    plt = None
    Circle = None
    ScalarMappable = None
    Normalize = None
    _HAVE_MPL = False

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import gurobipy as gp
    from gurobipy import GRB
    _HAVE_GUROBI = True
    _GUROBI_IMPORT_ERROR = ""
except Exception as exc:
    gp = None
    GRB = None
    _HAVE_GUROBI = False
    _GUROBI_IMPORT_ERROR = repr(exc)


# ======================================================================
# ===  MODULE: config.py
# ======================================================================

# ----------------------------------------------------------------------
# VERSION
# ----------------------------------------------------------------------
VERSION = "v2gran-4.6.0-full-from-scratch"

EPS = 1e-12
_STD_NORMAL = NormalDist()


def normal_cdf(x):
    return _STD_NORMAL.cdf(float(x))


def normal_ppf(p):
    return _STD_NORMAL.inv_cdf(float(np.clip(p, 1e-12, 1 - 1e-12)))

# ----------------------------------------------------------------------
# RADIO MODES  (paper Table 2)
# Power factor alpha_m and capacity factor beta_m relative to nominal.
# These are *defaults*; if the modes CSV supplies values they win.
# ----------------------------------------------------------------------
MODE_ORDER: List[str] = ["N", "C1", "C2", "S", "O"]
# Per-mode static and dynamic power factors are controlled study settings
# informed by the affine EARTH power-model structure.  They are not copied
# hardware parameters for named 3GPP or vendor-specific sleep states.
#
# static_factor  : fraction of the BS static power REMAINING in this mode.
#   N=1.00 (all hardware on), C1=0.90 (one carrier sleeps, some baseband
#   off), C2=0.75 (two carriers off, deeper sleep), S=0.50 (survival:
#   single-carrier minimum config), O=0.00 (full shutdown).
# dynamic_factor : fraction of the dynamic (load-dependent) power slope
#   REMAINING.  Reflects active antenna/transceiver chains still on:
#   N=1.00 (all chains), C1=0.60, C2=0.30, S=0.10, O=0.00.
# capacity_factor: fraction of nominal serving capacity (unchanged from
#   paper Table 2).
# degradation    : Lyapunov/MILP penalty term (1 - capacity_factor).
DEFAULT_MODE_PARAMS: Dict[str, Dict[str, float]] = {
    "N":  {"static_factor": 1.00, "dynamic_factor": 1.00,
           "capacity_factor": 1.00, "degradation": 0.00},
    "C1": {"static_factor": 0.90, "dynamic_factor": 0.60,
           "capacity_factor": 0.75, "degradation": 0.25},
    "C2": {"static_factor": 0.75, "dynamic_factor": 0.30,
           "capacity_factor": 0.50, "degradation": 0.50},
    "S":  {"static_factor": 0.50, "dynamic_factor": 0.10,
           "capacity_factor": 0.25, "degradation": 0.75},
    "O":  {"static_factor": 0.00, "dynamic_factor": 0.00,
           "capacity_factor": 0.00, "degradation": 1.00},
}


@dataclass
class SimConfig:
    # ---- Monte Carlo ------------------------------------------------
    n_scenarios: int = 400
    seed: int = 42
    dt_h: float = 0.25                       # time-step Delta t (hours)

    # ---- Outage duration model -------------------------------------
    # Lognormal body + Generalised-Pareto tail.  The MEDIAN (~0.75 h /
    # ~45 min) is empirically grounded in reported restoration times,
    # but the spread is INTENTIONALLY heavy: combined with the stress
    # stratum below, ~30-35% of scenarios are HILF (> 1.5 h).  This is a
    # DELIBERATE stress-test of cluster resilience under a high incidence
    # of long outages, NOT a claim that long outages occur this often in
    # the field.  Average-case (full-set) results are reported separately
    # from HILF-conditional results so both views are visible.
    #   * hilf_probability: per-draw chance of sampling from the GPD tail
    #     instead of the lognormal body (a mixture weight, not the
    #     realised HILF fraction, which is dominated by the lognormal
    #     spread and the stress stratum).
    hilf_threshold_h: float = 1.50
    hilf_probability: float = 0.03
    lognormal_mu: float = -0.29              # exp(-0.29) ~= 0.75 h median
    lognormal_sigma: float = 1.10            # wide spread -> HILF-heavy by design
    gpd_kappa: float = 0.18                  # GPD shape (xi)
    gpd_sigma: float = 0.52                  # GPD scale
    min_duration_h: float = 0.50
    max_duration_h: float = 24.0

    # Stress stratum: guarantees coverage of long, daytime extended-outage events
    stress_fraction: float = 0.10
    stress_dur_min_h: float = 8.0
    stress_start_hours: Tuple[int, ...] = (7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18)

    # ---- Battery (paper Eqs. 6-8) ----------------------------------
    initial_soc: float = 0.95                # E_i(0)/E_i^max
    soc_min: float = 0.05                    # E_i^min / E_i^max
    battery_scale: float = 1.00              # global sensitivity multiplier on BS backup batteries
    eta_dis: float = 0.95                    # discharge efficiency eta^dis
    eta_v2g: float = 0.92                    # V2G conversion efficiency eta^V2G

    # V2G recharge policy for anchor BS backup batteries.  When enabled,
    # unused V2G power/energy after serving the instantaneous BS load may
    # recharge the local backup battery up to a conservative target SoC.
    # This lets an anchor that has been depleted become usable again when
    # EVs arrive, without assuming unlimited charging or overfilling.
    v2g_recharge_enabled: bool = True
    v2g_recharge_target_soc: float = 0.80

    # Stationary-battery power limits expressed as C-rates (kW per kWh of
    # nominal capacity).  The charge limit applies to the battery-side energy
    # added by V2G recharge; the discharge limit applies to the energy
    # withdrawn from the battery.  A value <= 0 disables the limit and
    # reproduces the v4.3 behaviour.
    batt_charge_c_rate: float = 1.0
    batt_discharge_c_rate: float = 1.0

    # ---- Radio-mode SoC thresholds (heuristic baselines only) ------
    # The MILP and Lyapunov controllers do NOT use these; they are the
    # decision rule for the simple `independent` / `static` baselines.
    theta_N: float = 0.55
    theta_C1: float = 0.35
    theta_C2: float = 0.20
    theta_S: float = 0.08
    anchor_relax: float = 1.00               # baseline default: no hidden anchor radio advantage

    # ---- Capacity / interference -----------------------------------
    capacity_margin: float = 1.25            # C_nominal = margin * peak demand
    # Controlled capacity-derating abstraction; not a fitted propagation or
    # interference model and not a parameter copied from a 3GPP specification.
    interference_alpha: float = 0.18
    interference_gamma: float = 1.85
    max_load_ratio: float = 2.50

    # ---- BS power model: P = P_static + eta * rho * P_dynamic_max  ----
    # Standard two-component model from Auer et al. (EURASIP JWCN 2011)
    # and the EARTH / 3GPP TR 36.814 framework.  ALL quantities here are
    # FRACTIONS of the BS's nominal full-load power P_nom (from the CSV).
    #
    # P_static_frac  : fraction of P_nom consumed at ZERO load (static
    #                  hardware: cooling, baseband idle, DC-DC losses).
    #                  Literature: ~0.50-0.65 for urban small cells.
    # eta_dynamic    : slope of the load-dependent part.  At full load
    #                  (rho=1) the dynamic part adds
    #                  (1 - P_static_frac) * P_nom, so total = P_nom.
    #                  eta_dynamic = (1 - P_static_frac).
    # Together: P(rho) = [P_static_frac + eta_dynamic * rho] * P_nom
    #        => P(0)  = P_static_frac * P_nom   (never zero unless mode O)
    #        => P(1)  = P_nom                   (full-load = as measured)
    #
    # Calibrated to the EARTH small-cell reference point:
    #   micro BS: P_static ≈ 56 W, eta ≈ 2.6, max_dynamic ≈ 6.8 W
    #   => static fraction of total ≈ 56/(56+6.8*2.6) ≈ 0.76  (macro-heavy)
    # For urban 5G small cells in the 20-80 W range:
    #   P_static_frac = 0.55 is a representative literature-informed setting,
    #   not a calibration to the Turin sites or a universal equipment value.
    P_static_frac: float = 0.55             # fraction of P_nom always on
    # eta_dynamic = 1 - P_static_frac is computed in ClusterModel.__init__
    # so it does not need to be stored here separately.

    # ---- Resilience-critical traffic slice --------------------------
    # Primary paper results use full aggregate traffic (1.00) to preserve
    # reproducibility of the main tables. Network slicing is an optional
    # sensitivity experiment: values below 1.00 mean that only that share of
    # each BS demand is treated as outage-critical traffic; the remainder is
    # best-effort.
    critical_slice_fraction: float = 1.00

    # ---- Traffic reconstruction -------------------------------------
    # If measured traffic is available for only one/few BSs, missing BS
    # profiles are reconstructed from the measured reference temporal shape.
    # This keeps the simulation time-varying without pretending that all BSs
    # were directly measured.
    traffic_fill_missing_from_reference: bool = True
    traffic_reference_bs: str = "BS01"       # measured BS used as reconstruction reference
    traffic_measured_bs: str = "BS01"        # true measured BS ids; others are reconstructed
    traffic_site_scale_min: float = 0.70
    traffic_site_scale_max: float = 1.35
    traffic_context_variation: float = 0.12
    traffic_context_shape_strength: float = 0.55

    # ---- Handover (migration) success ------------------------------
    ho_base: float = 0.97
    ho_dist_decay: float = 0.001             # per metre
    ho_load_penalty: float = 0.04            # per unit receiver load ratio
    emergency_reassoc_min_success: float = 0.25
    emergency_reassoc_max_distance_m: float = 750.0

    # ---- EV occupancy process --------------------------------------
    # Hourly overdispersed aggregate-availability snapshots per anchor.
    # The CSV supplies a baseline hourly intensity.  A deterministic,
    # mean-preserving demand-conditioning factor converts it to an effective
    # hourly Negative-Binomial mean: high-demand hours receive less expected
    # parked-EV availability when the coefficient below is negative.  The
    # 24-hour expected total remains unchanged for each anchor.
    ev_overdispersion: float = 0.35          # negative-binomial dispersion
    ev_penetration: float = 1.00             # global multiplier on parked-EV values

    # Aggregate EV-flexibility model used by the V2G anchor interface.
    # The controller never optimises individual vehicles.  It only sees the
    # resulting aggregate energy and power boundaries at each anchor.
    v2g_participation: float = 0.30          # share of parked EVs that are V2G-capable/enrolled
    ev_battery_capacity_kwh: float = 40.0    # representative EV battery capacity
    ev_arrival_soc_mean: float = 0.60        # arrival/current SoC mean while parked
    ev_arrival_soc_std: float = 0.10         # heterogeneity in arrival/current SoC
    ev_required_soc: float = 0.40            # driver-reserved minimum SoC at departure
    ev_soc_floor: float = 0.05               # physical lower clipping bound for sampled SoC
    ev_soc_ceiling: float = 0.95             # physical upper clipping bound for sampled SoC
    ev_energy_per_vehicle_kwh: float = 8.0   # legacy fallback; baseline equals 40*(0.60-0.40)
    ev_power_per_vehicle_kw: float = 3.3     # charger discharge power per V2G participant
    ev_demand_conditioning: float = -0.45
    # Negative values shift the expected parked-EV count toward lower-demand
    # hours. The transformation is normalised per anchor to preserve its
    # expected 24-hour total. This is a study-design coefficient, not a
    # Pearson correlation and not a Gaussian-copula parameter.

    # ---- MILP (paper Eq. 19 objective weights) ---------------------
    # C_u >> C_d >= C_x >= C_v  (paper Eq. 20).
    milp_Cu: float = 100.0                   # unserved-traffic penalty
    milp_Cx: float = 1.0                     # migration penalty
    milp_Cd: float = 2.0                     # radio-degradation penalty
    milp_Cv: float = 0.5                     # raw EV-side V2G-energy penalty
    milp_time_limit_s: float = 300.0         # per-scenario Gurobi time budget (15x former 20 s limit)
    milp_mip_gap: float = 1.0e-6             # near-exact relative MIP gap
    milp_threads: int = 0                    # 0 lets Gurobi choose
    milp_output_flag: int = 0                # 1 prints Gurobi progress
    milp_numeric_focus: int = 1              # modest numerical robustness
    milp_seed: int = 42
    milp_lexicographic: bool = True           # service first; penalties are strictly secondary
    milp_horizon_cap_steps: int = 96         # 24 h at dt=0.25; covers configured Dmax
    # Post-solve audit tolerances used only to decide whether an Optimal,
    # full-horizon solution is admitted to the certified comparison set.
    # These are intentionally reported with every scenario.  A tolerance of
    # 1e-5 is tight relative to the traffic/energy scales in this model while
    # avoiding rejection solely because Gurobi reports residuals of a few
    # micro-units after a hierarchical multi-objective solve.
    milp_cert_feas_tol: float = 1.0e-5
    milp_cert_int_tol: float = 1.0e-5

    # If true, an online slot that violates the pre-dispatch energy-feasibility
    # calculation raises immediately instead of silently scaling served traffic.
    strict_energy_feasibility: bool = True
    energy_feasibility_tol_kwh: float = 1.0e-8
    gap_numerical_tol: float = 1.0e-5       # clip solver-scale MTR-gap noise before certification statistics

    # Physical autonomy used only when generating the optional synthetic input
    # dataset.  This is intentionally separate from lyap_budget_horizon_h,
    # which is a controller pacing target rather than a battery-sizing fact.
    synthetic_battery_autonomy_h: float = 1.6

    # ---- Online drift-plus-penalty controller -----------------------
    # With normalised drift and penalty terms, V is O(1).  Larger V serves
    # more aggressively now; smaller V conserves energy.  The controller is
    # Lyapunov/DPP-inspired, but only the fixed-autonomy budget is used as the
    # headline distribution-free online policy.  Prior-based budgets remain
    # sensitivity variants because they assume a correctly estimated outage law.
    # Express traffic in units of the scenario peak demand inside the MILP
    # (exact change of units for numerical conditioning).
    milp_scale_traffic: bool = True

    lyap_V: float = 0.5
    lyap_V_sweep: tuple = (0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0)
    # Small mode-degradation weight lambda_delta in the mode score (Eq. 31).
    lyap_lambda_delta: float = 1.0e-3
    lyap_horizon: int = 4
    lyap_budget_rule: str = "fixed_autonomy"  # fixed_autonomy|conditional_quantile|conditional_mean|fixed
    lyap_residual_quantile: float = 0.80
    lyap_budget_horizon_h: float = 6.0
    lyap_prior_sample_size: int = 20000
    lyap_prior_duration_scale: float = 1.00

    # Receiver-score weights used only by the safeguarded migration ranking
    # inside the Lyapunov policy. They are exposed here so sensitivity checks
    # can report and vary them instead of hiding them in controller code.
    rx_w_aji: float = 0.35       # transfer / topology feasibility
    rx_w_cap: float = 0.25       # residual capacity at candidate receiver
    rx_w_ev: float = 0.20        # remaining local EV support
    rx_w_soc: float = 0.10       # usable battery fraction above protected reserve
    rx_w_queue: float = 0.10     # receiver Lyapunov energy-headroom term
    rx_ev_reference_kwh: float = 50.0
    static_rx_w_aji: float = 0.70
    static_rx_w_centrality: float = 0.30

    # Greedy reassociation: order in which source cells are processed.
    # largest_residual (paper default) | smallest_residual | index | random.
    # "random" draws an independent permutation in every interval from a
    # stream seeded by (reassoc_order_seed, scenario, interval).
    reassoc_source_order: str = "largest_residual"
    reassoc_order_seed: int = 0

    # Absolute tolerance of the online constraint audit (traffic units or kWh).
    audit_tol: float = 1.0e-7

    # ---- Battery degradation (rainflow + power-law, Xu et al. 2018) -
    deg_alpha: float = 2.03e-4
    deg_beta: float = 0.717
    batt_replace_eur_kwh: float = 180.0

    # ---- Economics -------------------------------------------------
    voll_eur_per_unit: float = 1.00          # value of lost (traffic) load
    v2g_cost_eur_kwh: float = 0.30
    mig_cost_eur_unit: float = 0.02

    # ---- MTR reporting thresholds and statistics --------------------
    target_qos: float = 0.95
    qos_critical: float = 0.80
    qos_severe: float = 0.60
    cvar_alpha: float = 0.95
    n_bootstrap: int = 1000
    ci_level: float = 0.95

    # ---- Output ----------------------------------------------------
    export_pdf: bool = True
    export_png: bool = True
    # Default to an unclipped sensitivity heatmap.  Clipping low QoS values
    # at 50% hides severe collapses and can make the result look overstated.
    heatmap_vmin: float = 0.0
    heatmap_vmax: float = 100.0
    # Legacy fallback used only when policy results are unavailable.  The
    # paper run selects the injected-stress realization whose proposed MTR is
    # closest to the stress-subset median; this duration quantile merely gives
    # a deterministic fallback for diagnostic runs without that policy.
    representative_hilf_quantile: float = 0.75


def validate_config(cfg: SimConfig) -> None:
    """Fail fast on parameter values that make the stochastic model invalid
    or physically implausible. These checks are intentionally conservative:
    they catch accidental typos without preventing deliberate stress tests.
    """
    if cfg.dt_h <= 0:
        raise ValueError("dt_h must be positive")
    if cfg.n_scenarios <= 0:
        raise ValueError("n_scenarios must be positive")
    if not (0.0 <= cfg.ev_penetration <= 2.0):
        raise ValueError("ev_penetration must be in [0, 2]. Values >1 are super-penetration stress tests.")
    if cfg.ev_penetration > 1.0:
        warnings.warn(
            "ev_penetration > 1.0 can exceed physical parking capacity; interpret as a stress test.",
            RuntimeWarning,
        )
    if not (0.0 <= cfg.v2g_participation <= 1.0):
        raise ValueError("v2g_participation must be in [0, 1]")
    if not (0.0 < cfg.critical_slice_fraction <= 1.0):
        raise ValueError("critical_slice_fraction must be in (0, 1]")
    if not (0.1 <= cfg.traffic_site_scale_min <= cfg.traffic_site_scale_max <= 5.0):
        raise ValueError("traffic site scales must satisfy 0.1 <= min <= max <= 5")
    if not (0.0 <= cfg.traffic_context_variation <= 1.0):
        raise ValueError("traffic_context_variation must be in [0, 1]")
    if not (0.0 <= cfg.traffic_context_shape_strength <= 1.0):
        raise ValueError("traffic_context_shape_strength must be in [0, 1]")
    if not (cfg.soc_min <= cfg.v2g_recharge_target_soc <= 1.0):
        raise ValueError("v2g_recharge_target_soc must be in [soc_min, 1.0]")
    if cfg.ev_battery_capacity_kwh <= 0:
        raise ValueError("ev_battery_capacity_kwh must be positive")
    if not (0.0 <= cfg.ev_soc_floor < cfg.ev_required_soc < cfg.ev_soc_ceiling <= 1.0):
        raise ValueError("EV SoC bounds must satisfy 0 <= floor < required < ceiling <= 1")
    if not (cfg.ev_soc_floor <= cfg.ev_arrival_soc_mean <= cfg.ev_soc_ceiling):
        raise ValueError("ev_arrival_soc_mean must lie within EV SoC clipping bounds")
    if cfg.ev_arrival_soc_std < 0:
        raise ValueError("ev_arrival_soc_std must be non-negative")
    if not (-0.95 <= cfg.ev_demand_conditioning <= 0.95):
        raise ValueError("ev_demand_conditioning must be in [-0.95, 0.95]")
    if not (0.05 <= cfg.P_static_frac <= 0.95):
        raise ValueError("P_static_frac must be in [0.05, 0.95]")
    if not (0.0 <= cfg.emergency_reassoc_min_success <= 1.0):
        raise ValueError("emergency_reassoc_min_success must be in [0, 1]")
    if cfg.emergency_reassoc_max_distance_m <= 0:
        raise ValueError("emergency_reassoc_max_distance_m must be positive")
    if not (0.0 <= cfg.initial_soc <= 1.0):
        raise ValueError("initial_soc must be in [0, 1]")
    if not (0.0 <= cfg.soc_min < cfg.initial_soc):
        raise ValueError("soc_min must satisfy 0 <= soc_min < initial_soc")
    if cfg.battery_scale <= 0:
        raise ValueError("battery_scale must be positive")
    if cfg.lyap_budget_rule not in {"fixed_autonomy", "conditional_quantile", "conditional_mean", "fixed"}:
        raise ValueError("lyap_budget_rule must be fixed_autonomy, conditional_quantile, conditional_mean, or fixed")
    if cfg.lyap_budget_horizon_h <= 0:
        raise ValueError("lyap_budget_horizon_h must be positive")
    if not (0.0 < cfg.lyap_residual_quantile < 1.0):
        raise ValueError("lyap_residual_quantile must be in (0, 1)")
    if cfg.lyap_prior_sample_size < 1000:
        raise ValueError("lyap_prior_sample_size must be at least 1000")
    if cfg.lyap_prior_duration_scale <= 0:
        raise ValueError("lyap_prior_duration_scale must be positive")
    if not (0.0 < cfg.representative_hilf_quantile < 1.0):
        raise ValueError("representative_hilf_quantile must be in (0, 1)")
    if cfg.lognormal_sigma <= 0 or cfg.lognormal_sigma > 2.5:
        raise ValueError("lognormal_sigma must be in (0, 2.5]; large values make unrealistically heavy outage bodies")
    if cfg.gpd_sigma <= 0:
        raise ValueError("gpd_sigma must be positive")
    if not (-0.5 < cfg.gpd_kappa < 1.0):
        raise ValueError("gpd_kappa must be in (-0.5, 1.0) for a finite, numerically stable tail")
    if not (0.0 <= cfg.stress_fraction <= 0.5):
        raise ValueError("stress_fraction must be in [0, 0.5]")
    if cfg.max_duration_h < cfg.min_duration_h:
        raise ValueError("max_duration_h must be >= min_duration_h")
    if cfg.milp_time_limit_s <= 0:
        raise ValueError("milp_time_limit_s must be positive")
    if not (0.0 <= cfg.milp_mip_gap < 1.0):
        raise ValueError("milp_mip_gap must be in [0,1)")
    if cfg.milp_threads < 0:
        raise ValueError("milp_threads must be non-negative")
    if cfg.milp_cert_feas_tol <= 0 or cfg.milp_cert_int_tol <= 0:
        raise ValueError("MILP certification tolerances must be positive")
    if cfg.energy_feasibility_tol_kwh < 0:
        raise ValueError("energy_feasibility_tol_kwh must be non-negative")
    if cfg.gap_numerical_tol < 0:
        raise ValueError("gap_numerical_tol must be non-negative")
    if cfg.synthetic_battery_autonomy_h <= 0:
        raise ValueError("synthetic_battery_autonomy_h must be positive")
    if cfg.batt_charge_c_rate < 0 or cfg.batt_discharge_c_rate < 0:
        raise ValueError("battery C-rates must be non-negative (0 = unlimited)")
    if cfg.lyap_lambda_delta < 0:
        raise ValueError("lyap_lambda_delta must be non-negative")
    if cfg.reassoc_source_order not in {
            "largest_residual", "smallest_residual", "index", "random"}:
        raise ValueError("reassoc_source_order must be largest_residual, "
                         "smallest_residual, index, or random")
    if cfg.audit_tol < 0:
        raise ValueError("audit_tol must be non-negative")
    wsum = cfg.rx_w_aji + cfg.rx_w_cap + cfg.rx_w_ev + cfg.rx_w_soc + cfg.rx_w_queue
    if any(w < 0 for w in [cfg.rx_w_aji, cfg.rx_w_cap, cfg.rx_w_ev, cfg.rx_w_soc, cfg.rx_w_queue]):
        raise ValueError("receiver-score weights must be non-negative")
    if not (0.95 <= wsum <= 1.05):
        raise ValueError(f"receiver-score weights sum to {wsum:.3f}, expected 1.0 ± 0.05")
    if cfg.rx_ev_reference_kwh <= 0:
        raise ValueError("rx_ev_reference_kwh must be positive")
    static_wsum = cfg.static_rx_w_aji + cfg.static_rx_w_centrality
    if cfg.static_rx_w_aji < 0 or cfg.static_rx_w_centrality < 0:
        raise ValueError("static receiver-score weights must be non-negative")
    if abs(static_wsum - 1.0) > 1.0e-9:
        raise ValueError("static receiver-score weights must sum to one")


# ----------------------------------------------------------------------
# POLICIES
# ----------------------------------------------------------------------
@dataclass
class Policy:
    name: str
    use_v2g: bool
    allow_migration: bool
    kind: str                 # 'independent'|'local_v2g'|'static_single'|
                              # 'static'|'lyapunov'|'milp'
    description: str = ""


ALL_POLICIES: List[Policy] = [
    Policy("independent", False, False, "independent",
           "Battery only. No V2G, no migration (paper baseline)."),
    Policy("local_v2g_only", True, False, "local_v2g",
           "Anchors use V2G for own demand only; no migration."),
    Policy("static_single_anchor", True, True, "static_single",
           "Migration to one fixed topologically-central anchor."),
    Policy("static_anchor", True, True, "static",
           "Migration to all anchors, fixed topology ranking."),
    Policy("myopic_anchor", True, True, "myopic",
           "Same V2G and safeguarded reassociation as the proposal, but selects the best immediately feasible mode without inter-temporal energy pacing."),
    Policy("lyapunov_anchor", True, True, "lyapunov",
           "Lyapunov drift-plus-penalty online controller (proposed)."),
    Policy("milp_clairvoyant", True, True, "milp",
           "Per-scenario clairvoyant MILP benchmark; a result is a certified optimum only when status is Optimal and the full outage horizon is solved, otherwise it is a feasible incumbent."),
]
POLICY_MAP: Dict[str, Policy] = {p.name: p for p in ALL_POLICIES}

DEFAULT_POLICY_SET = [
    "independent", "local_v2g_only", "static_single_anchor",
    "static_anchor", "myopic_anchor", "lyapunov_anchor", "milp_clairvoyant",
]

# ----------------------------------------------------------------------
# PLOTTING / LABELS
# ----------------------------------------------------------------------
POLICY_ORDER = [
    "independent", "local_v2g_only", "static_single_anchor",
    "static_anchor", "myopic_anchor", "lyapunov_anchor", "milp_clairvoyant",
]
POLICY_LABELS = {
    "independent": "Battery-only",
    "local_v2g_only": "Local V2G",
    "static_single_anchor": "Static single",
    "static_anchor": "Static anchors",
    "myopic_anchor": "Myopic anchors",
    "lyapunov_anchor": "Lyapunov (proposed)",
    "milp_clairvoyant": "MILP incumbent",
}
POLICY_SHORT = {
    "independent": "Battery-only",
    "local_v2g_only": "LocalV2G",
    "static_single_anchor": "Single",
    "static_anchor": "Static",
    "myopic_anchor": "Myopic",
    "lyapunov_anchor": "Lyapunov",
    "milp_clairvoyant": "MILP-inc.",
}
POLICY_COLORS = {
    "independent": "#b03a2e",
    "local_v2g_only": "#2f6f9f",
    "static_single_anchor": "#7e57a3",
    "static_anchor": "#d18f00",
    "myopic_anchor": "#6c757d",
    "lyapunov_anchor": "#228b63",
    "milp_clairvoyant": "#444444",
}
MODE_COLORS = {"N": "#228b63", "C1": "#8ab17d", "C2": "#e9c46a",
               "S": "#f4a261", "O": "#b03a2e"}

# ----------------------------------------------------------------------
# INPUT-DATA CONTRACT
# ----------------------------------------------------------------------
# These are the CSV files the pipeline reads.  Schema is documented in
# data_io.py.  File names match the legacy dataset so your existing data
# loads unchanged.
REQUIRED_FILES = {
    "bs":            "01_bs_sites_1km_cluster.csv",
    "distance":      "02_distance_matrix.csv",
    "transfer":      "03_transfer_feasibility_matrix.csv",
    "modes":         "04_bs_mode_parameters.csv",
    "traffic":       "07_bs_hourly_traffic_profiles.csv",
    "ev_summary":    "08b_anchor_ev_availability_stochastic_summary.csv",
}
OPTIONAL_FILES = {
    "ev_scenarios":  "08_anchor_ev_availability_stochastic_scenarios.csv",
}
ZIP_NAMES = [
    "simulation_input_csv_files.zip",
    "ran_anchor_dataset_v3_stochastic_ev.zip",
    "ran_anchor_dataset.zip",
]


# ======================================================================
# ===  MODULE: data_io.py
# ======================================================================

# ----------------------------------------------------------------------
def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def archive_previous_generated_outputs(out_dir: Path) -> Optional[Path]:
    """Move an earlier generated package aside before starting a new run.

    This prevents stale sensitivity tables from being mistaken for outputs of
    the current run while preserving the previous results for recovery.
    Required input CSVs are never moved.
    """
    ensure_dir(out_dir)
    generated_dirs = [
        out_dir / name for name in ("figures", "tables", "latex")
        if (out_dir / name).exists()
    ]
    protected_names = set(REQUIRED_FILES.values()) | set(OPTIONAL_FILES.values())
    generated_files = [
        p for p in out_dir.iterdir()
        if p.is_file()
        and p.name not in protected_names
        and p.suffix.lower() in {
            ".csv", ".json", ".md", ".tex", ".pdf", ".png", ".zip"
        }
    ]
    candidates = generated_dirs + generated_files
    if not candidates:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_dir = ensure_dir(out_dir / "_previous_runs" / stamp)
    for path in candidates:
        target = archive_dir / path.name
        if target.exists():
            target = archive_dir / f"{path.stem}_{time.time_ns()}{path.suffix}"
        shutil.move(str(path), str(target))
    return archive_dir


def export_input_checksums(data_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Record SHA-256 hashes for every input used by the paper run."""
    rows: List[Dict[str, object]] = []
    names = list(REQUIRED_FILES.values()) + list(OPTIONAL_FILES.values())
    for name in names:
        path = data_dir / name
        if not path.exists() or not path.is_file():
            if name in OPTIONAL_FILES.values():
                continue
            rows.append({
                "filename": name,
                "bytes": np.nan,
                "sha256": "",
                "required": True,
                "present": False,
            })
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        rows.append({
            "filename": name,
            "bytes": int(path.stat().st_size),
            "sha256": digest.hexdigest(),
            "required": name in REQUIRED_FILES.values(),
            "present": True,
        })
    table = pd.DataFrame(rows)
    ensure_dir(out_dir / "tables")
    table.to_csv(out_dir / "input_file_checksums.csv", index=False)
    table.to_csv(out_dir / "tables" / "input_file_checksums.csv", index=False)
    return table


def find_data_dir(user_dir: Optional[str], out_dir: Path) -> Optional[Path]:
    """Locate a directory containing all REQUIRED_FILES, or extract a zip.
    Returns None if nothing is found (caller may then synthesise)."""
    candidates: List[Path] = []
    if user_dir:
        candidates.append(Path(user_dir).expanduser())
    cwd = Path.cwd().resolve()
    here = Path(__file__).resolve().parent
    for base in list(dict.fromkeys([cwd, here, here.parent, here.parent.parent])):
        candidates += [base, base / "data",
                       base / "simulation_input_csv_files",
                       base / "ran_anchor_dataset"]
    for c in candidates:
        try:
            cc = c.expanduser().resolve()
        except Exception:
            continue
        if cc.is_dir() and all((cc / f).exists() for f in REQUIRED_FILES.values()):
            return cc
    # zip fallback
    for base in list(dict.fromkeys([cwd, here, here.parent, here.parent.parent])):
        for zname in ZIP_NAMES:
            zp = base / zname
            if not zp.exists():
                continue
            xdir = out_dir / "_input_extracted"
            if xdir.exists():
                shutil.rmtree(xdir)
            ensure_dir(xdir)
            try:
                with zipfile.ZipFile(zp) as zf:
                    zf.extractall(xdir)
            except zipfile.BadZipFile:
                continue
            for d in [xdir] + list(xdir.rglob("*")):
                if isinstance(d, Path) and d.is_dir() and all(
                        (d / f).exists() for f in REQUIRED_FILES.values()):
                    return d
    return None


def load_inputs(data_dir: Path) -> Dict[str, pd.DataFrame]:
    data: Dict[str, pd.DataFrame] = {}
    for key, fname in REQUIRED_FILES.items():
        p = data_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")
        data[key] = pd.read_csv(p)
    for key, fname in OPTIONAL_FILES.items():
        p = data_dir / fname
        if p.exists():
            data[key] = pd.read_csv(p)
    _validate(data)
    return data


def _validate(data: Dict[str, pd.DataFrame]) -> None:
    bs = data["bs"]
    for col in ["bs_id", "x_m", "y_m"]:
        if col not in bs.columns:
            raise ValueError(f"bs sites CSV missing column '{col}'")
    if "is_anchor" not in bs.columns:
        bs["is_anchor"] = 0
    if "anchor_type" not in bs.columns:
        bs["anchor_type"] = "none"
    md = data["modes"]
    for m in MODE_ORDER:
        if m not in set(md["mode"].astype(str)):
            raise ValueError(f"modes CSV missing mode '{m}'")
    # Back-compat: if the modes CSV only has the old 'power_factor' column,
    # inject static_factor and dynamic_factor from DEFAULT_MODE_PARAMS.
    # This lets existing datasets load without modification.
    if "static_factor" not in md.columns or "dynamic_factor" not in md.columns:
        md = md.copy()
        md["mode"] = md["mode"].astype(str)
        for col in ["static_factor", "dynamic_factor"]:
            md[col] = md["mode"].map({m: DEFAULT_MODE_PARAMS[m][col] for m in MODE_ORDER})
        data["modes"] = md
    tr = data["traffic"]
    for col in ["bs_id", "hour"]:
        if col not in tr.columns:
            raise ValueError(f"traffic CSV missing column '{col}'")
    if "dl_volume" not in tr.columns and "demand" not in tr.columns:
        raise ValueError("traffic CSV needs 'dl_volume' or 'demand'")


# ======================================================================
# SYNTHETIC DATASET  (for testing the pipeline and as a documented fallback)
# Mirrors the 12-BS Turin cluster described in the paper (3 anchors:
# BS04 mixed, BS06 workplace, BS12 residential).
# ======================================================================
def synthesise_dataset(out_dir: Path, seed: int = 7, battery_autonomy_h: float = 1.6) -> Path:
    rng = np.random.default_rng(seed)
    ensure_dir(out_dir)

    n = 12
    ids = [f"BS{i:02d}" for i in range(1, n + 1)]
    anchors = {"BS04": "mixed", "BS06": "workplace", "BS12": "residential"}

    # Backup autonomy (paper Eq. 24): a BS on nominal power survives
    # T_aut hours alone.  We set T_aut so median outages (~0.75 h) are
    # survivable without help, while extended-outage events (> 1.5 h) force radio
    # degradation and make cluster coordination valuable.  This is what
    # isolates the contribution of anchor-cell reconfiguration.
    T_AUT_H = float(battery_autonomy_h)  # physical battery-sizing autonomy
    DOD = 0.90              # usable depth-of-discharge

    # Coordinates spread over a 1 km x 1 km area (metres).
    xy = {
        "BS01": (180, 120), "BS02": (520, 110), "BS03": (760, 150),
        "BS04": (300, 360), "BS05": (470, 470), "BS06": (520, 540),
        "BS07": (650, 640), "BS08": (700, 820), "BS09": (430, 880),
        "BS10": (820, 860), "BS11": (560, 880), "BS12": (840, 960),
    }

    # ---- 02 distances + 03 transfer feasibility (paper Eq. 23) -----
    drows, trows = [], []
    for a in ids:
        for b in ids:
            d = float(np.hypot(xy[a][0] - xy[b][0], xy[a][1] - xy[b][1]))
            drows.append({"from_bs": a, "to_bs": b, "distance_m": round(d, 2)})
            if a == b:
                aji = 1.0
            elif d < 250:
                aji = 0.70
            elif d < 500:
                aji = 0.45
            elif d < 750:
                aji = 0.20
            else:
                aji = 0.0
            trows.append({"from_bs": a, "to_bs": b, "A_ji": aji})
    pd.DataFrame(drows).to_csv(out_dir / REQUIRED_FILES["distance"], index=False)
    pd.DataFrame(trows).to_csv(out_dir / REQUIRED_FILES["transfer"], index=False)

    # ---- 04 modes (paper Table 2) ----------------------------------
    md = pd.DataFrame([
        {"mode": m, **DEFAULT_MODE_PARAMS[m]} for m in MODE_ORDER
    ])
    md.to_csv(out_dir / REQUIRED_FILES["modes"], index=False)

    # ---- 07 traffic profiles ---------------------------------------
    hours = np.arange(24)
    # Context shaping functions g_i(h) (paper Eq. 22).
    def workplace(h):
        return 0.4 + 0.9 * np.exp(-0.5 * ((h - 13) / 3.2) ** 2)
    def residential(h):
        return 0.5 + 0.8 * np.exp(-0.5 * ((h - 21) / 3.0) ** 2) \
                   + 0.3 * np.exp(-0.5 * ((h - 8) / 2.0) ** 2)
    def mixed(h):
        return 0.55 + 0.45 * np.sin((h - 7) / 24 * 2 * np.pi) ** 2
    ctx_map = {"workplace": workplace, "residential": residential,
               "mixed": mixed, "none": mixed}
    # Assign each BS an urban context (anchors per paper; others varied).
    bs_ctx = {
        "BS01": "mixed", "BS02": "residential", "BS03": "residential",
        "BS04": "mixed", "BS05": "workplace", "BS06": "workplace",
        "BS07": "mixed", "BS08": "workplace", "BS09": "workplace",
        "BS10": "residential", "BS11": "mixed", "BS12": "residential",
    }
    trows = []
    avg_power = {}
    for b in ids:
        ctx = bs_ctx[b]
        s_i = float(rng.uniform(0.8, 1.3))           # site-intensity factor
        base = s_i * 100.0 * ctx_map[ctx](hours)
        noise = rng.normal(1.0, 0.03, 24)
        dl = np.clip(base * noise, 5, None)
        ul = dl * rng.uniform(0.12, 0.20)
        pw = 0.30 + 0.020 * dl                       # nominal power (kW)
        avg_power[b] = float(np.mean(pw))
        for h in hours:
            trows.append({"bs_id": b, "hour": int(h),
                          "dl_volume": round(float(dl[h]), 3),
                          "ul_volume": round(float(ul[h]), 3),
                          "nominal_power_kw": round(float(pw[h]), 4)})
    pd.DataFrame(trows).to_csv(out_dir / REQUIRED_FILES["traffic"], index=False)

    # ---- 01 sites (battery sized via paper Eq. 24) -----------------
    # E_bat_i = (P_avg_i * T_aut) / DoD.  Anchors get a modest +30%
    # installed reserve, reflecting their designation as resilience sites.
    batt = {}
    for b in ids:
        base_kwh = avg_power[b] * T_AUT_H / DOD
        batt[b] = round(base_kwh * (1.30 if b in anchors else 1.0), 3)
    sites = pd.DataFrame({
        "bs_id": ids,
        "x_m": [xy[b][0] for b in ids],
        "y_m": [xy[b][1] for b in ids],
        "is_anchor": [1 if b in anchors else 0 for b in ids],
        "anchor_type": [anchors.get(b, "none") for b in ids],
        "battery_kwh_assumed": [batt[b] for b in ids],
    })
    sites.to_csv(out_dir / REQUIRED_FILES["bs"], index=False)

    # ---- 08b EV availability summary (mean profiles lambda_i(h)) ----
    # Workplace peaks daytime; residential peaks night; mixed smoother.
    def ev_workplace(h):
        return 1.0 + 8.0 * np.exp(-0.5 * ((h - 12.5) / 2.6) ** 2)
    def ev_residential(h):
        v = 7.5 * np.ones_like(h, dtype=float)
        day = (h >= 8) & (h <= 16)
        v[day] = 2.0
        return v
    def ev_mixed(h):
        return 3.0 + 2.0 * np.sin((h - 6) / 24 * 2 * np.pi) ** 2
    ev_map = {"workplace": ev_workplace, "residential": ev_residential,
              "mixed": ev_mixed}
    erows = []
    for b, atype in anchors.items():
        lam = ev_map[atype](hours)
        for h in hours:
            ec = float(lam[h])
            erows.append({"bs_id": b, "hour": int(h),
                          "ev_mean": round(ec, 3),
                          "energy_mean": round(ec * 8.0, 3),   # kWh
                          "power_mean": round(ec * 3.3, 3)})   # kW
    pd.DataFrame(erows).to_csv(out_dir / REQUIRED_FILES["ev_summary"], index=False)

    return out_dir


# ======================================================================
# ===  MODULE: physics.py
# ======================================================================

# ----------------------------------------------------------------------
def safe_div(n: float, d: float, default: float = 0.0) -> float:
    return float(n) / float(d) if abs(float(d)) > EPS else default


def interp_hour(series: pd.Series, hour: float) -> float:
    """Linear interpolation of an hourly profile at fractional hour."""
    h = hour % 24.0
    h0 = int(math.floor(h)) % 24
    h1 = (h0 + 1) % 24
    f = h - math.floor(h)
    return (1.0 - f) * float(series.loc[h0]) + f * float(series.loc[h1])


# ======================================================================
# OUTAGE MODEL
# ======================================================================
class OutageModel:
    """Heavy-tailed outage durations with diurnal start weighting."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        w = np.array([
            0.40, 0.35, 0.30, 0.30, 0.35, 0.45, 0.60, 0.85, 1.20, 1.50,
            1.70, 1.90, 2.00, 2.14, 1.95, 1.80, 1.65, 1.50, 1.30, 1.10,
            0.90, 0.75, 0.60, 0.50], dtype=float)
        self.hour_weights = w / w.sum()

    def _gpd_excess(self, rng: np.random.Generator) -> float:
        u = float(rng.random())
        k, s = self.cfg.gpd_kappa, self.cfg.gpd_sigma
        if abs(k) < EPS:
            return -s * math.log(max(EPS, 1.0 - u))
        return s * ((1.0 - u) ** (-k) - 1.0) / k

    def generate(self, n: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        cfg = self.cfg
        if cfg.stress_fraction > 0 and n >= 20:
            n_stress = max(1, int(round(n * cfg.stress_fraction)))
            n_reg = max(1, n - n_stress)
        else:
            n_reg, n_stress = n, 0

        starts_r = rng.choice(np.arange(24), size=n_reg,
                              p=self.hour_weights).astype(float)
        durs_r = np.empty(n_reg)
        for i in range(n_reg):
            if rng.random() > cfg.hilf_probability:
                durs_r[i] = rng.lognormal(cfg.lognormal_mu, cfg.lognormal_sigma)
            else:
                durs_r[i] = cfg.hilf_threshold_h + self._gpd_excess(rng)
        durs_r = np.clip(durs_r, cfg.min_duration_h, cfg.max_duration_h)
        cls_r = np.full(n_reg, "regular", dtype=object)

        if n_stress > 0:
            starts_s = rng.choice(np.array(cfg.stress_start_hours, dtype=float),
                                  size=n_stress).astype(float)
            durs_s = np.clip(cfg.stress_dur_min_h + rng.gamma(2.1, 2.2, n_stress),
                             cfg.stress_dur_min_h, cfg.max_duration_h)
            cls_s = np.full(n_stress, "stress_hilf", dtype=object)
            starts = np.concatenate([starts_r, starts_s])
            durs = np.concatenate([durs_r, durs_s])
            cls = np.concatenate([cls_r, cls_s])
        else:
            starts, durs, cls = starts_r, durs_r, cls_r

        perm = rng.permutation(len(starts))
        starts, durs, cls = starts[perm], durs[perm], cls[perm]
        is_hilf = durs > cfg.hilf_threshold_h
        n_total = len(starts)

        return pd.DataFrame({
            "scenario_id": [f"OUT_{i:04d}" for i in range(n_total)],
            "scenario_index": np.arange(n_total, dtype=int),
            "start_hour": starts,
            "duration_h": durs,
            "is_hilf": is_hilf,
            "is_stress_hilf": cls == "stress_hilf",
            "scenario_class": cls,
            "scenario_weight": np.full(n_total, 1.0 / n_total),
        })


# ======================================================================
# CLUSTER MODEL
# ======================================================================
class ClusterModel:
    def __init__(self, inputs: Dict[str, pd.DataFrame], cfg: SimConfig):
        self.cfg = cfg
        self.ev_pen = cfg.ev_penetration

        # ---- BS metadata -------------------------------------------
        bs = inputs["bs"].copy()
        bs["bs_id"] = bs["bs_id"].astype(str)
        bs["is_anchor"] = bs.get("is_anchor", pd.Series(0)).fillna(0).astype(int)
        bs["anchor_type"] = bs.get("anchor_type", pd.Series("none")).fillna("none").astype(str)
        self.bs = bs
        self.bs_ids = list(bs["bs_id"])
        self.anchor_ids = list(bs.loc[bs["is_anchor"] == 1, "bs_id"])
        self.non_anchor = [b for b in self.bs_ids if b not in self.anchor_ids]
        self.anchor_type = dict(zip(bs["bs_id"], bs["anchor_type"]))

        # ---- modes -------------------------------------------------
        md = inputs["modes"].copy()
        md["mode"] = md["mode"].astype(str)
        self.modes_order = [m for m in MODE_ORDER if m in set(md["mode"])]
        self.mode_params = md.set_index("mode").to_dict(orient="index")

        # ---- transfer feasibility A_ji -----------------------------
        tf = inputs["transfer"].copy()
        tf["from_bs"] = tf["from_bs"].astype(str)
        tf["to_bs"] = tf["to_bs"].astype(str)
        self.A = (tf.pivot_table(index="from_bs", columns="to_bs",
                                 values="A_ji", aggfunc="mean")
                  .reindex(index=self.bs_ids, columns=self.bs_ids).fillna(0.0))
        for b in self.bs_ids:
            self.A.loc[b, b] = 1.0
        incoming = self.A.sum(axis=0) - 1.0
        mx = max(float(incoming.max()), EPS)
        self.centrality = {str(k): float(v) / mx for k, v in incoming.items()}
        self.static_single = (max(self.anchor_ids,
                                  key=lambda b: self.centrality.get(b, 0.0))
                              if self.anchor_ids else None)

        # ---- distances + coordinates -------------------------------
        self.dist_m: Dict[Tuple[str, str], float] = {}
        dd = inputs.get("distance", pd.DataFrame())
        if not dd.empty and "distance_m" in dd.columns:
            dd = dd.copy()
            dd["from_bs"] = dd["from_bs"].astype(str)
            dd["to_bs"] = dd["to_bs"].astype(str)
            for _, r in dd.iterrows():
                self.dist_m[(r["from_bs"], r["to_bs"])] = float(r["distance_m"])
        self.xy = {str(r["bs_id"]): (float(r.get("x_m", 0.0)),
                                     float(r.get("y_m", 0.0)))
                   for _, r in bs.iterrows()}

        self._prepare_traffic(inputs)
        self._prepare_ev(inputs)
        self._mode_capacity_cache: Dict[Tuple[str, str], float] = {}

    # ------------------------------------------------------------------
    def _prepare_traffic(self, inputs):
        tr = inputs["traffic"].copy()
        tr["bs_id"] = tr["bs_id"].astype(str)
        tr["hour"] = tr["hour"].astype(int) % 24
        if "demand" not in tr.columns:
            if "ul_volume" in tr.columns:
                tr["demand"] = tr["dl_volume"].fillna(0) + tr["ul_volume"].fillna(0)
            else:
                tr["demand"] = tr["dl_volume"].fillna(0)
        if "nominal_power_kw" not in tr.columns:
            tr["nominal_power_kw"] = 0.30 + 0.020 * tr["demand"].fillna(tr["demand"].mean())

        # Paper default for this dataset: only BS01 is directly measured.
        # Other BS rows may exist in the CSV from previous generated inputs,
        # but they must not be treated as real measurements unless explicitly
        # listed in traffic_measured_bs.
        measured_override = {
            x.strip() for x in str(self.cfg.traffic_measured_bs or "BS01").split(",")
            if x.strip()
        }
        if measured_override:
            unknown = sorted(measured_override - set(self.bs_ids))
            if unknown:
                raise ValueError(f"traffic_measured_bs contains unknown BS ids: {unknown}")
            measured_ids = [b for b in self.bs_ids
                            if b in measured_override
                            and b in set(tr["bs_id"])
                            and tr.loc[tr["bs_id"] == b, "demand"].notna().any()]
        else:
            measured_ids = [b for b in self.bs_ids
                            if b in set(tr["bs_id"]) and tr.loc[tr["bs_id"] == b, "demand"].notna().any()]
        if not measured_ids:
            raise ValueError("traffic CSV contains no usable measured demand profile")
        ref_id = str(self.cfg.traffic_reference_bs).strip()
        if ref_id not in measured_ids:
            ref_id = measured_ids[0]

        ref_df = (tr[tr["bs_id"] == ref_id].sort_values("hour")
                  .set_index("hour").reindex(range(24)))
        ref_df[["demand", "nominal_power_kw"]] = (
            ref_df[["demand", "nominal_power_kw"]].interpolate().ffill().bfill())
        ref_demand = ref_df["demand"].astype(float)
        ref_power = ref_df["nominal_power_kw"].astype(float)
        ref_mean = max(EPS, float(ref_demand.mean()))
        ref_power_mean = max(EPS, float(ref_power.mean()))

        self.demand: Dict[str, pd.Series] = {}
        self.power: Dict[str, pd.Series] = {}
        self.nominal_cap: Dict[str, float] = {}
        self.battery_kwh: Dict[str, float] = {}
        self.P_max_kw:    Dict[str, float] = {}    # full-load reference power (kW)
        self.traffic_source: Dict[str, str] = {}
        self.traffic_scale: Dict[str, float] = {}
        self.traffic_context: Dict[str, str] = {}

        for _, brow in self.bs.iterrows():
            b = str(brow["bs_id"])
            df = tr[tr["bs_id"] == b].sort_values("hour").set_index("hour").reindex(range(24))
            has_measured = b in measured_ids and df["demand"].notna().any()
            ctx = self._infer_traffic_context(b)
            self.traffic_context[b] = ctx

            if has_measured:
                df[["demand", "nominal_power_kw"]] = (
                    df[["demand", "nominal_power_kw"]].interpolate().ffill().bfill())
                scale = safe_div(float(df["demand"].mean()), ref_mean, 1.0)
                self.traffic_source[b] = "measured"
            elif self.cfg.traffic_fill_missing_from_reference:
                scale = self._reference_traffic_scale(b, ctx)
                shape = self._context_shape_multiplier(ctx)
                df["demand"] = ref_demand.to_numpy(float) * scale * shape
                # Preserve the measured power scale, but allow context-specific
                # diurnal shape variation. This avoids treating every missing
                # BS as an amplitude-only copy of the reference cell.
                p_scale = max(0.2, safe_div(float(df["demand"].mean()), ref_mean, 1.0))
                df["nominal_power_kw"] = ref_power.to_numpy(float) * p_scale * shape
                self.traffic_source[b] = f"reference:{ref_id}"
            else:
                raise ValueError(
                    f"Missing traffic profile for BS '{b}'. Enable "
                    "traffic_fill_missing_from_reference or provide measured traffic."
                )
            df[["demand", "nominal_power_kw"]] = df[["demand", "nominal_power_kw"]].clip(lower=EPS)
            self.traffic_scale[b] = float(scale)
            self.demand[b] = df["demand"].astype(float)
            # P_max_kw: peak power across 24h, used as the FULL-LOAD reference
            # in the two-component model P = f_s*P_static + f_d*rho*P_dynamic_max.
            # This is consistent with the EARTH convention: nominal_power_kw in
            # the CSV is the measured/estimated full-load power.
            self.P_max_kw[b] = max(EPS, float(df["nominal_power_kw"].max()))
            # Keep the hourly profile as a diurnal shape for battery-sizing only
            # (battery_kwh uses the mean); power_for_mode uses P_max_kw exclusively.
            self.power[b] = df["nominal_power_kw"].astype(float)
            peak = max(EPS, float(df["demand"].max()))
            self.nominal_cap[b] = self.cfg.capacity_margin * peak
            raw_batt = float(brow.get("battery_kwh_assumed",
                                      brow.get("battery_kwh", 3.0)))
            self.battery_kwh[b] = max(EPS, raw_batt * float(self.cfg.battery_scale))

    def _infer_traffic_context(self, b: str) -> str:
        """Lightweight urban-context proxy for missing traffic reconstruction."""
        at = str(self.anchor_type.get(b, "none")).lower()
        if at in {"workplace", "residential", "mixed"}:
            return at
        xs = np.array([self.xy[k][0] for k in self.bs_ids], dtype=float)
        ys = np.array([self.xy[k][1] for k in self.bs_ids], dtype=float)
        x, y = self.xy.get(b, (float(xs.mean()), float(ys.mean())))
        xn = safe_div(x - float(xs.min()), float(xs.max() - xs.min()), 0.5)
        yn = safe_div(y - float(ys.min()), float(ys.max() - ys.min()), 0.5)
        dist_c = math.hypot(xn - 0.5, yn - 0.5)
        if dist_c < 0.24:
            return "workplace"
        if yn > 0.72 or yn < 0.18:
            return "residential"
        return "mixed"

    def _reference_traffic_scale(self, b: str, ctx: str) -> float:
        cfg = self.cfg
        context_base = {"workplace": 1.12, "mixed": 1.00, "residential": 0.92}.get(ctx, 1.0)
        centrality = float(self.centrality.get(b, 0.0))
        centrality_term = 0.85 + 0.30 * centrality
        stable = (sum((i + 1) * ord(ch) for i, ch in enumerate(str(b))) % 997) / 996.0
        jitter = 1.0 + cfg.traffic_context_variation * (stable - 0.5)
        scale = context_base * centrality_term * jitter
        return float(np.clip(scale, cfg.traffic_site_scale_min, cfg.traffic_site_scale_max))

    def _context_shape_multiplier(self, ctx: str) -> np.ndarray:
        """Mean-one diurnal shape multiplier for reconstructed BS traffic.

        With only one measured BS, amplitude-only reconstruction would copy the
        same temporal shape to every site.  For paper-grade robustness we use a
        conservative, mean-preserving context prior: workplace sites are biased
        toward daytime peaks, residential sites toward evening/night peaks, and
        mixed sites remain close to the measured reference shape.
        """
        h = np.arange(24, dtype=float)
        workplace = 0.65 + 0.75 * np.exp(-0.5 * ((h - 13.0) / 3.5) ** 2)
        residential = (0.65
                       + 0.45 * np.exp(-0.5 * ((h - 7.5) / 2.4) ** 2)
                       + 0.65 * np.exp(-0.5 * ((h - 20.0) / 3.0) ** 2))
        mixed = 0.85 + 0.30 * np.exp(-0.5 * ((h - 15.5) / 5.0) ** 2)
        raw = {"workplace": workplace, "residential": residential, "mixed": mixed}.get(ctx, mixed)
        raw = raw / max(EPS, float(raw.mean()))
        strength = float(self.cfg.traffic_context_shape_strength)
        shaped = (1.0 - strength) + strength * raw
        return shaped / max(EPS, float(shaped.mean()))

    # ------------------------------------------------------------------
    def _prepare_ev(self, inputs):
        """Build baseline EV-availability intensity profiles for anchors."""
        es = inputs["ev_summary"].copy()
        es["bs_id"] = es["bs_id"].astype(str)
        es["hour"] = es["hour"].astype(int) % 24
        self.ev_mean_count: Dict[str, np.ndarray] = {}
        self.ev_energy_per: Dict[str, np.ndarray] = {}
        self.ev_power_per: Dict[str, np.ndarray] = {}
        for b in self.anchor_ids:
            sub = es[es["bs_id"] == b].sort_values("hour")
            counts = np.zeros(24)
            if not sub.empty:
                col_c = ("ev_mean" if "ev_mean" in sub.columns else
                         "mean_ev_count" if "mean_ev_count" in sub.columns else
                         "ev_count" if "ev_count" in sub.columns else None)
                if col_c:
                    s = sub.set_index("hour")[col_c].reindex(range(24)).interpolate().ffill().bfill()
                    counts = s.to_numpy(float)
            self.ev_mean_count[b] = counts * self.ev_pen
            # Per-vehicle energy/power: prefer explicit means, else derive.
            if not sub.empty and "energy_mean" in sub.columns and counts.sum() > EPS:
                e = sub.set_index("hour")["energy_mean"].reindex(range(24)).interpolate().ffill().bfill().to_numpy(float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    per_e = np.where(counts > EPS, e / np.maximum(counts, EPS),
                                     self.cfg.ev_energy_per_vehicle_kwh)
            else:
                per_e = np.full(24, self.cfg.ev_energy_per_vehicle_kwh)
            self.ev_energy_per[b] = per_e
            self.ev_power_per[b] = np.full(24, self.cfg.ev_power_per_vehicle_kw)

        # Normalised cluster demand used only to tilt the *conditional mean*
        # of the hourly Negative-Binomial availability model.  The tilt is
        # normalised separately at every anchor, so it preserves the anchor's
        # expected 24-hour total availability from the input CSV.
        tot = np.zeros(24)
        for b in self.bs_ids:
            tot += self.demand[b].to_numpy(float)
        self.demand_intensity = np.asarray(tot, dtype=float)

    def conditioned_ev_intensity(self, anchor: str) -> np.ndarray:
        """Return the explicit hourly NB mean after demand conditioning.

        cfg.ev_demand_conditioning is a deterministic exponential-tilt
        coefficient, not a Pearson correlation or Gaussian-copula parameter.
        A negative coefficient shifts expected parked-EV availability toward
        lower-demand hours. The normalisation preserves the expected 24-hour
        total for every anchor.
        """
        lam = np.maximum(0.0, np.asarray(self.ev_mean_count[anchor], dtype=float))
        total = float(lam.sum())
        if total <= EPS:
            return np.zeros_like(lam)
        demand = np.asarray(self.demand_intensity, dtype=float)
        z = (demand - float(demand.mean())) / max(float(demand.std(ddof=0)), EPS)
        coef = float(self.cfg.ev_demand_conditioning)
        tilt = np.exp(np.clip(coef * z, -8.0, 8.0))
        weighted = lam * tilt
        return weighted * (total / max(float(weighted.sum()), EPS))

    # ------------------------------------------------------------------
    def sample_ev_availability(self, scenario_index: int
                               ) -> Dict[Tuple[str, int], Dict[str, float]]:
        """Sample aggregate EV/V2G flexibility for every anchor and hour.

        The model follows the aggregate-flexibility viewpoint used in recent
        EV-fleet scheduling work: individual connection and SoC uncertainty is
        not exposed to the RAN controller; it is collapsed into per-anchor
        energy and power boundaries.

        For each anchor i and hour h:
          1. The parked-EV count is sampled from a Negative-Binomial model with
             an explicit demand-conditioned mean.  A negative conditioning
             coefficient shifts the expected availability toward lower-demand
             hours, while an anchor-wise normalisation preserves the expected
             24-hour total in the CSV profile.
          2. Only a Binomial share of these parked EVs is V2G-capable/enrolled:
             N_v2g ~ Binomial(N_parked, cfg.v2g_participation).
          3. Each enrolled EV receives a sampled current/arrival SoC.  Usable
             V2G energy is only the surplus above the driver-required SoC:
             C_EV * max(0, SoC - SoC_req).  This preserves a mobility reserve.
          4. Aggregate anchor boundaries are returned as energy [kWh] and
             power [kW].  The BS controller then enforces
             v_i(t) <= E_EV(i,t) and v_i(t) <= P_EV(i,t)*Delta t.
        """
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed + 5003 * (scenario_index + 1))
        out: Dict[Tuple[str, int], Dict[str, float]] = {}

        for b in self.anchor_ids:
            lam = np.maximum(0.0, self.conditioned_ev_intensity(b))
            # Parked EV count: exact NB mean lambda and
            # Var[N] = lambda + ev_overdispersion * lambda^2.
            disp = max(1e-3, cfg.ev_overdispersion)
            r = 1.0 / disp
            p_nb = r / (r + lam)
            parked_counts = rng.negative_binomial(r, p_nb).astype(int)

            # V2G-capable/enrolled participants are a conservative subset.
            if cfg.v2g_participation <= 0:
                v2g_counts = np.zeros_like(parked_counts, dtype=int)
            elif cfg.v2g_participation >= 1:
                v2g_counts = parked_counts.astype(int)
            else:
                v2g_counts = rng.binomial(parked_counts.astype(int), cfg.v2g_participation)

            for h, (n_parked, n_v2g) in enumerate(zip(parked_counts, v2g_counts)):
                n_parked = int(n_parked)
                n_v2g = int(n_v2g)
                if n_v2g > 0:
                    if cfg.ev_arrival_soc_std > 0:
                        soc = rng.normal(cfg.ev_arrival_soc_mean, cfg.ev_arrival_soc_std, size=n_v2g)
                    else:
                        soc = np.full(n_v2g, cfg.ev_arrival_soc_mean)
                    soc = np.clip(soc, cfg.ev_soc_floor, cfg.ev_soc_ceiling)
                    surplus_soc = np.maximum(0.0, soc - cfg.ev_required_soc)
                    energy_kwh = float(cfg.ev_battery_capacity_kwh * surplus_soc.sum())
                else:
                    energy_kwh = 0.0
                power_kw = float(n_v2g * cfg.ev_power_per_vehicle_kw)
                avg_usable_per_v2g = safe_div(energy_kwh, n_v2g, 0.0)
                out[(b, h)] = {
                    "ev_count": float(n_parked),
                    "v2g_count": float(n_v2g),
                    "v2g_participation": float(cfg.v2g_participation),
                    "energy": energy_kwh,
                    "power": power_kw,
                    "avg_usable_kwh_per_v2g": float(avg_usable_per_v2g),
                }
        return out

    # ------------------------------------------------------------------
    # Physics helpers
    # ------------------------------------------------------------------
    def get_demand(self, b: str, hour: float) -> float:
        """Full aggregate BS traffic demand before emergency slicing."""
        return max(0.0, interp_hour(self.demand[b], hour))

    def get_resilience_demand(self, b: str, hour: float) -> float:
        """Outage-critical slice demand served by the resilience controller.

        Following the network-slicing abstraction used in 5G/6G, only a
        configurable fraction of the full BS traffic is treated as
        resilience-critical during blackout operation.  This function keeps
        the controller and MILP focused on the critical slice while preserving
        the original full-demand profiles for reporting and sensitivity.
        """
        return self.cfg.critical_slice_fraction * self.get_demand(b, hour)

    def get_distance(self, a: str, b: str) -> float:
        d = self.dist_m.get((a, b), self.dist_m.get((b, a)))
        if d is not None:
            return float(d)
        xa, ya = self.xy.get(a, (0.0, 0.0))
        xb, yb = self.xy.get(b, (0.0, 0.0))
        return math.hypot(xa - xb, ya - yb)

    def cap_with_interference(self, nominal: float, load: float) -> float:
        """Instantaneous interference-limited capacity at a candidate load."""
        if nominal <= EPS:
            return 0.0
        ratio = min(self.cfg.max_load_ratio, max(0.0, load) / nominal)
        return max(0.0, nominal * (1.0 - self.cfg.interference_alpha
                                   * ratio ** self.cfg.interference_gamma))

    def cap_for_mode(self, b: str, mode: str, served_load: float = 0.0) -> float:
        """Capacity curve C(load) for diagnostics and fixed-point checks."""
        if mode == "O":
            return 0.0
        beta = float(self.mode_params[mode].get("capacity_factor", 1.0))
        return self.cap_with_interference(beta * self.nominal_cap[b], served_load)

    def max_feasible_load_for_mode(self, b: str, mode: str) -> float:
        """Largest total receiver load satisfying load <= C_mode(load).

        This scalar fixed point is the exact feasible-load envelope induced by
        the monotone interference model.  Using it in both the online simulator
        and MILP removes the former zero-load capacity relaxation.
        """
        key = (b, mode)
        if key in self._mode_capacity_cache:
            return self._mode_capacity_cache[key]
        if mode == "O":
            self._mode_capacity_cache[key] = 0.0
            return 0.0
        beta = float(self.mode_params[mode].get("capacity_factor", 1.0))
        upper = max(0.0, beta * self.nominal_cap[b])
        if upper <= EPS:
            self._mode_capacity_cache[key] = 0.0
            return 0.0
        lo, hi = 0.0, upper
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if mid <= self.cap_for_mode(b, mode, mid) + 1e-12:
                lo = mid
            else:
                hi = mid
        cap = max(0.0, min(upper, lo))
        self._mode_capacity_cache[key] = cap
        return cap

    def battery_discharge_cap_kwh(self, b: str, dt_h: float) -> float:
        """Largest battery-side energy that may be withdrawn in dt_h hours."""
        c = float(self.cfg.batt_discharge_c_rate)
        if c <= 0:
            return float("inf")
        return c * float(self.battery_kwh[b]) * max(0.0, float(dt_h))

    def battery_charge_cap_kwh(self, b: str, dt_h: float) -> float:
        """Largest battery-side energy that may be added in dt_h hours."""
        c = float(self.cfg.batt_charge_c_rate)
        if c <= 0:
            return float("inf")
        return c * float(self.battery_kwh[b]) * max(0.0, float(dt_h))

    def mode_static_power_kw(self, b: str, mode: str) -> float:
        if mode == "O":
            return 0.0
        mp = self.mode_params[mode]
        f_s = float(mp.get("static_factor", mp.get("power_factor", 1.0)))
        return f_s * self.cfg.P_static_frac * self.P_max_kw[b]

    def mode_dynamic_power_slope_kw_per_traffic(self, b: str, mode: str) -> float:
        """Linear dynamic-power coefficient multiplying total served load."""
        if mode == "O":
            return 0.0
        mp = self.mode_params[mode]
        f_d = float(mp.get("dynamic_factor", mp.get("power_factor", 1.0)))
        p_dyn = (1.0 - self.cfg.P_static_frac) * self.P_max_kw[b]
        return f_d * p_dyn / max(self.nominal_cap[b], EPS)

    def power_for_mode(self, b: str, mode: str, hour: float,
                       served_load: float = 0.0) -> float:
        """Load-dependent two-component BS power model.

        P_i^m(load) = P_static_i^m + slope_i^m * load.  The total load is
        local plus reassociated traffic.  Because all configured mode-capacity
        factors are <= 1, feasible served load never exceeds nominal capacity,
        so the original rho clipping is inactive in feasible operation.
        """
        if mode == "O":
            return 0.0
        load = min(self.nominal_cap[b], max(0.0, float(served_load)))
        return (self.mode_static_power_kw(b, mode)
                + self.mode_dynamic_power_slope_kw_per_traffic(b, mode) * load)

    def ho_success(self, dist_m: float, load_ratio: float) -> float:
        p = self.cfg.ho_base
        p *= math.exp(-self.cfg.ho_dist_decay * max(0.0, dist_m))
        p *= max(0.0, 1.0 - self.cfg.ho_load_penalty * min(1.0, max(0.0, load_ratio)))
        return max(0.0, min(1.0, p))

    def transfer_efficiency(self, source: str, receiver: str) -> float:
        """Delivered reassociation fraction shared by online and MILP.

        A fixed conservative handover factor evaluated at full receiver load is
        used to preserve MILP linearity and avoid the former double application
        of handover loss after traffic had already consumed receiver capacity.
        """
        if source == receiver:
            return 1.0
        if receiver not in self.anchor_ids:
            return 0.0
        dist = self.get_distance(source, receiver)
        if dist > self.cfg.emergency_reassoc_max_distance_m:
            return 0.0
        aji = float(self.A.loc[source, receiver])
        if aji <= 0.0:
            return 0.0
        eff = aji * self.ho_success(dist, 1.0)
        if eff < self.cfg.emergency_reassoc_min_success:
            return 0.0
        return max(0.0, min(1.0, eff))


# ----------------------------------------------------------------------
# Battery degradation (rainflow half-cycles + power-law fade)
# ----------------------------------------------------------------------
def rainflow_dods(soc_traj: List[float]) -> List[float]:
    soc = np.asarray(soc_traj, dtype=float)
    if len(soc) < 2:
        return []
    diff = np.diff(soc)
    changes = np.where(np.diff(np.sign(diff)))[0] + 1
    pv_idx = np.concatenate([[0], changes, [len(soc) - 1]])
    pv = soc[pv_idx]
    return [abs(float(pv[i]) - float(pv[i - 1]))
            for i in range(1, len(pv)) if abs(pv[i] - pv[i - 1]) > 0.01]


def capacity_fade(dods: List[float], cfg: SimConfig) -> float:
    if not dods:
        return 0.0
    return cfg.deg_alpha * sum(d ** cfg.deg_beta for d in dods)


# ======================================================================
# ===  MODULE: milp.py
# ======================================================================

def solve_milp_scenario(model: ClusterModel,
                        scenario: pd.Series,
                        ev_avail: Dict[Tuple[str, int], Dict[str, float]],
                        cfg: SimConfig, primary_only=False) -> Dict:
    """Solve one clairvoyant outage scenario with Gurobi.

    The formulation is a true MILP despite load-dependent power.  For each
    BS/mode/time tuple, z[i,m,t] is the amount of delivered traffic served while
    that mode is active.  Consequently:

      power = static_power * y + dynamic_slope * z

    is linear, and z <= C_feasible[i,m] * y enforces the exact fixed-point
    interference capacity.  Battery-side draw, V2G load support, and V2G
    recharge are represented separately, matching the online dispatch order.
    """
    if not _HAVE_GUROBI:
        raise ImportError(
            "Gurobi is required for the offline MILP benchmark. Install gurobipy and "
            "activate a valid Gurobi license. Import error: " + _GUROBI_IMPORT_ERROR
        )

    dt = float(cfg.dt_h)
    s_h = float(scenario["start_hour"])
    dur = float(scenario["duration_h"])
    raw_steps = max(1, int(math.ceil(dur / dt)))
    cap_steps = int(cfg.milp_horizon_cap_steps)
    n_steps = raw_steps if cap_steps <= 0 else min(raw_steps, cap_steps)
    full_horizon = bool(n_steps >= raw_steps)

    I = list(model.bs_ids)
    anchors = list(model.anchor_ids)
    anchor_set = set(anchors)
    modes = list(model.modes_order)
    T = range(n_steps)
    step_dt = {t: max(0.0, min(dt, dur - t * dt)) for t in T}

    hours_abs = [s_h + t * dt for t in T]
    hours = [h % 24.0 for h in hours_abs]
    hour_bucket_abs = [int(math.floor(h)) for h in hours_abs]
    hour_int = [hb % 24 for hb in hour_bucket_abs]
    hour_buckets = sorted(set(hour_bucket_abs))

    L = {(j, t): model.get_resilience_demand(j, hours[t]) for j in I for t in T}
    L_full = {(j, t): model.get_demand(j, hours[t]) for j in I for t in T}
    Cmax = {(i, md): model.max_feasible_load_for_mode(i, md) for i in I for md in modes}
    Pstat = {(i, md): model.mode_static_power_kw(i, md) for i in I for md in modes}
    Pslope = {(i, md): model.mode_dynamic_power_slope_kw_per_traffic(i, md)
              for i in I for md in modes}
    delta = {md: float(model.mode_params[md].get("degradation", 0.0)) for md in modes}

    # ---- numerical scaling of traffic (v4.4) ---------------------------
    # Traffic is O(1e7-1e8) units while the load-dependent power slope is
    # O(1e-8) kW per unit, i.e. coefficients spanning ~16 orders of magnitude.
    # Inside the MILP all traffic quantities (x, z, u, demand, capacity) are
    # expressed in units of TS = peak resilience demand of the scenario, and
    # the power slope is multiplied by TS.  This is an exact change of units:
    # the feasible set and the optimum are unchanged, but the constraint
    # matrix is well conditioned.  Reported values are converted back.
    TS = max(1.0, max((float(v) for v in L.values()), default=1.0),
             max((float(v) for v in Cmax.values()), default=1.0) * 1e-3)
    if not bool(getattr(cfg, "milp_scale_traffic", True)):
        TS = 1.0
    Ls = {k: float(v) / TS for k, v in L.items()}
    Cmaxs = {k: float(v) / TS for k, v in Cmax.items()}
    Pslopes = {k: float(v) * TS for k, v in Pslope.items()}

    Emax = {i: float(model.battery_kwh[i]) for i in I}
    Emin = {i: float(cfg.soc_min * model.battery_kwh[i]) for i in I}
    E0 = {i: float(cfg.initial_soc * model.battery_kwh[i]) for i in I}
    Etarget = {i: float(min(Emax[i], cfg.v2g_recharge_target_soc * Emax[i])) for i in I}

    def ev_E(i, t):
        return float(ev_avail.get((i, hour_int[t]), {}).get("energy", 0.0)) if i in anchor_set else 0.0

    def ev_P(i, t):
        return float(ev_avail.get((i, hour_int[t]), {}).get("power", 0.0)) if i in anchor_set else 0.0

    # x is delivered traffic.  Reassociation pairs use the same conservative
    # delivered-fraction coefficient as the online controller.
    pair_eff: Dict[Tuple[str, str], float] = {}
    for j in I:
        pair_eff[(j, j)] = 1.0
        for i in anchors:
            if i != j:
                eff = model.transfer_efficiency(j, i)
                if eff > 0.0:
                    pair_eff[(j, i)] = eff
    feas_pairs = sorted(pair_eff)
    incoming = {i: [j for j in I if (j, i) in pair_eff] for i in I}
    outgoing = {j: [i for i in I if (j, i) in pair_eff] for j in I}

    mdl = gp.Model(f"cluster_blackout_{int(scenario['scenario_index'])}")
    mdl.Params.OutputFlag = int(cfg.milp_output_flag)
    mdl.Params.TimeLimit = float(cfg.milp_time_limit_s)
    mdl.Params.MIPGap = float(cfg.milp_mip_gap)
    mdl.Params.NumericFocus = int(cfg.milp_numeric_focus)
    mdl.Params.Seed = int(cfg.milp_seed)
    if int(cfg.milp_threads) > 0:
        mdl.Params.Threads = int(cfg.milp_threads)

    y = mdl.addVars(I, modes, T, vtype=GRB.BINARY, name="y")
    z = mdl.addVars(I, modes, T, lb=0.0, vtype=GRB.CONTINUOUS, name="z")
    E = mdl.addVars(I, range(n_steps + 1), lb=0.0, vtype=GRB.CONTINUOUS, name="E")
    bdraw = mdl.addVars(I, T, lb=0.0, vtype=GRB.CONTINUOUS, name="bdraw")
    x = mdl.addVars([(j, i, t) for (j, i) in feas_pairs for t in T],
                    lb=0.0, vtype=GRB.CONTINUOUS, name="x")
    u = mdl.addVars(I, T, lb=0.0, vtype=GRB.CONTINUOUS, name="u")
    vload = mdl.addVars(anchors, T, lb=0.0, vtype=GRB.CONTINUOUS, name="vload")
    vrch = mdl.addVars(anchors, T, lb=0.0, vtype=GRB.CONTINUOUS, name="vrch")
    q_rch = mdl.addVars(anchors, T, vtype=GRB.BINARY, name="q_rch")
    # Remaining aggregate EV-side energy at the start of each absolute hour.
    # This state prevents the same parked-fleet envelope from being replenished
    # automatically at every hour boundary.
    ev_rem = mdl.addVars(anchors, hour_buckets, lb=0.0,
                         vtype=GRB.CONTINUOUS, name="ev_remaining")

    served_volume = gp.quicksum(step_dt[t] * x[j, i, t]
                                for (j, i) in feas_pairs for t in T)
    migrated_volume = gp.quicksum(step_dt[t] * x[j, i, t]
                                  for (j, i) in feas_pairs if j != i for t in T)
    degradation_time = gp.quicksum(step_dt[t] * delta[md] * y[i, md, t]
                                    for i in I for md in modes for t in T)
    v2g_raw_energy = gp.quicksum(vload[i, t] + vrch[i, t] for i in anchors for t in T)
    if primary_only:
        mdl.setObjective(served_volume, GRB.MAXIMIZE)
    elif cfg.milp_lexicographic:
        # Hierarchical objectives make the benchmark a genuine maximum-service
        # upper bound. Secondary preferences can never trade away served traffic.
        mdl.ModelSense = GRB.MAXIMIZE
        mdl.setObjectiveN(served_volume, index=0, priority=4, weight=1.0,
                          abstol=1e-8, reltol=0.0, name="max_served")
        mdl.setObjectiveN(-migrated_volume, index=1, priority=3, weight=1.0,
                          abstol=1e-8, reltol=0.0, name="min_migration")
        mdl.setObjectiveN(-degradation_time, index=2, priority=2, weight=1.0,
                          abstol=1e-8, reltol=0.0, name="min_degradation")
        mdl.setObjectiveN(-v2g_raw_energy, index=3, priority=1, weight=1.0,
                          abstol=1e-8, reltol=0.0, name="min_v2g")
    else:
        mdl.setObjective(cfg.milp_Cu * TS * served_volume
                         - cfg.milp_Cx * TS * migrated_volume
                         - cfg.milp_Cd * degradation_time
                         - cfg.milp_Cv * v2g_raw_energy,
                         GRB.MAXIMIZE)

    for i in I:
        mdl.addConstr(E[i, 0] == E0[i], name=f"E0_{i}")
        for t in T:
            mdl.addConstr(gp.quicksum(y[i, md, t] for md in modes) == 1,
                          name=f"one_mode_{i}_{t}")
            for md in modes:
                mdl.addConstr(z[i, md, t] <= Cmaxs[(i, md)] * y[i, md, t],
                              name=f"mode_load_{i}_{md}_{t}")

            served_by_i = gp.quicksum(x[j, i, t] for j in incoming[i])
            mdl.addConstr(served_by_i == gp.quicksum(z[i, md, t] for md in modes),
                          name=f"load_link_{i}_{t}")

            radio_bus_energy = step_dt[t] * gp.quicksum(
                Pstat[(i, md)] * y[i, md, t] + Pslopes[(i, md)] * z[i, md, t]
                for md in modes
            )
            vload_eff = cfg.eta_v2g * vload[i, t] if i in anchor_set else 0.0
            mdl.addConstr(cfg.eta_dis * bdraw[i, t] + vload_eff == radio_bus_energy,
                          name=f"bus_energy_{i}_{t}")
            # No same-slot borrowing from future recharge.
            mdl.addConstr(bdraw[i, t] <= E[i, t] - Emin[i],
                          name=f"battery_available_{i}_{t}")
            vrch_eff = cfg.eta_v2g * vrch[i, t] if i in anchor_set else 0.0
            mdl.addConstr(E[i, t + 1] == E[i, t] - bdraw[i, t] + vrch_eff,
                          name=f"battery_dyn_{i}_{t}")
            mdl.addConstr(E[i, t + 1] >= Emin[i], name=f"Emin_{i}_{t}")
            mdl.addConstr(E[i, t + 1] <= Emax[i], name=f"Emax_{i}_{t}")
            # Stationary-battery power limits (C-rates), same as online.
            dcap = model.battery_discharge_cap_kwh(i, step_dt[t])
            if np.isfinite(dcap):
                mdl.addConstr(bdraw[i, t] <= dcap, name=f"bdis_pow_{i}_{t}")
            ccap = model.battery_charge_cap_kwh(i, step_dt[t])
            if i in anchor_set and np.isfinite(ccap):
                mdl.addConstr(cfg.eta_v2g * vrch[i, t] <= ccap,
                              name=f"bch_pow_{i}_{t}")

    for t in T:
        for j in I:
            mdl.addConstr(gp.quicksum(x[j, i, t] for i in outgoing[j]) + u[j, t] == Ls[(j, t)],
                          name=f"demand_{j}_{t}")
            for i in outgoing[j]:
                mdl.addConstr(x[j, i, t] <= pair_eff[(j, i)] * Ls[(j, t)],
                              name=f"pair_{j}_{i}_{t}")

        for i in anchors:
            slot_power_energy = max(0.0, ev_P(i, t) * step_dt[t])
            slot_energy = max(0.0, ev_E(i, t))
            mdl.addConstr(vload[i, t] + vrch[i, t] <= slot_power_energy,
                          name=f"vpower_{i}_{t}")
            mdl.addConstr(vload[i, t] + vrch[i, t] <= slot_energy,
                          name=f"vslot_{i}_{t}")

            # Recharge is optional. q_rch=0 disables it; q_rch=1 caps the
            # post-recharge battery state at the configured target. The
            # separate pre-recharge eligibility inequality is redundant:
            # post-target + nonnegative recharge already implies it.
            big_m = max(0.0, Emax[i] - Etarget[i])
            e_pre = E[i, t] - bdraw[i, t]
            mdl.addConstr(vrch[i, t] <= min(slot_power_energy, slot_energy) * q_rch[i, t],
                          name=f"rch_switch_{i}_{t}")
            mdl.addConstr(e_pre + cfg.eta_v2g * vrch[i, t]
                          <= Etarget[i] + big_m * (1 - q_rch[i, t]),
                          name=f"rch_target_{i}_{t}")

    # Aggregate EV-energy continuity across hourly availability envelopes.
    # A positive envelope increment is treated as conservative new-arrival
    # energy.  A decrease can only remove energy, never replenish previously
    # discharged vehicles.  The same rule is used by the online simulator.
    for i in anchors:
        for k, hb in enumerate(hour_buckets):
            ts = [t for t in T if hour_bucket_abs[t] == hb]
            use_h = gp.quicksum(vload[i, t] + vrch[i, t] for t in ts)
            envelope_h = max(
                0.0,
                float(ev_avail.get((i, hb % 24), {}).get("energy", 0.0)),
            )
            mdl.addConstr(use_h <= ev_rem[i, hb],
                          name=f"ev_use_{i}_{hb}")
            mdl.addConstr(ev_rem[i, hb] <= envelope_h,
                          name=f"ev_envelope_{i}_{hb}")
            if k == 0:
                mdl.addConstr(ev_rem[i, hb] == envelope_h,
                              name=f"ev_initial_{i}_{hb}")
            else:
                prev_hb = hour_buckets[k - 1]
                prev_ts = [t for t in T if hour_bucket_abs[t] == prev_hb]
                prev_use = gp.quicksum(
                    vload[i, t] + vrch[i, t] for t in prev_ts
                )
                prev_envelope = max(
                    0.0,
                    float(ev_avail.get((i, prev_hb % 24), {}).get("energy", 0.0)),
                )
                new_arrival_energy = max(0.0, envelope_h - prev_envelope)
                mdl.addConstr(
                    ev_rem[i, hb]
                    <= ev_rem[i, prev_hb] - prev_use + new_arrival_energy,
                    name=f"ev_continuity_{i}_{hb}",
                )

    # Record incumbent and best bound of the PRIMARY (served-traffic)
    # objective during the first lexicographic pass.  For a time-limited
    # solve this gives a valid upper bound on the full-information MTR.
    primary_cb = {"pass": 0, "bound": float("nan"), "incumbent": float("nan"),
                  "pass_done": False, "callback_ok": True}

    def _primary_bound_cb(cb_model, where):
        try:
            if where == GRB.Callback.MULTIOBJ:
                cnt = int(cb_model.cbGet(GRB.Callback.MULTIOBJ_OBJCNT))
                primary_cb["pass"] = cnt
                if cnt >= 1:
                    primary_cb["pass_done"] = True
            elif where == GRB.Callback.MIP and primary_cb["pass"] == 0:
                primary_cb["bound"] = float(cb_model.cbGet(GRB.Callback.MIP_OBJBND))
                primary_cb["incumbent"] = float(cb_model.cbGet(GRB.Callback.MIP_OBJBST))
        except Exception:
            primary_cb["callback_ok"] = False

    if primary_only:
        try:
            mdl.optimize()
            total = sum(L[j,t]*step_dt[t] for j in I for t in T)
            ub = float(mdl.ObjBound)*TS/total if total > EPS else 1.0
            incumbent = float(mdl.ObjVal)*TS/total if mdl.SolCount and total > EPS else None
            feasible = bool(mdl.SolCount and mdl.ConstrVio <= cfg.milp_cert_feas_tol
                            and mdl.BoundVio <= cfg.milp_cert_feas_tol and mdl.IntVio <= cfg.milp_cert_int_tol)
            valid = full_horizon and math.isfinite(ub) and mdl.Status in (GRB.OPTIMAL, GRB.TIME_LIMIT)
            return dict(scenario_index=int(scenario['scenario_index']), scenario_id=str(scenario['scenario_id']),
                        status_code=int(mdl.Status), source='primary_only_gurobi_ObjBound',
                        upper_bound=min(1.,max(0.,ub)) if valid else 1.,
                        incumbent=incumbent if feasible else None, raw_obj_bound_mtr=ub if math.isfinite(ub) else None,
                        solver_gap=float(mdl.MIPGap) if mdl.SolCount and math.isfinite(mdl.MIPGap) else None,
                        runtime_s=float(mdl.Runtime), full_horizon=full_horizon, feasible_incumbent=feasible,
                        valid_solver_bound=valid, demand_h=total,
                        constraint_violation=float(mdl.ConstrVio) if mdl.SolCount else None,
                        bound_violation=float(mdl.BoundVio) if mdl.SolCount else None,
                        integrality_violation=float(mdl.IntVio) if mdl.SolCount else None)
        finally:
            mdl.dispose()
    if cfg.milp_lexicographic:
        mdl.optimize(_primary_bound_cb)
    else:
        mdl.optimize()

    status_map = {
        GRB.OPTIMAL: "Optimal",
        GRB.TIME_LIMIT: "TimeLimit",
        GRB.INFEASIBLE: "Infeasible",
        GRB.INF_OR_UNBD: "InfOrUnbd",
        GRB.UNBOUNDED: "Unbounded",
        GRB.INTERRUPTED: "Interrupted",
        GRB.NUMERIC: "Numeric",
        GRB.SUBOPTIMAL: "Suboptimal",
    }
    status = status_map.get(mdl.Status, f"Status{mdl.Status}")
    has_incumbent = bool(mdl.SolCount > 0)
    if not has_incumbent:
        raise RuntimeError(
            f"Gurobi returned no feasible incumbent for scenario {scenario['scenario_id']}: {status}"
        )

    def val(var):
        return float(var.X)

    def tval(var):
        """Traffic variable in physical units."""
        return TS * float(var.X)

    tot_demand_h = tot_served_h = tot_unserved_h = tot_mig_h = 0.0
    tot_full_demand_h = 0.0
    bs_demand_h = {j: 0.0 for j in I}
    bs_served_h = {j: 0.0 for j in I}
    tot_v2g_raw = tot_v2g_eff = tot_bat = 0.0
    soc_traj = {i: [cfg.initial_soc] for i in anchors}
    cum_served = cum_demand = 0.0
    first_below_target = first_below_critical = first_below_severe = None

    for t in T:
        step_demand = sum(L[(j, t)] for j in I)
        step_full_demand = sum(L_full[(j, t)] for j in I)
        step_served = sum(tval(x[j, i, t]) for (j, i) in feas_pairs)
        step_unserved = sum(tval(u[j, t]) for j in I)
        step_mig = sum(tval(x[j, i, t]) for (j, i) in feas_pairs if j != i)
        step_v2g_raw = sum(val(vload[i, t]) + val(vrch[i, t]) for i in anchors)
        step_bat = sum(val(bdraw[i, t]) for i in I)

        sd = step_dt[t]
        tot_demand_h += step_demand * sd
        tot_full_demand_h += step_full_demand * sd
        tot_served_h += step_served * sd
        tot_unserved_h += step_unserved * sd
        tot_mig_h += step_mig * sd
        for j in I:
            bs_demand_h[j] += float(L[(j, t)]) * sd
            bs_served_h[j] += sum(tval(x[j, i, t]) for i in outgoing[j]) * sd
        tot_v2g_raw += step_v2g_raw
        tot_v2g_eff += cfg.eta_v2g * step_v2g_raw
        tot_bat += step_bat
        for i in anchors:
            soc_traj[i].append(safe_div(val(E[i, t + 1]), Emax[i]))

        cum_served += step_served * sd
        cum_demand += step_demand * sd
        cum_ratio = safe_div(cum_served, cum_demand, 1.0)
        elapsed = t * dt + step_dt[t]
        if first_below_target is None and cum_ratio < cfg.target_qos:
            first_below_target = elapsed
        if first_below_critical is None and cum_ratio < cfg.qos_critical:
            first_below_critical = elapsed
        if first_below_severe is None and cum_ratio < cfg.qos_severe:
            first_below_severe = elapsed

    qos = min(1.0, max(0.0, safe_div(tot_served_h, tot_demand_h, 1.0)))
    per_bs_mtr = np.asarray([
        safe_div(bs_served_h[j], bs_demand_h[j], 1.0) for j in I
    ], dtype=float)
    per_bs_mtr = np.clip(per_bs_mtr, 0.0, 1.0)
    jain_bs_mtr = safe_div(float(per_bs_mtr.sum() ** 2),
                           float(len(per_bs_mtr) * np.square(per_bs_mtr).sum()),
                           1.0)
    deg_cost = sum(capacity_fade(rainflow_dods(soc_traj[i]), cfg)
                   * cfg.batt_replace_eur_kwh * Emax[i] for i in anchors)
    ens_cost = (tot_demand_h - tot_served_h) * cfg.voll_eur_per_unit
    v2g_cost = tot_v2g_raw * cfg.v2g_cost_eur_kwh
    mig_cost = tot_mig_h * cfg.mig_cost_eur_unit
    active_anchor_per_step = [sum(1.0 - val(y[i, "O", t]) for i in anchors) for t in T]
    mean_active_anchors = (sum(step_dt[t] * active_anchor_per_step[t] for t in T)
                           / max(sum(step_dt.values()), EPS)) if active_anchor_per_step else 0.0

    try:
        mip_gap = float(mdl.MIPGap) if has_incumbent and mdl.IsMIP else 0.0
    except Exception:
        # Gurobi may not expose a single aggregate MIPGap after a hierarchical
        # multi-objective solve. OPTIMAL status still certifies every priority.
        mip_gap = 0.0 if status == "Optimal" else float("nan")
    try:
        obj_bound = float(mdl.ObjBound) if has_incumbent else float("nan")
    except Exception:
        obj_bound = float("nan")
    try:
        objective = float(mdl.ObjVal) if has_incumbent else float("nan")
    except Exception:
        objective = float(served_volume.getValue())
    if cfg.milp_lexicographic:
        # The reported (primary) objective is the served volume: back to
        # physical traffic units.
        obj_bound = obj_bound * TS if np.isfinite(obj_bound) else obj_bound
        objective = objective * TS if np.isfinite(objective) else objective
    try:
        constr_vio = float(mdl.ConstrVio)
        bound_vio = float(mdl.BoundVio)
        int_vio = float(mdl.IntVio)
    except Exception:
        constr_vio = bound_vio = int_vio = float("nan")

    cert_gap_tol = max(1.0e-6, float(cfg.milp_mip_gap) + 1.0e-9)
    cert_status_ok = status == "Optimal"
    cert_horizon_ok = bool(full_horizon)
    cert_gap_ok = bool(np.isfinite(mip_gap) and mip_gap <= cert_gap_tol)
    cert_constr_ok = bool(
        np.isfinite(constr_vio)
        and constr_vio <= float(cfg.milp_cert_feas_tol)
    )
    cert_bound_ok = bool(
        np.isfinite(bound_vio)
        and bound_vio <= float(cfg.milp_cert_feas_tol)
    )
    cert_int_ok = bool(
        np.isfinite(int_vio)
        and int_vio <= float(cfg.milp_cert_int_tol)
    )
    cert_reasons: List[str] = []
    if not cert_status_ok:
        cert_reasons.append(f"solver_status={status}")
    if not cert_horizon_ok:
        cert_reasons.append("horizon_capped")
    if not cert_gap_ok:
        cert_reasons.append("relative_gap_above_tolerance_or_missing")
    if not cert_constr_ok:
        cert_reasons.append("constraint_residual_above_tolerance_or_missing")
    if not cert_bound_ok:
        cert_reasons.append("bound_residual_above_tolerance_or_missing")
    if not cert_int_ok:
        cert_reasons.append("integrality_residual_above_tolerance_or_missing")
    milp_certified = bool(
        cert_status_ok
        and cert_horizon_ok
        and cert_gap_ok
        and cert_constr_ok
        and cert_bound_ok
        and cert_int_ok
    )
    cert_reason = "certified" if milp_certified else "|".join(cert_reasons)

    # ---- primary-objective (served traffic) bound ------------------------
    # Preferred source: Gurobi's per-pass attributes (ObjPassN*, Gurobi >= 11).
    # Fallback: the bound recorded by the callback during the first pass.
    primary_value = TS * float(served_volume.getValue())
    pass_status = "unavailable"
    pass_bound = float("nan")
    pass_gap = float("nan")
    primary_source = "callback"
    if cfg.milp_lexicographic:
        try:
            if int(mdl.NumObjPasses) >= 1:
                mdl.Params.ObjPassNumber = 0
                ps_code = int(mdl.ObjPassNStatus)
                pass_status = status_map.get(ps_code, f"Status{ps_code}")
                pass_bound = TS * float(mdl.ObjPassNObjBound)
                try:
                    pass_gap = float(mdl.ObjPassNMIPGap)
                except Exception:
                    pass_gap = float("nan")
                primary_source = "ObjPassN"
        except Exception:
            primary_source = "callback"
    if primary_source == "ObjPassN":
        primary_done = pass_status == "Optimal"
    else:
        # Without per-pass status, only an overall Optimal status proves the
        # primary pass finished; MULTIOBJ_OBJCNT also advances after a
        # time-limited pass and is therefore not used as proof.
        primary_done = status == "Optimal"
    if not cfg.milp_lexicographic:
        primary_done = status == "Optimal"
    # Genuine first-objective bound, never substitute the incumbent.
    raw_primary_bound = float("nan")
    if cfg.milp_lexicographic:
        if primary_source == "ObjPassN" and np.isfinite(pass_bound):
            raw_primary_bound = pass_bound
        elif primary_cb["callback_ok"] and np.isfinite(primary_cb["bound"]):
            raw_primary_bound = TS * primary_cb["bound"]
            primary_source = "callback"
    # A callback can emit solver infinity sentinels. Fall back to the
    # analytical bound rather than assigning a fictitious exact optimum.
    primary_bound = raw_primary_bound
    if np.isfinite(primary_bound) and primary_bound >= -EPS and primary_bound < 1e90:
        primary_rel_gap = safe_div(primary_bound - primary_value,
                                   max(abs(primary_bound), EPS), 0.0)
        mtr_upper = min(1.0, safe_div(primary_bound, tot_demand_h, 1.0))
    else:
        primary_source = "analytical_MTR_le_1"
        primary_bound = float(tot_demand_h)
        primary_rel_gap = safe_div(primary_bound - primary_value, max(abs(primary_bound), EPS), 0.0)
        mtr_upper = 1.0
    if not full_horizon:
        # A bound over a capped horizon is not a bound for the full outage.
        mtr_upper = 1.0
    if status == "Optimal":
        termination = "optimal"
    elif status == "TimeLimit":
        termination = ("time_limit_in_secondary_objectives" if primary_done
                       else "time_limit_in_primary_objective")
    else:
        termination = f"status_{status}"
    primary_certified = bool(
        primary_done and cert_horizon_ok and cert_constr_ok
        and cert_bound_ok and cert_int_ok)

    return {
        "scenario_id": str(scenario["scenario_id"]),
        "scenario_index": int(scenario["scenario_index"]),
        "policy": "milp_clairvoyant",
        "start_hour": s_h,
        "duration_h": dur,
        "is_hilf": bool(scenario.get("is_hilf", False)),
        "is_stress_hilf": bool(scenario.get("is_stress_hilf", False)),
        "scenario_class": str(scenario.get("scenario_class", "regular")),
        "qos": qos,  # backward-compatible column name
        "managed_traffic_ratio": qos,
        "served_traffic_ratio": qos,
        "critical_qos": qos,
        "full_traffic_equivalent_qos": safe_div(tot_served_h, tot_full_demand_h, 1.0),
        "critical_slice_fraction": float(cfg.critical_slice_fraction),
        "loss_ratio": 1.0 - qos,
        "worst_bs_mtr": float(np.min(per_bs_mtr)) if per_bs_mtr.size else 1.0,
        "p10_bs_mtr": float(np.percentile(per_bs_mtr, 10)) if per_bs_mtr.size else 1.0,
        "jain_bs_mtr": float(jain_bs_mtr),
        "demand_h": tot_demand_h,
        "full_demand_h": tot_full_demand_h,
        "served_h": tot_served_h,
        "unserved_h": tot_unserved_h,
        "migrated_h": tot_mig_h,
        "migration_share": safe_div(tot_mig_h, tot_demand_h),
        "v2g_kwh": tot_v2g_eff,
        "v2g_effective_kwh": tot_v2g_eff,
        "v2g_raw_kwh": tot_v2g_raw,
        "bat_kwh": tot_bat,
        "unserved_traffic_h": (tot_demand_h - tot_served_h),
        "ens_kwh": (tot_demand_h - tot_served_h),  # deprecated alias; not electrical energy
        "energy_shortage_kwh": 0.0,
        "survival_target_h": dur if first_below_target is None else float(first_below_target),
        "survival_critical_h": dur if first_below_critical is None else float(first_below_critical),
        "survival_severe_h": dur if first_below_severe is None else float(first_below_severe),
        "mean_active_anchors": float(mean_active_anchors),
        "total_cost_eur": ens_cost + v2g_cost + mig_cost + deg_cost,
        "ens_cost_eur": ens_cost,
        "v2g_cost_eur": v2g_cost,
        "mig_cost_eur": mig_cost,
        "deg_cost_eur": deg_cost,
        "milp_solver": "Gurobi",
        "milp_status": status,
        "milp_objective": objective,
        "milp_objective_bound": obj_bound,
        "milp_primary_served_volume": TS * float(served_volume.getValue()),
        "milp_secondary_migrated_volume": TS * float(migrated_volume.getValue()),
        "milp_traffic_scale": float(TS),
        "milp_secondary_degradation_time": float(degradation_time.getValue()),
        "milp_secondary_v2g_raw_energy": float(v2g_raw_energy.getValue()),
        "milp_relative_gap": mip_gap,
        "milp_constraint_violation": constr_vio,
        "milp_bound_violation": bound_vio,
        "milp_integrality_violation": int_vio,
        "milp_runtime_s": float(mdl.Runtime),
        "milp_node_count": float(mdl.NodeCount),
        "milp_solution_count": int(mdl.SolCount),
        "milp_n_steps": int(n_steps),
        "milp_raw_steps": int(raw_steps),
        "milp_full_horizon": full_horizon,
        "milp_gap_valid": milp_certified,
        "milp_certified": milp_certified,
        "milp_certification_reason": cert_reason,
        "milp_termination_reason": termination,
        "milp_primary_pass_completed": bool(primary_done),
        "milp_primary_certified": primary_certified,
        "milp_primary_incumbent_volume": primary_value,
        "milp_primary_bound_volume": float(primary_bound),
        "milp_primary_relative_gap": float(primary_rel_gap),
        "milp_mtr_upper_bound": float(mtr_upper),
        "milp_primary_bound_callback_ok": bool(primary_cb["callback_ok"]),
        "milp_primary_bound_source": primary_source,
        "milp_primary_pass_status": pass_status,
        "milp_primary_pass_mip_gap": float(pass_gap),
        "milp_batt_charge_c_rate": float(cfg.batt_charge_c_rate),
        "milp_batt_discharge_c_rate": float(cfg.batt_discharge_c_rate),
        "milp_cert_status_ok": cert_status_ok,
        "milp_cert_horizon_ok": cert_horizon_ok,
        "milp_cert_gap_ok": cert_gap_ok,
        "milp_cert_constraint_ok": cert_constr_ok,
        "milp_cert_bound_ok": cert_bound_ok,
        "milp_cert_integrality_ok": cert_int_ok,
        "milp_cert_relative_gap_tol": cert_gap_tol,
        "milp_cert_feasibility_tol": float(cfg.milp_cert_feas_tol),
        "milp_cert_integrality_tol": float(cfg.milp_cert_int_tol),
        "milp_lexicographic": bool(cfg.milp_lexicographic),
        "milp_load_dependent_energy": True,
        "milp_exact_interference_envelope": True,
        "plan_kind": "milp",
    }


# ======================================================================
# ===  MODULE: controllers.py
# ======================================================================

# ----------------------------------------------------------------------
def _select_mode_by_soc(model: ClusterModel, soc: float, is_anchor: bool,
                        cfg: SimConfig) -> str:
    """Baseline SoC-threshold mode rule (independent / static policies)."""
    relax = cfg.anchor_relax if is_anchor else 1.0
    if soc >= cfg.theta_N * relax:
        return "N"
    if soc >= cfg.theta_C1 * relax:
        return "C1"
    if soc >= cfg.theta_C2 * relax:
        return "C2"
    if soc >= cfg.theta_S * relax:
        return "S"
    return "O"


class ClusterSimulator:
    """Runs all online policies (everything except the MILP)."""

    def __init__(self, model: ClusterModel, cfg: SimConfig):
        self.m = model
        self.cfg = cfg
        # Prior-only outage samples used by the online Lyapunov controller.
        # They are not the realised Monte Carlo scenarios.  The headline
        # controller does not use them; they are retained only for the
        # conditional-prior sensitivity variants.
        n_prior = int(max(1000, cfg.lyap_prior_sample_size))
        self._duration_prior = (OutageModel(cfg).generate(n_prior, cfg.seed + 9101)["duration_h"].to_numpy(float)
                                * float(cfg.lyap_prior_duration_scale))

    def _online_residual_horizon(self, elapsed_h: float) -> float:
        """Return the online energy-rationing horizon from prior information.

        The controller may know that the outage has survived up to elapsed_h,
        but it must not know the realised final duration.  Conditional rules
        therefore use only samples with D > elapsed_h and compute a residual
        mean or quantile.  The fixed rule is retained only for sensitivity.
        """
        cfg = self.cfg
        if cfg.lyap_budget_rule == "fixed":
            return max(cfg.dt_h, float(cfg.lyap_budget_horizon_h))

        elapsed_h = max(0.0, float(elapsed_h))
        residual = self._duration_prior[self._duration_prior > elapsed_h + EPS] - elapsed_h
        if residual.size == 0:
            return cfg.dt_h
        if cfg.lyap_budget_rule == "conditional_mean":
            h = float(np.mean(residual))
        else:
            h = float(np.quantile(residual, cfg.lyap_residual_quantile))
        return max(cfg.dt_h, h)

    def _lyapunov_budget(self, battery: Dict[str, float], elapsed_h: float) -> Tuple[Dict[str, float], float]:
        """Per-BS online battery budget in kW for the next slot."""
        m, cfg = self.m, self.cfg
        if cfg.lyap_budget_rule == "fixed_autonomy":
            budget = {}
            for b in m.bs_ids:
                usable_total = max(0.0, (cfg.initial_soc - cfg.soc_min) * m.battery_kwh[b])
                budget[b] = usable_total / max(cfg.lyap_budget_horizon_h, EPS)
            return budget, float(cfg.lyap_budget_horizon_h)

        horizon_h = self._online_residual_horizon(elapsed_h)
        budget = {}
        for b in m.bs_ids:
            usable_now = max(0.0, battery[b] - cfg.soc_min * m.battery_kwh[b])
            budget[b] = usable_now / max(horizon_h, EPS)
        return budget, horizon_h

    # ------------------------------------------------------------------
    def simulate_scenario(self, scenario: pd.Series, policy: Policy,
                          ev_avail: Dict[Tuple[str, int], Dict[str, float]],
                          fleet_schedule=None
                          ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
        m, cfg = self.m, self.cfg
        dt = cfg.dt_h
        s_h = float(scenario["start_hour"])
        dur = float(scenario["duration_h"])
        s_idx = int(scenario["scenario_index"])
        s_id = str(scenario["scenario_id"])
        n_steps = int(math.ceil(dur / dt))

        # WHOLE-CLUSTER OUTAGE: every BS loses grid power (paper Eq. 25).
        battery = {b: cfg.initial_soc * m.battery_kwh[b] for b in m.bs_ids}
        # `ev_envelope` is immutable. `ev_remaining` carries the aggregate
        # EV-side energy state across hour boundaries so a persistent parked
        # fleet is not assigned a fresh battery surplus every hour.  Only a
        # positive change in the hourly envelope is admitted as conservative
        # new-arrival energy; a lower envelope removes unavailable energy.
        ev_envelope = deepcopy(ev_avail)
        ev = deepcopy(ev_avail)
        current_ev_hour_abs = int(math.floor(s_h))
        ev_remaining = {
            b: max(
                0.0,
                float(ev_envelope.get(
                    (b, current_ev_hour_abs % 24), {}
                ).get("energy", 0.0)),
            )
            for b in m.anchor_ids
        }

        physical_fleet = fleet_schedule is not None
        vehicle_state = {b: {} for b in m.anchor_ids}
        vehicle_previous = {b: {} for b in m.anchor_ids}
        vehicle_checks = 0
        vehicle_violations = 0
        vehicle_max_residual = 0.0
        vehicle_ledger = []
        individual_ledger = []
        def vehicle_check(residual):
            nonlocal vehicle_checks, vehicle_violations, vehicle_max_residual
            residual = float(residual)
            if not math.isfinite(residual): residual = float('inf')
            vehicle_checks += 1
            vehicle_violations += int(residual > cfg.audit_tol)
            vehicle_max_residual = max(vehicle_max_residual, residual)
        if physical_fleet:
            for b in m.anchor_ids:
                vehicle_state[b] = dict(fleet_schedule[b, current_ev_hour_abs])
                vehicle_previous[b] = dict(vehicle_state[b])
                ev_remaining[b] = sum(vehicle_state[b].values())
        Z = {b: 0.0 for b in m.bs_ids}                              # virtual queue
        self._cur_scenario_index = s_idx
        audit_acc = self._new_audit_accumulator()
        # Independent ledger: snapshots of actual states, not planned states.
        for b in m.bs_ids:
            self._audit_record(audit_acc, "battery_initial_state",
                               abs(battery[b] - cfg.initial_soc * m.battery_kwh[b]))
        for b in m.anchor_ids:
            initial_envelope = float(ev_envelope.get(
                (b, current_ev_hour_abs % 24), {}).get("energy", 0.0))
            self._audit_record(audit_acc, "ev_initial_state",
                               abs(ev_remaining[b] - max(0.0, initial_envelope)))
        previous_battery_post = dict(battery)
        previous_ev_post = dict(ev_remaining)
        max_charge_c = 0.0
        max_discharge_c = 0.0
        n_charge_binding = 0
        n_discharge_binding = 0
        ev_new_arrival_step = {b: 0.0 for b in m.anchor_ids}

        soc_traj = {b: [cfg.initial_soc] for b in m.anchor_ids}
        cumul = {k: 0.0 for k in ["demand", "full_demand", "served", "unserved", "migrated",
                                  "migrated_from_off", "v2g", "bat", "ens"]}
        bs_cumul_demand = {b: 0.0 for b in m.bs_ids}
        bs_cumul_served = {b: 0.0 for b in m.bs_ids}
        first_t = {"target": None, "critical": None, "severe": None}
        ts_rows: List[Dict] = []
        bs_rows: List[Dict] = []

        for step in range(n_steps):
            elapsed = step * dt
            if elapsed >= dur - EPS:
                break
            adt = min(dt, dur - elapsed)
            # Online policies do not know the restoration instant.  They plan
            # every action over the configured control interval; only the
            # realised dispatch/integration is truncated when grid service
            # actually returns during the final interval.
            decision_dt = dt
            elapsed_end = elapsed + adt
            hour_abs = s_h + elapsed
            hour = hour_abs % 24.0
            hour_bucket_abs = int(math.floor(hour_abs))
            hi = hour_bucket_abs % 24
            self._cur_step = step
            ev_new_arrival_step = {b: 0.0 for b in m.anchor_ids}

            # Reconstruct the expected pre-slot EV state independently from the
            # preceding post-slot snapshot and the immutable envelope.
            if physical_fleet:
                expected_ev_pre = {}
                for b in m.anchor_ids:
                    old = vehicle_previous[b]
                    members = fleet_schedule[b, hour_bucket_abs]
                    expected_ev_pre[b] = sum(old.get(k, e) for k,e in members.items())
                    # Members that remain retain their actual energy; departed members disappear.
                    vehicle_state[b] = {k: vehicle_state[b].get(k,e) for k,e in members.items()}
                    ev_remaining[b] = sum(vehicle_state[b].values())
                    ev_new_arrival_step[b] = sum(e for k,e in members.items() if k not in old)
                    vehicle_check(abs(ev_remaining[b] - expected_ev_pre[b]))
                    vehicle_check(float(set(vehicle_state[b]) != set(members)))
                    for k,e in vehicle_state[b].items():
                        vehicle_check(abs(e - old.get(k,members[k])))
                        vehicle_check(max(-e,e-members[k]))
                current_ev_hour_abs = hour_bucket_abs
            else:
                expected_ev_pre = dict(previous_ev_post)
                for abs_h in range(current_ev_hour_abs + 1, hour_bucket_abs + 1):
                    for b in m.anchor_ids:
                        old_e = max(0.0, float(ev_envelope.get(
                            (b, (abs_h - 1) % 24), {}).get("energy", 0.0)))
                        new_e = max(0.0, float(ev_envelope.get(
                            (b, abs_h % 24), {}).get("energy", 0.0)))
                        expected_ev_pre[b] = min(new_e, max(0.0, expected_ev_pre[b])
                                                   + max(0.0, new_e - old_e))
                while current_ev_hour_abs < hour_bucket_abs:
                    prev_hi = current_ev_hour_abs % 24
                    next_abs = current_ev_hour_abs + 1
                    next_hi = next_abs % 24
                    for b in m.anchor_ids:
                        prev_envelope = max(
                            0.0,
                            float(ev_envelope.get((b, prev_hi), {}).get(
                                "energy", 0.0
                            )),
                        )
                        next_envelope = max(
                            0.0,
                            float(ev_envelope.get((b, next_hi), {}).get(
                                "energy", 0.0
                            )),
                        )
                        new_arrival_energy = max(
                            0.0, next_envelope - prev_envelope
                        )
                        ev_new_arrival_step[b] += new_arrival_energy
                        ev_remaining[b] = min(
                            next_envelope,
                            max(0.0, ev_remaining[b]) + new_arrival_energy,
                        )
                    current_ev_hour_abs = next_abs

            # Present the current aggregate state through the existing
            # controller interface; power and count metadata remain the
            # immutable values sampled for this hour.
            for b in m.anchor_ids:
                current_state = deepcopy(ev_envelope.get((b, hi), {}))
                current_state["energy"] = max(0.0, ev_remaining[b])
                if physical_fleet:
                    # Equivalent power cap for the full planned interval. Conservative
                    # if power returns mid-slot; never use the future restoration time.
                    current_state['power'] = sum(min(e, cfg.ev_power_per_vehicle_kw*dt)
                                                 for e in vehicle_state[b].values()) / dt
                ev[(b, hi)] = current_state
            ev_state_pre = {b: float(ev_remaining[b]) for b in m.anchor_ids}
            battery_state_pre = dict(battery)
            for b in m.bs_ids:
                self._audit_record(audit_acc, "battery_state_continuity",
                                   abs(battery_state_pre[b] - previous_battery_post[b]))
            for b in m.anchor_ids:
                self._audit_record(audit_acc, "ev_period_transition",
                                   abs(ev_state_pre[b] - expected_ev_pre[b]))
            ev_envelope_now = {
                b: max(0.0, float(ev_envelope.get((b, hi), {}).get("energy", 0.0)))
                for b in m.anchor_ids
            }
            full_demand = {b: m.get_demand(b, hour) for b in m.bs_ids}
            demand = {b: m.get_resilience_demand(b, hour) for b in m.bs_ids}
            budget, budget_h = self._lyapunov_budget(battery, elapsed)

            # ----- V2G-coupled anchors --------------------------------
            # These anchors have EV energy and charger power available in the
            # current hour.  This set is used only for V2G dispatch and for
            # energy-feasibility in mode selection.  The set of radio receivers
            # is computed after mode selection from mode != O and residual
            # capacity, because an anchor can serve reassociated traffic using
            # battery energy charged by earlier V2G slots.
            v2g_available_anchors = []
            act_anchors = []
            if policy.use_v2g:
                for b in m.anchor_ids:
                    e = float(ev.get((b, hi), {}).get("energy", 0.0))
                    p = float(ev.get((b, hi), {}).get("power", 0.0))
                    if e > EPS and p > EPS:
                        v2g_available_anchors.append(b)
                        act_anchors.append(b)

            # ----- mode selection -------------------------------------
            mode = self._select_modes(policy, battery, ev, Z, budget,
                                       demand, hour, hi, decision_dt, act_anchors)

            # ----- local service --------------------------------------
            served_local = {}
            active_set = set(act_anchors)
            for b in m.bs_ids:
                cap_slot = self._slot_energy_load_cap(
                    b, mode[b], battery, ev, hour, hi, decision_dt,
                    b in active_set)
                served_local[b] = min(demand[b], cap_slot)

            # A receiver anchor is radio-active if it is not in mode O and
            # has residual capacity.  It does NOT need current EV availability:
            # it may operate on battery energy charged by earlier V2G slots.
            receiver_anchors = []
            for b in m.anchor_ids:
                if mode[b] == "O":
                    continue
                total_cap_b = self._slot_energy_load_cap(
                    b, mode[b], battery, ev, hour, hi, decision_dt,
                    b in active_set)
                residual_b = max(0.0, total_cap_b - served_local[b])
                if residual_b > EPS:
                    receiver_anchors.append(b)

            # ----- migration plan -------------------------------------
            if policy.allow_migration and receiver_anchors:
                # static_single uses ONLY the single most central anchor
                # (when it is active); all other migration policies may use
                # every active anchor.
                if policy.kind == "static_single":
                    receivers = ([m.static_single]
                                 if m.static_single in receiver_anchors else [])
                else:
                    receivers = receiver_anchors
                if receivers:
                    mm, load_recv = self._migration_plan(
                        policy, battery, ev, Z, receivers, demand,
                        served_local, mode, hour, hi, decision_dt, act_anchors)
                else:
                    mm, load_recv = {}, dict(served_local)
            else:
                mm, load_recv = {}, dict(served_local)

            # ----- energy dispatch (battery + V2G) --------------------
            (v2g_used, v2g_load_used, v2g_recharge_used,
             v2g_raw_used, v2g_load_raw_used, v2g_recharge_raw_used,
             bat_used, ens, e_rel) = self._dispatch(
                policy, battery, ev, mode, load_recv, served_local,
                demand, act_anchors, hour, hi, adt)

            for b in m.anchor_ids:
                ev_remaining[b] = max(0.0, float(ev.get((b, hi), {}).get("energy", 0.0)))
                if physical_fleet:
                    pre = dict(vehicle_state[b])
                    caps = {k:min(e, cfg.ev_power_per_vehicle_kw*adt) for k,e in pre.items()}
                    cap = sum(caps.values())
                    request = float(v2g_raw_used[b])
                    vehicle_check(request-cap)
                    # Proportional dispatch to available per-vehicle energy/power;
                    # preserves the aggregate energy exactly (up to roundoff).
                    fraction = min(1.,max(0.,request/cap)) if cap > 0 else 0.
                    draws = {k:fraction*c for k,c in caps.items()}
                    vehicle_state[b] = {k:e-draws[k] for k,e in pre.items()}
                    vehicle_check(abs(sum(draws.values())-request))
                    vehicle_check(abs(sum(vehicle_state[b].values())-ev_remaining[b]))
                    for k,e in pre.items():
                        post = vehicle_state[b][k]
                        vehicle_check(max(-draws[k], draws[k]-cfg.ev_power_per_vehicle_kw*adt, -post))
                        vehicle_check(abs(e-post-draws[k]))
                        individual_ledger.append(dict(scenario_index=s_idx, policy=policy.name, step=step,
                            bs_id=b, vehicle_id=k, hour_abs=hour_bucket_abs, slot_duration_h=adt,
                            entry_surplus_kwh=fleet_schedule[b,hour_bucket_abs][k], pre_kwh=e,
                            draw_kwh=draws[k], post_kwh=post, power_limit_kw=cfg.ev_power_per_vehicle_kw))
                    ev_remaining[b] = sum(vehicle_state[b].values())
                    ev[(b,hi)]['energy'] = ev_remaining[b]
                    vehicle_previous[b] = dict(vehicle_state[b])
                    vehicle_ledger.append(dict(scenario_index=s_idx, policy=policy.name, step=step,
                        bs_id=b, slot_duration_h=adt, connected=len(pre), pre_kwh=sum(pre.values()),
                        post_kwh=ev_remaining[b], requested_kwh=request, allocated_kwh=sum(draws.values()),
                        physically_deliverable_kwh=cap, arrival_kwh=ev_new_arrival_step[b],
                        max_individual_draw_kwh=max(draws.values(),default=0.),
                        min_individual_remaining_kwh=min(vehicle_state[b].values(),default=0.)))

            # ----- update Lyapunov virtual queues ---------------------
            for b in m.bs_ids:
                drawn = bat_used[b]                       # battery energy used [kWh]
                E_usable = max(EPS, (cfg.initial_soc - cfg.soc_min) * m.battery_kwh[b])
                Z[b] = (0.0 if policy.name == "matched_no_pacing" else
                        max(0.0, Z[b] + (drawn - budget[b] * adt) / E_usable))

            # ----- final delivered traffic -----------------------------
            served, mig_to, mig_from, total_mig, total_mig_from_off = self._finalise_served(
                mm, served_local, e_rel, load_recv, demand, mode)

            # ----- constraint audit (Reviewer 1, comment 2.3) ----------
            disp_audit = getattr(self, "_last_dispatch_audit", {})
            self._audit_interval(
                audit_acc, policy, mode, demand, served_local, mm, e_rel,
                load_recv, served, disp_audit, ev_state_pre, ev_envelope_now,
                adt)
            self._audit_state_ledger(
                audit_acc, policy, mode, hour, adt, demand, served_local,
                mm, e_rel, load_recv, served, battery_state_pre, battery,
                ev_state_pre, ev_remaining, ev_envelope, hi, bat_used,
                v2g_load_raw_used, v2g_recharge_raw_used, v2g_recharge_used,
                v2g_raw_used, disp_audit)
            previous_battery_post = dict(battery)
            previous_ev_post = dict(ev_remaining)
            for b in m.bs_ids:
                da = disp_audit.get(b, {})
                cap_kwh = max(float(m.battery_kwh[b]), EPS)
                if adt > EPS:
                    max_discharge_c = max(
                        max_discharge_c,
                        float(da.get("battery_draw", 0.0)) / (cap_kwh * adt))
                    max_charge_c = max(
                        max_charge_c,
                        float(da.get("recharge_eff", 0.0)) / (cap_kwh * adt))
                    ccap = m.battery_charge_cap_kwh(b, adt)
                    dcap = m.battery_discharge_cap_kwh(b, adt)
                    if (np.isfinite(ccap) and ccap > EPS and
                            float(da.get("recharge_eff", 0.0)) >= ccap - 1e-9):
                        n_charge_binding += 1
                    if (np.isfinite(dcap) and dcap > EPS and
                            float(da.get("battery_draw", 0.0)) >= dcap - 1e-9):
                        n_discharge_binding += 1

            # ----- SoC trajectory for degradation ---------------------
            for b in m.anchor_ids:
                soc_traj[b].append(safe_div(battery[b], m.battery_kwh[b]))

            # ----- KPIs for this step ---------------------------------
            tot_d = sum(demand.values())
            tot_full_d = sum(full_demand.values())
            tot_s = sum(served.values())
            qos = safe_div(tot_s, tot_d, 1.0)
            cumul["demand"] += tot_d * adt
            cumul["full_demand"] += tot_full_d * adt
            cumul["served"] += tot_s * adt
            cumul["unserved"] += max(0.0, tot_d - tot_s) * adt
            for b in m.bs_ids:
                bs_cumul_demand[b] += float(demand[b]) * adt
                bs_cumul_served[b] += float(served[b]) * adt
            cumul["migrated"] += total_mig * adt
            cumul["migrated_from_off"] += total_mig_from_off * adt
            cumul["v2g"] += sum(v2g_used.values())  # effective BS-side kWh
            cumul["v2g_raw"] = cumul.get("v2g_raw", 0.0) + sum(v2g_raw_used.values())
            cumul["v2g_load"] = cumul.get("v2g_load", 0.0) + sum(v2g_load_used.values())
            cumul["v2g_recharge"] = cumul.get("v2g_recharge", 0.0) + sum(v2g_recharge_used.values())
            cumul["v2g_load_raw"] = cumul.get("v2g_load_raw", 0.0) + sum(v2g_load_raw_used.values())
            cumul["v2g_recharge_raw"] = cumul.get("v2g_recharge_raw", 0.0) + sum(v2g_recharge_raw_used.values())
            cumul["bat"] += sum(bat_used.values())
            cumul["ens"] += sum(ens.values())

            cum_qos = safe_div(cumul["served"], cumul["demand"], 1.0)
            for key, thr in [("target", cfg.target_qos),
                             ("critical", cfg.qos_critical),
                             ("severe", cfg.qos_severe)]:
                if first_t[key] is None and cum_qos < thr:
                    first_t[key] = elapsed_end

            mode_counts = {f"n_mode_{mm_}": sum(1 for b in m.bs_ids if mode[b] == mm_)
                           for mm_ in m.modes_order}
            soc_by_bs = {b: safe_div(battery[b], m.battery_kwh[b]) for b in m.bs_ids}
            battery_depleted_by_bs = {
                b: int(soc_by_bs[b] <= cfg.soc_min + 1e-6) for b in m.bs_ids
            }
            radio_off_by_bs = {b: int(mode[b] == "O") for b in m.bs_ids}
            unavailable_by_bs = {
                b: int(battery_depleted_by_bs[b] or radio_off_by_bs[b]) for b in m.bs_ids
            }
            radio_active_anchors = [b for b in m.anchor_ids if mode[b] != "O"]
            mean_soc = float(np.mean(list(soc_by_bs.values())))
            min_soc = float(np.min(list(soc_by_bs.values())))
            n_depleted = int(sum(battery_depleted_by_bs.values()))
            n_depleted_anchor = int(sum(battery_depleted_by_bs[b] for b in m.anchor_ids))
            n_depleted_non_anchor = int(sum(battery_depleted_by_bs[b] for b in m.non_anchor))
            n_off = int(sum(radio_off_by_bs.values()))
            n_unavailable = int(sum(unavailable_by_bs.values()))
            n_unavailable_anchor = int(sum(unavailable_by_bs[b] for b in m.anchor_ids))
            n_unavailable_non_anchor = int(sum(unavailable_by_bs[b] for b in m.non_anchor))
            ts_rec = {
                "scenario_id": s_id, "scenario_index": s_idx, "policy": policy.name,
                "step": step, "elapsed_h": elapsed, "slot_start_h": elapsed,
                "slot_end_h": elapsed_end, "slot_duration_h": adt,
                "decision_interval_h": decision_dt, "hour_of_day": hour,
                "duration_h": dur, "start_hour": s_h,
                "is_hilf": bool(scenario.get("is_hilf", False)),
                "is_stress_hilf": bool(scenario.get("is_stress_hilf", False)),
                "cluster_demand": tot_d, "cluster_full_demand": tot_full_d, "cluster_served": tot_s,
                "cluster_qos": qos,  # backward-compatible
                "cluster_managed_traffic_ratio": qos,
                "critical_qos": qos,
                "full_traffic_equivalent_qos": safe_div(tot_s, tot_full_d, 1.0),
                "critical_slice_fraction": float(cfg.critical_slice_fraction),
                "cumulative_qos": cum_qos,
                "migrated_traffic": total_mig,
                "migrated_from_off_traffic": total_mig_from_off,
                "migration_share": safe_div(total_mig, tot_d),
                "migration_from_off_demand_share": safe_div(
                    total_mig_from_off, tot_d),
                "v2g_kwh": sum(v2g_used.values()),
                "v2g_effective_kwh": sum(v2g_used.values()),
                "v2g_raw_kwh": sum(v2g_raw_used.values()),
                "v2g_load_support_kwh": sum(v2g_load_used.values()),
                "v2g_recharge_kwh": sum(v2g_recharge_used.values()),
                "v2g_load_support_raw_kwh": sum(v2g_load_raw_used.values()),
                "v2g_recharge_raw_kwh": sum(v2g_recharge_raw_used.values()),
                "battery_kwh": sum(bat_used.values()),
                "energy_shortage_kwh": sum(ens.values()),
                "unserved_traffic": max(0.0, tot_d - tot_s),
                "v2g_available_anchor_count": len(v2g_available_anchors),
                "active_anchor_count": len(radio_active_anchors),
                "radio_active_anchor_count": len(radio_active_anchors),
                "receiver_capable_anchor_count": len(receiver_anchors),
                "v2g_coupled_anchor_count": len(act_anchors),
                "mean_soc": mean_soc,
                "min_soc": min_soc,
                "n_depleted_bs": n_depleted,
                "n_depleted_anchor_bs": n_depleted_anchor,
                "n_depleted_non_anchor_bs": n_depleted_non_anchor,
                "n_radio_off_bs": n_off,
                "n_unavailable_bs": n_unavailable,
                "n_unavailable_anchor_bs": n_unavailable_anchor,
                "n_unavailable_non_anchor_bs": n_unavailable_non_anchor,
                "mean_virtual_queue": float(np.mean(list(Z.values()))),
                "lyap_budget_horizon_h": float(budget_h),
                "lyap_budget_rule": cfg.lyap_budget_rule,
            }
            ts_rec.update(mode_counts)
            ts_rows.append(ts_rec)

            for b in m.bs_ids:
                is_anc = int(b in m.anchor_ids)
                evv = ev.get((b, hi), {}) if is_anc else {}
                bs_rows.append({
                    "scenario_id": s_id, "scenario_index": s_idx, "policy": policy.name,
                    "step": step, "elapsed_h": elapsed,
                    "slot_start_h": elapsed, "slot_end_h": elapsed_end,
                    "slot_duration_h": adt,
                    "decision_interval_h": decision_dt,
                    "hour_of_day": hour,
                    "bs_id": b, "is_anchor": is_anc,
                    "anchor_type": m.anchor_type.get(b, "none"),
                    "mode": mode[b], "demand": demand[b], "full_demand": full_demand[b], "served": served[b],
                    "critical_slice_fraction": float(cfg.critical_slice_fraction),
                    "unserved": max(0.0, demand[b] - served[b]),
                    "unserved_ratio": safe_div(max(0.0, demand[b] - served[b]), demand[b]),
                    "migrated_in": mig_to[b], "migrated_out": mig_from[b],
                    "migration_in_share": safe_div(mig_to[b], load_recv[b]),
                    "migration_out_share": safe_div(mig_from[b], demand[b]),
                    "v2g_kwh": v2g_used[b],
                    "v2g_effective_kwh": v2g_used[b],
                    "v2g_raw_kwh": v2g_raw_used[b],
                    "v2g_load_support_kwh": v2g_load_used[b],
                    "v2g_recharge_kwh": v2g_recharge_used[b],
                    "v2g_load_support_raw_kwh": v2g_load_raw_used[b],
                    "v2g_recharge_raw_kwh": v2g_recharge_raw_used[b],
                    "battery_kwh": bat_used[b],
                    "energy_shortage_kwh": ens[b],
                    "soc": safe_div(battery[b], m.battery_kwh[b]),
                    "battery_depleted": battery_depleted_by_bs[b],
                    "radio_off": radio_off_by_bs[b],
                    "depleted_or_off": unavailable_by_bs[b],
                    "virtual_queue": Z[b],
                    "active_anchor": int(b in radio_active_anchors),
                    "radio_active_anchor": int(b in radio_active_anchors),
                    "receiver_capable_anchor": int(b in receiver_anchors),
                    "v2g_coupled_anchor": int(b in act_anchors),
                    "ev_energy_kwh": float(evv.get("energy", 0.0)),
                    "ev_envelope_kwh": float(ev_envelope_now.get(b, 0.0)) if is_anc else 0.0,
                    "ev_state_pre_kwh": float(ev_state_pre.get(b, 0.0)) if is_anc else 0.0,
                    "ev_new_arrival_kwh": float(ev_new_arrival_step.get(b, 0.0)) if is_anc else 0.0,
                    "ev_dispatched_raw_kwh": float(v2g_raw_used[b]),
                    "battery_charge_c_rate": safe_div(
                        float(disp_audit.get(b, {}).get("recharge_eff", 0.0)),
                        float(m.battery_kwh[b]) * adt, 0.0),
                    "battery_discharge_c_rate": safe_div(
                        float(disp_audit.get(b, {}).get("battery_draw", 0.0)),
                        float(m.battery_kwh[b]) * adt, 0.0),
                    "ev_power_kw": float(evv.get("power", 0.0)),
                    "ev_count": float(evv.get("ev_count", 0.0)),
                    "v2g_count": float(evv.get("v2g_count", 0.0)),
                    "v2g_participation": float(evv.get("v2g_participation", cfg.v2g_participation)),
                    "avg_usable_kwh_per_v2g": float(evv.get("avg_usable_kwh_per_v2g", 0.0)),
                })

        # ----- degradation & economics ------------------------------
        deg_cost = 0.0
        for b in m.anchor_ids:
            deg_cost += capacity_fade(rainflow_dods(soc_traj[b]), cfg) \
                        * cfg.batt_replace_eur_kwh * m.battery_kwh[b]
        ens_cost = cumul["unserved"] * cfg.voll_eur_per_unit
        v2g_cost = cumul.get("v2g_raw", 0.0) * cfg.v2g_cost_eur_kwh
        mig_cost = cumul["migrated"] * cfg.mig_cost_eur_unit

        ts_df = pd.DataFrame(ts_rows)
        bs_df = pd.DataFrame(bs_rows)
        per_bs_mtr = np.asarray([
            safe_div(bs_cumul_served[b], bs_cumul_demand[b], 1.0)
            for b in m.bs_ids
        ], dtype=float)
        per_bs_mtr = np.clip(per_bs_mtr, 0.0, 1.0)
        jain_bs_mtr = safe_div(float(per_bs_mtr.sum() ** 2),
                               float(len(per_bs_mtr) * np.square(per_bs_mtr).sum()),
                               1.0)
        kpi = {
            "scenario_id": s_id, "scenario_index": s_idx, "policy": policy.name,
            "start_hour": s_h, "duration_h": dur,
            "is_hilf": bool(scenario.get("is_hilf", False)),
            "is_stress_hilf": bool(scenario.get("is_stress_hilf", False)),
            "scenario_class": str(scenario.get("scenario_class", "regular")),
            "qos": min(1.0, max(0.0, safe_div(cumul["served"], cumul["demand"], 1.0))),  # backward-compatible
            "managed_traffic_ratio": min(1.0, max(0.0, safe_div(cumul["served"], cumul["demand"], 1.0))),
            "served_traffic_ratio": min(1.0, max(0.0, safe_div(cumul["served"], cumul["demand"], 1.0))),
            "critical_qos": min(1.0, max(0.0, safe_div(cumul["served"], cumul["demand"], 1.0))),
            "full_traffic_equivalent_qos": safe_div(cumul["served"], cumul["full_demand"], 1.0),
            "critical_slice_fraction": float(cfg.critical_slice_fraction),
            "loss_ratio": safe_div(cumul["unserved"], cumul["demand"], 0.0),
            "worst_bs_mtr": float(np.min(per_bs_mtr)) if per_bs_mtr.size else 1.0,
            "p10_bs_mtr": float(np.percentile(per_bs_mtr, 10)) if per_bs_mtr.size else 1.0,
            "jain_bs_mtr": float(jain_bs_mtr),
            "demand_h": cumul["demand"], "full_demand_h": cumul["full_demand"], "served_h": cumul["served"],
            "unserved_h": cumul["unserved"], "migrated_h": cumul["migrated"],
            "migrated_from_off_h": cumul["migrated_from_off"],
            "migration_from_off_share": safe_div(cumul["migrated_from_off"], cumul["migrated"]),
            "migration_from_off_demand_share": safe_div(
                cumul["migrated_from_off"], cumul["demand"]),
            "migration_share": safe_div(cumul["migrated"], cumul["demand"]),
            "v2g_kwh": cumul["v2g"],
            "v2g_effective_kwh": cumul["v2g"],
            "v2g_raw_kwh": cumul.get("v2g_raw", 0.0),
            "v2g_load_support_kwh": cumul.get("v2g_load", 0.0),
            "v2g_recharge_kwh": cumul.get("v2g_recharge", 0.0),
            "v2g_load_support_raw_kwh": cumul.get("v2g_load_raw", 0.0),
            "v2g_recharge_raw_kwh": cumul.get("v2g_recharge_raw", 0.0),
            "bat_kwh": cumul["bat"],
            "energy_shortage_kwh": cumul["ens"],
            "unserved_traffic_h": cumul["unserved"],
            "ens_kwh": cumul["unserved"],  # deprecated alias; not electrical energy
            "survival_target_h": dur if first_t["target"] is None else float(first_t["target"]),
            "survival_critical_h": dur if first_t["critical"] is None else float(first_t["critical"]),
            "survival_severe_h": dur if first_t["severe"] is None else float(first_t["severe"]),
            "mean_soc_end": float(ts_df["mean_soc"].iloc[-1]) if not ts_df.empty else cfg.initial_soc,
            "min_soc_end": float(ts_df["min_soc"].iloc[-1]) if not ts_df.empty and "min_soc" in ts_df else cfg.initial_soc,
            "mean_depleted_bs": float(ts_df["n_depleted_bs"].mean()) if not ts_df.empty and "n_depleted_bs" in ts_df else 0.0,
            "max_depleted_bs": float(ts_df["n_depleted_bs"].max()) if not ts_df.empty and "n_depleted_bs" in ts_df else 0.0,
            "mean_depleted_non_anchor_bs": float(ts_df["n_depleted_non_anchor_bs"].mean()) if not ts_df.empty and "n_depleted_non_anchor_bs" in ts_df else 0.0,
            "mean_unavailable_bs": float(ts_df["n_unavailable_bs"].mean()) if not ts_df.empty and "n_unavailable_bs" in ts_df else 0.0,
            "max_unavailable_bs": float(ts_df["n_unavailable_bs"].max()) if not ts_df.empty and "n_unavailable_bs" in ts_df else 0.0,
            "mean_unavailable_non_anchor_bs": float(ts_df["n_unavailable_non_anchor_bs"].mean()) if not ts_df.empty and "n_unavailable_non_anchor_bs" in ts_df else 0.0,
            "mean_active_anchors": (float(np.average(ts_df["active_anchor_count"],
                                                       weights=ts_df["slot_duration_h"]))
                                    if not ts_df.empty and ts_df["slot_duration_h"].sum() > EPS else 0.0),
            "lyap_budget_horizon_h": float(ts_df["lyap_budget_horizon_h"].mean()) if not ts_df.empty and "lyap_budget_horizon_h" in ts_df else float("nan"),
            "lyap_budget_rule": cfg.lyap_budget_rule,
            "online_uses_realized_duration": False,
            "total_cost_eur": ens_cost + v2g_cost + mig_cost + deg_cost,
            "ens_cost_eur": ens_cost, "v2g_cost_eur": v2g_cost,
            "mig_cost_eur": mig_cost, "deg_cost_eur": deg_cost,
            "plan_kind": policy.kind,
            "max_battery_charge_c_rate": float(max_charge_c),
            "max_battery_discharge_c_rate": float(max_discharge_c),
            "n_bs_intervals_charge_limit_binding": int(n_charge_binding),
            "n_bs_intervals_discharge_limit_binding": int(n_discharge_binding),
            "batt_charge_c_rate_limit": float(cfg.batt_charge_c_rate),
            "batt_discharge_c_rate_limit": float(cfg.batt_discharge_c_rate),
            "reassoc_source_order": str(cfg.reassoc_source_order),
        }
        kpi.update(self._audit_kpis(audit_acc))
        if physical_fleet:
            kpi.update(vehicle_checks=vehicle_checks, vehicle_violations=vehicle_violations,
                       vehicle_max_residual=vehicle_max_residual)
        self.final_review_vehicle_ledger = vehicle_ledger
        self.final_review_individual_ledger = individual_ledger
        return ts_df, bs_df, kpi

    # ==================================================================
    # CONSTRAINT AUDIT (same constraint classes as the MILP)
    # ==================================================================
    AUDIT_CLASSES: Tuple[str, ...] = (
        "single_mode_selected",
        "radio_mode_capacity",
        "off_mode_carries_no_load",
        "pair_delivery_limit",
        "reassociation_to_feasible_anchor",
        "demand_conservation",
        "nonnegativity",
        "bus_energy_balance",
        "battery_withdrawal_limit",
        "battery_min_energy",
        "battery_max_energy",
        "battery_discharge_power",
        "battery_charge_power",
        "recharge_target",
        "ev_charger_power",
        "ev_energy_available",
        "ev_state_within_envelope",
        "non_anchor_no_v2g",
        "battery_initial_state",
        "battery_state_continuity",
        "battery_state_transition",
        "ev_initial_state",
        "ev_period_transition",
        "ev_interval_transition",
        "ev_post_state_bounds",
        "independent_bus_balance",
        "independent_ev_power_limit",
        "recharge_conversion",
        "raw_ev_dispatch_decomposition",
        "dispatch_record_present",
        "served_traffic_consistency",
        "receiver_load_consistency",
        "policy_v2g_permission",
        "policy_migration_permission",
        "recharge_permission",
        "realised_interval_duration",
    )

    def _new_audit_accumulator(self) -> Dict[str, List[float]]:
        # [number of violating checks, maximum violation, number of checks]
        return {c: [0, 0.0, 0] for c in self.AUDIT_CLASSES}

    def _audit_kpis(self, acc: Dict[str, List[float]]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        total = 0
        for c, (n_bad, worst, n_chk) in acc.items():
            out[f"audit_{c}_n_violations"] = int(n_bad)
            out[f"audit_{c}_max_violation"] = float(worst)
            out[f"audit_{c}_n_checks"] = int(n_chk)
            total += int(n_bad)
        out["audit_total_violations"] = int(total)
        out["audit_tolerance"] = float(self.cfg.audit_tol)
        return out

    def _audit_record(self, acc, cls, excess):
        """Store an absolute equality residual or positive inequality excess."""
        e = float(excess)
        if math.isnan(e):
            e = float("inf")
        rec = acc[cls]
        rec[2] += 1
        if e > self.cfg.audit_tol:
            rec[0] += 1
        rec[1] = max(rec[1], e)

    def _audit_state_ledger(self, acc, policy, mode, hour, adt, demand,
                            served_local, mm, e_rel, load_recv, served,
                            battery_pre, battery_post, ev_pre, ev_post,
                            ev_envelope, hi, bat_used, ev_load_raw,
                            ev_recharge_raw, recharge_eff, ev_raw, disp):
        """Read-only checks on actual pre/post states and dispatched flows.

        This validates the *aggregate* modeled constraints, not individual EV
        feasibility or radio propagation. No policy decision is changed.
        """
        m, cfg = self.m, self.cfg
        def chk(c, e):
            self._audit_record(acc, c, e)
        chk("realised_interval_duration", max(-adt, adt - cfg.dt_h))
        anchors = set(m.anchor_ids)
        x_out = {b: float(served_local[b]) * float(e_rel[b]) for b in m.bs_ids}
        x_in = dict(x_out)
        for (src, dst), amount in mm.items():
            delivered = float(amount) * float(e_rel[dst])
            x_out[src] += delivered
            x_in[dst] += delivered
            permitted = policy.allow_migration and (
                policy.kind != "static_single" or dst == m.static_single)
            chk("policy_migration_permission", 0.0 if permitted else abs(delivered))
        for b in m.bs_ids:
            chk("dispatch_record_present", 0.0 if b in disp else float("inf"))
            draw = float(bat_used[b])
            raw_l = float(ev_load_raw[b])
            raw_r = float(ev_recharge_raw[b])
            raw = float(ev_raw[b])
            rech = float(recharge_eff[b])
            chk("battery_state_transition",
                abs(float(battery_post[b]) - float(battery_pre[b]) + draw - rech))
            chk("recharge_conversion", abs(rech - cfg.eta_v2g * raw_r))
            chk("raw_ev_dispatch_decomposition", abs(raw - raw_l - raw_r))
            chk("nonnegativity", -raw_l)
            chk("nonnegativity", -raw_r)
            chk("nonnegativity", -rech)
            chk("served_traffic_consistency", abs(float(served[b]) - x_out[b]))
            chk("receiver_load_consistency",
                abs(float(load_recv[b]) * float(e_rel[b]) - x_in[b]))
            required = m.power_for_mode(b, mode[b], hour, x_in[b]) * adt
            chk("independent_bus_balance",
                abs(required - cfg.eta_dis * draw - cfg.eta_v2g * raw_l))
            chk("policy_v2g_permission",
                0.0 if policy.use_v2g and b in anchors else abs(raw))
            chk("recharge_permission",
                0.0 if cfg.v2g_recharge_enabled else abs(rech))
            if b in anchors:
                envelope = ev_envelope.get((b, hi), {})
                power = max(0.0, float(envelope.get("power", 0.0)))
                energy = max(0.0, float(envelope.get("energy", 0.0)))
                chk("independent_ev_power_limit", raw - power * adt)
                chk("ev_interval_transition",
                    abs(float(ev_post[b]) - float(ev_pre[b]) + raw))
                chk("ev_post_state_bounds", max(-float(ev_post[b]),
                                                  float(ev_post[b]) - energy))

    def _audit_interval(self, acc, policy, mode, demand, served_local, mm,
                        e_rel, load_recv, served, disp, ev_state_pre,
                        ev_envelope_now, adt) -> None:
        """Check one realised interval against every MILP constraint class.

        A check records max(0, lhs - rhs); a violation is counted when this
        exceeds cfg.audit_tol.  The checks use the realised (dispatched)
        quantities, not the controller's planning estimates.
        """
        m, cfg = self.m, self.cfg
        tol = float(cfg.audit_tol)

        def chk(cls: str, excess: float) -> None:
            rec = acc[cls]
            rec[2] += 1
            e = float(excess)
            if np.isnan(e):
                e = float("inf")      # an undefined check counts as violated
            elif e == float("-inf"):
                e = 0.0               # unlimited right-hand side
            if e > tol:
                rec[0] += 1
            if e > rec[1]:
                rec[1] = e

        anchors = set(m.anchor_ids)
        # delivered traffic x_ji (local and reassociated)
        x_out = {j: float(served_local[j]) * float(e_rel[j]) for j in m.bs_ids}
        x_in = {i: float(served_local[i]) * float(e_rel[i]) for i in m.bs_ids}
        for (j, i), amt in mm.items():
            delivered = float(amt) * float(e_rel[i])
            x_out[j] += delivered
            x_in[i] += delivered
            chk("nonnegativity", -delivered)
            eff = m.transfer_efficiency(j, i)
            chk("pair_delivery_limit", delivered - eff * float(demand[j]))
            ok_pair = (i in anchors) and (i != j) and eff > 0.0
            chk("reassociation_to_feasible_anchor",
                0.0 if ok_pair else abs(delivered))
            chk("off_mode_carries_no_load",
                abs(delivered) if mode[i] == "O" else 0.0)

        for b in m.bs_ids:
            chk("single_mode_selected", 0.0 if mode[b] in m.modes_order else 1.0)
            L = float(demand[b])
            local = float(served_local[b]) * float(e_rel[b])
            chk("nonnegativity", -local)
            chk("nonnegativity", -float(served[b]))
            chk("pair_delivery_limit", local - L)          # alpha_jj = 1
            chk("demand_conservation", x_out[b] - L)
            cap = (m.max_feasible_load_for_mode(b, mode[b])
                   if mode[b] != "O" else 0.0)
            chk("radio_mode_capacity", x_in[b] - cap)
            chk("off_mode_carries_no_load",
                x_in[b] if mode[b] == "O" else 0.0)

            d = disp.get(b)
            if not d:
                continue
            e_max = float(m.battery_kwh[b])
            e_min = float(cfg.soc_min * e_max)
            # bus-side balance: eta_dis*b + eta_v2g*v_load = Delta_t * P_i(t)
            chk("bus_energy_balance",
                abs(float(d["e_req_bus"]) - float(d["supplied_bus"])))
            chk("battery_withdrawal_limit",
                float(d["battery_draw"]) - max(0.0, float(d["battery_pre"]) - e_min))
            chk("battery_min_energy", e_min - float(d["battery_after_draw"]))
            chk("battery_min_energy", e_min - float(d["battery_post"]))
            chk("battery_max_energy", float(d["battery_post"]) - e_max)
            chk("battery_discharge_power",
                float(d["battery_draw"]) - m.battery_discharge_cap_kwh(b, adt))
            chk("battery_charge_power",
                float(d["recharge_eff"]) - m.battery_charge_cap_kwh(b, adt))
            target = min(e_max, cfg.v2g_recharge_target_soc * e_max)
            chk("recharge_target",
                (float(d["battery_post"]) - target)
                if float(d["recharge_eff"]) > EPS else 0.0)
            chk("nonnegativity", -float(d["battery_draw"]))
            chk("nonnegativity", -float(d["ev_raw_used"]))
            if b in anchors:
                chk("ev_charger_power",
                    float(d["ev_raw_used"]) - float(d["ev_power_slot"]))
                chk("ev_energy_available",
                    float(d["ev_raw_used"]) - max(0.0, float(ev_state_pre.get(b, 0.0))))
                chk("ev_state_within_envelope",
                    float(ev_state_pre.get(b, 0.0)) - float(ev_envelope_now.get(b, 0.0)))
                chk("nonnegativity", -float(ev_state_pre.get(b, 0.0)))
            else:
                chk("non_anchor_no_v2g", abs(float(d["ev_raw_used"])))

    # ==================================================================
    # SHARED RADIO/ENERGY FEASIBILITY
    # ==================================================================
    def _self_consistent_local_service(self, b: str, mode: str, demand_b: float) -> float:
        return max(0.0, min(float(demand_b), self.m.max_feasible_load_for_mode(b, mode)))

    def _available_bus_energy(self, b: str, battery: Dict[str, float], ev,
                              hi: int, adt: float, anchor_active: bool) -> float:
        m, cfg = self.m, self.cfg
        usable_battery = max(0.0, battery[b] - cfg.soc_min * m.battery_kwh[b])
        usable_battery = min(usable_battery, m.battery_discharge_cap_kwh(b, adt))
        available = cfg.eta_dis * usable_battery
        if anchor_active:
            evv = ev.get((b, hi), {})
            raw = min(float(evv.get("energy", 0.0)),
                      float(evv.get("power", 0.0)) * adt)
            available += cfg.eta_v2g * max(0.0, raw)
        return max(0.0, available)

    def _slot_energy_load_cap(self, b: str, mode: str, battery: Dict[str, float],
                              ev, hour: float, hi: int, adt: float,
                              anchor_active: bool) -> float:
        """Maximum total served load supportable by radio capacity and energy.

        This check is performed before reassociation.  It removes the former
        assign-first/scale-later behaviour and guarantees that additional
        traffic cannot be routed to an anchor unless its current battery plus
        current V2G load support can power the resulting dynamic BS load.
        """
        m, cfg = self.m, self.cfg
        if mode == "O":
            return 0.0
        radio_cap = m.max_feasible_load_for_mode(b, mode)
        available_bus_energy = self._available_bus_energy(
            b, battery, ev, hi, adt, anchor_active)
        static_e = m.mode_static_power_kw(b, mode) * adt
        slope_e = m.mode_dynamic_power_slope_kw_per_traffic(b, mode) * adt
        if available_bus_energy + cfg.energy_feasibility_tol_kwh < static_e:
            return 0.0
        if slope_e <= EPS:
            energy_cap = float("inf")
        else:
            energy_cap = max(0.0, (available_bus_energy - static_e) / slope_e)
        return max(0.0, min(radio_cap, energy_cap))

    # ==================================================================
    # MODE SELECTION
    # ==================================================================
    def _select_modes(self, policy, battery, ev, Z, budget, demand,
                       hour, hi, adt, act_anchors) -> Dict[str, str]:
        m, cfg = self.m, self.cfg
        mode = {}
        active_set = set(act_anchors)
        for b in m.bs_ids:
            soc = safe_div(battery[b], m.battery_kwh[b])
            is_anc = b in m.anchor_ids
            anchor_active = is_anc and b in active_set
            if policy.kind in ("lyapunov", "lyapunov_static_score"):
                mode[b] = self._lyapunov_mode(b, soc, Z[b], budget[b],
                                              demand[b], hour, adt,
                                              anchor_active, ev, hi)
            elif policy.kind == "myopic":
                mode[b] = self._myopic_mode(b, battery, demand[b], ev,
                                             hour, hi, adt, anchor_active)
            else:
                desired = _select_mode_by_soc(m, soc, is_anc, cfg)
                mode[b] = self._enforce_energy_feasible(
                    b, desired, battery, demand[b], ev, hour, hi, adt,
                    anchor_active)
        return mode

    def _enforce_energy_feasible(self, b, desired, battery, demand_b, ev,
                                 hour, hi, adt, anchor_active) -> str:
        """Return the first lower mode that can provide feasible service.

        Traffic is continuous in the system model.  A mode therefore remains
        feasible when its static power can be supplied even if the remaining
        energy supports only part of the local demand.  Rejecting such a mode
        would create an artificial all-or-nothing shutdown absent from the
        paper's traffic variables.
        """
        order = self.m.modes_order
        start = order.index(desired) if desired in order else 0
        for md in order[start:]:
            if md == "O":
                return "O"
            static_e = self.m.mode_static_power_kw(b, md) * adt
            available_e = self._available_bus_energy(b, battery, ev, hi, adt, anchor_active)
            if available_e + self.cfg.energy_feasibility_tol_kwh < static_e:
                continue
            cap = self._slot_energy_load_cap(b, md, battery, ev, hour, hi, adt,
                                             anchor_active)
            if demand_b <= EPS or cap > EPS:
                return md
        return "O"

    def _myopic_mode(self, b, battery, demand_b, ev, hour, hi, adt,
                     anchor_active) -> str:
        """Immediate-service baseline with no virtual-queue pacing."""
        best = "O"
        best_key = (-1.0, float("inf"), float("inf"))
        for rank, md in enumerate(self.m.modes_order):
            cap_energy = self._slot_energy_load_cap(
                b, md, battery, ev, hour, hi, adt, anchor_active)
            served = min(float(demand_b), cap_energy)
            p = self.m.power_for_mode(b, md, hour, served)
            # Maximise immediate service; tie-break toward lower power and then
            # the less degraded mode order.
            key = (served, -p, -rank)
            if key > best_key:
                best_key = key
                best = md
        return best

    def _lyapunov_mode(self, b, soc, Zb, budget_b, demand_b, hour, adt,
                       anchor_active, ev, hi) -> str:
        """Select a feasible mode using a normalised drift-plus-penalty score."""
        m, cfg = self.m, self.cfg
        E_usable = max(EPS, (cfg.initial_soc - cfg.soc_min) * m.battery_kwh[b])
        dem = float(demand_b)
        best_mode, best_val = "O", float("inf")
        battery_map = {b: soc * m.battery_kwh[b]}
        # _slot_energy_load_cap expects the complete battery mapping.
        battery_map.update({k: 0.0 for k in m.bs_ids if k != b})

        for md in m.modes_order:
            if md != "O":
                static_e = m.mode_static_power_kw(b, md) * adt
                available_e = self._available_bus_energy(
                    b, battery_map, ev, hi, adt, anchor_active)
                if available_e + cfg.energy_feasibility_tol_kwh < static_e:
                    continue
            radio_service = self._self_consistent_local_service(b, md, demand_b)
            energy_cap = self._slot_energy_load_cap(
                b, md, battery_map, ev, hour, hi, adt, anchor_active)
            served = min(radio_service, energy_cap)
            # Do not burn static energy in an active mode that cannot carry
            # any traffic.  The off mode remains the zero-service fallback.
            if md != "O" and demand_b > EPS and served <= EPS:
                continue
            e_bus = m.power_for_mode(b, md, hour, served) * adt
            ev_eff = 0.0
            if anchor_active and e_bus > EPS:
                evv = ev.get((b, hi), {})
                raw = min(e_bus / max(cfg.eta_v2g, EPS),
                          float(evv.get("energy", 0.0)),
                          float(evv.get("power", 0.0)) * adt)
                ev_eff = cfg.eta_v2g * max(0.0, raw)
            battery_draw = max(0.0, e_bus - ev_eff) / max(cfg.eta_dis, EPS)
            arrival = (battery_draw - budget_b * adt) / E_usable
            loss = max(0.0, dem - served) / max(EPS, dem)
            degr = float(m.mode_params[md].get("degradation", 0.0))
            score = Zb * arrival + cfg.lyap_V * (loss + cfg.lyap_lambda_delta * degr)
            if score < best_val - 1e-12:
                best_val, best_mode = score, md
        return best_mode

    # ==================================================================
    # MIGRATION
    # ==================================================================
    def _migration_plan(self, policy, battery, ev, Z, receivers, demand,
                        served_local, mode, hour, hi, adt, act_anchors):
        m, cfg = self.m, self.cfg
        active_set = set(act_anchors)
        residual_demand = {b: max(0.0, demand[b] - served_local[b]) for b in m.bs_ids}
        total_cap = {
            i: self._slot_energy_load_cap(
                i, mode[i], battery, ev, hour, hi, adt, i in active_set)
            for i in receivers
        }
        residual_cap = {i: max(0.0, total_cap[i] - served_local[i]) for i in receivers}
        load_recv = dict(served_local)
        mm: Dict[Tuple[str, str], float] = {}

        # Any BS with residual demand may be recovered, including an overloaded
        # anchor.  A source is simply not allowed to reassociate to itself.
        origins = self._source_order(
            [b for b in m.bs_ids if residual_demand[b] > EPS], residual_demand)

        for j in origins:
            remaining = residual_demand[j]
            scored = []
            for i in receivers:
                if i == j or residual_cap.get(i, 0.0) <= EPS:
                    continue
                eff = m.transfer_efficiency(j, i)
                if eff <= 0.0:
                    continue
                score = self._receiver_score(policy, i, j, eff, battery,
                                             ev, Z, residual_cap, hour, hi)
                scored.append((score, i, eff))
            scored.sort(reverse=True)
            for _, i, eff in scored:
                if remaining <= EPS:
                    break
                # mm is delivered traffic and therefore consumes the same amount
                # of receiver capacity.  The source-specific delivery bound is
                # eff * demand[j].
                already = mm.get((j, i), 0.0)
                pair_remaining = max(0.0, eff * demand[j] - already)
                amount = min(remaining, residual_cap[i], pair_remaining)
                if amount <= EPS:
                    continue
                mm[(j, i)] = already + amount
                load_recv[i] += amount
                residual_cap[i] = max(0.0, total_cap[i] - load_recv[i])
                remaining -= amount
        return mm, load_recv

    def _source_order(self, sources: List[str],
                      residual_demand: Dict[str, float]) -> List[str]:
        """Order in which source cells are processed by greedy reassociation.

        Default (paper): decreasing residual demand; exact ties keep the BS
        index order because Python's sort is stable.  Eligible receivers are
        then visited in decreasing receiver score, exact score ties being
        broken by the BS identifier (descending), so every run is
        deterministic.  The alternatives exist for the ordering sensitivity.
        """
        rule = self.cfg.reassoc_source_order
        if rule == "largest_residual":
            return sorted(sources, key=lambda x: residual_demand[x], reverse=True)
        if rule == "smallest_residual":
            return sorted(sources, key=lambda x: residual_demand[x])
        if rule == "index":
            return list(sources)
        seed = (int(self.cfg.reassoc_order_seed) * 1_000_003
                + 7919 * int(getattr(self, "_cur_scenario_index", 0))
                + int(getattr(self, "_cur_step", 0)))
        rng = np.random.default_rng(abs(seed) + 17)
        perm = rng.permutation(len(sources))
        return [sources[k] for k in perm]

    def _usable_battery_fraction(self, i, battery) -> float:
        """Return usable stationary-battery energy normalised to [0, 1].

        The protected reserve is unavailable to the controller and therefore
        should not improve a receiver's ranking.
        """
        e_max = float(self.m.battery_kwh[i])
        e_min = float(self.cfg.soc_min * e_max)
        return float(np.clip(
            safe_div(float(battery[i]) - e_min, e_max - e_min, 0.0),
            0.0,
            1.0,
        ))

    def _receiver_score(self, policy, i, j, transfer_eff, battery, ev, Z,
                        residual_cap, hour, hi) -> float:
        m, cfg = self.m, self.cfg
        if policy.kind in ("static", "static_single", "lyapunov_static_score"):
            return (cfg.static_rx_w_aji * transfer_eff
                    + cfg.static_rx_w_centrality
                    * m.centrality.get(i, 0.0))
        if policy.kind in ("lyapunov", "myopic"):
            usable_soc = self._usable_battery_fraction(i, battery)
            ev_e = float(ev.get((i, hi), {}).get("energy", 0.0))
            cap_n = min(1.0, residual_cap.get(i, 0.0) / max(m.nominal_cap[i], EPS))
            ev_n = min(1.0, ev_e / cfg.rx_ev_reference_kwh)
            queue_term = (1.0 / (1.0 + max(0.0, Z[i]))) if policy.kind == "lyapunov" else 1.0
            return (cfg.rx_w_aji * transfer_eff + cfg.rx_w_cap * cap_n
                    + cfg.rx_w_ev * ev_n + cfg.rx_w_soc * usable_soc
                    + cfg.rx_w_queue * queue_term)
        return (cfg.static_rx_w_aji * transfer_eff
                + cfg.static_rx_w_centrality
                * m.centrality.get(i, 0.0))

    # ==================================================================
    # DISPATCH
    # ==================================================================
    def _dispatch(self, policy, battery, ev, mode, load_recv, served_local,
                  demand, act_anchors, hour, hi, adt):
        """Apply V2G load support, battery draw, then optional recharge.

        bat_used is battery-cell energy removed from stored battery state, not
        bus-side energy.  This makes the physical state update and virtual queue
        use exactly the same unit.
        """
        m, cfg = self.m, self.cfg
        active_set = set(act_anchors)
        v2g_used = {b: 0.0 for b in m.bs_ids}
        v2g_load_used = {b: 0.0 for b in m.bs_ids}
        v2g_recharge_used = {b: 0.0 for b in m.bs_ids}
        v2g_raw_used = {b: 0.0 for b in m.bs_ids}
        v2g_load_raw_used = {b: 0.0 for b in m.bs_ids}
        v2g_recharge_raw_used = {b: 0.0 for b in m.bs_ids}
        bat_used = {b: 0.0 for b in m.bs_ids}
        ens = {b: 0.0 for b in m.bs_ids}
        e_rel = {b: 1.0 for b in m.bs_ids}
        audit_rec: Dict[str, Dict[str, float]] = {}

        for b in m.bs_ids:
            battery_pre = float(battery[b])
            served_load = load_recv.get(b, served_local[b])
            e_req_bus = (m.power_for_mode(b, mode[b], hour, served_load) * adt
                         if mode[b] != "O" else 0.0)

            anchor_active = policy.use_v2g and b in active_set
            evv = ev.get((b, hi), {}) if anchor_active else {}
            ev_energy_raw = float(evv.get("energy", 0.0)) if anchor_active else 0.0
            ev_power_raw_slot = (float(evv.get("power", 0.0)) * adt
                                 if anchor_active else 0.0)
            ev_energy_pre = ev_energy_raw
            ev_power_slot_pre = ev_power_raw_slot

            ev_load_raw = 0.0
            e_v2g_load_eff = 0.0
            if anchor_active and e_req_bus > EPS:
                ev_load_raw = min(e_req_bus / max(cfg.eta_v2g, EPS),
                                  ev_energy_raw, ev_power_raw_slot)
                e_v2g_load_eff = cfg.eta_v2g * max(0.0, ev_load_raw)
                ev_energy_raw -= ev_load_raw
                ev_power_raw_slot -= ev_load_raw

            remaining_bus = max(0.0, e_req_bus - e_v2g_load_eff)
            available_cell = max(0.0, battery[b] - cfg.soc_min * m.battery_kwh[b])
            required_cell = remaining_bus / max(cfg.eta_dis, EPS)
            battery_draw = min(required_cell, available_cell,
                               m.battery_discharge_cap_kwh(b, adt))
            battery[b] = max(cfg.soc_min * m.battery_kwh[b], battery[b] - battery_draw)
            supplied_bus = cfg.eta_dis * battery_draw
            shortage_bus = max(0.0, remaining_bus - supplied_bus)

            if shortage_bus > cfg.energy_feasibility_tol_kwh:
                if cfg.strict_energy_feasibility:
                    raise RuntimeError(
                        f"Pre-dispatch energy feasibility failed for {b}: "
                        f"shortage={shortage_bus:.6g} kWh, mode={mode[b]}, "
                        f"load={served_load:.6g}"
                    )
                e_rel[b] = max(0.0, 1.0 - shortage_bus / max(e_req_bus, EPS))
                ens[b] = shortage_bus

            e_v2g_recharge_eff = 0.0
            ev_recharge_raw = 0.0
            if (anchor_active and cfg.v2g_recharge_enabled
                    and ev_energy_raw > EPS and ev_power_raw_slot > EPS):
                target = min(m.battery_kwh[b], cfg.v2g_recharge_target_soc * m.battery_kwh[b])
                gap = max(0.0, target - battery[b])
                gap = min(gap, m.battery_charge_cap_kwh(b, adt))
                if gap > EPS:
                    ev_recharge_raw = min(gap / max(cfg.eta_v2g, EPS),
                                          ev_energy_raw, ev_power_raw_slot)
                    e_v2g_recharge_eff = cfg.eta_v2g * max(0.0, ev_recharge_raw)
                    battery[b] = min(m.battery_kwh[b], battery[b] + e_v2g_recharge_eff)
                    ev_energy_raw -= ev_recharge_raw
                    ev_power_raw_slot -= ev_recharge_raw

            if anchor_active:
                evv["energy"] = max(0.0, ev_energy_raw)
                ev[(b, hi)] = evv

            v2g_load_used[b] = e_v2g_load_eff
            v2g_recharge_used[b] = e_v2g_recharge_eff
            v2g_used[b] = e_v2g_load_eff + e_v2g_recharge_eff
            v2g_load_raw_used[b] = ev_load_raw
            v2g_recharge_raw_used[b] = ev_recharge_raw
            v2g_raw_used[b] = ev_load_raw + ev_recharge_raw
            bat_used[b] = battery_draw
            audit_rec[b] = {
                "battery_pre": battery_pre,
                "battery_post": float(battery[b]),
                "battery_after_draw": battery_pre - battery_draw,
                "battery_draw": battery_draw,
                "recharge_eff": e_v2g_recharge_eff,
                "e_req_bus": e_req_bus,
                "supplied_bus": supplied_bus + e_v2g_load_eff,
                "ev_energy_pre": ev_energy_pre,
                "ev_power_slot": ev_power_slot_pre,
                "ev_raw_used": ev_load_raw + ev_recharge_raw,
                "ev_load_raw": ev_load_raw,
                "ev_recharge_raw": ev_recharge_raw,
                "anchor_active": float(anchor_active),
                "shortage_bus": shortage_bus,
            }
        self._last_dispatch_audit = audit_rec

        return (v2g_used, v2g_load_used, v2g_recharge_used,
                v2g_raw_used, v2g_load_raw_used, v2g_recharge_raw_used,
                bat_used, ens, e_rel)

    # ==================================================================
    def _finalise_served(self, mm, served_local, e_rel, load_recv, demand, mode):
        """Aggregate delivered local and reassociated traffic.

        Handover loss is already embedded in transfer_efficiency and therefore
        is not applied a second time here.
        """
        m = self.m
        served = {}
        mig_to = {b: 0.0 for b in m.bs_ids}
        mig_from = {b: 0.0 for b in m.bs_ids}
        total_mig = 0.0
        total_mig_from_off = 0.0
        for j in m.bs_ids:
            local = served_local[j] * e_rel[j]
            recv = 0.0
            for i in m.bs_ids:
                if i == j:
                    continue
                amt = mm.get((j, i), 0.0) * e_rel[i]
                if amt <= EPS:
                    continue
                recv += amt
                total_mig += amt
                if mode.get(j) == "O":
                    total_mig_from_off += amt
                mig_to[i] += amt
                mig_from[j] += amt
            served[j] = min(demand[j], local + recv)
        return served, mig_to, mig_from, total_mig, total_mig_from_off

    # ------------------------------------------------------------------
    def representative_idx(
            self, scenarios: pd.DataFrame,
            policy_results: Optional[pd.DataFrame] = None) -> int:
        """Select the temporal example without cherry-picking a best case.

        Once online results exist, the manuscript example is the injected-
        stress scenario whose Proposed MTR is closest to the stratum median.
        The duration-based HILF rule is retained only as a deterministic
        fallback for reduced policy sets or diagnostic runs without stress.
        """
        if policy_results is not None and not policy_results.empty:
            pr = policy_results[
                policy_results["policy"].astype(str) == "lyapunov_anchor"
            ].copy()
            if "is_stress_hilf" in pr.columns:
                pr = pr[pr["is_stress_hilf"].fillna(False).astype(bool)]
            else:
                stress_ids = set(scenarios.loc[
                    scenarios.get(
                        "is_stress_hilf",
                        pd.Series(False, index=scenarios.index),
                    ).fillna(False).astype(bool),
                    "scenario_index",
                ].astype(int))
                pr = pr[pr["scenario_index"].astype(int).isin(stress_ids)]
            if not pr.empty:
                metric = ("managed_traffic_ratio"
                          if "managed_traffic_ratio" in pr.columns else "qos")
                values = pd.to_numeric(pr[metric], errors="coerce")
                pr = pr.loc[values.notna()].copy()
                if not pr.empty:
                    pr["_metric"] = pd.to_numeric(
                        pr[metric], errors="coerce")
                    target = float(pr["_metric"].median())
                    pr["_distance"] = (pr["_metric"] - target).abs()
                    return int(pr.sort_values(
                        ["_distance", "scenario_index"],
                        kind="mergesort",
                    ).iloc[0]["scenario_index"])

        h = scenarios[scenarios["is_hilf"].astype(bool)]
        if h.empty:
            return int(scenarios.iloc[0]["scenario_index"])
        cfg = self.cfg
        h = h.copy()
        # Use the configured HILF duration quantile for the mechanism figure.
        # The previous max_duration/2 target selected a severe long outage,
        # which made the representative plot look like a worst-case stress case.
        q = float(np.clip(cfg.representative_hilf_quantile, 0.05, 0.95))
        target_duration = float(h["duration_h"].quantile(q))
        target_start = float(h["start_hour"].median())
        dur_scale = max(float(h["duration_h"].std(ddof=0)), cfg.dt_h)
        start_scale = max(float(h["start_hour"].std(ddof=0)), 1.0)
        h["score"] = ((h["duration_h"] - target_duration).abs() / dur_scale
                      + 0.25 * (h["start_hour"] - target_start).abs() / start_scale)
        return int(h.sort_values("score").iloc[0]["scenario_index"])


# ======================================================================
# ===  MODULE: analysis.py
# ======================================================================

# ----------------------------------------------------------------------
def cvar(losses: np.ndarray, alpha: float = 0.95) -> float:
    arr = np.asarray(losses, float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    var = np.quantile(arr, alpha)
    tail = arr[arr >= var - EPS]
    return float(tail.mean()) if tail.size else float(var)


def bootstrap_bca(data, stat_fn, n_boot=1000, ci=0.95, rng=None
                  ) -> Tuple[float, float, float]:
    data = np.asarray(data, float)
    data = data[np.isfinite(data)]
    if data.size < 4:
        pt = float(stat_fn(data)) if data.size else float("nan")
        return pt, float("nan"), float("nan")
    if rng is None:
        rng = np.random.default_rng(0)
    pt = float(stat_fn(data))
    boots = np.array([float(stat_fn(rng.choice(data, data.size, replace=True)))
                      for _ in range(n_boot)])
    if not _HAVE_SCIPY:
        a = (1.0 - ci) / 2.0
        lo, hi = np.percentile(boots, [100 * a, 100 * (1.0 - a)])
        return pt, float(lo), float(hi)

    z0 = sp_stats.norm.ppf(np.clip(np.mean(boots < pt) + EPS, EPS, 1 - EPS))
    jack = np.array([float(stat_fn(np.delete(data, i))) for i in range(data.size)])
    jm = jack.mean()
    num = np.sum((jm - jack) ** 3)
    den = 6.0 * (np.sum((jm - jack) ** 2) ** 1.5)
    acc = num / den if abs(den) > EPS else 0.0
    a = (1 - ci) / 2

    def adj(z):
        return 100 * sp_stats.norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))
    lo = float(np.percentile(boots, np.clip(adj(sp_stats.norm.ppf(a)), 0, 100)))
    hi = float(np.percentile(boots, np.clip(adj(sp_stats.norm.ppf(1 - a)), 0, 100)))
    return pt, lo, hi


def wilcoxon(a, b) -> Tuple[float, float, int]:
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = (a - b)[np.isfinite(a - b) & (a != b)]
    if d.size < 5:
        return float("nan"), float("nan"), int(d.size)
    if not _HAVE_SCIPY:
        # Fallback: normal approximation to the paired signed-rank statistic.
        ranks = pd.Series(np.abs(d)).rank(method="average").to_numpy(float)
        w_pos = float(ranks[d > 0].sum())
        w_neg = float(ranks[d < 0].sum())
        stat = min(w_pos, w_neg)
        n = float(d.size)
        mu = n * (n + 1.0) / 4.0
        sigma = math.sqrt(n * (n + 1.0) * (2.0 * n + 1.0) / 24.0)
        if sigma <= EPS:
            return stat, float("nan"), int(d.size)
        z = abs((stat - mu) / sigma)
        p = math.erfc(z / math.sqrt(2.0))
        return stat, float(min(1.0, max(0.0, p))), int(d.size)
    r = sp_stats.wilcoxon(d, alternative="two-sided")
    return float(r.statistic), float(r.pvalue), int(d.size)


# Policy-order helper is defined in the figures module to avoid duplicate
# single-file definitions when the code is later split into modules.


# ----------------------------------------------------------------------
def aggregate_policy_metrics(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed + 99)
    rows = []
    for pol, g in df.groupby("policy"):
        h = g[g["is_hilf"].astype(bool)]
        q = g["qos"].dropna().to_numpy(float)
        qh = h["qos"].dropna().to_numpy(float)
        _, lo, hi = bootstrap_bca(q, np.mean, cfg.n_bootstrap, cfg.ci_level, rng)
        _, hlo, hhi = bootstrap_bca(qh, np.mean, cfg.n_bootstrap, cfg.ci_level, rng)
        rows.append({
            "policy": pol, "n": len(g), "n_hilf": len(h),
            "mean_qos": float(g["qos"].mean()),
            "mean_critical_qos": float(g["critical_qos"].mean()) if "critical_qos" in g else float(g["qos"].mean()),
            "mean_full_traffic_equivalent_qos": float(g["full_traffic_equivalent_qos"].mean()) if "full_traffic_equivalent_qos" in g else float("nan"),
            "critical_slice_fraction": float(g["critical_slice_fraction"].iloc[0]) if "critical_slice_fraction" in g else float(cfg.critical_slice_fraction),
            "mean_qos_ci_lo": lo, "mean_qos_ci_hi": hi,
            "median_qos": float(g["qos"].median()),
            "p10_qos": float(np.percentile(q, 10)) if q.size else float("nan"),
            "mean_qos_hilf": float(h["qos"].mean()) if len(h) else float("nan"),
            "mean_critical_qos_hilf": float(h["critical_qos"].mean()) if "critical_qos" in h and len(h) else (float(h["qos"].mean()) if len(h) else float("nan")),
            "mean_full_traffic_equivalent_qos_hilf": float(h["full_traffic_equivalent_qos"].mean()) if "full_traffic_equivalent_qos" in h and len(h) else float("nan"),
            "hilf_ci_lo": hlo, "hilf_ci_hi": hhi,
            "p10_qos_hilf": float(np.percentile(qh, 10)) if qh.size else float("nan"),
            "cvar95_loss": cvar(1 - q, cfg.cvar_alpha),
            "cvar95_loss_hilf": cvar(1 - qh, cfg.cvar_alpha) if qh.size else float("nan"),
            "prob_below_target": float((g["qos"] < cfg.target_qos).mean()),
            "prob_below_critical": float((g["qos"] < cfg.qos_critical).mean()),
            "prob_below_critical_hilf": float((h["qos"] < cfg.qos_critical).mean()) if len(h) else float("nan"),
            # All-scenario migration metrics. These are useful for headline statements
            # such as "only x% of total network demand is reassociated."
            "mean_migration_share": float(g["migration_share"].mean()) if "migration_share" in g else float("nan"),
            "mean_migrated_from_off_h": float(g["migrated_from_off_h"].mean()) if "migrated_from_off_h" in g else float("nan"),
            "mean_migration_from_off_share": float(g["migration_from_off_share"].mean()) if "migration_from_off_share" in g else float("nan"),
            "mean_migration_from_off_demand_share": float((g["migrated_from_off_h"] / g["demand_h"].replace(0, np.nan)).mean()) if {"migrated_from_off_h", "demand_h"}.issubset(g.columns) else float("nan"),

            # HILF-only mechanism metrics. Fig. 5/Mechanism decomposition uses
            # these consistently so that all panels describe the same scenario subset.
            "mean_migration_share_hilf": float(h["migration_share"].mean()) if "migration_share" in h and len(h) else float("nan"),
            "mean_migrated_from_off_h_hilf": float(h["migrated_from_off_h"].mean()) if "migrated_from_off_h" in h and len(h) else float("nan"),
            "mean_migration_from_off_share_hilf": float(h["migration_from_off_share"].mean()) if "migration_from_off_share" in h and len(h) else float("nan"),
            "mean_migration_from_off_demand_share_hilf": float((h["migrated_from_off_h"] / h["demand_h"].replace(0, np.nan)).mean()) if {"migrated_from_off_h", "demand_h"}.issubset(h.columns) and len(h) else float("nan"),
            "mean_v2g_kwh_hilf": float(h["v2g_kwh"].mean()) if len(h) else float("nan"),
            "mean_v2g_raw_kwh_hilf": float(h["v2g_raw_kwh"].mean()) if "v2g_raw_kwh" in h and len(h) else float("nan"),
            "mean_survival_crit_h": float(h["survival_critical_h"].mean()) if "survival_critical_h" in h and len(h) else float("nan"),
            "mean_active_anchors_hilf": float(h["mean_active_anchors"].mean()) if "mean_active_anchors" in h and len(h) else float("nan"),
            "mean_depleted_bs_hilf": float(h["mean_depleted_bs"].mean()) if "mean_depleted_bs" in h and len(h) else float("nan"),
            "mean_depleted_non_anchor_bs_hilf": float(h["mean_depleted_non_anchor_bs"].mean()) if "mean_depleted_non_anchor_bs" in h and len(h) else float("nan"),
            "mean_max_depleted_bs_hilf": float(h["max_depleted_bs"].mean()) if "max_depleted_bs" in h and len(h) else float("nan"),
            "mean_unavailable_bs_hilf": float(h["mean_unavailable_bs"].mean()) if "mean_unavailable_bs" in h and len(h) else float("nan"),
            "mean_unavailable_non_anchor_bs_hilf": float(h["mean_unavailable_non_anchor_bs"].mean()) if "mean_unavailable_non_anchor_bs" in h and len(h) else float("nan"),
            "mean_max_unavailable_bs_hilf": float(h["max_unavailable_bs"].mean()) if "max_unavailable_bs" in h and len(h) else float("nan"),
            "mean_worst_bs_mtr_hilf": float(h["worst_bs_mtr"].mean()) if "worst_bs_mtr" in h and len(h) else float("nan"),
            "mean_p10_bs_mtr_hilf": float(h["p10_bs_mtr"].mean()) if "p10_bs_mtr" in h and len(h) else float("nan"),
            "mean_jain_bs_mtr_hilf": float(h["jain_bs_mtr"].mean()) if "jain_bs_mtr" in h and len(h) else float("nan"),
            "mean_total_cost_hilf": float(h["total_cost_eur"].mean()) if "total_cost_eur" in h and len(h) else float("nan"),
            "mean_deg_cost_hilf": float(h["deg_cost_eur"].mean()) if "deg_cost_eur" in h and len(h) else float("nan"),
            "mean_runtime_s": float(g["runtime_s"].mean()) if "runtime_s" in g else float("nan"),
            "median_runtime_s": float(g["runtime_s"].median()) if "runtime_s" in g else float("nan"),
            "p95_runtime_s": float(np.percentile(g["runtime_s"].dropna(), 95)) if "runtime_s" in g and g["runtime_s"].dropna().size else float("nan"),
        })
    out = pd.DataFrame(rows)
    out["_o"] = out["policy"].map({p: i for i, p in enumerate(POLICY_ORDER)}).fillna(99)
    out = out.sort_values("_o").drop(columns="_o")

    # Wilcoxon vs the battery-only baseline (internal key: independent)
    piv = df.pivot_table(index="scenario_index", columns="policy", values="qos", aggfunc="first")
    if "independent" in piv.columns:
        wt = []
        for pol in out["policy"]:
            if pol == "independent" or pol not in piv.columns:
                continue
            pair = piv[[pol, "independent"]].dropna()
            st, pv, neff = wilcoxon(pair[pol].to_numpy(float),
                                    pair["independent"].to_numpy(float))
            wt.append({"policy": pol, "wilcoxon_stat": st, "wilcoxon_pval": pv,
                       "wilcoxon_effective_n": neff,
                       "wilcoxon_n_pairs": int(len(pair)),
                       "wilcoxon_n_zero_removed": int(len(pair) - neff)})
        if wt:
            out = out.merge(pd.DataFrame(wt), on="policy", how="left")

    hilf_idx = df.loc[df["is_hilf"].astype(bool), "scenario_index"].astype(int).unique()
    hpiv = piv[piv.index.isin(hilf_idx)] if len(hilf_idx) else pd.DataFrame()
    if not hpiv.empty and "independent" in hpiv.columns:
        wt_h = []
        for pol in out["policy"]:
            if pol == "independent" or pol not in hpiv.columns:
                continue
            pair = hpiv[[pol, "independent"]].dropna()
            st, pv, neff = wilcoxon(pair[pol].to_numpy(float), pair["independent"].to_numpy(float))
            wt_h.append({"policy": pol, "wilcoxon_hilf_stat": st,
                         "wilcoxon_hilf_pval": pv,
                         "wilcoxon_hilf_effective_n": neff,
                         "wilcoxon_hilf_n_pairs": int(len(pair)),
                         "wilcoxon_hilf_n_zero_removed": int(len(pair) - neff)})
        if wt_h:
            out = out.merge(pd.DataFrame(wt_h), on="policy", how="left")
    return out


def aggregate_optimality_gap(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Status-aware per-policy gap vs certified MILP bound.

    A Gurobi solve with a time limit can return a feasible incumbent rather than
    a proven optimum.  Horizon-capped quick MILP runs are also not comparable
    with full-duration online controllers.  Therefore the headline gap uses
    only scenarios whose MILP status is Optimal and whose MILP horizon covers
    the whole outage.  Other solves remain in the exported scenario table and
    MILP-status table as references.
    """
    if "milp_clairvoyant" not in set(df["policy"]):
        return pd.DataFrame()
    milp = df[df["policy"].astype(str) == "milp_clairvoyant"].copy()
    if "milp_gap_valid" in milp.columns:
        valid_idx = set(milp.loc[milp["milp_gap_valid"].astype(bool), "scenario_index"].astype(int))
    else:
        valid_idx = set(milp.loc[milp.get("milp_status", "") == "Optimal", "scenario_index"].astype(int))
    if not valid_idx:
        return pd.DataFrame()
    dvalid = df[df["scenario_index"].astype(int).isin(valid_idx)].copy()
    piv = dvalid.pivot_table(index="scenario_index", columns="policy",
                             values="qos", aggfunc="first")
    if "milp_clairvoyant" not in piv.columns:
        return pd.DataFrame()
    opt = piv["milp_clairvoyant"]
    rng = np.random.default_rng(cfg.seed + 123)
    rows = []
    total_milp = int((df["policy"].astype(str) == "milp_clairvoyant").sum())
    n_valid = int(len(valid_idx))
    for pol in piv.columns:
        if pol == "milp_clairvoyant":
            continue
        raw_gap = (opt - piv[pol]).dropna().to_numpy(float)
        tol = float(cfg.gap_numerical_tol)
        # Gurobi and reporting round-off can produce gaps of order 1e-6 even
        # when the certified MILP solution dominates. Treat solver-scale noise
        # as zero, but retain any material negative gap as a bound violation.
        gap = np.where(np.abs(raw_gap) <= tol, 0.0, raw_gap)
        opt_aligned = opt.loc[(opt - piv[pol]).dropna().index].to_numpy(float)
        rel = np.divide(gap, opt_aligned,
                        out=np.full_like(gap, np.nan, dtype=float),
                        where=np.abs(opt_aligned) > EPS)
        rel = rel[np.isfinite(rel)]
        pt, lo, hi = bootstrap_bca(gap, np.mean, cfg.n_bootstrap, cfg.ci_level, rng)
        rows.append({
            "policy": pol,
            "n_valid_gap_scenarios": n_valid,
            "n_total_milp_scenarios": total_milp,
            "valid_gap_fraction": safe_div(n_valid, total_milp),
            "mean_abs_gap": pt, "gap_ci_lo": lo, "gap_ci_hi": hi,
            "mean_abs_gap_pp": 100 * pt,
            "gap_ci_lo_pp": 100 * lo,
            "gap_ci_hi_pp": 100 * hi,
            "median_abs_gap": float(np.median(gap)) if gap.size else float("nan"),
            "median_abs_gap_pp": 100 * float(np.median(gap)) if gap.size else float("nan"),
            "p90_abs_gap": float(np.percentile(gap, 90)) if gap.size else float("nan"),
            "p90_abs_gap_pp": 100 * float(np.percentile(gap, 90)) if gap.size else float("nan"),
            "mean_rel_gap_pct": 100 * float(np.mean(rel)) if rel.size else float("nan"),
            "frac_within_1pct": float(np.mean(gap <= 0.01)) if gap.size else float("nan"),
            "frac_within_5pct": float(np.mean(gap <= 0.05)) if gap.size else float("nan"),
            "n_bound_violations": int(np.sum(gap < -tol)) if gap.size else 0,
            "worst_bound_violation": float(np.min(gap)) if gap.size else float("nan"),
            "gap_numerical_tolerance": tol,
        })
    out = pd.DataFrame(rows)
    out["_o"] = out["policy"].map({p: i for i, p in enumerate(POLICY_ORDER)}).fillna(99)
    return out.sort_values("_o").drop(columns="_o")


# ======================================================================
# REVISION OUTPUTS (COMNET-D-26-07429)
# ======================================================================
def _bool_series(df: pd.DataFrame, col: str, default: bool = False) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index)
    return df[col].fillna(default).astype(bool)


def aggregate_constraint_audit(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Constraint-by-constraint audit of the online policies (comment 2.3).

    For every policy and constraint class: number of scenarios, number of
    interval-level checks, number of checks whose excess over the right-hand
    side exceeds the tolerance, and the largest excess observed.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    online = df[df["policy"].astype(str) != "milp_clairvoyant"]
    classes = list(ClusterSimulator.AUDIT_CLASSES)
    rows = []
    for pol, g in online.groupby("policy"):
        for c in classes:
            ncol = f"audit_{c}_n_violations"
            if ncol not in g.columns:
                continue
            rows.append({
                "policy": str(pol),
                "constraint_class": c,
                "n_scenarios": int(len(g)),
                "n_checks": int(pd.to_numeric(g[f"audit_{c}_n_checks"], errors="coerce").sum()),
                "n_violations": int(pd.to_numeric(g[ncol], errors="coerce").sum()),
                "n_scenarios_with_violation": int((pd.to_numeric(g[ncol], errors="coerce") > 0).sum()),
                "max_violation": float(pd.to_numeric(g[f"audit_{c}_max_violation"], errors="coerce").max()),
                "tolerance": float(cfg.audit_tol),
            })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["_p"] = out["policy"].map({p: i for i, p in enumerate(POLICY_ORDER)}).fillna(99)
    out["_c"] = out["constraint_class"].map({c: i for i, c in enumerate(classes)})
    return out.sort_values(["_p", "_c"]).drop(columns=["_p", "_c"])


def aggregate_battery_rate_summary(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Observed stationary-battery C-rates and how often the limits bind."""
    if df is None or df.empty or "max_battery_charge_c_rate" not in df.columns:
        return pd.DataFrame()
    online = df[df["policy"].astype(str) != "milp_clairvoyant"]
    rows = []
    for pol, g in online.groupby("policy"):
        ch = pd.to_numeric(g["max_battery_charge_c_rate"], errors="coerce")
        di = pd.to_numeric(g["max_battery_discharge_c_rate"], errors="coerce")
        rows.append({
            "policy": str(pol),
            "charge_c_rate_limit": float(cfg.batt_charge_c_rate),
            "discharge_c_rate_limit": float(cfg.batt_discharge_c_rate),
            "max_charge_c_rate": float(ch.max()),
            "p95_scenario_max_charge_c_rate": float(ch.quantile(0.95)),
            "max_discharge_c_rate": float(di.max()),
            "p95_scenario_max_discharge_c_rate": float(di.quantile(0.95)),
            "bs_intervals_charge_limit_binding": int(pd.to_numeric(
                g.get("n_bs_intervals_charge_limit_binding", 0), errors="coerce").sum()),
            "bs_intervals_discharge_limit_binding": int(pd.to_numeric(
                g.get("n_bs_intervals_discharge_limit_binding", 0), errors="coerce").sum()),
        })
    out = pd.DataFrame(rows)
    out["_p"] = out["policy"].map({p: i for i, p in enumerate(POLICY_ORDER)}).fillna(99)
    return out.sort_values("_p").drop(columns="_p")


def _scenario_subset_masks(sc: pd.DataFrame) -> List[Tuple[str, pd.Series]]:
    hilf = _bool_series(sc, "is_hilf")
    stress = _bool_series(sc, "is_stress_hilf")
    return [
        ("all", pd.Series(True, index=sc.index)),
        ("non_extended", ~hilf),
        ("extended_all", hilf),
        ("extended_regular", hilf & ~stress),
        ("injected_stress", stress),
        ("regular_all", ~stress),
    ]


def _scenario_class_series(d: pd.DataFrame) -> pd.Series:
    hilf = _bool_series(d, "is_hilf")
    stress = _bool_series(d, "is_stress_hilf")
    return pd.Series(np.where(stress, "injected_stress",
                              np.where(hilf, "regular_extended", "regular_short")),
                     index=d.index)


def aggregate_scenario_composition(scenarios: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """How many scenarios of each class are evaluated (comment 4.6).

    regular_short     regular outage, D <= 1.5 h
    regular_extended  regular outage, D > 1.5 h
    injected_stress   deliberately injected long daytime outage (always extended)
    """
    if scenarios is None or scenarios.empty:
        return pd.DataFrame()
    sc = scenarios.copy()
    sc["scenario_class"] = _scenario_class_series(sc)
    cert = pd.Series(dtype=bool)
    if df is not None and not df.empty and "milp_clairvoyant" in set(df["policy"].astype(str)):
        m = df[df["policy"].astype(str) == "milp_clairvoyant"].set_index("scenario_index")
        cert = _bool_series(m, "milp_gap_valid")
    groups = [("regular_short", sc["scenario_class"] == "regular_short"),
              ("regular_extended", sc["scenario_class"] == "regular_extended"),
              ("injected_stress", sc["scenario_class"] == "injected_stress"),
              ("regular_all", sc["scenario_class"] != "injected_stress"),
              ("extended_all", sc["scenario_class"] != "regular_short"),
              ("all", pd.Series(True, index=sc.index))]
    rows = []
    for name, mask in groups:
        g = sc.loc[mask]
        dur = pd.to_numeric(g["duration_h"], errors="coerce")
        ids = g["scenario_index"].astype(int)
        rows.append({
            "scenario_class": name,
            "n_scenarios": int(len(g)),
            "share_of_all_pct": 100.0 * safe_div(len(g), len(sc)),
            "duration_min_h": float(dur.min()) if len(g) else np.nan,
            "duration_median_h": float(dur.median()) if len(g) else np.nan,
            "duration_mean_h": float(dur.mean()) if len(g) else np.nan,
            "duration_max_h": float(dur.max()) if len(g) else np.nan,
            "start_hour_min": float(pd.to_numeric(g["start_hour"], errors="coerce").min()) if len(g) else np.nan,
            "start_hour_max": float(pd.to_numeric(g["start_hour"], errors="coerce").max()) if len(g) else np.nan,
            "n_milp_certified": (int(cert.reindex(ids).fillna(False).astype(bool).sum())
                                 if len(cert) else np.nan),
        })
    return pd.DataFrame(rows)


def aggregate_headline_by_class(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Table-4 style results reported separately for regular and stress cases.

    The stress scenarios are injected on purpose, so pooled averages mix two
    different populations.  This table keeps them apart (comment 4.6).
    """
    if df is None or df.empty:
        return pd.DataFrame()
    d = df.copy()
    d["scenario_class"] = _scenario_class_series(d)
    piv = d.pivot_table(index="scenario_index", columns="policy", values="qos", aggfunc="first")
    cls = d.drop_duplicates("scenario_index").set_index("scenario_index")["scenario_class"]
    worst = d.pivot_table(index="scenario_index", columns="policy",
                          values="worst_bs_mtr", aggfunc="first") if "worst_bs_mtr" in d.columns else None
    classes = [("regular_all", cls.index[cls != "injected_stress"]),
               ("regular_extended", cls.index[cls == "regular_extended"]),
               ("injected_stress", cls.index[cls == "injected_stress"])]
    rows = []
    rng = np.random.default_rng(cfg.seed + 31337)
    for pol in [p for p in POLICY_ORDER if p in piv.columns]:
        row = {"policy": pol, "label": POLICY_LABELS.get(pol, pol)}
        for name, ids in classes:
            q = piv.loc[ids, pol].dropna().to_numpy(float)
            row[f"{name}_n"] = int(q.size)
            row[f"{name}_mean_mtr_pct"] = 100 * float(np.mean(q)) if q.size else np.nan
            row[f"{name}_p10_mtr_pct"] = 100 * float(np.percentile(q, 10)) if q.size else np.nan
            row[f"{name}_share_below_80_pct"] = 100 * float(np.mean(q < cfg.qos_critical)) if q.size else np.nan
            if worst is not None and pol in worst.columns:
                w = worst.loc[ids, pol].dropna().to_numpy(float)
                row[f"{name}_mean_min_bs_mtr_pct"] = 100 * float(np.mean(w)) if w.size else np.nan
            if "independent" in piv.columns and pol != "independent" and q.size:
                pair = piv.loc[ids, [pol, "independent"]].dropna()
                diff = 100 * (pair[pol].to_numpy(float) - pair["independent"].to_numpy(float))
                pt, lo, hi = bootstrap_bca(diff, np.mean, cfg.n_bootstrap, cfg.ci_level, rng)
                row[f"{name}_gain_vs_battery_only_pp"] = float(pt)
                row[f"{name}_gain_ci_lo_pp"] = float(lo)
                row[f"{name}_gain_ci_hi_pp"] = float(hi)
        rows.append(row)
    return pd.DataFrame(rows)


def export_headline_by_class_latex(tab: pd.DataFrame, comp: pd.DataFrame, out_dir: Path) -> None:
    if tab is None or tab.empty:
        return
    n = {r["scenario_class"]: int(r["n_scenarios"]) for _, r in comp.iterrows()} if comp is not None and not comp.empty else {}
    def f(x, k=2):
        return "--" if x is None or not np.isfinite(x) else f"{x:.{k}f}"
    lines = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Service continuity reported separately for regular outages and injected-stress outages.}",
             r"\label{tab:results_by_class}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
             r" & \multicolumn{1}{c}{Regular, all} & \multicolumn{3}{c}{Regular extended}"
             r" & \multicolumn{3}{c}{Injected stress} \\",
             r"\cmidrule(lr){2-2}\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             (r"\textbf{Policy} & Mean [\%] & Mean [\%] & P10 [\%] & Gain [pp] & Mean [\%] & P10 [\%] & Gain [pp] \\"),
             (rf" & ($n={n.get('regular_all', '')}$) & \multicolumn{{3}}{{c}}{{($n={n.get('regular_extended', '')}$)}}"
              rf" & \multicolumn{{3}}{{c}}{{($n={n.get('injected_stress', '')}$)}} \\"),
             r"\midrule"]
    for _, r in tab.iterrows():
        lines.append(" & ".join([
            str(r["label"]),
            f(r.get("regular_all_mean_mtr_pct")),
            f(r.get("regular_extended_mean_mtr_pct")), f(r.get("regular_extended_p10_mtr_pct")),
            f(r.get("regular_extended_gain_vs_battery_only_pp", np.nan)),
            f(r.get("injected_stress_mean_mtr_pct")), f(r.get("injected_stress_p10_mtr_pct")),
            f(r.get("injected_stress_gain_vs_battery_only_pp", np.nan)),
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    ensure_dir(out_dir / "latex")
    (out_dir / "latex" / "tab_results_by_scenario_class.tex").write_text("\n".join(lines), encoding="utf-8")


def aggregate_milp_uncertified_details(df: pd.DataFrame) -> pd.DataFrame:
    """Solver details for every MILP scenario that is not certified (2.6)."""
    if df is None or df.empty or "milp_clairvoyant" not in set(df["policy"].astype(str)):
        return pd.DataFrame()
    milp = df[df["policy"].astype(str) == "milp_clairvoyant"].copy()
    cert = _bool_series(milp, "milp_gap_valid")
    unc = milp.loc[~cert].copy()
    if unc.empty:
        return pd.DataFrame()
    prop = (df[df["policy"].astype(str) == "lyapunov_anchor"]
            .set_index("scenario_index")["qos"])
    myo = (df[df["policy"].astype(str) == "myopic_anchor"]
           .set_index("scenario_index")["qos"])
    rows = []
    for _, r in unc.iterrows():
        idx = int(r["scenario_index"])
        ub = float(r.get("milp_mtr_upper_bound", np.nan))
        inc = float(r["qos"])
        p = float(prop.get(idx, np.nan))
        my = float(myo.get(idx, np.nan))
        rows.append({
            "scenario_id": r.get("scenario_id"),
            "scenario_index": idx,
            "scenario_class": ("injected_stress" if bool(r.get("is_stress_hilf", False))
                               else ("extended_regular" if bool(r.get("is_hilf", False))
                                     else "non_extended")),
            "duration_h": float(r.get("duration_h", np.nan)),
            "solver_status": r.get("milp_status"),
            "termination_reason": r.get("milp_termination_reason", r.get("milp_certification_reason")),
            "certification_reason": r.get("milp_certification_reason"),
            "primary_pass_completed": bool(r.get("milp_primary_pass_completed", False)),
            "incumbent_served_volume": float(r.get("milp_primary_incumbent_volume", np.nan)),
            "best_bound_served_volume": float(r.get("milp_primary_bound_volume", np.nan)),
            "primary_relative_gap": float(r.get("milp_primary_relative_gap", np.nan)),
            "reported_mip_gap": float(r.get("milp_relative_gap", np.nan)),
            "incumbent_mtr_pct": 100.0 * inc,
            "mtr_upper_bound_pct": 100.0 * ub if np.isfinite(ub) else np.nan,
            "proposed_mtr_pct": 100.0 * p,
            "myopic_mtr_pct": 100.0 * my,
            "proposed_gap_to_incumbent_pp": 100.0 * (inc - p),
            "proposed_gap_to_upper_bound_pp": 100.0 * (ub - p) if np.isfinite(ub) else np.nan,
            "runtime_s": float(r.get("milp_runtime_s", np.nan)),
            "node_count": float(r.get("milp_node_count", np.nan)),
            "solution_count": int(r.get("milp_solution_count", 0) or 0),
            "n_steps": int(r.get("milp_n_steps", 0) or 0),
        })
    return pd.DataFrame(rows).sort_values(["scenario_class", "duration_h"])


def aggregate_gap_by_certification_subset(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Gaps to the full-information benchmark, reported per subset (2.6, 4.6).

    Three references are kept separate:
      * solver-certified incumbent gap (within numerical tolerance), certified scenarios only;
      * gap to incumbent: time-limited incumbent (descriptive, may be < 0);
      * gap to upper bound: MILP best bound on the primary objective.  Because
        the bound is valid for every scenario, this is an upper bound on the
        true gap, also for uncertified scenarios.
    """
    if df is None or df.empty or "milp_clairvoyant" not in set(df["policy"].astype(str)):
        return pd.DataFrame()
    milp = df[df["policy"].astype(str) == "milp_clairvoyant"].set_index("scenario_index")
    cert = _bool_series(milp, "milp_gap_valid")
    ub = pd.to_numeric(milp.get("milp_mtr_upper_bound", milp["qos"]), errors="coerce")
    ub = ub.where(ub.notna(), 1.0)
    inc = milp["qos"].astype(float)
    sc = milp.reset_index()
    tol = float(cfg.gap_numerical_tol)
    subsets = _scenario_subset_masks(sc)
    subsets += [
        ("milp_certified", cert.reset_index(drop=True)),
        ("milp_not_certified", ~cert.reset_index(drop=True)),
    ]
    rng = np.random.default_rng(cfg.seed + 4242)
    rows = []
    online = [p for p in POLICY_ORDER if p != "milp_clairvoyant"
              and p in set(df["policy"].astype(str))]
    piv = df.pivot_table(index="scenario_index", columns="policy", values="qos", aggfunc="first")
    for subset, mask in subsets:
        mask = pd.Series(np.asarray(mask, bool), index=sc.index)
        ids = sc.loc[mask, "scenario_index"].astype(int).to_numpy()
        if ids.size == 0:
            continue
        c_ids = [i for i in ids if bool(cert.get(i, False))]
        for pol in online:
            if pol not in piv.columns:
                continue
            pv = piv.loc[ids, pol].astype(float)
            g_inc = 100.0 * (inc.loc[ids].to_numpy(float) - pv.to_numpy(float))
            g_ub = 100.0 * (ub.loc[ids].to_numpy(float) - pv.to_numpy(float))
            g_ub = np.where(np.abs(g_ub) <= 100 * tol, 0.0, g_ub)
            if c_ids:
                g_ex = 100.0 * (inc.loc[c_ids].to_numpy(float) - piv.loc[c_ids, pol].to_numpy(float))
                g_ex = np.where(np.abs(g_ex) <= 100 * tol, 0.0, g_ex)
                ex_pt, ex_lo, ex_hi = bootstrap_bca(g_ex, np.mean, cfg.n_bootstrap, cfg.ci_level, rng)
            else:
                g_ex = np.asarray([], float)
                ex_pt = ex_lo = ex_hi = np.nan
            ub_pt, ub_lo, ub_hi = bootstrap_bca(g_ub, np.mean, cfg.n_bootstrap, cfg.ci_level, rng)
            rows.append({
                "subset": subset,
                "policy": pol,
                "n_scenarios": int(ids.size),
                "n_certified": int(len(c_ids)),
                "n_primary_objective_certified": int(_bool_series(
                    milp.loc[ids], "milp_primary_certified").sum()),
                "certified_fraction": safe_div(len(c_ids), ids.size),
                "policy_mean_mtr_pct": 100.0 * float(pv.mean()),
                "milp_incumbent_mean_mtr_pct": 100.0 * float(inc.loc[ids].mean()),
                "milp_upper_bound_mean_mtr_pct": 100.0 * float(ub.loc[ids].mean()),
                "exact_gap_mean_pp": float(ex_pt),
                "exact_gap_ci_lo_pp": float(ex_lo),
                "exact_gap_ci_hi_pp": float(ex_hi),
                "exact_gap_within_1pp_fraction": float(np.mean(g_ex <= 1.0)) if g_ex.size else np.nan,
                "exact_gap_min_pp": float(np.min(g_ex)) if g_ex.size else np.nan,
                "gap_to_incumbent_mean_pp": float(np.mean(g_inc)),
                "gap_to_incumbent_min_pp": float(np.min(g_inc)),
                "gap_upper_bound_mean_pp": float(ub_pt),
                "gap_upper_bound_ci_lo_pp": float(ub_lo),
                "gap_upper_bound_ci_hi_pp": float(ub_hi),
                "gap_upper_bound_max_pp": float(np.max(g_ub)),
                "n_trivial_bound": int(np.sum(~np.isfinite(pd.to_numeric(
                    milp.loc[ids].get("milp_primary_bound_volume", pd.Series(np.nan, index=ids)),
                    errors="coerce").to_numpy(float)) | (milp.loc[ids].get("milp_primary_bound_source", pd.Series("", index=ids)).to_numpy() == "analytical_MTR_le_1"))),
            })
    return pd.DataFrame(rows)


def aggregate_wilcoxon_details(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Sample sizes behind every reported Wilcoxon test (comment N4).

    The test discards pairs with an exactly zero difference before ranking
    (Wilcoxon's original zero method); the remaining pairs form n_eff.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    piv = df.pivot_table(index="scenario_index", columns="policy", values="qos", aggfunc="first")
    sc = df.drop_duplicates("scenario_index").set_index("scenario_index")
    hilf = _bool_series(sc, "is_hilf")
    stress = _bool_series(sc, "is_stress_hilf")
    subsets = [("all", hilf.index), ("extended_all", hilf[hilf].index),
               ("extended_regular", hilf[hilf & ~stress].index),
               ("injected_stress", stress[stress].index),
               ("regular_all", stress[~stress].index)]
    comps = [("lyapunov_anchor", "independent"), ("lyapunov_anchor", "myopic_anchor"),
             ("lyapunov_anchor", "static_anchor"), ("lyapunov_anchor", "local_v2g_only")]
    rows = []
    for subset, idx in subsets:
        p = piv.loc[piv.index.isin(idx)]
        for a, b in comps:
            if a not in p.columns or b not in p.columns:
                continue
            pair = p[[a, b]].dropna()
            d = pair[a].to_numpy(float) - pair[b].to_numpy(float)
            stat, pval, neff = wilcoxon(pair[a].to_numpy(float), pair[b].to_numpy(float))
            rows.append({
                "subset": subset, "policy": a, "reference": b,
                "n_pairs": int(len(pair)),
                "n_zero_differences_removed": int(np.sum(d == 0.0)),
                "n_effective": int(neff),
                "n_positive": int(np.sum(d > 0)), "n_negative": int(np.sum(d < 0)),
                "wilcoxon_stat": float(stat), "wilcoxon_pvalue": float(pval),
                "zero_method": "wilcox (zero differences discarded)",
                "alternative": "two-sided",
            })
    return pd.DataFrame(rows)


def export_ev_transition_example(bs: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Two-period worked example of the EV-energy state (comment 2.4).

    Uses the representative scenario of the proposed controller and selects
    the first anchor and hourly boundary at which energy was dispatched in
    the earlier period, then lists every interval of both periods.
    """
    need = {"bs_id", "is_anchor", "hour_of_day", "ev_envelope_kwh", "ev_state_pre_kwh"}
    if bs is None or bs.empty or not need.issubset(bs.columns):
        return pd.DataFrame()
    a = bs[bs["is_anchor"].astype(int) == 1].copy()
    if a.empty:
        return pd.DataFrame()
    # Hourly EV period of each interval (consecutive periods differ in hour).
    a["abs_hour"] = np.floor(a["hour_of_day"].astype(float) + 1e-9).astype(int) % 24
    # Prefer a boundary where energy was dispatched in the first period and
    # EVs remain connected in the second one (both envelopes positive).
    best, fallback = None, None
    for b, g in a.groupby("bs_id"):
        g = g.sort_values("step")
        hours = g["abs_hour"].to_numpy(int)
        steps = g["step"].to_numpy(int)
        changes = np.where(np.diff(hours) != 0)[0]
        for c in changes:
            h0, h1 = hours[c], hours[c + 1]
            per0 = g[g["abs_hour"] == h0]
            per1 = g[g["abs_hour"] == h1]
            if per0["ev_dispatched_raw_kwh"].sum() <= 1e-6:
                continue
            if fallback is None:
                fallback = (b, h0, h1, steps[c])
            if (per0["ev_envelope_kwh"].min() > 1e-6
                    and per1["ev_envelope_kwh"].min() > 1e-6):
                best = (b, h0, h1, steps[c])
                break
        if best:
            break
    best = best or fallback
    if best is None:
        return pd.DataFrame()
    b, h0, h1, _ = best
    g = a[(a["bs_id"] == b) & (a["abs_hour"].isin([h0, h1]))].sort_values("step")
    cols = ["scenario_index", "bs_id", "step", "elapsed_h", "hour_of_day",
            "ev_envelope_kwh", "ev_new_arrival_kwh", "ev_state_pre_kwh",
            "v2g_load_support_raw_kwh", "v2g_recharge_raw_kwh",
            "ev_dispatched_raw_kwh", "ev_energy_kwh", "ev_power_kw", "v2g_count",
            "soc", "battery_charge_c_rate", "battery_discharge_c_rate", "mode"]
    ex = g[[c for c in cols if c in g.columns]].copy()
    ex = ex.rename(columns={"ev_energy_kwh": "ev_state_post_kwh"})
    ensure_dir(out_dir / "tables")
    ex.to_csv(out_dir / "tables" / "ev_state_transition_example.csv", index=False)
    return ex


def aggregate_milp_status(df: pd.DataFrame) -> pd.DataFrame:
    """MILP termination-status table for paper reporting.

    Gurobi is called with a time limit, so reporting the status distribution is
    necessary before claiming that the clairvoyant reference is exact.
    """
    if "milp_status" not in df.columns:
        return pd.DataFrame()
    g = df[df["policy"].astype(str) == "milp_clairvoyant"].copy()
    if g.empty:
        return pd.DataFrame()
    total = len(g)
    rows = []
    for status, sub in g.groupby(g["milp_status"].fillna("missing")):
        valid = sub["milp_gap_valid"].astype(bool) if "milp_gap_valid" in sub else pd.Series(False, index=sub.index)
        full = sub["milp_full_horizon"].astype(bool) if "milp_full_horizon" in sub else pd.Series(True, index=sub.index)
        rows.append({
            "milp_status": str(status),
            "n": int(len(sub)),
            "fraction": float(len(sub) / max(total, 1)),
            "n_gap_valid": int(valid.sum()),
            "gap_valid_fraction_of_all_milp": float(valid.sum() / max(total, 1)),
            "full_horizon_fraction": float(full.mean()) if len(full) else float("nan"),
            "mean_qos": float(sub["qos"].mean()) if "qos" in sub else float("nan"),
            "mean_runtime_s": float(sub["runtime_s"].mean()) if "runtime_s" in sub else float("nan"),
            "median_runtime_s": float(sub["runtime_s"].median()) if "runtime_s" in sub else float("nan"),
            "mean_gurobi_runtime_s": float(pd.to_numeric(sub.get("milp_runtime_s"), errors="coerce").mean()) if "milp_runtime_s" in sub else float("nan"),
            "max_relative_gap": float(pd.to_numeric(sub.get("milp_relative_gap"), errors="coerce").max()) if "milp_relative_gap" in sub else float("nan"),
            "max_constraint_violation": float(pd.to_numeric(sub.get("milp_constraint_violation"), errors="coerce").max()) if "milp_constraint_violation" in sub else float("nan"),
        })
    out = pd.DataFrame(rows).sort_values(["fraction", "milp_status"], ascending=[False, True])
    return out



def aggregate_milp_certification(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """One-row, paper-ready certification table for the clairvoyant MILP.

    A scenario is certified only when Gurobi reports Optimal and the MILP horizon
    covers the complete realised outage.  This is stricter than just reporting
    a solver incumbent.
    """
    if "policy" not in df.columns:
        return pd.DataFrame()
    g = df[df["policy"].astype(str) == "milp_clairvoyant"].copy()
    if g.empty:
        return pd.DataFrame()
    n = int(len(g))
    status = g.get("milp_status", pd.Series("missing", index=g.index)).fillna("missing").astype(str)
    full = g.get("milp_full_horizon", pd.Series(False, index=g.index)).astype(bool)
    valid = g.get("milp_gap_valid", pd.Series(False, index=g.index)).astype(bool)
    optimal = status.eq("Optimal")
    time_limited = (~optimal) & status.str.contains("time|limit|not solved|undefined", case=False, regex=True, na=False)
    horizon_capped = ~full
    runtime = pd.to_numeric(g.get("milp_runtime_s", g.get("runtime_s", pd.Series(np.nan, index=g.index))), errors="coerce")
    raw_steps = pd.to_numeric(g.get("milp_raw_steps", pd.Series(np.nan, index=g.index)), errors="coerce")
    n_steps = pd.to_numeric(g.get("milp_n_steps", pd.Series(np.nan, index=g.index)), errors="coerce")

    rows = [{
        "scenarios": n,
        "certified_full_horizon_optima": int((optimal & full & valid).sum()),
        "certified_coverage_fraction": float((optimal & full & valid).mean()) if n else float("nan"),
        "optimal_solver_status": int(optimal.sum()),
        "time_limited_or_nonoptimal": int((~optimal).sum()),
        "horizon_capped_scenarios": int(horizon_capped.sum()),
        "time_limited_incumbents_used_as_bounds": 0,
        "median_solve_time_s": float(runtime.median()) if runtime.notna().any() else float("nan"),
        "p95_solve_time_s": float(np.nanpercentile(runtime, 95)) if runtime.notna().any() else float("nan"),
        "max_solve_time_s": float(runtime.max()) if runtime.notna().any() else float("nan"),
        "median_milp_steps": float(n_steps.median()) if n_steps.notna().any() else float("nan"),
        "median_realized_steps": float(raw_steps.median()) if raw_steps.notna().any() else float("nan"),
        "max_reported_mip_gap": float(pd.to_numeric(g.get("milp_relative_gap", pd.Series(np.nan, index=g.index)), errors="coerce").max()),
        "max_constraint_violation": float(pd.to_numeric(g.get("milp_constraint_violation", pd.Series(np.nan, index=g.index)), errors="coerce").max()),
        "certification_feasibility_tolerance": float(cfg.milp_cert_feas_tol),
        "certification_integrality_tolerance": float(cfg.milp_cert_int_tol),
        "all_load_dependent_energy": bool(g.get("milp_load_dependent_energy", pd.Series(False, index=g.index)).fillna(False).astype(bool).all()),
        "all_exact_interference_envelope": bool(g.get("milp_exact_interference_envelope", pd.Series(False, index=g.index)).fillna(False).astype(bool).all()),
        "all_lexicographic": bool(g.get("milp_lexicographic", pd.Series(False, index=g.index)).fillna(False).astype(bool).all()),
    }]
    return pd.DataFrame(rows)


def aggregate_milp_certification_by_subset(
        df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Expose where the clairvoyant reference is actually certified.

    Coverage is reported for disjoint and nested evaluation strata so an
    all-scenario gap cannot be mistaken for evidence about the long/stress
    cases where a time-limited MILP may lack a certified optimum.
    """
    if df is None or df.empty or "policy" not in df.columns:
        return pd.DataFrame()
    milp = df[df["policy"].astype(str) == "milp_clairvoyant"].copy()
    if milp.empty:
        return pd.DataFrame()
    hilf = milp.get(
        "is_hilf", pd.Series(False, index=milp.index)
    ).fillna(False).astype(bool)
    stress = milp.get(
        "is_stress_hilf", pd.Series(False, index=milp.index)
    ).fillna(False).astype(bool)
    subsets = [
        ("all", pd.Series(True, index=milp.index)),
        ("non_extended", ~hilf),
        ("extended_all", hilf),
        ("extended_organic", hilf & ~stress),
        ("injected_stress", stress),
        ("regular_all", ~stress),
    ]
    proposed = (
        df[df["policy"].astype(str) == "lyapunov_anchor"]
        .set_index("scenario_index")["qos"]
        if "lyapunov_anchor" in set(df["policy"].astype(str))
        else pd.Series(dtype=float)
    )
    rows = []
    for subset, mask in subsets:
        g = milp.loc[mask].copy()
        valid = g.get(
            "milp_gap_valid", pd.Series(False, index=g.index)
        ).fillna(False).astype(bool)
        status = g.get(
            "milp_status", pd.Series("missing", index=g.index)
        ).fillna("missing").astype(str)
        optimal = status.eq("Optimal")
        time_limited = status.str.contains(
            "time|limit|not solved|undefined", case=False,
            regex=True, na=False,
        ) & ~optimal
        cert = g.loc[valid].copy()
        gaps = []
        for _, row in cert.iterrows():
            idx = int(row["scenario_index"])
            if idx in proposed.index and np.isfinite(proposed.loc[idx]):
                gaps.append(max(
                    0.0,
                    100.0 * (float(row["qos"]) - float(proposed.loc[idx])),
                ))
        rows.append({
            "subset": subset,
            "n_milp_scenarios": int(len(g)),
            "n_certified": int(valid.sum()),
            "certified_coverage_fraction": (
                float(valid.mean()) if len(g) else np.nan),
            "n_optimal_status": int(optimal.sum()),
            "n_time_limited_or_nonoptimal": int((~optimal).sum()),
            "n_explicit_time_limit_status": int(time_limited.sum()),
            "median_duration_h": (
                float(pd.to_numeric(g["duration_h"], errors="coerce").median())
                if len(g) and "duration_h" in g else np.nan),
            "median_certified_duration_h": (
                float(pd.to_numeric(cert["duration_h"], errors="coerce").median())
                if len(cert) and "duration_h" in cert else np.nan),
            "mean_certified_proposed_abs_gap_pp": (
                float(np.mean(gaps)) if gaps else np.nan),
            "n_certified_proposed_pairs": int(len(gaps)),
            "uncertified_incumbents_used_for_exact_gap": 0,
            "nominal_time_limit_s": float(cfg.milp_time_limit_s),
        })
    return pd.DataFrame(rows)


def build_milp_certification_audit(
        df: pd.DataFrame,
        cfg: SimConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return scenario-level and reason-level MILP certification audits.

    The scenario table is the authoritative record of why an MILP result is or
    is not admitted to the certified comparison set.  The reason table counts
    each individual check, so overlapping causes are visible instead of being
    hidden inside one aggregate rejection count.
    """
    if df is None or df.empty or "policy" not in df.columns:
        return pd.DataFrame(), pd.DataFrame()
    g = df[df["policy"].astype(str) == "milp_clairvoyant"].copy()
    if g.empty:
        return pd.DataFrame(), pd.DataFrame()

    def bool_col(name: str, default: bool = False) -> pd.Series:
        return g.get(name, pd.Series(default, index=g.index)).fillna(default).astype(bool)

    status = g.get(
        "milp_status", pd.Series("missing", index=g.index)
    ).fillna("missing").astype(str)
    optimal = status.eq("Optimal")
    full = bool_col("milp_full_horizon")
    gap_ok = bool_col("milp_cert_gap_ok")
    constr_ok = bool_col("milp_cert_constraint_ok")
    bound_ok = bool_col("milp_cert_bound_ok")
    int_ok = bool_col("milp_cert_integrality_ok")
    certified = bool_col("milp_gap_valid")

    audit = pd.DataFrame(index=g.index)
    for col in [
        "scenario_id", "scenario_index", "scenario_class", "start_hour",
        "duration_h", "is_hilf", "is_stress_hilf", "qos",
        "milp_status", "milp_solution_count", "milp_runtime_s",
        "milp_node_count", "milp_raw_steps", "milp_n_steps",
        "milp_full_horizon", "milp_relative_gap",
        "milp_constraint_violation", "milp_bound_violation",
        "milp_integrality_violation", "milp_certification_reason",
    ]:
        if col in g.columns:
            audit[col] = g[col]
    audit["status_optimal"] = optimal
    audit["full_horizon"] = full
    audit["relative_gap_ok"] = gap_ok
    audit["constraint_residual_ok"] = constr_ok
    audit["bound_residual_ok"] = bound_ok
    audit["integrality_residual_ok"] = int_ok
    audit["certified"] = certified
    audit["relative_gap_tolerance"] = max(
        1.0e-6, float(cfg.milp_mip_gap) + 1.0e-9
    )
    audit["feasibility_tolerance"] = float(cfg.milp_cert_feas_tol)
    audit["integrality_tolerance"] = float(cfg.milp_cert_int_tol)
    if "duration_h" in audit.columns:
        audit["duration_group"] = pd.cut(
            pd.to_numeric(audit["duration_h"], errors="coerce"),
            bins=[-np.inf, 2.0, 4.0, 8.0, 12.0, np.inf],
            labels=["0-2h", "2-4h", "4-8h", "8-12h", ">12h"],
            right=True,
        ).astype(str)
    sort_cols = [
        c for c in ["certified", "duration_h", "scenario_index"]
        if c in audit.columns
    ]
    if sort_cols:
        ascending = [True, False, True][:len(sort_cols)]
        audit = audit.sort_values(sort_cols, ascending=ascending)

    checks = [
        ("certified", certified),
        ("solver_status_not_optimal", ~optimal),
        ("horizon_not_full", ~full),
        ("relative_gap_failed", ~gap_ok),
        ("constraint_residual_failed", ~constr_ok),
        ("bound_residual_failed", ~bound_ok),
        ("integrality_residual_failed", ~int_ok),
    ]
    duration = pd.to_numeric(
        g.get("duration_h", pd.Series(np.nan, index=g.index)),
        errors="coerce",
    )
    reason_rows: List[Dict[str, object]] = []
    n = int(len(g))
    for reason, mask in checks:
        mask = mask.reindex(g.index, fill_value=False).astype(bool)
        vals = duration.loc[mask].dropna()
        reason_rows.append({
            "reason": reason,
            "n_scenarios": int(mask.sum()),
            "fraction_of_milp_scenarios": float(mask.mean()) if n else np.nan,
            "median_duration_h": float(vals.median()) if len(vals) else np.nan,
            "p95_duration_h": (
                float(np.nanpercentile(vals, 95)) if len(vals) else np.nan
            ),
        })
    reason_summary = pd.DataFrame(reason_rows)
    return audit.reset_index(drop=True), reason_summary


def _package_version(package_name: str) -> str:
    try:
        return str(importlib_metadata.version(package_name))
    except Exception:
        return "not available"


def _cpu_model_name() -> str:
    name = (platform.processor() or "").strip()
    if name:
        return name
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.machine() or "unknown"


def _physical_core_count() -> Optional[int]:
    try:
        import psutil  # optional; no new hard dependency
        value = psutil.cpu_count(logical=False)
        if value:
            return int(value)
    except Exception:
        pass
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            physical_core_pairs = set()
            physical_id = None
            core_id = None
            for line in cpuinfo.read_text(errors="ignore").splitlines() + [""]:
                if not line.strip():
                    if physical_id is not None and core_id is not None:
                        physical_core_pairs.add((physical_id, core_id))
                    physical_id = None
                    core_id = None
                elif line.lower().startswith("physical id") and ":" in line:
                    physical_id = line.split(":", 1)[1].strip()
                elif line.lower().startswith("core id") and ":" in line:
                    core_id = line.split(":", 1)[1].strip()
            if physical_core_pairs:
                return len(physical_core_pairs)
    except Exception:
        pass
    return None


def _ram_gib() -> Optional[float]:
    try:
        import psutil  # optional; no new hard dependency
        return float(psutil.virtual_memory().total) / (1024.0 ** 3)
    except Exception:
        pass
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kib = float(line.split()[1])
                    return kib / (1024.0 ** 2)
    except Exception:
        pass
    return None


def collect_computational_environment(cfg: SimConfig, args: argparse.Namespace) -> pd.DataFrame:
    """Collect the hardware/software settings needed to interpret runtime results."""
    logical = os.cpu_count()
    physical = _physical_core_count()
    ram = _ram_gib()
    gurobi_version = ".".join(map(str, gp.gurobi.version())) if _HAVE_GUROBI else "not available"
    rows = [
        {"item": "Execution timestamp (UTC)", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        {"item": "Operating system", "value": platform.platform()},
        {"item": "CPU model", "value": _cpu_model_name()},
        {"item": "Physical CPU cores", "value": str(physical) if physical is not None else "not detected"},
        {"item": "Logical CPU cores", "value": str(logical) if logical is not None else "not detected"},
        {"item": "System memory", "value": f"{ram:.2f} GiB" if ram is not None else "not detected"},
        {"item": "Python", "value": platform.python_version()},
        {"item": "NumPy", "value": np.__version__},
        {"item": "pandas", "value": pd.__version__},
        {"item": "SciPy", "value": _package_version("scipy")},
        {"item": "Matplotlib", "value": _package_version("matplotlib")},
        {"item": "Gurobi", "value": gurobi_version},
        {"item": "Simulation workers", "value": str(int(args.jobs))},
        {"item": "MILP scenario workers", "value": str(int(args.milp_jobs))},
        {"item": "Gurobi threads per scenario", "value": ("automatic" if int(args.gurobi_threads) == 0 else str(int(args.gurobi_threads)))},
        {"item": "MILP time limit", "value": f"{float(cfg.milp_time_limit_s):.3f} s per scenario"},
        {"item": "Control interval", "value": f"{3600.0 * float(cfg.dt_h):.3f} s"},
        {"item": "Scenario count", "value": str(int(cfg.n_scenarios))},
        {"item": "Random seed", "value": str(int(cfg.seed))},
        {"item": "Pipeline version", "value": VERSION},
    ]
    return pd.DataFrame(rows)


def _latex_escape_text(value: object) -> str:
    text = str(value)
    repl = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def export_runtime_paper_table(latex_dir: Path,
                               performance: pd.DataFrame,
                               environment: pd.DataFrame) -> None:
    """Write one compact paper-ready LaTeX table with runtime and environment."""
    if performance is None or performance.empty:
        return
    perf = performance.set_index("method", drop=False)
    prop = perf.loc["Proposed"] if "Proposed" in perf.index else None
    milp = perf.loc["Offline MILP benchmark"] if "Offline MILP benchmark" in perf.index else None

    def num(row, key, scale=1.0, digits=3):
        if row is None:
            return "--"
        value = pd.to_numeric(pd.Series([row.get(key, np.nan)]), errors="coerce").iloc[0]
        if not np.isfinite(value):
            return "--"
        return f"{float(value) * scale:.{digits}f}"

    env_map = dict(zip(environment.get("item", []), environment.get("value", []))) if environment is not None else {}
    cpu = _latex_escape_text(env_map.get("CPU model", "not detected"))
    cores = _latex_escape_text(
        f"{env_map.get('Physical CPU cores', 'not detected')} physical / "
        f"{env_map.get('Logical CPU cores', 'not detected')} logical"
    )
    ram = _latex_escape_text(env_map.get("System memory", "not detected"))
    python_v = _latex_escape_text(env_map.get("Python", "not available"))
    gurobi_v = _latex_escape_text(env_map.get("Gurobi", "not available"))
    sim_workers = _latex_escape_text(env_map.get("Simulation workers", "--"))
    milp_workers = _latex_escape_text(env_map.get("MILP scenario workers", "--"))
    grb_threads = _latex_escape_text(env_map.get("Gurobi threads per scenario", "--"))

    certified = num(milp, "certified_fraction", scale=100.0, digits=2)
    time_limited = num(milp, "time_limit_fraction", scale=100.0, digits=2)
    n_scenarios = int(prop.get("n_scenarios", 0)) if prop is not None else int(milp.get("n_scenarios", 0))

    tex = rf"""\begin{{table*}}[!t]
\centering
\caption{{Computational performance and execution environment over {n_scenarios} outage scenarios.}}
\label{{tab:computational_performance}}
\small
\setlength{{\tabcolsep}}{{5.0pt}}
\renewcommand{{\arraystretch}}{{1.12}}
\begin{{tabular}}{{@{{}}p{{0.16\textwidth}}p{{0.29\textwidth}}rrp{{0.29\textwidth}}@{{}}}}
\toprule
\textbf{{Method}} & \textbf{{Runtime basis}} & \textbf{{Median}} & \textbf{{95th pct.}} & \textbf{{Additional outcome}} \\
\midrule
Proposed controller & Amortized execution time per control interval & {num(prop, 'median_decision_ms_per_interval', digits=3)}~ms & {num(prop, 'p95_decision_ms_per_interval', digits=3)}~ms & End-to-end: {num(prop, 'median_end_to_end_s', scale=1000.0, digits=3)}~ms median, {num(prop, 'p95_end_to_end_s', scale=1000.0, digits=3)}~ms at the 95th percentile \\
Offline MILP benchmark & Full-horizon Gurobi solver runtime & {num(milp, 'median_solver_s', digits=3)}~s & {num(milp, 'p95_solver_s', digits=3)}~s & Certified optimum: {certified}\%; time limit reached: {time_limited}\% \\
\midrule
\multicolumn{{5}}{{@{{}}p{{0.97\textwidth}}@{{}}}}{{\textit{{Execution environment:}} {cpu}; {cores}; {ram}; Python {python_v}; Gurobi {gurobi_v}; {sim_workers} simulation worker(s), {milp_workers} MILP worker(s), and {grb_threads} Gurobi thread(s) per scenario.}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    (latex_dir / "tab_computational_performance.tex").write_text(tex, encoding="utf-8")

def aggregate_computational_performance(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Paper-ready online-versus-offline runtime summary.

    Online runtime is reported both per full scenario and per control interval.
    MILP runtime is reported as solver-only and end-to-end scenario time.  No
    maximum runtime is used in the paper-ready table because isolated outliers
    require separate auditing.
    """
    if df is None or df.empty or "policy" not in df.columns:
        return pd.DataFrame()
    rows = []

    proposed = df[df["policy"].astype(str) == "lyapunov_anchor"].copy()
    if not proposed.empty and "runtime_s" in proposed.columns:
        rt = pd.to_numeric(proposed["runtime_s"], errors="coerce")
        duration = pd.to_numeric(proposed.get("duration_h"), errors="coerce")
        steps = np.maximum(1.0, np.ceil(duration / max(cfg.dt_h, EPS)))
        per_interval_ms = 1000.0 * rt.to_numpy(float) / steps.to_numpy(float)
        per_interval_ms = per_interval_ms[np.isfinite(per_interval_ms)]
        rt_clean = rt[np.isfinite(rt)]
        rows.append({
            "method": "Proposed",
            "role": "Causal online controller",
            "n_scenarios": int(len(proposed)),
            "runtime_basis": "End-to-end policy execution",
            "median_end_to_end_s": float(rt_clean.median()) if len(rt_clean) else np.nan,
            "p95_end_to_end_s": float(np.nanpercentile(rt_clean, 95)) if len(rt_clean) else np.nan,
            "median_solver_s": np.nan,
            "p95_solver_s": np.nan,
            "median_decision_ms_per_interval": float(np.nanmedian(per_interval_ms)) if per_interval_ms.size else np.nan,
            "p95_decision_ms_per_interval": float(np.nanpercentile(per_interval_ms, 95)) if per_interval_ms.size else np.nan,
            "control_interval_s": float(3600.0 * cfg.dt_h),
            "p95_decision_fraction_of_interval": (float(np.nanpercentile(per_interval_ms, 95) / (3.6e6 * cfg.dt_h))
                                                  if per_interval_ms.size else np.nan),
            "certified_fraction": np.nan,
            "time_limit_fraction": np.nan,
            "nonoptimal_fraction": np.nan,
        })

    milp = df[df["policy"].astype(str) == "milp_clairvoyant"].copy()
    if not milp.empty:
        e2e = pd.to_numeric(milp.get("runtime_s"), errors="coerce")
        solver = pd.to_numeric(milp.get("milp_runtime_s", milp.get("runtime_s")), errors="coerce")
        status = milp.get("milp_status", pd.Series("missing", index=milp.index)).fillna("missing").astype(str)
        full = milp.get("milp_full_horizon", pd.Series(False, index=milp.index)).fillna(False).astype(bool)
        valid = milp.get("milp_gap_valid", pd.Series(False, index=milp.index)).fillna(False).astype(bool)
        optimal = status.eq("Optimal")
        time_limit = status.str.contains("TimeLimit", case=False, regex=False, na=False)
        e2e_clean = e2e[np.isfinite(e2e)]
        solver_clean = solver[np.isfinite(solver)]
        rows.append({
            "method": "Offline MILP benchmark",
            "role": "Offline full-information benchmark",
            "n_scenarios": int(len(milp)),
            "runtime_basis": "Gurobi solve and end-to-end scenario execution",
            "median_end_to_end_s": float(e2e_clean.median()) if len(e2e_clean) else np.nan,
            "p95_end_to_end_s": float(np.nanpercentile(e2e_clean, 95)) if len(e2e_clean) else np.nan,
            "median_solver_s": float(solver_clean.median()) if len(solver_clean) else np.nan,
            "p95_solver_s": float(np.nanpercentile(solver_clean, 95)) if len(solver_clean) else np.nan,
            "median_decision_ms_per_interval": np.nan,
            "p95_decision_ms_per_interval": np.nan,
            "control_interval_s": float(3600.0 * cfg.dt_h),
            "p95_decision_fraction_of_interval": np.nan,
            "certified_fraction": float((optimal & full & valid).mean()),
            "time_limit_fraction": float(time_limit.mean()),
            "nonoptimal_fraction": float((~optimal).mean()),
        })
    return pd.DataFrame(rows)


def aggregate_runtime_audit(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Scenario-level MILP runtime audit for anomalous timing records."""
    if df is None or df.empty or "policy" not in df.columns:
        return pd.DataFrame()
    g = df[df["policy"].astype(str) == "milp_clairvoyant"].copy()
    if g.empty:
        return pd.DataFrame()
    solver = pd.to_numeric(g.get("milp_runtime_s"), errors="coerce")
    e2e = pd.to_numeric(g.get("runtime_s"), errors="coerce")
    g["solver_runtime_exceeds_110pct_limit"] = solver > (1.10 * cfg.milp_time_limit_s)
    g["end_to_end_runtime_exceeds_2x_limit"] = e2e > (2.0 * cfg.milp_time_limit_s)
    keep = [c for c in ["scenario_id", "scenario_index", "start_hour", "duration_h",
                         "milp_status", "milp_full_horizon", "milp_gap_valid",
                         "milp_certification_reason",
                         "milp_relative_gap", "milp_constraint_violation",
                         "milp_bound_violation", "milp_integrality_violation",
                         "milp_runtime_s", "runtime_s", "milp_node_count",
                         "solver_runtime_exceeds_110pct_limit",
                         "end_to_end_runtime_exceeds_2x_limit"] if c in g.columns]
    return g[keep].sort_values("runtime_s", ascending=False, na_position="last")


def aggregate_improvements(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    piv = df.pivot_table(index="scenario_index", columns="policy", values="qos", aggfunc="first")
    if "independent" not in piv.columns:
        return pd.DataFrame()
    rng = np.random.default_rng(cfg.seed + 77)
    rows = []
    for pol in piv.columns:
        if pol == "independent":
            continue
        diff = (piv[pol] - piv["independent"]).dropna().to_numpy(float)
        pt, lo, hi = bootstrap_bca(diff, np.mean, cfg.n_bootstrap, cfg.ci_level, rng)
        st, pv, neff = wilcoxon(piv[pol].to_numpy(float), piv["independent"].to_numpy(float))
        rows.append({
            "policy": pol, "mean_delta_qos": pt, "ci_lo": lo, "ci_hi": hi,
            "median_delta": float(np.median(diff)),
            "p10_delta": float(np.percentile(diff, 10)),
            "win_rate": float((diff > 1e-9).mean()),
            "wilcoxon_stat": st, "wilcoxon_pval": pv,
            "wilcoxon_effective_n": neff,
        })
    return pd.DataFrame(rows)


def _group_mtr_summary(
        g: pd.DataFrame,
        cfg: SimConfig,
        seed_offset: int = 0) -> Dict[str, object]:
    """Consistent Results-facing summary for one scenario/policy subset."""
    q = pd.to_numeric(g.get("qos"), errors="coerce").dropna().to_numpy(float)
    if q.size:
        mean_mtr, ci_lo, ci_hi = bootstrap_bca(
            q,
            np.mean,
            cfg.n_bootstrap,
            cfg.ci_level,
            np.random.default_rng(cfg.seed + 12001 + int(seed_offset)),
        )
        loss = 1.0 - q
    else:
        mean_mtr = ci_lo = ci_hi = float("nan")
        loss = np.asarray([], dtype=float)
    return {
        "n_eval_scenarios": int(q.size),
        "mean_mtr": float(mean_mtr),
        "mean_mtr_ci_lo": float(ci_lo),
        "mean_mtr_ci_hi": float(ci_hi),
        "median_mtr": float(np.median(q)) if q.size else np.nan,
        "p10_mtr": float(np.percentile(q, 10)) if q.size else np.nan,
        "cvar95_loss": cvar(loss, cfg.cvar_alpha) if loss.size else np.nan,
        "mean_survival_critical_h": (
            float(pd.to_numeric(g["survival_critical_h"], errors="coerce").mean())
            if "survival_critical_h" in g.columns else np.nan
        ),
        "mean_v2g_kwh": (
            float(pd.to_numeric(g["v2g_kwh"], errors="coerce").mean())
            if "v2g_kwh" in g.columns else np.nan
        ),
        "mean_migration_share": (
            float(pd.to_numeric(g["migration_share"], errors="coerce").mean())
            if "migration_share" in g.columns else np.nan
        ),
        "mean_worst_bs_mtr": (
            float(pd.to_numeric(g["worst_bs_mtr"], errors="coerce").mean())
            if "worst_bs_mtr" in g.columns else np.nan
        ),
        "mean_jain_bs_mtr": (
            float(pd.to_numeric(g["jain_bs_mtr"], errors="coerce").mean())
            if "jain_bs_mtr" in g.columns else np.nan
        ),
    }


def aggregate_policy_subset_metrics(
        df: pd.DataFrame,
        cfg: SimConfig) -> pd.DataFrame:
    """Policy metrics for all manuscript-relevant scenario subsets."""
    stress = df.get(
        "is_stress_hilf", pd.Series(False, index=df.index)
    ).fillna(False).astype(bool)
    hilf = df.get(
        "is_hilf", pd.Series(False, index=df.index)
    ).fillna(False).astype(bool)
    subset_masks = [
        ("all", pd.Series(True, index=df.index)),
        ("non_extended", ~hilf),
        ("extended_all", hilf),
        ("extended_organic", hilf & ~stress),
        ("injected_stress", stress),
        ("regular_all", ~stress),
    ]
    rows: List[Dict[str, object]] = []
    for subset_idx, (subset, mask) in enumerate(subset_masks):
        d = df.loc[mask].copy()
        for policy_idx, (policy, g) in enumerate(d.groupby("policy")):
            row = {
                "subset": subset,
                "policy": str(policy),
                "n_unique_scenarios": int(g["scenario_index"].nunique()),
            }
            row.update(_group_mtr_summary(
                g,
                cfg,
                seed_offset=1000 * subset_idx + 37 * policy_idx,
            ))
            rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    subset_order = {
        "all": 0, "regular_all": 0.5, "non_extended": 1, "extended_all": 2,
        "extended_organic": 3, "injected_stress": 4,
    }
    out["_s"] = out["subset"].map(subset_order).fillna(99)
    out["_p"] = out["policy"].map(
        {p: i for i, p in enumerate(POLICY_ORDER)}
    ).fillna(99)
    return out.sort_values(["_s", "_p"]).drop(columns=["_s", "_p"])


def aggregate_time_of_day(
        df: pd.DataFrame,
        cfg: SimConfig) -> pd.DataFrame:
    """MTR by outage-start window with internally consistent subsets.

    Each row is computed wholly from all, extended, or organic-extended
    scenarios in the start window.  Sample size, MTR, V2G use, migration,
    tail loss, and survival therefore always refer to the same observations.
    """
    def win(h):
        h = int(round(h)) % 24
        if 6 <= h < 12:
            return "morning_06-12"
        if 12 <= h < 18:
            return "afternoon_12-18"
        if 18 <= h < 22:
            return "evening_18-22"
        return "night_22-06"
    d = df.copy()
    d["window"] = d["start_hour"].apply(win)
    stress = d.get(
        "is_stress_hilf", pd.Series(False, index=d.index)
    ).fillna(False).astype(bool)
    hilf = d["is_hilf"].fillna(False).astype(bool)
    rows: List[Dict[str, object]] = []
    for subset_idx, (subset, mask) in enumerate([
        ("all", pd.Series(True, index=d.index)),
        ("extended", hilf),
        ("organic_extended", hilf & ~stress),
    ]):
        ds = d.loc[mask]
        for group_idx, ((pol, w), g) in enumerate(
                ds.groupby(["policy", "window"])):
            row = {
                "subset": subset,
                "policy": str(pol),
                "window": str(w),
            }
            row.update(_group_mtr_summary(
                g,
                cfg,
                seed_offset=2000 * subset_idx + group_idx,
            ))
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate_duration_bins(
        df: pd.DataFrame,
        cfg: SimConfig) -> pd.DataFrame:
    def dbin(x):
        if x <= 2: return "0-2h"
        if x <= 4: return "2-4h"
        if x <= 8: return "4-8h"
        if x <= 12: return "8-12h"
        return ">12h"
    d = df.copy()
    d["dur_bin"] = d["duration_h"].apply(dbin)
    rows: List[Dict[str, object]] = []
    for group_idx, ((pol, b), g) in enumerate(
            d.groupby(["policy", "dur_bin"])):
        row = {"policy": str(pol), "dur_bin": str(b)}
        row.update(_group_mtr_summary(g, cfg, seed_offset=3000 + group_idx))
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_grid(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["start_h_int"] = d["start_hour"].round().astype(int) % 24
    d["dur_bin_h"] = np.ceil(d["duration_h"]).clip(1, 24).astype(int)
    return d.groupby(["policy", "start_h_int", "dur_bin_h"], as_index=False).agg(
        mean_qos=("qos", "mean"),
        p10_qos=("qos", lambda x: float(np.percentile(x, 10))),
        n=("qos", "size"))



def aggregate_subset_gains(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Paired MTR gains over battery-only for extended and stress subsets."""
    # Differences below the solver/numerical tolerance count as ties.
    tie_pp = 100.0 * float(cfg.gap_numerical_tol)
    if df.empty or "independent" not in set(df["policy"].astype(str)):
        return pd.DataFrame()
    mtr_col = _mtr_col(df)
    hilf = df["is_hilf"].astype(bool)
    stress = df.get(
        "is_stress_hilf", pd.Series(False, index=df.index)
    ).astype(bool)
    subsets = [
        ("All scenarios", pd.Series(True, index=df.index)),
        ("Non-extended outages", ~hilf),
        ("Extended outages", hilf),
        ("Organic extended outages", hilf & ~stress),
        ("Injected stress", stress),
        ("Regular scenarios (no injected stress)", ~stress),
    ]
    policies = [p for p in POLICY_ORDER
                if p != "independent" and p in set(df["policy"].astype(str))]
    rows = []
    for subset_name, mask in subsets:
        d = df.loc[mask, ["scenario_index", "policy", mtr_col]].copy()
        piv = d.pivot_table(index="scenario_index", columns="policy",
                            values=mtr_col, aggfunc="first")
        if "independent" not in piv.columns:
            continue
        for p in policies:
            if p not in piv.columns:
                continue
            pair = piv[["independent", p]].dropna()
            diff = 100 * (pair[p].to_numpy(float) - pair["independent"].to_numpy(float))
            if diff.size == 0:
                continue
            pt, lo, hi = bootstrap_bca(diff, np.mean, cfg.n_bootstrap,
                                       cfg.ci_level,
                                       np.random.default_rng(cfg.seed + 701 + len(rows)))
            rows.append({
                "subset": subset_name,
                "policy": p,
                "n": int(diff.size),
                "mean_gain_pp": float(pt),
                "ci_lo_pp": float(lo),
                "ci_hi_pp": float(hi),
                "median_gain_pp": float(np.median(diff)),
                "p10_gain_pp": float(np.percentile(diff, 10)),
                "win_fraction": float(np.mean(diff > tie_pp)),
                "tie_fraction": float(np.mean(np.abs(diff) <= tie_pp)),
                "loss_fraction": float(np.mean(diff < -tie_pp)),
                "tie_tolerance_pp": float(tie_pp),
            })
    return pd.DataFrame(rows)


def aggregate_pacing_comparison(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Paired Proposed-minus-Myopic statistics for the pacing claim."""
    # Differences below the solver/numerical tolerance count as ties.
    tie_pp = 100.0 * float(cfg.gap_numerical_tol)
    need = {"myopic_anchor", "lyapunov_anchor"}
    if df.empty or not need.issubset(set(df["policy"].astype(str))):
        return pd.DataFrame()
    mtr_col = _mtr_col(df)
    hilf = df["is_hilf"].astype(bool)
    stress = df.get(
        "is_stress_hilf", pd.Series(False, index=df.index)
    ).astype(bool)
    masks = [
        ("All scenarios", pd.Series(True, index=df.index)),
        ("Non-extended outages", ~hilf),
        ("Extended outages", hilf),
        ("Organic extended outages", hilf & ~stress),
        ("Injected stress", stress),
        ("Regular scenarios (no injected stress)", ~stress),
    ]
    rows = []
    for name, mask in masks:
        d = df.loc[mask, ["scenario_index", "policy", mtr_col]]
        piv = d.pivot_table(index="scenario_index", columns="policy",
                            values=mtr_col, aggfunc="first")
        if not need.issubset(piv.columns):
            continue
        pair = piv[["myopic_anchor", "lyapunov_anchor"]].dropna()
        diff = 100 * (pair["lyapunov_anchor"].to_numpy(float) -
                      pair["myopic_anchor"].to_numpy(float))
        if diff.size == 0:
            continue
        pt, lo, hi = bootstrap_bca(diff, np.mean, cfg.n_bootstrap,
                                   cfg.ci_level,
                                   np.random.default_rng(cfg.seed + 811 + len(rows)))
        stat, pval, neff = wilcoxon(pair["lyapunov_anchor"].to_numpy(float),
                                    pair["myopic_anchor"].to_numpy(float))
        rows.append({
            "subset": name,
            "n": int(diff.size),
            "mean_gain_pp": float(pt),
            "ci_lo_pp": float(lo),
            "ci_hi_pp": float(hi),
            "median_gain_pp": float(np.median(diff)),
            "p10_gain_pp": float(np.percentile(diff, 10)),
            "p90_gain_pp": float(np.percentile(diff, 90)),
            "win_fraction": float(np.mean(diff > tie_pp)),
            "tie_fraction": float(np.mean(np.abs(diff) <= tie_pp)),
            "loss_fraction": float(np.mean(diff < -tie_pp)),
            "tie_tolerance_pp": float(tie_pp),
            "wilcoxon_stat": float(stat),
            "wilcoxon_pvalue": float(pval),
            "wilcoxon_effective_n": int(neff),
            "wilcoxon_n_zero_removed": int(diff.size - neff),
        })
    return pd.DataFrame(rows)


def aggregate_paired_policy_comparisons(
        df: pd.DataFrame,
        cfg: SimConfig) -> pd.DataFrame:
    """Paired Proposed-controller gains against every causal baseline."""
    tie_pp = 100.0 * float(cfg.gap_numerical_tol)
    proposed = "lyapunov_anchor"
    if df.empty or proposed not in set(df["policy"].astype(str)):
        return pd.DataFrame()
    available = set(df["policy"].astype(str))
    references = [
        p for p in [
            "independent", "local_v2g_only", "static_anchor", "myopic_anchor"
        ] if p in available
    ]
    hilf = df["is_hilf"].astype(bool)
    stress = df.get(
        "is_stress_hilf", pd.Series(False, index=df.index)
    ).astype(bool)
    subsets = [
        ("all", pd.Series(True, index=df.index)),
        ("non_extended", ~hilf),
        ("extended_all", hilf),
        ("extended_organic", hilf & ~stress),
        ("injected_stress", stress),
        ("regular_all", ~stress),
    ]
    mtr_col = _mtr_col(df)
    rows: List[Dict[str, object]] = []
    for subset_idx, (subset, mask) in enumerate(subsets):
        d = df.loc[mask, ["scenario_index", "policy", mtr_col]]
        piv = d.pivot_table(
            index="scenario_index",
            columns="policy",
            values=mtr_col,
            aggfunc="first",
        )
        if proposed not in piv.columns:
            continue
        for ref_idx, reference in enumerate(references):
            if reference not in piv.columns:
                continue
            pair = piv[[reference, proposed]].dropna()
            if pair.empty:
                continue
            proposed_values = pair[proposed].to_numpy(float)
            reference_values = pair[reference].to_numpy(float)
            delta_pp = 100.0 * (proposed_values - reference_values)
            mean_delta, ci_lo, ci_hi = bootstrap_bca(
                delta_pp,
                np.mean,
                cfg.n_bootstrap,
                cfg.ci_level,
                np.random.default_rng(
                    cfg.seed + 15001 + 1000 * subset_idx + 31 * ref_idx
                ),
            )
            stat, pvalue, effective_n = wilcoxon(
                proposed_values, reference_values
            )
            rows.append({
                "subset": subset,
                "proposed_policy": proposed,
                "reference_policy": reference,
                "n_paired_scenarios": int(len(pair)),
                "proposed_mean_mtr_pct": 100.0 * float(np.mean(proposed_values)),
                "reference_mean_mtr_pct": 100.0 * float(np.mean(reference_values)),
                "mean_gain_pp": float(mean_delta),
                "gain_ci95_lo_pp": float(ci_lo),
                "gain_ci95_hi_pp": float(ci_hi),
                "median_gain_pp": float(np.median(delta_pp)),
                "p10_gain_pp": float(np.percentile(delta_pp, 10)),
                "p90_gain_pp": float(np.percentile(delta_pp, 90)),
                "win_fraction": float(np.mean(delta_pp > tie_pp)),
                "tie_fraction": float(np.mean(np.abs(delta_pp) <= tie_pp)),
                "loss_fraction": float(np.mean(delta_pp < -tie_pp)),
                "tie_tolerance_pp": float(tie_pp),
                "wilcoxon_stat": float(stat),
                "wilcoxon_pvalue": float(pvalue),
                "wilcoxon_effective_n": int(effective_n),
                "wilcoxon_n_zero_removed": int(len(pair) - effective_n),
            })
    return pd.DataFrame(rows)


def sanity_checks(df: pd.DataFrame, ps: pd.DataFrame, gaps: pd.DataFrame,
                  cfg: SimConfig) -> pd.DataFrame:
    rows = []
    def add(name, ok, val, exp):
        rows.append({"check": name, "passed": bool(ok), "value": str(val), "expected": str(exp)})

    idx = ps.set_index("policy") if not ps.empty else pd.DataFrame()

    # MILP must dominate every online policy (it's an upper bound).
    if not gaps.empty:
        total_viol = int(gaps["n_bound_violations"].sum()) if "n_bound_violations" in gaps else -1
        min_valid_frac = float(gaps["valid_gap_fraction"].min()) if "valid_gap_fraction" in gaps else float("nan")
        worst = float(gaps["worst_bound_violation"].min()) if "worst_bound_violation" in gaps else float("nan")
        add("milp_certified_gap_has_no_violations", total_viol == 0,
            f"violations={total_viol}, worst_gap={worst:.4f}", "0 violations")
        add("milp_gap_valid_fraction_reported", min_valid_frac > 0,
            f"{min_valid_frac:.3f}", "> 0; inspect milp_status_summary")
        if "lyapunov_anchor" in set(gaps["policy"]):
            g = float(gaps.loc[gaps["policy"] == "lyapunov_anchor", "mean_rel_gap_pct"].iloc[0])
            add("lyapunov_gap_reported", np.isfinite(g), f"{g:.2f}%", "finite")

    # Lyapunov >= independent on HILF.
    if "lyapunov_anchor" in idx.index and "independent" in idx.index:
        d = float(idx.loc["lyapunov_anchor", "mean_qos_hilf"]) - float(idx.loc["independent", "mean_qos_hilf"])
        add("lyapunov_ge_independent_hilf", d >= -1e-3, f"{d:.4f}", ">= 0")

    # No-migration / no-V2G policies must be exactly zero.
    for pol in ["independent", "local_v2g_only"]:
        if pol in set(df["policy"]):
            mig = float(df.loc[df["policy"] == pol, "migrated_h"].abs().max())
            add(f"{pol}_zero_migration", mig <= 1e-9, mig, "0")
    if "independent" in set(df["policy"]):
        v2g = float(df.loc[df["policy"] == "independent", "v2g_kwh"].abs().max())
        add("independent_zero_v2g", v2g <= 1e-9, v2g, "0")

    add("qos_in_[0,1]",
        bool(((df["qos"] >= -1e-9) & (df["qos"] <= 1 + 1e-9)).all()),
        f"[{df['qos'].min():.3f},{df['qos'].max():.3f}]", "[0,1]")

    if "lyapunov_anchor" in idx.index:
        if "wilcoxon_hilf_pval" in idx.columns and np.isfinite(float(idx.loc["lyapunov_anchor", "wilcoxon_hilf_pval"])):
            pv = float(idx.loc["lyapunov_anchor", "wilcoxon_hilf_pval"])
            neff = int(idx.loc["lyapunov_anchor", "wilcoxon_hilf_effective_n"]) if "wilcoxon_hilf_effective_n" in idx.columns else -1
            add("lyapunov_vs_ind_hilf_significant", pv < 0.05, f"p={pv:.4g}, effective_n={neff}", "< 0.05")
        elif "wilcoxon_pval" in idx.columns:
            pv = float(idx.loc["lyapunov_anchor", "wilcoxon_pval"])
            add("lyapunov_vs_ind_significant", pv < 0.05, f"{pv:.4g}", "< 0.05")

    return pd.DataFrame(rows)



# ======================================================================
# ===  FIGURES MODULE — Elsevier Computer Networks compliant v2
# ======================================================================
# ======================================================================
# FIGURES MODULE v2 — Elsevier Computer Networks
# Fixes: integer anchor ticks, % escape strings, color style restored,
#        legend clipping, step function for discrete counts, font sizes
# Style: color fills (original style) + B&W hatch secondary cue
# ======================================================================

import math
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

# --- Elsevier CN dimensions ---
CN_COL1_IN = 3.31
CN_COL2_IN = 6.85
CN_DPI     = 300

# --- Policy palette and monochrome secondary cues ---
POLICY_COLORS = {
    "independent":          "#b03a2e",
    "local_v2g_only":       "#2f6f9f",
    "static_single_anchor": "#7e57a3",
    "static_anchor":        "#d18f00",
    "myopic_anchor":        "#5b8fa3",
    "lyapunov_anchor":      "#228b63",
    "milp_clairvoyant":     "#444444",
}
POLICY_ORDER = [
    "independent", "local_v2g_only", "static_single_anchor",
    "static_anchor", "myopic_anchor", "lyapunov_anchor", "milp_clairvoyant",
]
POLICY_LABELS = {
    "independent":          "Battery-only",
    "local_v2g_only":       "Local V2G",
    "static_single_anchor": "Static (single)",
    "static_anchor":        "Static (multi)",
    "myopic_anchor":        "Myopic",
    "lyapunov_anchor":      "Proposed",
    "milp_clairvoyant":     "MILP incumbent",
}
POLICY_HATCH = {
    "independent":          "",
    "local_v2g_only":       "///",
    "static_single_anchor": "xxx",
    "static_anchor":        "...",
    "myopic_anchor":        "+++",
    "lyapunov_anchor":      "",
    "milp_clairvoyant":     "oooo",
}
POLICY_LS = {
    "independent":          "-",
    "local_v2g_only":       "--",
    "static_single_anchor": "-.",
    "static_anchor":        ":",
    "myopic_anchor":        "--",
    "lyapunov_anchor":      "-",
    "milp_clairvoyant":     "--",
}
POLICY_MK = {
    "independent":          "o",
    "local_v2g_only":       "s",
    "static_single_anchor": "^",
    "static_anchor":        "D",
    "myopic_anchor":        "v",
    "lyapunov_anchor":      "P",
    "milp_clairvoyant":     "x",
}
MODE_COLORS = {
    "N": "#228b63","C1": "#8ab17d","C2": "#e9c46a",
    "S": "#f4a261","O": "#b03a2e",
}
EPS = 1e-12

# Final paper-visualization typography.
# These constants affect only plotting, not simulation or optimization.
AXIS_LABEL_FS = 12.5
AXIS_LABEL_FS_SMALL = 12.0
TICK_LABEL_FS = 9.5
PANEL_LABEL_FS = 10.5
LEGEND_FS = 8.8


def _setup(mpl, col=2):
    """Apply CN-compliant rcParams."""
    mpl.rcParams.update({
        "font.family":       "serif",
        "font.serif":        ["Times New Roman","DejaVu Serif","serif"],
        "font.size":         9.5,
        "axes.titlesize":    10.5,
        "axes.labelsize":    AXIS_LABEL_FS,
        "xtick.labelsize":   TICK_LABEL_FS,
        "ytick.labelsize":   TICK_LABEL_FS,
        "legend.fontsize":   LEGEND_FS,
        "lines.linewidth":   1.3,
        "lines.markersize":  5.0,
        "axes.linewidth":    0.5,
        "grid.linewidth":    0.4,
        "patch.linewidth":   0.5,
        "axes.grid":         True,
        "grid.alpha":        0.35,
        "grid.color":        "#cccccc",
        "axes.facecolor":    "#f9f9f9",
        "figure.facecolor":  "white",
        "savefig.facecolor": "white",
        "xtick.direction":   "in",
        "ytick.direction":   "in",
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "figure.dpi":        CN_DPI,
        "savefig.dpi":       CN_DPI,
        "pdf.fonttype":      42,
        "ps.fonttype":       42,
        "legend.framealpha": 0.95,
        "legend.edgecolor":  "#bbbbbb",
        "legend.fancybox":   False,
    })


def _ax(ax, grid="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ["left","bottom"]:
        ax.spines[sp].set_linewidth(0.5)
    ax.tick_params(which="both", length=3, width=0.5)
    ax.set_axisbelow(True)
    if "y" in grid:
        ax.yaxis.grid(True, alpha=0.35, color="#cccccc", lw=0.4)
    if "x" in grid:
        ax.xaxis.grid(True, alpha=0.35, color="#cccccc", lw=0.4)


def _lab(ax, letter, x=0.5, y=-0.17):
    """Place subplot label centered below the axes.

    Final journal-figure convention: panel letters are outside the plotting
    area, centred below each subplot, rather than inside the top-left corner.
    This keeps the data region clean and applies consistently to all A/B/C/D
    multi-panel figures.  The x/y arguments are kept for backward
    compatibility, but the default now implements the bottom-centred style.
    """
    ax.text(x, y, str(letter).lower(), transform=ax.transAxes,
            va="top", ha="center", fontsize=PANEL_LABEL_FS,
            fontweight="bold", clip_on=False)


def _lab_bottom(ax, letter, y=-0.20):
    """Place subplot label centered below the axes."""
    ax.text(0.5, y, str(letter).lower(), transform=ax.transAxes,
            va="top", ha="center", fontsize=PANEL_LABEL_FS, fontweight="bold",
            clip_on=False)


def _leg(ax, **kw):
    kw.setdefault("fontsize", LEGEND_FS)
    kw.setdefault("framealpha", 0.95)
    kw.setdefault("edgecolor", "#bbbbbb")
    kw.setdefault("fancybox", False)
    lg = ax.legend(**kw)
    if lg:
        lg.get_frame().set_linewidth(0.5)
    return lg


def _col(p):   return POLICY_COLORS.get(p, "#777777")
def _short(p): return POLICY_LABELS.get(p, p)


def _line_kw(p, lw=None):
    c = _col(p)
    lw_ = (1.6 if p == "lyapunov_anchor" else 1.0) if lw is None else lw
    return dict(color=c, linestyle=POLICY_LS.get(p,"-"),
                marker=POLICY_MK.get(p,"o"), markevery=5,
                linewidth=lw_, markersize=4,
                markerfacecolor="white", markeredgecolor=c,
                markeredgewidth=0.7)


def _bar_kw(p, alpha=0.82):
    fc = _col(p)
    return dict(facecolor=fc, edgecolor="#333333",
                hatch=POLICY_HATCH.get(p,""),
                linewidth=0.5, alpha=alpha)


def _present(df):
    s = set(df["policy"].astype(str))
    return [p for p in POLICY_ORDER if p in s]


def _mtr_col(df):
    """Return the preferred scenario-level MTR column."""
    return "managed_traffic_ratio" if "managed_traffic_ratio" in df.columns else "qos"


def _ts_mtr_col(df):
    """Return the preferred time-series MTR column."""
    return ("cluster_managed_traffic_ratio"
            if "cluster_managed_traffic_ratio" in df.columns else "cluster_qos")


def _extended_label(cfg):
    return f"Extended outages ($D>{cfg.hilf_threshold_h:g}$ h)"


def _thr(ax, cfg):
    ax.axhline(cfg.target_qos * 100, color="#333333", ls="--", lw=0.8,
               label=f"{cfg.target_qos*100:.0f}% target")
    ax.axhline(cfg.qos_critical * 100, color="#333333", ls=":", lw=0.8,
               label=f"{cfg.qos_critical*100:.0f}% threshold")


def _save(fig, path, cfg, pad=0.5, h_pad=0.7, w_pad=0.7):
    try:
        fig.tight_layout(pad=pad, h_pad=h_pad, w_pad=w_pad)
    except Exception:
        pass
    import matplotlib.pyplot as plt_
    fig.savefig(str(path) + ".pdf", bbox_inches="tight",
                facecolor="white", dpi=CN_DPI)
    fig.savefig(str(path) + ".png", bbox_inches="tight",
                facecolor="white", dpi=CN_DPI)
    plt_.close(fig)


# ======================================================================
# FIG 1 — Headline MTR performance (double-column, two panels)
# ======================================================================
def fig_performance(df, ps, fig_dir, cfg, plt, mpl):
    """Compact headline performance figure without redundant tail summaries."""
    _setup(mpl)
    if df.empty or ps.empty:
        return
    pols = _present(df)
    mtr_col = _mtr_col(df)
    ext = df[df["is_hilf"].astype(bool)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(CN_COL2_IN, CN_COL2_IN * 0.49))
    x = np.arange(len(pols))

    # (a) Distribution in extended outages.
    _ax(a1, "y")
    data = [100 * ext.loc[ext["policy"] == p, mtr_col].dropna().to_numpy(float)
            for p in pols]
    if any(len(d) for d in data):
        bp = a1.boxplot(data, positions=x, widths=0.55, patch_artist=True,
                        showfliers=True,
                        medianprops=dict(color="black", lw=1.2),
                        whiskerprops=dict(lw=0.6, color="#444"),
                        capprops=dict(lw=0.6, color="#444"),
                        flierprops=dict(marker=".", ms=2, color="#999", alpha=0.5))
        rng = np.random.default_rng(42)
        for patch, p in zip(bp["boxes"], pols):
            patch.set_facecolor(_col(p)); patch.set_alpha(0.45)
            patch.set_hatch(POLICY_HATCH.get(p, ""))
            patch.set_edgecolor("#333"); patch.set_linewidth(0.6)
        for i, (p, arr) in enumerate(zip(pols, data)):
            if arr.size:
                shown = arr if arr.size <= 150 else rng.choice(arr, 150, replace=False)
                a1.scatter(i + rng.normal(0, 0.05, len(shown)), shown, s=5,
                           color=_col(p), alpha=0.25, edgecolors="none", zorder=2)
                a1.scatter(i, arr.mean(), marker="D", s=20,
                           facecolor="white", edgecolor=_col(p), lw=0.8, zorder=5)
    _thr(a1, cfg)
    a1.set_xticks(x)
    a1.set_xticklabels([_short(p) for p in pols], rotation=25, ha="right")
    a1.set_ylabel("MTR [%]", fontsize=AXIS_LABEL_FS, labelpad=7)
    a1.set_ylim(0, 108)
    _leg(a1, loc="lower right", ncol=2, fontsize=7.5)
    _lab_bottom(a1, "a", y=-0.25)

    # (b) Empirical CDF over all outage scenarios.  Perfect-MTR
    # realizations remain in the sample and therefore appear as the final jump
    # at 100%.  This directly reports Pr(MTR <= threshold).
    _ax(a2, "xy")
    for p in pols:
        vals = 100 * df.loc[df["policy"] == p, mtr_col].dropna().to_numpy(float)
        vals = np.clip(vals, 0.0, 100.0)
        # Values within the solver tolerance of 100% (MILP solved to a
        # relative MIP gap) are shown as full service.
        vals = np.where(vals >= 100.0 * (1.0 - float(cfg.gap_numerical_tol)), 100.0, vals)
        vals = np.sort(vals)
        if vals.size < 2:
            continue
        xv, counts = np.unique(vals, return_counts=True)
        y = 100 * np.cumsum(counts) / vals.size
        a2.step(np.r_[0.0, xv], np.r_[0.0, y],
                where="post", label=_short(p), **_line_kw(p))
    a2.axvline(cfg.target_qos * 100, color="#333", ls="--", lw=0.8)
    a2.axvline(cfg.qos_critical * 100, color="#333", ls=":", lw=0.8)
    a2.set_xlabel("MTR threshold [%]")
    a2.set_ylabel("Scenario share [%]",
                  fontsize=AXIS_LABEL_FS_SMALL, labelpad=7)
    a2.set_xlim(0, 100.5)
    a2.set_xticks([0, 20, 40, 60, 80, 100])
    a2.set_ylim(0, 100)
    _leg(a2, loc="upper left", ncol=1, fontsize=8.1)
    _lab_bottom(a2, "b", y=-0.25)

    _save(fig, fig_dir / "fig01_performance", cfg,
          pad=0.55, h_pad=0.45, w_pad=0.95)

def fig_optimality_gap(df, gaps, fig_dir, cfg, plt, mpl):
    """Certified-only gap summary with its evaluation coverage on the figure."""
    _setup(mpl)
    if gaps.empty:
        return
    online = [p for p in _present(df) if p != "milp_clairvoyant"]
    idx = gaps.set_index("policy").reindex(online)
    gap_pp = idx["mean_abs_gap_pp"].astype(float).to_numpy()
    lo_pp = (idx["gap_ci_lo_pp"].astype(float).to_numpy()
             if "gap_ci_lo_pp" in idx.columns else np.full(len(online), np.nan))
    hi_pp = (idx["gap_ci_hi_pp"].astype(float).to_numpy()
             if "gap_ci_hi_pp" in idx.columns else np.full(len(online), np.nan))

    fig, ax = plt.subplots(1, 1, figsize=(CN_COL2_IN * 0.78, CN_COL2_IN * 0.47))
    _ax(ax, "y")
    finite = gap_pp[np.isfinite(gap_pp)]
    ymax_data = float(np.nanmax(finite)) if finite.size else 1.0
    finite_hi = hi_pp[np.isfinite(hi_pp)]
    ymax_error = float(np.nanmax(finite_hi)) if finite_hi.size else ymax_data
    label_tops = []
    for i, p in enumerate(online):
        if not np.isfinite(gap_pp[i]):
            continue
        ax.bar(i, gap_pp[i], 0.65, **_bar_kw(p))
        if np.isfinite(lo_pp[i]) and np.isfinite(hi_pp[i]):
            yerr = np.array([[max(gap_pp[i] - lo_pp[i], 0.0)],
                             [max(hi_pp[i] - gap_pp[i], 0.0)]])
            ax.errorbar(i, gap_pp[i], yerr=yerr, fmt="none",
                        color="black", lw=0.7, capsize=2.5, zorder=5)
        bar_top = (max(gap_pp[i], hi_pp[i])
                   if np.isfinite(hi_pp[i]) else gap_pp[i])
        label_y = bar_top + 0.045 * max(ymax_error, 0.2)
        label_tops.append(label_y)
        ax.text(i, label_y,
                f"{gap_pp[i]:.2f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(np.arange(len(online)))
    ax.set_xticklabels([_short(p) for p in online], rotation=25, ha="right")
    ax.set_ylabel("Certified MTR gap [pp]",
                  fontsize=AXIS_LABEL_FS, labelpad=8)
    def _max_count(column):
        values = pd.to_numeric(
            gaps.get(column, pd.Series(dtype=float)), errors="coerce"
        ).dropna()
        return int(values.max()) if not values.empty else 0

    n_valid = _max_count("n_valid_gap_scenarios")
    n_total = _max_count("n_total_milp_scenarios")
    if n_valid > 0 and n_total > 0:
        ax.text(
            0.985, 0.965,
            f"Certified full-horizon cases: {n_valid}/{n_total}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
            bbox=dict(facecolor="white", edgecolor="#bbbbbb",
                      linewidth=0.4, alpha=0.92, pad=2.0),
        )
    ymax_label = max(label_tops) if label_tops else ymax_error
    ax.set_ylim(0, max(0.5, ymax_error * 1.14, ymax_label * 1.08))
    _save(fig, fig_dir / "fig02_optimality_gap", cfg,
          pad=0.55, h_pad=0.45, w_pad=0.55)

def fig_mechanism(df, ps, anchor_sweep, fig_dir, cfg, plt, mpl):
    """Mechanism decomposition plus the requested anchor-count sensitivity."""
    _setup(mpl)
    if df.empty or ps.empty:
        return
    pols = _present(df)
    idx = ps.set_index("policy").reindex(pols)
    x = np.arange(len(pols))
    fig, axes = plt.subplots(1, 3, figsize=(CN_COL2_IN, CN_COL2_IN * 0.43))
    a1, a2, a3 = axes

    def _series(col, fallback=None):
        if col in idx.columns:
            return idx[col].astype(float).to_numpy()
        if fallback and fallback in idx.columns:
            return idx[fallback].astype(float).to_numpy()
        return np.full(len(pols), np.nan)

    def bpanel(ax, vals, ylabel, label, fmt="{:.1f}"):
        _ax(ax, "y")
        vals = np.asarray(vals, float)
        finite = vals[np.isfinite(vals)]
        mx = max(float(np.nanmax(np.abs(finite))) if finite.size else 0.0, EPS)
        for i, (p, value) in enumerate(zip(pols, vals)):
            if not np.isfinite(value):
                continue
            ax.bar(i, value, 0.65, **_bar_kw(p))
            if abs(value) > 0.001:
                ax.text(i, value + 0.025 * mx, fmt.format(value),
                        ha="center", va="bottom", fontsize=7.4,
                        fontweight="bold" if p == "lyapunov_anchor" else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels([_short(p) for p in pols],
                           rotation=29, ha="right", fontsize=7.7)
        ax.set_ylabel(ylabel, fontsize=10.0, labelpad=5)
        ax.set_ylim(bottom=0)
        _lab_bottom(ax, label, y=-0.29)

    bpanel(a1,
           100 * _series("mean_migration_share_hilf", "mean_migration_share"),
           "Reassociated traffic [%]", "a")
    bpanel(a2, _series("mean_v2g_kwh_hilf"),
           "BS-side V2G energy [kWh]", "b")

    # Requested sensitivity to the number of installed V2G anchors.
    _ax(a3, "y")
    if anchor_sweep is not None and not anchor_sweep.empty:
        for p in ["static_anchor", "lyapunov_anchor"]:
            g = anchor_sweep[anchor_sweep["policy"].astype(str) == p].sort_values("n_anchors")
            if g.empty:
                continue
            xx = g["n_anchors"].to_numpy(int)
            yy = 100 * g["mean_mtr"].to_numpy(float)
            a3.plot(xx, yy, label=_short(p), **_line_kw(p, lw=1.5))
            if {"ci_lo", "ci_hi"}.issubset(g.columns):
                lo = 100 * g["ci_lo"].to_numpy(float)
                hi = 100 * g["ci_hi"].to_numpy(float)
                a3.fill_between(xx, lo, hi, color=_col(p), alpha=0.12, linewidth=0)
            for xi, yi in zip(xx, yy):
                if p == "lyapunov_anchor":
                    ytxt, va = yi + 0.65, "bottom"
                else:
                    ytxt, va = yi - 1.0, "top"
                a3.text(xi, ytxt, f"{yi:.1f}", ha="center", va=va,
                        fontsize=7.2,
                        fontweight="bold" if p == "lyapunov_anchor" else "normal")
        a3.set_xticks(sorted(anchor_sweep["n_anchors"].dropna().astype(int).unique()))
        _leg(a3, loc="lower right", fontsize=7.5)
    else:
        a3.text(0.5, 0.5, "Anchor-count results unavailable",
                transform=a3.transAxes, ha="center", va="center", fontsize=8)
    a3.set_xlabel("V2G anchor count", fontsize=9.5)
    a3.set_ylabel("Mean MTR [%]", fontsize=9.5, labelpad=5)
    if anchor_sweep is not None and not anchor_sweep.empty:
        bound_cols = [c for c in ["ci_lo", "mean_mtr", "ci_hi"] if c in anchor_sweep.columns]
        vals_for_limits = 100 * anchor_sweep[bound_cols].to_numpy(float).ravel()
        vals_for_limits = vals_for_limits[np.isfinite(vals_for_limits)]
        if vals_for_limits.size:
            lo_v, hi_v = float(vals_for_limits.min()), float(vals_for_limits.max())
            margin = max(3.0, 0.20 * max(hi_v - lo_v, 1.0))
            ylo = max(0.0, 5.0 * math.floor((lo_v - margin) / 5.0))
            yhi = min(100.0, 5.0 * math.ceil((hi_v + margin) / 5.0))
            if yhi - ylo < 15.0:
                mid = 0.5 * (ylo + yhi)
                ylo = max(0.0, 5.0 * math.floor((mid - 7.5) / 5.0))
                yhi = min(100.0, 5.0 * math.ceil((mid + 7.5) / 5.0))
            a3.set_ylim(ylo, yhi)
        else:
            a3.set_ylim(0, 105)
    else:
        a3.set_ylim(0, 105)
    _lab_bottom(a3, "c", y=-0.29)

    _save(fig, fig_dir / "fig03_mechanism", cfg,
          pad=0.50, h_pad=0.45, w_pad=0.70)

def fig_mechanism_diagnostics(df, ps, fig_dir, cfg, plt, mpl):
    """Two supplementary diagnostics: recovered traffic and worst-site service."""
    _setup(mpl)
    if df.empty or ps.empty:
        return
    idx = ps.set_index("policy")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(CN_COL2_IN, CN_COL2_IN * 0.47))

    def bpanel(ax, policies, col, ylabel, label, scale=100.0, fmt="{:.1f}"):
        _ax(ax, "y")
        policies = [p for p in policies if p in idx.index and col in idx.columns]
        vals = np.array([scale * float(idx.loc[p, col]) for p in policies], float)
        finite = vals[np.isfinite(vals)]
        mx = max(float(np.nanmax(np.abs(finite))) if finite.size else 0.0, EPS)
        for i, (p, value) in enumerate(zip(policies, vals)):
            if not np.isfinite(value):
                continue
            ax.bar(i, value, 0.65, **_bar_kw(p))
            ax.text(i, value + 0.03 * mx, fmt.format(value),
                    ha="center", va="bottom", fontsize=8.0,
                    fontweight="bold" if p == "lyapunov_anchor" else "normal")
        ax.set_xticks(np.arange(len(policies)))
        ax.set_xticklabels([_short(p) for p in policies], rotation=26, ha="right")
        ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_FS_SMALL, labelpad=6)
        ax.set_ylim(bottom=0)
        _lab_bottom(ax, label, y=-0.26)

    recovery_policies = ["static_single_anchor", "static_anchor",
                         "myopic_anchor", "lyapunov_anchor"]
    bpanel(a1, recovery_policies,
           "mean_migration_from_off_demand_share_hilf",
           "Recovered traffic / total demand [%]", "a")

    fairness_policies = ["independent", "local_v2g_only", "static_anchor",
                         "myopic_anchor", "lyapunov_anchor", "milp_clairvoyant"]
    bpanel(a2, fairness_policies, "mean_worst_bs_mtr_hilf",
           "Mean minimum per-BS MTR [%]", "b")

    _save(fig, fig_dir / "figS01_recovery_fairness", cfg,
          pad=0.55, h_pad=0.45, w_pad=0.85)

def fig_representative(ts, bs, fig_dir, cfg, plt, mpl):
    """Representative extended/stress outage dynamics on a common time axis."""
    _setup(mpl)
    if ts is None or ts.empty:
        return
    pols = _present(ts)
    prop = ("lyapunov_anchor"
            if "lyapunov_anchor" in set(ts["policy"].astype(str))
            else (pols[-1] if pols else None))
    x_max = float(ts["elapsed_h"].max()) + cfg.dt_h if "elapsed_h" in ts.columns else 1.0
    tick_stop = int(math.floor(x_max / 2.0) * 2)
    xticks = np.arange(0, tick_stop + 0.1, 2.0)
    if xticks.size == 0:
        xticks = np.array([0.0])

    fig, axes = plt.subplots(4, 1, figsize=(CN_COL2_IN, CN_COL2_IN * 1.48),
                             sharex=True)
    a1, a2, a3, a4 = axes

    # (a) MTR trajectories.
    _ax(a1, "y")
    ts_mtr_col = _ts_mtr_col(ts)
    for p in pols:
        d = ts[ts["policy"].astype(str) == p].sort_values("elapsed_h")
        if not d.empty:
            a1.plot(d["elapsed_h"], 100 * d[ts_mtr_col],
                    label=_short(p), **_line_kw(p))
    _thr(a1, cfg)
    a1.set_ylabel("MTR [%]", fontsize=AXIS_LABEL_FS, labelpad=8)
    a1.set_ylim(0, 105)
    _leg(a1, loc="upper right", ncol=3, fontsize=8.0)
    _lab_bottom(a1, "a", y=-0.22)

    # (b) V2G dispatch and radio-active anchors for the proposed controller.
    _ax(a2, "y")
    if prop:
        d = ts[ts["policy"].astype(str) == prop].sort_values("elapsed_h")
        if not d.empty:
            bw = cfg.dt_h * 0.82
            xv = d["elapsed_h"].to_numpy(float)
            if "v2g_load_support_kwh" in d.columns and "v2g_recharge_kwh" in d.columns:
                ls_kwh = d["v2g_load_support_kwh"].to_numpy(float)
                rc_kwh = d["v2g_recharge_kwh"].to_numpy(float)
                a2.bar(xv, ls_kwh, width=bw,
                       facecolor=_col("lyapunov_anchor"), alpha=0.75,
                       edgecolor="none", label="Load support")
                a2.bar(xv, rc_kwh, bottom=ls_kwh, width=bw,
                       facecolor=_col("local_v2g_only"), alpha=0.60,
                       edgecolor="none", hatch="///", label="Recharge")
            elif "v2g_kwh" in d.columns:
                a2.bar(xv, d["v2g_kwh"], width=bw,
                       facecolor=_col("lyapunov_anchor"), alpha=0.75,
                       edgecolor="none", label="V2G")

            if "active_anchor_count" in d.columns:
                a2b = a2.twinx()
                cnt = d["active_anchor_count"].to_numpy(int)
                max_anc = max(int(cnt.max()), 1)
                a2b.step(np.append(xv, x_max), np.append(cnt, cnt[-1]),
                         where="post", color="black", lw=1.2,
                         label="Radio-active anchors")
                a2b.set_ylim(-0.05, max_anc + 0.15)
                a2b.set_yticks(np.arange(0, max_anc + 1, 1))
                a2b.yaxis.set_major_locator(MaxNLocator(integer=True))
                a2b.set_ylabel("Radio-active anchors",
                               fontsize=AXIS_LABEL_FS_SMALL, labelpad=8)
                a2b.spines["top"].set_visible(False)
                a2b.spines["right"].set_linewidth(0.5)
                a2b.tick_params(which="both", length=3, width=0.5,
                                right=True, labelright=True)
                h1, l1 = a2.get_legend_handles_labels()
                h2, l2 = a2b.get_legend_handles_labels()
                a2.legend(h1 + h2, l1 + l2, fontsize=8.0, ncol=3,
                          loc="upper center", bbox_to_anchor=(0.5, 0.99),
                          framealpha=0.9, edgecolor="#bbbbbb", fancybox=False)
    a2.set_ylabel("BS-side V2G energy\n[kWh/interval]",
                  fontsize=AXIS_LABEL_FS_SMALL, labelpad=8)
    a2.set_ylim(bottom=0)
    _lab_bottom(a2, "b", y=-0.22)

    # (c) Anchor SoC.
    _ax(a3, "y")
    anchor_ls = ["-", "--", "-."]
    anchor_mk = ["o", "s", "^"]
    if prop and bs is not None and not bs.empty:
        anch = bs[(bs["policy"].astype(str) == prop) &
                  (bs["is_anchor"].astype(int) == 1)]
        for k, (bid, g) in enumerate(anch.groupby("bs_id")):
            g = g.sort_values("elapsed_h")
            at = str(g["anchor_type"].iloc[0]) if "anchor_type" in g.columns else "anchor"
            color = [_col("lyapunov_anchor"), _col("local_v2g_only"),
                     _col("static_anchor")][k % 3]
            x_soc = (g["slot_end_h"].to_numpy(float)
                     if "slot_end_h" in g.columns else
                     g["elapsed_h"].to_numpy(float) + g.get("slot_duration_h", cfg.dt_h))
            x_soc = np.concatenate(([0.0], np.asarray(x_soc, dtype=float)))
            y_soc = np.concatenate(([100.0 * cfg.initial_soc],
                                    100.0 * g["soc"].to_numpy(float)))
            a3.plot(x_soc, y_soc, color=color, ls=anchor_ls[k % 3], lw=1.0,
                    marker=anchor_mk[k % 3], ms=3, markevery=4,
                    markerfacecolor="white", markeredgecolor=color,
                    markeredgewidth=0.6, label=f"{bid} ({at})")
    floor_pct = cfg.soc_min * 100
    a3.axhline(floor_pct, color="#b03a2e", ls="--", lw=0.8,
               label=f"Minimum SoC ({floor_pct:.0f}%)")
    a3.set_ylabel("Anchor SoC [%]", fontsize=AXIS_LABEL_FS, labelpad=8)
    a3.set_ylim(0, 103)
    _leg(a3, loc="lower right", ncol=1, fontsize=8.0)
    _lab_bottom(a3, "c", y=-0.22)

    # (d) Radio-mode distribution.
    _ax(a4, "y")
    if prop:
        d = ts[ts["policy"].astype(str) == prop].sort_values("elapsed_h")
        modes_p = [m for m in ["N", "C1", "C2", "S", "O"]
                   if f"n_mode_{m}" in d.columns]
        xv = d["elapsed_h"].to_numpy(float)
        bot = np.zeros(len(d))
        bw = cfg.dt_h * 0.82
        for mode in modes_p:
            values = d[f"n_mode_{mode}"].to_numpy(float)
            a4.bar(xv, values, bottom=bot, width=bw,
                   facecolor=MODE_COLORS.get(mode, "#888"),
                   edgecolor="white", linewidth=0.2, label=mode)
            bot += values
        if modes_p:
            _leg(a4, loc="upper right", ncol=len(modes_p),
                 fontsize=7.0, title="Mode", title_fontsize=8.0)
        if bot.size and bot.max() > 0:
            n_bs = int(round(float(bot.max())))
            a4.set_ylim(0, n_bs)
            a4.set_yticks(np.linspace(0, n_bs, 5) if n_bs % 4 == 0 else np.arange(0, n_bs + 1, 3))
    a4.set_ylabel("Number of BSs", fontsize=AXIS_LABEL_FS, labelpad=8)
    a4.set_xlabel("Elapsed outage time [h]", fontsize=AXIS_LABEL_FS, labelpad=8)
    _lab_bottom(a4, "d", y=-0.30)

    for ax in axes:
        ax.set_xlim(0, x_max)
        ax.set_xticks(xticks)
        ax.tick_params(axis="x", labelbottom=True)

    _save(fig, fig_dir / "fig05_temporal_operation", cfg,
          pad=0.50, h_pad=1.05, w_pad=0.65)

# ======================================================================
# FIG 4 — Dedicated extended/injected-stress analysis
# ======================================================================
def fig_severe_outage_gain(gains, fig_dir, cfg, plt, mpl):
    """Paired MTR gain over battery-only in the difficult-outage subsets."""
    _setup(mpl)
    if gains is None or gains.empty:
        return
    policies = [p for p in POLICY_ORDER
                if p != "independent" and p in set(gains["policy"].astype(str))]
    subsets = [s for s in ["Organic extended outages", "Injected stress"]
               if s in set(gains["subset"].astype(str))]
    if not policies or not subsets:
        return
    fig, ax = plt.subplots(1, 1, figsize=(CN_COL2_IN, CN_COL2_IN * 0.43))
    _ax(ax, "y")
    x = np.arange(len(policies))
    width = 0.72 / len(subsets)
    subset_hatches = {
        "Organic extended outages": "", "Injected stress": "///"
    }
    subset_alpha = {
        "Organic extended outages": 0.82, "Injected stress": 0.48
    }
    for k, subset in enumerate(subsets):
        vals, lo, hi = [], [], []
        for p in policies:
            row = gains[(gains["subset"] == subset) & (gains["policy"] == p)]
            if row.empty:
                vals.append(np.nan); lo.append(np.nan); hi.append(np.nan)
            else:
                vals.append(float(row["mean_gain_pp"].iloc[0]))
                lo.append(float(row["ci_lo_pp"].iloc[0]))
                hi.append(float(row["ci_hi_pp"].iloc[0]))
        vals = np.asarray(vals, float); lo = np.asarray(lo, float); hi = np.asarray(hi, float)
        xpos = x + (k - (len(subsets)-1)/2) * width
        for i, p in enumerate(policies):
            if not np.isfinite(vals[i]):
                continue
            ax.bar(xpos[i], vals[i], width * 0.92,
                   facecolor=_col(p), edgecolor="#333333", linewidth=0.5,
                   hatch=subset_hatches[subset], alpha=subset_alpha[subset])
            if np.isfinite(lo[i]) and np.isfinite(hi[i]):
                ax.errorbar(xpos[i], vals[i],
                            yerr=[[max(vals[i]-lo[i], 0)], [max(hi[i]-vals[i], 0)]],
                            fmt="none", color="black", lw=0.6, capsize=2)
    ax.axhline(0, color="#333333", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([_short(p) for p in policies], rotation=25, ha="right")
    ax.set_ylabel("MTR gain [pp]", fontsize=AXIS_LABEL_FS)
    from matplotlib.patches import Patch
    subset_handles = []
    for subset in subsets:
        n_values = pd.to_numeric(
            gains.loc[gains["subset"] == subset, "n"], errors="coerce"
        ).dropna() if "n" in gains.columns else pd.Series(dtype=float)
        n_text = (f", $n={int(n_values.iloc[0])}$"
                  if not n_values.empty else "")
        base_label = ("Organic extended"
                      if subset == "Organic extended outages" else subset)
        subset_handles.append(
            Patch(facecolor="#777777", edgecolor="#333333", linewidth=0.5,
                  alpha=subset_alpha[subset], hatch=subset_hatches[subset],
                  label=f"{base_label}{n_text}")
        )
    ax.legend(handles=subset_handles, loc="upper left", ncol=2, fontsize=8.2,
              framealpha=0.95, edgecolor="#bbbbbb", fancybox=False)
    _save(fig, fig_dir / "fig04_severe_outage_gain", cfg,
          pad=0.55, h_pad=0.45, w_pad=0.55)


def fig_hilf_envelope(all_ts, fig_dir, cfg, plt, mpl):
    """Conditional MTR trajectory for outages that are still active.

    The active-scenario count is shown explicitly to make the changing sample
    size visible and prevent the late-time mean from being interpreted as a
    fixed-cohort recovery curve.
    """
    _setup(mpl)
    if all_ts is None or all_ts.empty:
        return
    ts_mtr_col = _ts_mtr_col(all_ts)
    needed = {"policy", "elapsed_h", ts_mtr_col, "is_hilf", "scenario_index"}
    if not needed.issubset(set(all_ts.columns)):
        return
    ext_ts = all_ts[all_ts["is_hilf"].astype(bool)].copy()
    if ext_ts.empty:
        return
    ext_ts["elapsed_bin"] = (
        np.round(ext_ts["elapsed_h"].astype(float) / cfg.dt_h) * cfg.dt_h
    ).round(6)
    counts = (ext_ts[["scenario_index", "elapsed_bin"]]
              .drop_duplicates().groupby("elapsed_bin").size())
    min_cnt = max(3, int(0.10 * counts.max()))
    x_lim = (float(counts[counts >= min_cnt].index.max())
             if (counts >= min_cnt).any() else None)

    pols = _present(ext_ts)
    fig, ax = plt.subplots(1, 1, figsize=(CN_COL2_IN, CN_COL2_IN * 0.48))
    _ax(ax, "xy")
    for p in pols:
        d = ext_ts[ext_ts["policy"].astype(str) == p]
        if d.empty:
            continue
        grp = d.groupby("elapsed_bin")[ts_mtr_col]
        mn = grp.mean()
        q25 = grp.quantile(0.25)
        q75 = grp.quantile(0.75)
        xv = mn.index.to_numpy(float)
        ax.plot(xv, 100 * mn.to_numpy(), label=_short(p), **_line_kw(p))
        if p in ("lyapunov_anchor", "independent"):
            ax.fill_between(xv, 100 * q25.to_numpy(), 100 * q75.to_numpy(),
                            alpha=0.12, color=_col(p), linewidth=0)
    _thr(ax, cfg)
    ax.set_ylabel("Conditional mean MTR [%]", fontsize=AXIS_LABEL_FS)
    ax.set_xlabel("Elapsed outage time [h]", fontsize=AXIS_LABEL_FS)
    ax.set_ylim(0, 105)
    if x_lim and np.isfinite(x_lim):
        ax.set_xlim(0, x_lim)

    # Active-scenario count. This is a reporting aid, not a second performance
    # metric; it exposes survivor composition at late elapsed times.
    ax2 = ax.twinx()
    cx = counts.index.to_numpy(float)
    cy = counts.to_numpy(float)
    ax2.step(cx, cy, where="post", color="#777777", lw=0.8, ls=":",
             label="Outages still active, $n(t)$")
    ax2.set_ylabel("Active outage scenarios", fontsize=9.5, color="#555555")
    ax2.tick_params(axis="y", labelsize=8, colors="#555555")
    ax2.spines["top"].set_visible(False)
    ax2.set_ylim(0, max(cy.max() * 1.08, 1.0))

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=4, fontsize=7.2,
              framealpha=0.95, edgecolor="#bbbbbb", fancybox=False)
    _save(fig, fig_dir / "figS03_extended_outage_mtr_envelope", cfg)


# ======================================================================
# FIG 6 — Time-of-day sensitivity (single-column)
# FIX: legend inside figure, no cut-off
# ======================================================================
def fig_time_of_day(tod, fig_dir, cfg, plt, mpl):
    """Supplementary time-of-day sensitivity.

    The previous single-column layout made the legend cover the bars.  This
    uses a wider supplementary layout, smaller tick labels, and an external
    legend so the bars remain readable.
    """
    _setup(mpl)
    if tod.empty:
        return
    plot_data = (
        tod[tod["subset"].astype(str) == "organic_extended"].copy()
        if "subset" in tod.columns else tod.copy()
    )
    metric = "mean_mtr" if "mean_mtr" in plot_data.columns else "mean_qos_hilf"
    pols = [p for p in POLICY_ORDER if p in set(plot_data["policy"])]
    windows = ["morning_06-12","afternoon_12-18","evening_18-22","night_22-06"]
    base_labels = ["Morning\n06--12", "Afternoon\n12--18",
                   "Evening\n18--22", "Night\n22--06"]
    counts_by_window = {win: 0 for win in windows}
    if "n_eval_scenarios" in plot_data.columns:
        for win in windows:
            vals = pd.to_numeric(
                plot_data.loc[
                    plot_data["window"] == win, "n_eval_scenarios"
                ],
                errors="coerce",
            ).dropna()
            if not vals.empty:
                counts_by_window[win] = int(round(float(vals.iloc[0])))
    wlabels = [
        f"{label}\n$n={counts_by_window[win]}$"
        for label, win in zip(base_labels, windows)
    ]
    fig, ax = plt.subplots(1, 1, figsize=(CN_COL2_IN, CN_COL2_IN*0.43))
    _ax(ax, "y")
    n = max(len(pols), 1)
    w = 0.76 / n
    x = np.arange(len(windows))
    for k, p in enumerate(pols):
        vals = []
        for win in windows:
            sub = plot_data[
                (plot_data["policy"] == p)
                & (plot_data["window"] == win)
            ]
            vals.append(100*float(sub[metric].iloc[0])
                        if not sub.empty and np.isfinite(sub[metric].iloc[0])
                        else np.nan)
        ax.bar(x + (k - n/2 + 0.5)*w, vals, w*0.88,
               label=_short(p), **_bar_kw(p))
    _thr(ax, cfg)
    ax.set_xticks(x)
    ax.set_xticklabels(wlabels, fontsize=9.5)
    ax.set_ylabel("Mean MTR [%]", fontsize=AXIS_LABEL_FS)
    ax.set_xlabel("Outage start window", fontsize=AXIS_LABEL_FS)
    ax.set_ylim(0, 108)
    ax.tick_params(axis="y", labelsize=9.5)
    # External right-side legend: prevents overlap with bars and axis labels.
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
              ncol=1, fontsize=8.2, framealpha=0.95,
              edgecolor="#bbbbbb", fancybox=False)
    _save(fig, fig_dir / "figS04_time_of_day", cfg, pad=0.45, h_pad=0.4, w_pad=0.9)


# ======================================================================
# SUPPLEMENTARY — Start-hour/duration sensitivity heatmaps
# ======================================================================
def fig_sensitivity(grid, fig_dir, cfg, plt, mpl):
    """Supplementary start-hour/duration heatmaps with sparse bins masked.

    The duration axis is cropped to the largest populated bin so the actual
    information is visible.  Panel identities are left to the manuscript
    caption; only standard panel letters are printed inside the image.
    """
    _setup(mpl)
    if grid.empty:
        return
    show_pols = [p for p in ["independent", "static_anchor", "lyapunov_anchor"]
                 if p in set(grid["policy"].astype(str))]
    if len(show_pols) < 2:
        return

    valid = grid[(grid["policy"].astype(str).isin(show_pols)) &
                 (pd.to_numeric(grid["n"], errors="coerce") >= 3)]
    if valid.empty:
        return
    max_dur = int(np.clip(valid["dur_bin_h"].max(), 2, 24))
    dur_index = np.arange(1, max_dur + 1)

    fig, axes = plt.subplots(1, len(show_pols),
                             figsize=(CN_COL2_IN, CN_COL2_IN * 0.44), sharey=True)
    axes = [axes] if len(show_pols) == 1 else list(axes)
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#eeeeee")
    im = None
    for k, (ax, pol) in enumerate(zip(axes, show_pols)):
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_linewidth(0.5)
        g = grid[grid["policy"].astype(str) == pol]
        mean_p = g.pivot_table(index="dur_bin_h", columns="start_h_int",
                               values="mean_qos", aggfunc="mean").reindex(
                                   index=dur_index, columns=np.arange(24))
        count_p = g.pivot_table(index="dur_bin_h", columns="start_h_int",
                                values="n", aggfunc="sum").reindex(
                                    index=dur_index, columns=np.arange(24))
        arr = 100 * mean_p.to_numpy(float)
        counts = count_p.to_numpy(float)
        arr[(~np.isfinite(counts)) | (counts < 3)] = np.nan
        im = ax.imshow(np.ma.masked_invalid(arr), origin="lower", aspect="auto",
                       vmin=cfg.heatmap_vmin, vmax=cfg.heatmap_vmax,
                       cmap=cmap, extent=[0, 24, 0.5, max_dur + 0.5])
        panel = chr(ord("a") + k)
        ax.text(0.5, -0.18, f"({panel})", transform=ax.transAxes,
                va="top", ha="center", fontsize=10.5, fontweight="bold",
                clip_on=False)
        ax.set_xlabel("Outage start hour", fontsize=AXIS_LABEL_FS, labelpad=7)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.tick_params(labelsize=9.5)
    axes[0].set_ylabel("Outage duration [h]", fontsize=AXIS_LABEL_FS, labelpad=7)
    fig.subplots_adjust(left=0.075, right=0.84, bottom=0.18, top=0.96, wspace=0.12)
    if im is not None:
        cax = fig.add_axes([0.875, 0.18, 0.018, 0.78])
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Mean MTR [%]", fontsize=AXIS_LABEL_FS, labelpad=9)
        cbar.ax.tick_params(labelsize=9.5)
    import matplotlib.pyplot as plt_
    fig.savefig(str(fig_dir / "figS05_sensitivity_heatmap") + ".pdf",
                bbox_inches="tight", facecolor="white", dpi=CN_DPI)
    fig.savefig(str(fig_dir / "figS05_sensitivity_heatmap") + ".png",
                bbox_inches="tight", facecolor="white", dpi=CN_DPI)
    plt_.close(fig)

def fig_sensitivity_gain(grid, fig_dir, cfg, plt, mpl):
    """Supplementary Proposed-minus-Static gain heatmap.

    Bins with fewer than three observations per policy are masked, and the
    duration axis is cropped to the populated range.
    """
    _setup(mpl)
    if grid.empty:
        return
    need = {"static_anchor", "lyapunov_anchor"}
    if not need.issubset(set(grid["policy"].astype(str))):
        return
    means, counts = {}, {}
    full_index = np.arange(1, 25)
    for pol in ["static_anchor", "lyapunov_anchor"]:
        g = grid[grid["policy"].astype(str) == pol]
        means[pol] = g.pivot_table(index="dur_bin_h", columns="start_h_int",
                                   values="mean_qos", aggfunc="mean").reindex(
                                       index=full_index, columns=np.arange(24))
        counts[pol] = g.pivot_table(index="dur_bin_h", columns="start_h_int",
                                    values="n", aggfunc="sum").reindex(
                                        index=full_index, columns=np.arange(24))
    delta = 100 * (means["lyapunov_anchor"] - means["static_anchor"])
    arr = delta.to_numpy(float).copy()
    paired_n = np.minimum(counts["lyapunov_anchor"].to_numpy(float),
                          counts["static_anchor"].to_numpy(float))
    valid_mask = np.isfinite(paired_n) & (paired_n >= 3)
    arr[~valid_mask] = np.nan
    valid_rows = np.where(np.any(np.isfinite(arr), axis=1))[0]
    if valid_rows.size == 0:
        return
    max_dur = int(valid_rows.max() + 1)
    arr = arr[:max_dur, :]
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return
    vmax = max(1.0, float(np.nanpercentile(np.abs(finite), 98)))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#eeeeee")
    fig, ax = plt.subplots(1, 1, figsize=(CN_COL2_IN, CN_COL2_IN * 0.42))
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    im = ax.imshow(np.ma.masked_invalid(arr), origin="lower", aspect="auto",
                   vmin=-vmax, vmax=vmax, cmap=cmap,
                   extent=[0, 24, 0.5, max_dur + 0.5])
    ax.set_xlabel("Outage start hour", fontsize=AXIS_LABEL_FS)
    ax.set_ylabel("Outage duration [h]", fontsize=AXIS_LABEL_FS)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax.tick_params(labelsize=9.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("MTR gain [pp]", fontsize=AXIS_LABEL_FS_SMALL)
    cbar.ax.tick_params(labelsize=8.5)
    _save(fig, fig_dir / "figS06_incremental_gain_heatmap", cfg)

def fig_v2g_participation(out, fig_dir, cfg, plt, mpl):
    _setup(mpl)
    if out is None or out.empty:
        return
    pols_s = [p for p in ["local_v2g_only","static_anchor","lyapunov_anchor"]
              if p in set(out["policy"])]
    fig, ax = plt.subplots(1, 1, figsize=(CN_COL1_IN, CN_COL1_IN*0.72))
    _ax(ax, "xy")
    for p in pols_s:
        d = out[out["policy"]==p].sort_values("v2g_participation")
        if d.empty: continue
        ax.plot(100*d["v2g_participation"], 100*d["mean_qos_hilf"],
                label=_short(p), **_line_kw(p))
    _thr(ax, cfg)
    ax.set_xlabel("V2G participation [%]", fontsize=AXIS_LABEL_FS)
    ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
    ax.set_ylim(0, 105)
    _leg(ax, loc="lower right")
    _save(fig, fig_dir / "fig08_v2g_participation", cfg)


# ======================================================================
# FIG 9 — Lyapunov V tradeoff (single-column)
# ======================================================================
def fig_lyapunov_v(sweep, fig_dir, cfg, plt, mpl):
    _setup(mpl)
    if sweep is None or sweep.empty:
        return
    fig, ax1 = plt.subplots(1, 1, figsize=(CN_COL1_IN, CN_COL1_IN*0.72))
    _ax(ax1, "xy")
    xv = sweep["lyap_V"].to_numpy(float)
    ax1.semilogx(xv, 100*sweep["mean_service_loss"],
                 color=_col("independent"), ls="-", marker="o", ms=4,
                 markerfacecolor="white", lw=1.1,
                 label="Service loss")
    ax1.set_xlabel("Lyapunov weight $V$", fontsize=AXIS_LABEL_FS)
    ax1.set_ylabel("Mean extended-outage traffic loss [%]", fontsize=AXIS_LABEL_FS)
    ax2 = ax1.twinx()
    ax2.semilogx(xv, sweep["mean_survival_crit_h"],
                 color=_col("lyapunov_anchor"), ls="--", marker="s", ms=4,
                 markerfacecolor="white", lw=1.1,
                 label="Survival time [h]")
    ax2.set_ylabel("Survival time [h]", fontsize=AXIS_LABEL_FS_SMALL)
    ax2.spines["top"].set_visible(False)
    ax2.tick_params(labelsize=8)
    ax1.axvline(cfg.lyap_V, color="#333", ls=":", lw=0.8,
               label=f"$V = {cfg.lyap_V}$ (pre-specified)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1+h2, l1+l2, fontsize=8, loc="center right",
               framealpha=0.95, edgecolor="#bbbbbb", fancybox=False)
    _save(fig, fig_dir / "fig09_lyapunov_v_tradeoff", cfg)


# ======================================================================
# FIG 10 — Ablation study (single-column)
# ======================================================================
def fig_ablation(abl, fig_dir, cfg, plt, mpl):
    _setup(mpl)
    if abl is None or abl.empty:
        return
    from matplotlib.patches import Patch
    hatches = ["","///","xxx","...","\\\\\\","|||"]
    colors_abl = [_col("lyapunov_anchor"),
                  _col("local_v2g_only"),
                  _col("static_anchor"),
                  _col("independent"),
                  _col("static_single_anchor"),
                  "#888888"]
    labels_ = list(abl["ablation"])
    vals = 100*abl["mean_qos_hilf"].to_numpy(float)
    fig, ax = plt.subplots(1, 1, figsize=(CN_COL1_IN, CN_COL1_IN*0.75))
    _ax(ax, "y")
    for i, (lab, v, h, c) in enumerate(zip(labels_, vals, hatches, colors_abl)):
        ax.bar(i, v, 0.72, facecolor=c, edgecolor="#333",
               hatch=h, linewidth=0.5, alpha=0.82)
        if np.isfinite(v):
            ax.text(i, v+0.4, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")
    _thr(ax, cfg)
    ax.set_xticks(range(len(labels_)))
    ax.set_xticklabels([l.replace("_","\n") for l in labels_],
                       fontsize=9, rotation=20, ha="right")
    ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
    ax.set_ylim(0, 108)
    _save(fig, fig_dir / "fig10_ablation", cfg)


# ======================================================================
# FIG 11 — Battery autonomy sensitivity (single-column)
# ======================================================================
def fig_battery_sensitivity(sens, fig_dir, cfg, plt, mpl):
    _setup(mpl)
    if sens is None or sens.empty:
        return
    pols_s = [p for p in ["independent","static_anchor","lyapunov_anchor"]
              if p in set(sens["policy"])]
    fig, ax = plt.subplots(1, 1, figsize=(CN_COL1_IN, CN_COL1_IN*0.72))
    _ax(ax, "xy")
    for p in pols_s:
        d = sens[sens["policy"]==p].sort_values("median_autonomy_h_at_nominal")
        if d.empty: continue
        ax.plot(d["median_autonomy_h_at_nominal"], 100*d["mean_qos_hilf"],
                label=_short(p), **_line_kw(p))
    _thr(ax, cfg)
    ax.set_xlabel("Median backup autonomy [h]", fontsize=AXIS_LABEL_FS)
    ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
    ax.set_ylim(0, 105)
    _leg(ax, loc="lower right")
    _save(fig, fig_dir / "fig11_battery_sensitivity", cfg)


# ======================================================================
# MASTER GENERATE
# ======================================================================
def write_figure_manifest(fig_dir: Path, df: Optional[pd.DataFrame] = None,
                          gaps: Optional[pd.DataFrame] = None) -> None:
    """Write data-derived, publication-safe notes for every final figure."""
    n_all = n_extended = n_organic = n_stress = 0
    if df is not None and not df.empty and "scenario_index" in df.columns:
        base = (df[df["policy"].astype(str) == "independent"].copy()
                if "policy" in df.columns else df.copy())
        if base.empty:
            base = df.drop_duplicates("scenario_index").copy()
        n_all = int(base["scenario_index"].nunique())
        hilf = base.get(
            "is_hilf", pd.Series(False, index=base.index)
        ).fillna(False).astype(bool)
        stress = base.get(
            "is_stress_hilf", pd.Series(False, index=base.index)
        ).fillna(False).astype(bool)
        n_extended = int(base.loc[hilf, "scenario_index"].nunique())
        n_organic = int(base.loc[hilf & ~stress, "scenario_index"].nunique())
        n_stress = int(base.loc[stress, "scenario_index"].nunique())

    n_certified = n_milp = 0
    if gaps is not None and not gaps.empty:
        certified_values = pd.to_numeric(
            gaps.get("n_valid_gap_scenarios", pd.Series(dtype=float)),
            errors="coerce",
        ).dropna()
        total_values = pd.to_numeric(
            gaps.get("n_total_milp_scenarios", pd.Series(dtype=float)),
            errors="coerce",
        ).dropna()
        n_certified = (int(certified_values.max())
                       if not certified_values.empty else 0)
        n_milp = int(total_values.max()) if not total_values.empty else 0

    all_note = f" (n={n_all})" if n_all else ""
    ext_note = f" (n={n_extended})" if n_extended else ""
    organic_note = f"n={n_organic}" if n_organic else "n from output table"
    stress_note = f"n={n_stress}" if n_stress else "n from output table"
    cert_note = (f" ({n_certified}/{n_milp} certified full-horizon cases)"
                 if n_certified and n_milp else "")
    lines = [
        "# Figure manifest", "",
        "All figures are generated directly by this run. No plotted value or label requires manual editing.",
        "In descriptive plots, `MILP incumbent` denotes the feasible Gurobi incumbent returned within the time limit; it is not asserted to be optimal.",
        "Only `fig02_optimality_gap` uses certified full-horizon MILP optima, and no time-limited incumbent enters an exact-gap calculation.",
        "", "## Main manuscript figures", "",
        f"1. `fig01_performance`: extended-outage MTR distribution{ext_note} and all-scenario empirical threshold distribution{all_note}; MILP is an incumbent.",
        f"2. `fig02_optimality_gap`: mean gap to the certified MILP optimum{cert_note}.",
        f"3. `fig03_mechanism`: reassociated traffic, BS-side V2G energy use, and anchor-count sensitivity on extended outages{ext_note}; MILP is an incumbent.",
        f"4. `fig04_severe_outage_gain`: disjoint organic-extended ({organic_note}) versus injected-stress ({stress_note}) gains over battery-only; MILP is an incumbent.",
        "5. `fig05_temporal_operation`: median-Proposed-MTR injected-stress event dynamics.",
        "", "## Supplementary / diagnostic figures", "",
        f"- `figS01_recovery_fairness`: recovered traffic and mean minimum per-BS MTR on extended outages{ext_note}; MILP is an incumbent (filename retained for compatibility).",
        f"- `figS03_extended_outage_mtr_envelope`: conditional mean over outages still active at each elapsed time; initial extended-outage cohort{ext_note}. A late rise is survivor composition, not recovery.",
        f"- `figS04_time_of_day`: descriptive organic-extended ({organic_note}), duration-unadjusted start-window comparison with each window's n shown; MILP is an incumbent.",
        "- `figS05_sensitivity_heatmap`: cropped absolute MTR heatmaps; bins with n<3 are masked.",
        "- `figS06_incremental_gain_heatmap`: cropped Proposed-minus-Static heatmap; bins with n<3 are masked.",
        "- `fig09_lyapunov_tradeoff`: empirical robustness/trade-off sweep; the vertical line marks the pre-specified default V and does not claim that it is optimal.",
        "- `fig12_ablation_study`: component ablation on extended outages; interpret near-equal bars as negligible measured contribution in this testbed.",
        "- Additional sensitivity figures are exported only when requested.", "",
    ]
    try:
        (fig_dir / "FIGURE_MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")
    except Exception:
        pass

def generate_all_cn(inputs, results, ps, gaps, tod, grid, out_dir,
                    cfg, plt, mpl, anchor_sweep=None, severe_gains=None,
                    v2g_part=None, lyap_sweep=None,
                    ablation=None, battery_sens=None):
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = results["scenario_results"]
    print("\nGenerating revised paper figures ...", flush=True)

    fig_performance(df, ps, fig_dir, cfg, plt, mpl)
    print("  main fig01_performance done", flush=True)
    fig_optimality_gap(df, gaps, fig_dir, cfg, plt, mpl)
    print("  main fig02_optimality_gap done", flush=True)
    fig_mechanism(df, ps, anchor_sweep, fig_dir, cfg, plt, mpl)
    print("  main fig03_mechanism done", flush=True)
    fig_severe_outage_gain(severe_gains, fig_dir, cfg, plt, mpl)
    print("  main fig04_severe_outage_gain done", flush=True)

    fig_mechanism_diagnostics(df, ps, fig_dir, cfg, plt, mpl)
    print("  supplementary figS01_recovery_fairness done", flush=True)
    fig_representative(results.get("representative_ts"),
                       results.get("representative_bs"),
                       fig_dir, cfg, plt, mpl)
    print("  main fig05_temporal_operation done", flush=True)
    fig_hilf_envelope(results.get("scenario_timeseries"), fig_dir, cfg, plt, mpl)
    print("  supplementary figS03_extended_outage_mtr_envelope done", flush=True)
    fig_time_of_day(tod, fig_dir, cfg, plt, mpl)
    print("  supplementary figS04_time_of_day done", flush=True)

    fig_sensitivity(grid, fig_dir, cfg, plt, mpl)
    print("  supplementary figS05_sensitivity_heatmap done", flush=True)
    fig_sensitivity_gain(grid, fig_dir, cfg, plt, mpl)
    print("  supplementary figS06_incremental_gain_heatmap done", flush=True)
    if v2g_part is not None and not v2g_part.empty:
        fig_v2g_participation(v2g_part, fig_dir, cfg, plt, mpl)
    if lyap_sweep is not None and not lyap_sweep.empty:
        fig_lyapunov_v(lyap_sweep, fig_dir, cfg, plt, mpl)
    if ablation is not None and not ablation.empty:
        fig_ablation(ablation, fig_dir, cfg, plt, mpl)
    if battery_sens is not None and not battery_sens.empty:
        fig_battery_sensitivity(battery_sens, fig_dir, cfg, plt, mpl)

    write_figure_manifest(fig_dir, df=df, gaps=gaps)
    print(f"  All figures saved to {fig_dir}", flush=True)

def generate_all(inputs, results, ps, gaps, tod, grid, out_dir, cfg,
                 anchor_sweep=None, severe_gains=None):
    """Wrapper for the revised paper-figure generator."""
    if not _HAVE_MPL:
        print("\nMatplotlib not installed; skipping figures.", flush=True)
        return
    import matplotlib as mpl_mod
    import matplotlib.pyplot as plt_mod

    def _try_csv(name):
        path = out_dir / name
        try:
            return pd.read_csv(path) if path.exists() else pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    if anchor_sweep is None or anchor_sweep.empty:
        anchor_sweep = _try_csv("anchor_count_sweep.csv")
    if severe_gains is None or severe_gains.empty:
        severe_gains = _try_csv("outage_subset_gains.csv")

    generate_all_cn(
        inputs, results, ps, gaps, tod, grid, out_dir, cfg,
        plt_mod, mpl_mod,
        anchor_sweep=anchor_sweep,
        severe_gains=severe_gains,
        v2g_part=_try_csv("v2g_participation_sensitivity.csv"),
        lyap_sweep=_try_csv("lyapunov_v_sweep.csv"),
        ablation=_try_csv("ablation_study.csv"),
        battery_sens=_try_csv("battery_autonomy_sensitivity.csv"),
    )

# ======================================================================
# ===  MODULE: export.py
# ======================================================================


def _table_text(df, *, floatfmt=".4f"):
    """Format a DataFrame as markdown or CSV for the summary report."""
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except Exception:
        return df.to_csv(index=False)

def build_paper_numbers(ps: pd.DataFrame, gaps: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Create one canonical table of manuscript numbers.

    Use this file after every run to update the abstract/results text. It is
    derived only from `policy_summary.csv` and `optimality_gap.csv`, which are
    also the sources for the corrected figures.
    """
    rows = []
    ps_idx = ps.set_index("policy") if ps is not None and not ps.empty else pd.DataFrame()
    gp_idx = gaps.set_index("policy") if gaps is not None and not gaps.empty else pd.DataFrame()

    def add(metric, policy, value, unit, source,
            claim_scope="descriptive evaluated scenarios"):
        rows.append({"metric": metric, "policy": policy, "value": value,
                     "unit": unit, "source_table": source,
                     "claim_scope": claim_scope})

    if not ps_idx.empty:
        for pol in [p for p in POLICY_ORDER if p in ps_idx.index]:
            r = ps_idx.loc[pol]
            for col, metric, unit, scale in [
                ("mean_qos", "mean MTR, all scenarios", "%", 100),
                ("mean_qos_hilf", "mean MTR, extended outages", "%", 100),
                ("prob_below_critical", f"empirical share MTR < {cfg.qos_critical*100:.0f}%, all scenarios", "%", 100),
                ("prob_below_critical_hilf", f"empirical share MTR < {cfg.qos_critical*100:.0f}%, extended outages", "%", 100),
                ("mean_migration_share", "reassociated demand share, all scenarios", "%", 100),
                ("mean_migration_share_hilf", "reassociated traffic share, extended outages", "%", 100),
                ("mean_migration_from_off_demand_share_hilf", "off-source recovered traffic share, extended outages", "%", 100),
                ("mean_v2g_kwh_hilf", "V2G energy, extended outages", "kWh", 1),
                ("mean_active_anchors_hilf", "radio-active designated anchors, extended outages", "count", 1),
                ("mean_survival_crit_h", f"time above {cfg.qos_critical*100:.0f}% cumulative MTR, extended outages", "h", 1),
                ("mean_unavailable_non_anchor_bs_hilf", "unavailable/off non-anchor BSs, extended outages", "count", 1),
                ("mean_worst_bs_mtr_hilf", "mean worst-BS MTR, extended outages", "%", 100),
                ("mean_jain_bs_mtr_hilf", "mean Jain fairness of per-BS MTR, extended outages", "index", 1),
                ("p10_qos_hilf", "10th-percentile MTR, extended outages", "%", 100),
            ]:
                if col in r.index:
                    scope = (
                        "feasible MILP incumbents across evaluated scenarios; not a certified-optimum claim"
                        if pol == "milp_clairvoyant"
                        else "descriptive evaluated scenarios"
                    )
                    add(metric, pol, float(r[col]) * scale, unit,
                        "policy_summary.csv", scope)

    if not gp_idx.empty:
        for pol in [p for p in POLICY_ORDER if p in gp_idx.index]:
            r = gp_idx.loc[pol]
            for col, metric, unit, scale in [
                ("mean_abs_gap_pp", "mean gap to certified MILP optimum", "pp", 1),
                ("mean_rel_gap_pct", "mean relative gap to certified MILP optimum", "%", 1),
                ("frac_within_5pct", "share within 5 pp of certified MILP optimum", "%", 100),
                ("frac_within_1pct", "share within 1 pp of certified MILP optimum", "%", 100),
                ("valid_gap_fraction", "certified MILP coverage", "%", 100),
            ]:
                if col in r.index:
                    add(metric, pol, float(r[col]) * scale, unit,
                        "optimality_gap.csv",
                        "certified Optimal full-horizon scenarios only")

        first = gp_idx.iloc[0]
        if "n_valid_gap_scenarios" in first.index:
            add("certified MILP scenario count", "milp_clairvoyant",
                int(first["n_valid_gap_scenarios"]), "count",
                "optimality_gap.csv",
                "certified Optimal full-horizon scenarios only")
        if "n_total_milp_scenarios" in first.index:
            add("total MILP scenario count", "milp_clairvoyant",
                int(first["n_total_milp_scenarios"]), "count",
                "optimality_gap.csv", "all MILP attempts")

        if "independent" in gp_idx.index and "lyapunov_anchor" in gp_idx.index:
            base = float(gp_idx.loc["independent", "mean_abs_gap_pp"])
            prop = float(gp_idx.loc["lyapunov_anchor", "mean_abs_gap_pp"])
            if np.isfinite(base) and abs(base) > EPS:
                add("absolute-gap reduction vs battery-only", "lyapunov_anchor",
                    100 * (base - prop) / base, "%", "optimality_gap.csv",
                    "certified Optimal full-horizon scenarios only")

    return pd.DataFrame(rows)


def export_paper_numbers(out_dir: Path, ps: pd.DataFrame, gaps: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    paper = build_paper_numbers(ps, gaps, cfg)
    if paper.empty:
        return paper
    paper.to_csv(out_dir / "paper_numbers_canonical.csv", index=False)
    ensure_dir(out_dir / "tables")
    paper.to_csv(out_dir / "tables" / "paper_numbers_canonical.csv", index=False)

    def val(metric, policy, default="n/a", digits=1):
        hit = paper[(paper["metric"] == metric) & (paper["policy"] == policy)]
        if hit.empty:
            return default
        x = float(hit["value"].iloc[0])
        unit = str(hit["unit"].iloc[0])
        if not np.isfinite(x):
            return default
        return f"{x:.{digits}f}{unit if unit in ['%', 'pp'] else ' ' + unit}"

    lines = [
        "# Canonical paper numbers",
        "",
        "Use this file, not old figure labels or manually copied values, when updating the manuscript.",
        "",
        "## Main abstract/results candidates",
        f"- Battery-only mean MTR, all scenarios: {val('mean MTR, all scenarios', 'independent')}.",
        f"- Proposed mean MTR, all scenarios: {val('mean MTR, all scenarios', 'lyapunov_anchor')}.",
        f"- Battery-only mean MTR, extended outages: {val('mean MTR, extended outages', 'independent')}.",
        f"- Proposed mean MTR, extended outages: {val('mean MTR, extended outages', 'lyapunov_anchor')}.",
        f"- Battery-only gap to certified MILP optimum: {val('mean gap to certified MILP optimum', 'independent')}.",
        f"- Proposed gap to certified MILP optimum: {val('mean gap to certified MILP optimum', 'lyapunov_anchor')}.",
        f"- Certified absolute-gap reduction: {val('absolute-gap reduction vs battery-only', 'lyapunov_anchor')}.",
        f"- Proposed share within 5 pp of the certified MILP optimum: {val('share within 5 pp of certified MILP optimum', 'lyapunov_anchor')}.",
        f"- Proposed reassociated demand share, all scenarios: {val('reassociated demand share, all scenarios', 'lyapunov_anchor')}.",
        f"- Proposed reassociated traffic share, extended outages: {val('reassociated traffic share, extended outages', 'lyapunov_anchor')}.",
        "",
        "## Full canonical table",
        _table_text(paper, floatfmt=".4f"),
    ]
    (out_dir / "paper_numbers_canonical.md").write_text("\n".join(lines), encoding="utf-8")
    return paper


def _public_export_frame(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Remove ambiguous unnormalised reassociation fields from public CSVs.

    The simulator keeps traffic-rate/hour integrals internally for costing and
    validation.  Results-facing files expose dimensionless, denominator-clear
    reassociation shares instead, avoiding interpretation of those internal
    quantities as transferable energy or user counts.
    """
    drop_by_name = {
        "scenario_results": ["migrated_h", "migrated_from_off_h"],
        "scenario_timeseries": [
            "migrated_traffic", "migrated_from_off_traffic"
        ],
        "representative_ts": [
            "migrated_traffic", "migrated_from_off_traffic"
        ],
        "representative_bs": ["migrated_in", "migrated_out"],
        "policy_summary": [
            "mean_migrated_from_off_h",
            "mean_migrated_from_off_h_hilf",
        ],
    }
    return df.drop(
        columns=[c for c in drop_by_name.get(name, []) if c in df.columns],
        errors="ignore",
    ).copy()


def export_all(out_dir: Path, cfg: SimConfig, data_dir: Path,
               scenarios: pd.DataFrame, results: Dict, ps: pd.DataFrame,
               gaps: pd.DataFrame, improvements: pd.DataFrame,
               tod: pd.DataFrame, dur_sum: pd.DataFrame, grid: pd.DataFrame,
               sanity: pd.DataFrame, policies: List[Policy],
               milp_status: Optional[pd.DataFrame] = None,
               milp_certification: Optional[pd.DataFrame] = None,
               computational_performance: Optional[pd.DataFrame] = None,
               runtime_audit: Optional[pd.DataFrame] = None,
               computational_environment: Optional[pd.DataFrame] = None) -> None:
    ensure_dir(out_dir)
    tables = ensure_dir(out_dir / "tables")
    latex = ensure_dir(out_dir / "latex")

    scenarios.to_csv(out_dir / "outage_scenarios.csv", index=False)
    for name, df in results.items():
        _public_export_frame(name, df).to_csv(
            out_dir / f"{name}.csv", index=False)
    public_ps = _public_export_frame("policy_summary", ps)
    public_ps.to_csv(out_dir / "policy_summary.csv", index=False)
    gaps.to_csv(out_dir / "optimality_gap.csv", index=False)
    paper_numbers = export_paper_numbers(out_dir, ps, gaps, cfg)
    if milp_status is not None and not milp_status.empty:
        milp_status.to_csv(out_dir / "milp_status_summary.csv", index=False)
    if milp_certification is not None and not milp_certification.empty:
        milp_certification.to_csv(out_dir / "milp_certification_summary.csv", index=False)
    milp_certification_by_subset = results.get(
        "milp_certification_by_subset", pd.DataFrame()
    )
    if computational_performance is not None and not computational_performance.empty:
        computational_performance.to_csv(out_dir / "computational_performance.csv", index=False)
    if runtime_audit is not None and not runtime_audit.empty:
        runtime_audit.to_csv(out_dir / "runtime_audit.csv", index=False)
    if computational_environment is not None and not computational_environment.empty:
        computational_environment.to_csv(out_dir / "computational_environment.csv", index=False)
        env_dict = dict(zip(computational_environment["item"], computational_environment["value"]))
        (out_dir / "computational_environment.json").write_text(
            json.dumps(env_dict, indent=2), encoding="utf-8")
    improvements.to_csv(out_dir / "improvements_vs_independent.csv", index=False)
    tod.to_csv(out_dir / "time_of_day_summary.csv", index=False)
    dur_sum.to_csv(out_dir / "duration_summary.csv", index=False)
    grid.to_csv(out_dir / "grid_summary.csv", index=False)
    sanity.to_csv(out_dir / "sanity_checks.csv", index=False)

    for f in ["policy_summary.csv", "optimality_gap.csv",
              "improvements_vs_independent.csv", "milp_status_summary.csv",
              "milp_certification_summary.csv",
              "milp_certification_by_subset.csv",
              "computational_performance.csv",
              "runtime_audit.csv", "computational_environment.csv",
              "sanity_checks.csv", "paper_numbers_canonical.csv",
              "time_of_day_summary.csv", "duration_summary.csv",
              "grid_summary.csv"]:
        if (out_dir / f).exists():
            shutil.copyfile(out_dir / f, tables / f)

    for df, name, cap, lab in [
        (public_ps, "tab_policy_summary", "Policy performance (Managed Traffic Ratio)", "tab:ps"),
        (gaps, "tab_optimality_gap", "Gap to the certified full-horizon MILP optimum", "tab:gap"),
        (improvements, "tab_improvements", "MTR gain vs battery-only", "tab:imp"),
        (milp_status if milp_status is not None else pd.DataFrame(),
         "tab_milp_status", "MILP termination-status summary", "tab:milp_status"),
        (milp_certification if milp_certification is not None else pd.DataFrame(),
         "tab_milp_certification", "MILP certification summary", "tab:milp_certification"),
        (milp_certification_by_subset,
         "tab_milp_certification_by_subset",
         "MILP certification coverage by outage subset",
         "tab:milp_certification_subset"),
        (computational_performance if computational_performance is not None else pd.DataFrame(),
         "tab_computational_performance", "Computational performance", "tab:runtime"),
    ]:
        if not df.empty:
            try:
                tex = df.to_latex(index=False, escape=True, caption=cap,
                                  label=lab, float_format="%.4f")
            except Exception:
                tex = df.to_csv(index=False)
            (latex / f"{name}.tex").write_text(tex, encoding="utf-8")

    export_runtime_paper_table(
        latex,
        computational_performance if computational_performance is not None else pd.DataFrame(),
        computational_environment if computational_environment is not None else pd.DataFrame(),
    )

    meta = {
        "version": VERSION,
        "config": asdict(cfg),
        "policies": [{"name": p.name, "kind": p.kind, "description": p.description}
                     for p in policies],
        "data_dir": str(data_dir),
        "physical_model": {
            "outage": "WHOLE-CLUSTER: I_out(omega) = I (paper Eq. 25). Every BS loses grid power.",
            "anchor_survival": "Anchors extend operation through local V2G load support and bounded opportunistic battery recharge.",
            "primary_metric": "managed_traffic_ratio = served/demand over the whole cluster; qos is retained as a backward-compatible alias.",
            "milp": (
                "Per-scenario clairvoyant Gurobi MILP with actual "
                "load-dependent energy, exact fixed-point interference "
                "capacity, separate V2G load/recharge accounting, and a "
                "lexicographic service-first objective by default. Only "
                "Optimal full-horizon solves satisfying the residual "
                "tolerances are certified optima; every other MILP result "
                "is exported and plotted only as a feasible incumbent."
            ),
            "online_controller": (
                "Distribution-free drift-plus-penalty controller with per-BS virtual energy queue. "
                "Prior-based residual-duration variants are exported only as sensitivity checks."
            ),
            "online_uses_realized_duration": False,
            "online_decision_interval_h": cfg.dt_h,
            "restoration_timing": (
                "Online actions are chosen for a full control interval. Only "
                "physical dispatch and KPI integration are truncated when "
                "restoration occurs inside the final interval."
            ),
            "lyapunov_budget_rule": cfg.lyap_budget_rule,
            "lyapunov_residual_quantile": cfg.lyap_residual_quantile,
            "lyapunov_fixed_budget_horizon_h": cfg.lyap_budget_horizon_h,
            "migration_model": (
                "Residual demand from an offline source cell can be re-associated "
                "to active anchor cells only when distance and Aji*handover-success "
                "exceed the configured emergency-reassociation thresholds."
            ),
            "emergency_reassociation_min_success": cfg.emergency_reassoc_min_success,
            "emergency_reassociation_max_distance_m": cfg.emergency_reassoc_max_distance_m,
            "receiver_score_weights": {
                "Aji": cfg.rx_w_aji, "capacity": cfg.rx_w_cap,
                "EV": cfg.rx_w_ev, "SoC": cfg.rx_w_soc, "queue": cfg.rx_w_queue,
            },
            "receiver_score_normalisation": {
                "battery": (
                    "(E_i - E_i_min)/(E_i_max - E_i_min), clipped to [0,1]"
                ),
                "EV_reference_kWh": cfg.rx_ev_reference_kwh,
            },
            "static_receiver_score_weights": {
                "Aji": cfg.static_rx_w_aji,
                "topology_centrality": cfg.static_rx_w_centrality,
            },
            "bs_power_model": (
                "Two-component model: P(mode, rho) = f_s*P_static + f_d*eta*rho*P_max_dyn "
                "(Auer et al. EURASIP JWCN 2011 / EARTH project). "
                f"P_static_frac={cfg.P_static_frac} of P_nom is always-on hardware. "
                "f_s and f_d are controlled mode-reduction settings informed by the EARTH affine structure. "
                "Mode O = full shutdown (P=0). Conservation modes reduce dynamic part "
                "aggressively but static part partially remains."
            ),
            "bs_power_mode_factors": {
                m: {"static_factor": DEFAULT_MODE_PARAMS[m]["static_factor"],
                    "dynamic_factor": DEFAULT_MODE_PARAMS[m]["dynamic_factor"],
                    "capacity_factor": DEFAULT_MODE_PARAMS[m]["capacity_factor"]}
                for m in MODE_ORDER
            },
        },
        "ev_model": {
            "occupancy": (
                "Hourly Negative-Binomial aggregate snapshots with explicit "
                "conditional mean lambda and variance lambda + dispersion*lambda^2."
            ),
            "demand_conditioning": (
                "Deterministic exponential mean tilt, normalised separately "
                "per anchor to preserve the CSV expected 24-hour total; this "
                "is not a Gaussian copula. "
                f"The configured coefficient is {cfg.ev_demand_conditioning}."
            ),
            "energy_continuity": (
                "Aggregate remaining EV energy is carried between hours; only "
                "positive envelope increments are admitted as new-arrival energy."
            ),
            "penetration": cfg.ev_penetration,
            "v2g_recharge_enabled": cfg.v2g_recharge_enabled,
            "v2g_recharge_target_soc": cfg.v2g_recharge_target_soc,
        },
        "traffic_model": {
            "measured_input": "Per-BS traffic is used directly where available.",
            "missing_profiles": (
                "If only one/few BSs have measured traffic, missing BS profiles "
                "are reconstructed from the measured reference profile using deterministic "
                "site/context scaling and mean-preserving context-specific diurnal reshaping."
            ),
            "fill_missing_from_reference": cfg.traffic_fill_missing_from_reference,
            "reference_bs": cfg.traffic_reference_bs,
            "measured_bs_override": cfg.traffic_measured_bs,
            "site_scale_range": [cfg.traffic_site_scale_min, cfg.traffic_site_scale_max],
            "context_variation": cfg.traffic_context_variation,
            "context_shape_strength": cfg.traffic_context_shape_strength,
            "context_intensity_multipliers": {
                "workplace": 1.12,
                "mixed": 1.00,
                "residential": 0.92,
            },
            "context_template_parameters": {
                "workplace": {
                    "baseline": 0.65,
                    "peaks": [{"amplitude": 0.75, "centre_h": 13.0, "width_h": 3.5}],
                },
                "residential": {
                    "baseline": 0.65,
                    "peaks": [
                        {"amplitude": 0.45, "centre_h": 7.5, "width_h": 2.4},
                        {"amplitude": 0.65, "centre_h": 20.0, "width_h": 3.0},
                    ],
                },
                "mixed": {
                    "baseline": 0.85,
                    "peaks": [{"amplitude": 0.30, "centre_h": 15.5, "width_h": 5.0}],
                },
            },
        },
        "outage_model": {
            "distribution": "Lognormal body + GPD tail",
            "median_h": round(math.exp(cfg.lognormal_mu), 3),
            "tail_mixture_weight_hilf_probability": cfg.hilf_probability,
            "design_note": ("The evaluation deliberately enriches the extended-outage "
                            "subset and injects a separate long daytime stress stratum. "
                            "The realised extended-outage fraction is an evaluation-design "
                            "quantity and is not a field-incidence estimate."),
            "realised_hilf_fraction_total": float(scenarios["is_hilf"].mean()),
            "realised_hilf_fraction_stress": (
                float(scenarios["is_stress_hilf"].mean())
                if "is_stress_hilf" in scenarios.columns else 0.0),
            "regular_start_hour_probabilities": (
                OutageModel(cfg).hour_weights.astype(float).tolist()
            ),
            "stress_start_hours": list(cfg.stress_start_hours),
        },
        "runtime_environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": _package_version("scipy") if _HAVE_SCIPY else None,
            "matplotlib": getattr(matplotlib, "__version__", None) if _HAVE_MPL else None,
            "gurobi": (".".join(map(str, gp.gurobi.version())) if _HAVE_GUROBI else None),
            "gurobi_threads_per_scenario": cfg.milp_threads,
            "nominal_milp_time_limit_s": cfg.milp_time_limit_s,
            "computational_environment_table": (
                dict(zip(computational_environment["item"], computational_environment["value"]))
                if computational_environment is not None and not computational_environment.empty
                else {}
            ),
        },
        "scenario_summary": {
            "n": int(len(scenarios)),
            "n_hilf": int(scenarios["is_hilf"].sum()),
            "median_dur_h": float(scenarios["duration_h"].median()),
            "p95_dur_h": float(np.percentile(scenarios["duration_h"], 95)),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    lines = [
        f"# V2G RAN Resilience Report ({VERSION})\n",
        "## Physical model (now consistent with the paper)",
        "- **Whole-cluster outage** (paper Eq. 25): every BS loses grid power.",
        "- Anchors extend operation through local V2G load support and bounded opportunistic battery recharge.",
        "- **Primary metric**: managed traffic ratio; `qos` is retained only as a backward-compatible column alias.",
        "- **Offline MILP benchmark**: clairvoyant Gurobi model with actual load-dependent energy and a service-first lexicographic objective. `Optimal` full-horizon solves are certified optima; all other reported MILP values are feasible incumbents only.",
        f"- **Proposed controller**: distribution-free drift-plus-penalty with `{cfg.lyap_budget_rule}` energy budgeting. Prior-based variants are sensitivity checks.",
        "- Residual demand from offline source cells can migrate to active anchors.",
        "",
        "## Headline result: gap to certified full-horizon MILP optimum",
    ]
    if not gaps.empty:
        show = [c for c in ["policy", "mean_abs_gap_pp", "gap_ci_lo_pp", "gap_ci_hi_pp",
                            "mean_rel_gap_pct", "frac_within_5pct", "frac_within_1pct"] if c in gaps.columns]
        lines.append(_table_text(gaps[show], floatfmt=".4f"))
    if not paper_numbers.empty:
        lines += ["", "## Canonical manuscript numbers"]
        lines.append(_table_text(paper_numbers, floatfmt=".4f"))
    lines += ["", "## Policy performance summary"]
    show = [c for c in ["policy", "mean_qos", "mean_qos_ci_lo", "mean_qos_ci_hi",
                        "mean_qos_hilf", "cvar95_loss", "prob_below_critical",
                        "mean_migration_share", "mean_migration_from_off_share",
                        "mean_v2g_kwh_hilf",
                        "mean_survival_crit_h", "mean_runtime_s",
                        "median_runtime_s", "wilcoxon_pval", "wilcoxon_effective_n",
                        "wilcoxon_hilf_pval", "wilcoxon_hilf_effective_n"] if c in ps.columns]
    lines.append(_table_text(ps[show], floatfmt=".4f"))
    if milp_status is not None and not milp_status.empty:
        lines += ["", "## MILP termination-status summary"]
        lines.append(_table_text(milp_status, floatfmt=".4f"))
    if milp_certification is not None and not milp_certification.empty:
        lines += ["", "## Paper-ready MILP certification summary"]
        lines.append(_table_text(milp_certification, floatfmt=".4f"))
    if (milp_certification_by_subset is not None
            and not milp_certification_by_subset.empty):
        lines += ["", "## MILP certification coverage by outage subset"]
        lines.append(
            "Exact optimality-gap claims are restricted to rows certified as "
            "Optimal and full-horizon; all other MILP values are feasible "
            "incumbents only."
        )
        lines.append(_table_text(
            milp_certification_by_subset, floatfmt=".4f"))
    if computational_performance is not None and not computational_performance.empty:
        lines += ["", "## Computational performance"]
        lines.append(_table_text(computational_performance, floatfmt=".6f"))
    if runtime_audit is not None and not runtime_audit.empty:
        flagged = runtime_audit[
            runtime_audit.get("solver_runtime_exceeds_110pct_limit", False).astype(bool) |
            runtime_audit.get("end_to_end_runtime_exceeds_2x_limit", False).astype(bool)
        ]
        lines += ["", "## Runtime audit"]
        lines.append(f"Flagged MILP timing records: {len(flagged)} / {len(runtime_audit)}")
    lines += ["", "## Sanity checks"]
    lines.append(_table_text(sanity))
    (out_dir / "summary_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"  Results saved to {out_dir}", flush=True)


def validate_gurobi_runtime() -> None:
    """Fail early when gurobipy is importable but no usable license exists."""
    if not _HAVE_GUROBI:
        raise ImportError(
            "gurobipy is unavailable. Install it and activate a Gurobi license. "
            + _GUROBI_IMPORT_ERROR
        )
    try:
        probe = gp.Model("license_probe")
        probe.Params.OutputFlag = 0
        q = probe.addVar(lb=0.0, ub=1.0, name="q")
        probe.setObjective(q, GRB.MAXIMIZE)
        probe.optimize()
        if probe.Status != GRB.OPTIMAL:
            raise RuntimeError(f"Gurobi license probe returned status {probe.Status}")
    except Exception as exc:
        raise RuntimeError(
            "Gurobi is installed but a usable license/runtime was not detected. "
            f"Details: {exc}"
        ) from exc


# ======================================================================
# ===  MODULE: tests.py
# ======================================================================

def _test_scenario(start=9.0, dur=4.0):
    return pd.Series({
        "scenario_id": "TEST", "scenario_index": 0,
        "start_hour": start, "duration_h": dur,
        "is_hilf": dur > 1.5, "is_stress_hilf": False,
        "scenario_class": "test", "scenario_weight": 1.0,
    })


def run_unit_tests(inputs: Dict[str, pd.DataFrame], cfg: SimConfig) -> bool:
    print("\n  Running unit tests ...", flush=True)
    validate_config(cfg)
    ok = fail = 0

    def check(name, cond, got=""):
        nonlocal ok, fail
        if cond:
            print(f"    PASS {name}"); ok += 1
        else:
            print(f"    FAIL {name}: {got}"); fail += 1

    model = ClusterModel(inputs, cfg)
    sim = ClusterSimulator(model, cfg)
    b0 = model.bs_ids[0]

    # Physics
    check("T1 no-load capacity == nominal mode N",
          abs(model.cap_for_mode(b0, "N", 0.0) - model.nominal_cap[b0]) < 1e-6)
    check("T2 off mode capacity == 0", model.cap_for_mode(b0, "O", 0.0) == 0.0)
    check("T3 loaded capacity < nominal",
          model.cap_for_mode(b0, "N", model.nominal_cap[b0]) < model.nominal_cap[b0])
    emax0 = float(model.battery_kwh[b0])
    emin0 = float(cfg.soc_min * emax0)
    check("T3a usable battery fraction is zero at protected reserve",
          abs(sim._usable_battery_fraction(
              b0, {**{b: model.battery_kwh[b] for b in model.bs_ids},
                   b0: emin0}
          )) <= 1e-12)
    check("T3b usable battery fraction is one at full charge",
          abs(sim._usable_battery_fraction(
              b0, {**{b: model.battery_kwh[b] for b in model.bs_ids},
                   b0: emax0}
          ) - 1.0) <= 1e-12)
    check("T4 rainflow flat -> no cycles", len(rainflow_dods([0.9] * 20)) == 0)
    check("T5 capacity_fade monotone",
          capacity_fade([0.5], cfg) < capacity_fade([0.5, 0.5], cfg))

    # EV sampling reproducibility & coupling
    ev1 = model.sample_ev_availability(0)
    ev2 = model.sample_ev_availability(0)
    same = all(abs(ev1[k]["energy"] - ev2[k]["energy"]) < 1e-9 for k in ev1)
    check("T6 EV sampling reproducible", same)

    # Battery-only policy (internal key: independent): zero migration and zero V2G
    ev = model.sample_ev_availability(0)
    _, _, kpi = sim.simulate_scenario(_test_scenario(), POLICY_MAP["independent"], ev)
    check("T7 independent -> zero migration", abs(kpi["migrated_h"]) <= 1e-9, kpi["migrated_h"])
    check("T8 independent -> zero V2G", abs(kpi["v2g_kwh"]) <= 1e-9, kpi["v2g_kwh"])

    # Lyapunov produces valid QoS in [0,1]
    _, _, kl = sim.simulate_scenario(_test_scenario(), POLICY_MAP["lyapunov_anchor"], ev)
    check("T9 proposed MTR in [0,1]", 0 - 1e-9 <= kl["qos"] <= 1 + 1e-9, kl["qos"])

    # MILP solves and is an upper bound on this scenario.  Skip this test
    # gracefully when Gurobi/gurobipy is not available and the user is running --no-milp.
    if not _HAVE_GUROBI:
        print("    SKIP T10/T11 MILP tests: Gurobi/gurobipy is not available")
    else:
        try:
            sc_milp = _test_scenario(dur=0.6)
            _, _, kl_milp = sim.simulate_scenario(
                sc_milp, POLICY_MAP["lyapunov_anchor"], deepcopy(ev))
            km = solve_milp_scenario(model, sc_milp, deepcopy(ev), cfg)
            check("T10 MILP returns a certified solution",
                  "qos" in km and np.isfinite(km["qos"]) and bool(km.get("milp_gap_valid", False)),
                  f"status={km.get('milp_status')} valid={km.get('milp_gap_valid')}")
            # The MILP is solved to a relative MIP gap of cfg.milp_mip_gap, so
            # its served volume may sit below the true optimum by that relative
            # amount; the same numerical tolerance is used for the gap tables.
            check("T11 MILP >= lyapunov on identical scenario",
                  km["qos"] >= kl_milp["qos"] - float(cfg.gap_numerical_tol),
                  f"milp={km['qos']:.6f} lyap={kl_milp['qos']:.6f}")
        except Exception as e:
            check("T10 MILP returns a certified solution", False, str(e))

    # Lyapunov V tradeoff: larger V -> more aggressive early service,
    # hence >= early-window served and <= survival time (normalised form).
    cfg_lo = SimConfig(**{**cfg.__dict__, "lyap_V": 0.05})
    cfg_hi = SimConfig(**{**cfg.__dict__, "lyap_V": 1.0})
    sc = _test_scenario(start=10.0, dur=10.0)
    ev_l = model.sample_ev_availability(1)
    ts_lo, _, _ = ClusterSimulator(model, cfg_lo).simulate_scenario(sc, POLICY_MAP["lyapunov_anchor"], deepcopy(ev_l))
    ts_hi, _, _ = ClusterSimulator(model, cfg_hi).simulate_scenario(sc, POLICY_MAP["lyapunov_anchor"], deepcopy(ev_l))
    early_lo = float(ts_lo["cluster_qos"].to_numpy()[:8].mean())
    early_hi = float(ts_hi["cluster_qos"].to_numpy()[:8].mean())
    check("T12 larger V -> >= early service (Lyapunov tradeoff)",
          early_hi >= early_lo - 1e-6, f"V=.05:{early_lo:.3f} V=1:{early_hi:.3f}")

    # Physical invariant: the shared mode capacity is the fixed point of
    # load <= C(load), not a performance expectation tuned to one scenario.
    cfix = model.max_feasible_load_for_mode(b0, "N")
    check("T13 fixed-point capacity is feasible",
          cfix <= model.cap_for_mode(b0, "N", cfix) + 1e-7,
          f"cfix={cfix:.6f} C(cfix)={model.cap_for_mode(b0, 'N', cfix):.6f}")

    ev_d = model.sample_ev_availability(2)

    # Users in an offline source cell must still be eligible for emergency
    # re-association to an active anchor.  Migration is a user-coverage action,
    # not a forwarding action that requires the source BS radio to stay on.
    if model.anchor_ids:
        receiver = model.anchor_ids[0]
        origin = next((b for b in model.bs_ids
                       if b != receiver and float(model.A.loc[b, receiver]) > 0.0),
                      None)
        if origin is None:
            print("    SKIP T14 off-origin migration: no feasible source-anchor pair")
        else:
            mode = {b: "O" for b in model.bs_ids}
            mode[receiver] = "N"
            demand = {b: 0.0 for b in model.bs_ids}
            demand[origin] = max(1.0, 0.25 * model.nominal_cap[receiver])
            served_local = {b: 0.0 for b in model.bs_ids}
            battery = {b: cfg.initial_soc * model.battery_kwh[b] for b in model.bs_ids}
            Z = {b: 0.0 for b in model.bs_ids}
            mm, _ = sim._migration_plan(POLICY_MAP["static_anchor"], battery, ev_d, Z,
                                        [receiver], demand, served_local, mode,
                                        10.0, 10, cfg.dt_h, [receiver])
            migrated = sum(mm.values())
            check("T14 offline source cell can migrate residual demand",
                  migrated > EPS, f"origin={origin} receiver={receiver} migrated={migrated:.3f}")

    # A strict online run must finish without post-hoc energy scaling.
    ts_strict, _, _ = sim.simulate_scenario(_test_scenario(start=11.0, dur=6.0),
                                             POLICY_MAP["lyapunov_anchor"],
                                             model.sample_ev_availability(3))
    check("T15 strict pre-dispatch energy feasibility",
          bool((ts_strict["energy_shortage_kwh"] <= cfg.energy_feasibility_tol_kwh + 1e-12).all()),
          float(ts_strict["energy_shortage_kwh"].max()))

    # A zero-demand BS at its reserve floor cannot keep static hardware on.
    floor_battery = {b: cfg.soc_min * model.battery_kwh[b] for b in model.bs_ids}
    zero_demand = {b: 0.0 for b in model.bs_ids}
    zero_Z = {b: 0.0 for b in model.bs_ids}
    zero_budget = {b: 0.0 for b in model.bs_ids}
    modes_floor = sim._select_modes(POLICY_MAP["independent"], floor_battery, {},
                                    zero_Z, zero_budget, zero_demand,
                                    0.0, 0, cfg.dt_h, [])
    check("T16 static energy required even at zero traffic",
          all(md == "O" for md in modes_floor.values()), modes_floor)

    # State variables are recorded after dispatch; the explicit endpoint field
    # prevents the first post-slot SoC from being mistaken for the initial SoC.
    ts_timing, bs_timing, _ = sim.simulate_scenario(
        _test_scenario(start=9.0, dur=0.3), POLICY_MAP["lyapunov_anchor"],
        model.sample_ev_availability(3))
    check("T17 slot endpoint follows slot start",
          bool((ts_timing["slot_end_h"] > ts_timing["slot_start_h"]).all()),
          ts_timing[["slot_start_h", "slot_end_h"]].head().to_dict("records"))
    check("T18 active-anchor metric means radio-on anchors",
          bool((ts_timing["active_anchor_count"] == ts_timing["radio_active_anchor_count"]).all()),
          "active_anchor_count differs from radio_active_anchor_count")

    # A continuous traffic model must retain an active mode when the remaining
    # energy can support only part of its radio capacity.  The former code
    # discarded the mode and could switch directly to O.
    partial_b = b0
    partial_md = "S"
    partial_hour = 12.0
    partial_hi = 12
    partial_target_load = min(
        5.0, 0.25 * model.max_feasible_load_for_mode(partial_b, partial_md)
    )
    partial_static = model.mode_static_power_kw(partial_b, partial_md) * cfg.dt_h
    partial_slope = (
        model.mode_dynamic_power_slope_kw_per_traffic(partial_b, partial_md)
        * cfg.dt_h
    )
    partial_bus_energy = partial_static + partial_slope * partial_target_load
    partial_floor = cfg.soc_min * model.battery_kwh[partial_b]
    partial_cell_energy = partial_floor + partial_bus_energy / max(cfg.eta_dis, EPS)
    partial_battery = {
        b: (partial_cell_energy if b == partial_b
            else cfg.soc_min * model.battery_kwh[b])
        for b in model.bs_ids
    }
    partial_demand = model.get_resilience_demand(partial_b, partial_hour)
    partial_soc = safe_div(partial_cell_energy, model.battery_kwh[partial_b])
    lyap_partial_mode = sim._lyapunov_mode(
        partial_b, partial_soc, 0.0, 0.0, partial_demand,
        partial_hour, cfg.dt_h, False, {}, partial_hi
    )
    lyap_partial_cap = sim._slot_energy_load_cap(
        partial_b, lyap_partial_mode, partial_battery, {}, partial_hour,
        partial_hi, cfg.dt_h, False
    )
    check("T19 proposed retains energy-limited partial service",
          lyap_partial_mode != "O" and lyap_partial_cap > EPS,
          f"mode={lyap_partial_mode}, cap={lyap_partial_cap:.6g}")

    baseline_partial_mode = sim._enforce_energy_feasible(
        partial_b, partial_md, partial_battery, partial_demand, {},
        partial_hour, partial_hi, cfg.dt_h, False
    )
    baseline_partial_cap = sim._slot_energy_load_cap(
        partial_b, baseline_partial_mode, partial_battery, {}, partial_hour,
        partial_hi, cfg.dt_h, False
    )
    check("T20 SoC baseline retains energy-limited partial service",
          baseline_partial_mode != "O" and baseline_partial_cap > EPS,
          f"mode={baseline_partial_mode}, cap={baseline_partial_cap:.6g}")

    # A constant hourly EV envelope represents the same aggregate stock unless
    # the envelope increases.  It must not be replenished at the next hour.
    if model.anchor_ids:
        envelope_kwh = 0.10
        ev_constant = {}
        for anchor in model.anchor_ids:
            for h in range(24):
                ev_constant[(anchor, h)] = {
                    "ev_count": 1.0,
                    "v2g_count": 1.0,
                    "v2g_participation": 1.0,
                    "energy": envelope_kwh,
                    "power": 100.0,
                    "avg_usable_kwh_per_v2g": envelope_kwh,
                }
        _, _, k_ev_state = sim.simulate_scenario(
            _test_scenario(start=9.0, dur=2.0),
            POLICY_MAP["local_v2g_only"], ev_constant
        )
        max_raw = len(model.anchor_ids) * envelope_kwh
        check("T21 constant EV envelope is not replenished hourly",
              k_ev_state["v2g_raw_kwh"] <= max_raw + 1e-9,
              f"used={k_ev_state['v2g_raw_kwh']:.6g}, bound={max_raw:.6g}")
    else:
        print("    SKIP T21 EV continuity: no anchors in dataset")

    # The deterministic demand tilt changes hourly conditional means without
    # changing the expected daily total read from the EV profile.
    if model.anchor_ids:
        anchor = model.anchor_ids[0]
        lam_base = np.asarray(model.ev_mean_count[anchor], dtype=float)
        lam_eff = np.asarray(
            model.conditioned_ev_intensity(anchor), dtype=float)
        check("T22 conditioned EV intensity preserves expected daily total",
              abs(float(lam_base.sum() - lam_eff.sum())) <= 1e-9,
              f"base={lam_base.sum():.12g}, effective={lam_eff.sum():.12g}")
        nz = lam_base > EPS
        coef = float(cfg.ev_demand_conditioning)
        if int(nz.sum()) >= 3 and np.std(model.demand_intensity[nz]) > EPS:
            factor = lam_eff[nz] / lam_base[nz]
            corr = float(np.corrcoef(
                factor, model.demand_intensity[nz]
            )[0, 1])
            direction_ok = (
                corr < -1e-6 if coef < -EPS else
                corr > 1e-6 if coef > EPS else
                np.allclose(factor, factor[0])
            )
            check("T23 EV conditioning has the configured demand direction",
                  bool(direction_ok), f"coefficient={coef}, corr={corr}")
        else:
            print("    SKIP T23 EV conditioning direction: flat/sparse profile")
    else:
        print("    SKIP T22-T23 EV conditioning: no anchors in dataset")

    # Causality at restoration: changing only the unknown endpoint inside the
    # first control interval must not change the first online action/service.
    causal_cfg = SimConfig(**{
        **asdict(cfg), "battery_scale": min(cfg.battery_scale, 0.01)
    })
    causal_model = ClusterModel(inputs, causal_cfg)
    causal_sim = ClusterSimulator(causal_model, causal_cfg)
    causal_ev = causal_model.sample_ev_availability(17)
    short_ts, _, _ = causal_sim.simulate_scenario(
        _test_scenario(start=9.0, dur=0.02),
        POLICY_MAP["independent"], causal_ev)
    full_ts, _, _ = causal_sim.simulate_scenario(
        _test_scenario(start=9.0, dur=causal_cfg.dt_h),
        POLICY_MAP["independent"], causal_ev)
    action_cols = [
        "cluster_served", "cluster_demand",
        *[f"n_mode_{mode}" for mode in causal_model.modes_order],
    ]
    causal_equal = all(
        abs(float(short_ts.iloc[0][c]) - float(full_ts.iloc[0][c])) <= 1e-9
        for c in action_cols
    )
    interval_recorded = (
        abs(float(short_ts.iloc[0]["decision_interval_h"])
            - causal_cfg.dt_h) <= 1e-12
        and abs(float(short_ts.iloc[0]["slot_duration_h"]) - 0.02)
        <= 1e-12
    )
    check("T24 online action is invariant to an unknown intra-slot endpoint",
          causal_equal and interval_recorded,
          short_ts.iloc[0][
              ["slot_duration_h", "decision_interval_h", *action_cols]
          ].to_dict())

    # ---- revision tests (v4.4) ------------------------------------
    rev_model = ClusterModel(inputs, cfg)
    rev_sim = ClusterSimulator(rev_model, cfg)
    rev_ev = rev_model.sample_ev_availability(29)
    rev_sc = _test_scenario(start=10.0, dur=10.0)
    audit_ok, audit_info = True, {}
    for pname in ["independent", "local_v2g_only", "static_single_anchor",
                  "static_anchor", "myopic_anchor", "lyapunov_anchor"]:
        _, _, k_rev = rev_sim.simulate_scenario(rev_sc, POLICY_MAP[pname], deepcopy(rev_ev))
        audit_info[pname] = int(k_rev.get("audit_total_violations", -1))
        audit_ok = audit_ok and audit_info[pname] == 0
    check("T25 constraint audit: zero violations for every online policy",
          audit_ok, audit_info)

    cfg_c = SimConfig(**{**cfg.__dict__, "batt_charge_c_rate": 0.5,
                         "batt_discharge_c_rate": 0.8})
    m_c = ClusterModel(inputs, cfg_c)
    _, _, k_c = ClusterSimulator(m_c, cfg_c).simulate_scenario(
        rev_sc, POLICY_MAP["lyapunov_anchor"], m_c.sample_ev_availability(29))
    check("T26 battery charge/discharge C-rate limits respected",
          k_c["max_battery_charge_c_rate"] <= 0.5 + 1e-9
          and k_c["max_battery_discharge_c_rate"] <= 0.8 + 1e-9
          and k_c["audit_total_violations"] == 0,
          (k_c["max_battery_charge_c_rate"], k_c["max_battery_discharge_c_rate"]))

    cfg_r = SimConfig(**{**cfg.__dict__, "reassoc_source_order": "random",
                         "reassoc_order_seed": 3})
    m_r = ClusterModel(inputs, cfg_r)
    k_r1 = ClusterSimulator(m_r, cfg_r).simulate_scenario(
        rev_sc, POLICY_MAP["lyapunov_anchor"], m_r.sample_ev_availability(29))[2]
    k_r2 = ClusterSimulator(m_r, cfg_r).simulate_scenario(
        rev_sc, POLICY_MAP["lyapunov_anchor"], m_r.sample_ev_availability(29))[2]
    check("T27 random reassociation order is reproducible",
          abs(k_r1["qos"] - k_r2["qos"]) <= 1e-12, (k_r1["qos"], k_r2["qos"]))

    alt = [b for b in rev_model.bs_ids if b not in rev_model.anchor_ids][:len(rev_model.anchor_ids)]
    if alt:
        m_alt = ClusterModel(_anchor_placement_inputs(inputs, rev_model, alt), cfg)
        same_traffic = all(
            np.allclose(m_alt.demand[b].to_numpy(float), rev_model.demand[b].to_numpy(float))
            for b in rev_model.bs_ids)
        check("T28 anchor relocation keeps traffic and moves EV profiles",
              same_traffic and sorted(m_alt.anchor_ids) == sorted(alt)
              and all(m_alt.ev_mean_count[b].sum() > 0 for b in alt),
              sorted(m_alt.anchor_ids))

    print(f"\n  Tests: {ok} passed, {fail} failed.", flush=True)
    return fail == 0


# ======================================================================
# ===  ORCHESTRATION / CLI / MAIN
# ======================================================================

# Worker globals (set once per process to avoid re-pickling the model)
# ----------------------------------------------------------------------
_W: Dict = {}


def _init_worker(inputs, cfg):
    _W["model"] = ClusterModel(inputs, cfg)
    _W["sim"] = ClusterSimulator(_W["model"], cfg)
    _W["cfg"] = cfg


def _run_online_job(args):
    sc_dict, policy_name = args
    model, sim, cfg = _W["model"], _W["sim"], _W["cfg"]
    sc = pd.Series(sc_dict)
    ev = model.sample_ev_availability(int(sc["scenario_index"]))
    policy = POLICY_MAP[policy_name]
    t0 = time.perf_counter()
    ts, bs, kpi = sim.simulate_scenario(sc, policy, ev)
    kpi["runtime_s"] = time.perf_counter() - t0
    return policy_name, int(sc["scenario_index"]), kpi, ts, bs


def _run_milp_job(sc_dict):
    model, cfg = _W["model"], _W["cfg"]
    sc = pd.Series(sc_dict)
    ev = model.sample_ev_availability(int(sc["scenario_index"]))
    t0 = time.perf_counter()
    kpi = solve_milp_scenario(model, sc, ev, cfg)
    # Match the online-policy schema: runtime_s is the full per-scenario
    # job time, including MILP model construction, solve, extraction, and
    # post-processing.
    kpi["runtime_s"] = time.perf_counter() - t0
    return int(sc["scenario_index"]), kpi


# ======================================================================
# ===  PAPER-STRENGTHENING ADD-ONS (reporting + sensitivity only)
# ===  None of these change any QoS computation. They (a) verify the
# ===  calibration assumption on YOUR data, (b) draw the Lyapunov V
# ===  tradeoff curve, and (c) stress-test sensitivity to anchor count.
# ======================================================================

def calibration_report(scenarios: pd.DataFrame, model: "ClusterModel",
                       cfg: SimConfig, out_dir: Path) -> Dict:
    """Verify the FOUNDATIONAL assumption on the loaded data:
    median outages should be survivable on battery alone, while HILF
    events (> hilf_threshold_h) force degradation and make coordination
    valuable.  Prints a verdict and writes calibration_report.json /.md.

    'Battery-survivable' here means: the mean BS, on its nominal-mode
    power, lasts at least the median outage duration on usable battery.
    """
    dur = scenarios["duration_h"].to_numpy(float)
    med = float(np.median(dur))
    p95 = float(np.percentile(dur, 95))
    hilf_frac = float(scenarios["is_hilf"].mean())
    # Distinguish the non-injected part of the designed duration distribution
    # from the deliberately injected stress stratum. Neither realised share is
    # interpreted as a field-incidence estimate.
    if "is_stress_hilf" in scenarios.columns:
        n_stress = int(scenarios["is_stress_hilf"].sum())
        organic_hilf = scenarios["is_hilf"] & (~scenarios["is_stress_hilf"].astype(bool))
        organic_frac = float(organic_hilf.sum()) / max(len(scenarios), 1)
        stress_frac = n_stress / max(len(scenarios), 1)
    else:
        organic_frac, stress_frac = hilf_frac, 0.0

    # Per-BS battery autonomy under the same mode-N load-dependent power
    # equation used by the simulator, averaged over the 24-hour profile.
    autonomies = []
    for b in model.bs_ids:
        p_nom = float(np.mean([
            model.power_for_mode(
                b, "N", float(h), model.get_resilience_demand(b, float(h))
            )
            for h in range(24)
        ]))
        usable = (cfg.initial_soc - cfg.soc_min) * model.battery_kwh[b]
        autonomies.append(usable / max(p_nom, EPS))
    autonomies = np.array(autonomies)
    med_autonomy = float(np.median(autonomies))

    # Verdicts
    median_survivable = med_autonomy >= med            # short outages survivable
    hilf_forces_degrade = med_autonomy < p95           # long outages overwhelm battery
    min_extended = max(2, int(math.ceil(0.05 * len(scenarios))))
    extended_subset_covered = int(
        scenarios["is_hilf"].astype(bool).sum()
    ) >= min_extended

    verdict_ok = (
        median_survivable
        and hilf_forces_degrade
        and extended_subset_covered
    )

    rep = {
        "median_outage_h": round(med, 3),
        "p95_outage_h": round(p95, 3),
        "hilf_fraction_total": round(hilf_frac, 4),
        "hilf_fraction_organic": round(organic_frac, 4),
        "hilf_fraction_stress_stratum": round(stress_frac, 4),
        "median_BS_autonomy_h_at_nominal": round(med_autonomy, 3),
        "min_BS_autonomy_h": round(float(autonomies.min()), 3),
        "max_BS_autonomy_h": round(float(autonomies.max()), 3),
        "battery_capacity_scale": round(float(cfg.battery_scale), 3),
        "check_median_outage_survivable_on_battery": bool(median_survivable),
        "check_extended_outages_overwhelm_battery": bool(hilf_forces_degrade),
        "minimum_extended_scenarios_required": int(min_extended),
        "check_extended_subset_covered": bool(extended_subset_covered),
        "CALIBRATION_OK": bool(verdict_ok),
    }
    (out_dir / "calibration_report.json").write_text(
        json.dumps(rep, indent=2), encoding="utf-8")

    lines = [
        "# Calibration report\n",
        "The central result requires that **typical outages are survivable on",
        "battery alone, but extended-outage events force radio degradation and make",
        "cluster coordination valuable.** This report checks that on the data",
        "actually loaded.\n",
        f"- Median outage duration: **{med:.2f} h**  (p95: {p95:.2f} h)",
        f"- Extended-outage fraction in evaluation set: **{100*hilf_frac:.1f}%** "
        f"(organic heavy-tail: {100*organic_frac:.1f}%, "
        f"injected stress stratum: {100*stress_frac:.1f}%)",
        f"- Median per-BS battery autonomy at nominal power: **{med_autonomy:.2f} h**",
        f"  (range {autonomies.min():.2f}-{autonomies.max():.2f} h across BSs)",
        f"- Global battery capacity scale: **{cfg.battery_scale:.2f}**\n",
        "## Verdict",
        f"- Median outage survivable on battery (autonomy >= median dur): "
        f"**{'YES' if median_survivable else 'NO'}**",
        f"- extended-outage events overwhelm battery (autonomy < p95 dur): "
        f"**{'YES' if hilf_forces_degrade else 'NO'}**",
        f"- Extended-outage subset has at least {min_extended} scenarios: "
        f"**{'YES' if extended_subset_covered else 'NO'}**",
        "",
        "> Note: the evaluation intentionally enriches long events and injects",
        "> a separate stress stratum to guarantee severe-outage coverage.",
        "> Report the non-injected and injected-stress shares as evaluation-design",
        "> quantities, not field-incidence estimates. Extended-outage results are",
        "> computed over the full duration-based subset, including injected stress cases.",
        "",
        f"### {'CALIBRATION OK — the result rests on solid ground.' if verdict_ok else 'WARNING — calibration is OFF; see guidance below.'}",
    ]
    if not verdict_ok:
        lines += [
            "",
            "If autonomy >> median outage, almost everything is survivable and the",
            "gains will look small: reduce battery (`battery_kwh_assumed` in the BS",
            "CSV) or `initial_soc`. If autonomy << median outage, even short outages",
            "collapse and the baselines die instantly: increase battery or check",
            "that `nominal_power_kw` in the traffic CSV is realistic. If the",
            "extended-outage subset is too small, increase the Monte Carlo sample",
            "size or the explicitly documented stress stratum.",
        ]
    (out_dir / "calibration_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "-" * 72, flush=True)
    print("CALIBRATION CHECK (foundational assumption on YOUR data):", flush=True)
    print(f"  median outage = {med:.2f}h | p95 = {p95:.2f}h", flush=True)
    print(f"  extended-outage total = {100*hilf_frac:.1f}% "
          f"(organic = {100*organic_frac:.1f}%, stress = {100*stress_frac:.1f}%)", flush=True)
    print(f"  median BS autonomy at nominal = {med_autonomy:.2f}h", flush=True)
    print(f"  battery capacity scale = {cfg.battery_scale:.2f}", flush=True)
    print(f"  -> median survivable: {median_survivable} | "
          f"extended outages overwhelm battery: {hilf_forces_degrade} | "
          f"extended subset covered: {extended_subset_covered}", flush=True)
    print(f"  ==> CALIBRATION {'OK' if verdict_ok else 'OFF (see calibration_report.md)'}", flush=True)
    # Also print the BS power model breakdown so the user can verify it
    b0 = model.bs_ids[0]
    p_max_sample = model.P_max_kw[b0]
    p_static_w = cfg.P_static_frac * p_max_sample
    p_dyn_w = (1.0 - cfg.P_static_frac) * p_max_sample
    print(f"\n  Power model (Auer et al. 2011): P = P_static + eta*rho*P_dynamic", flush=True)
    print(f"  Sample BS '{b0}': P_max={p_max_sample:.2f}kW | "
          f"P_static={p_static_w:.2f}kW ({100*cfg.P_static_frac:.0f}%) | "
          f"P_dynamic_max={p_dyn_w:.2f}kW ({100*(1-cfg.P_static_frac):.0f}%)", flush=True)
    print(f"  Mode N at rho=0: {cfg.P_static_frac*p_max_sample:.2f}kW  "
          f"Mode N at rho=1: {p_max_sample:.2f}kW  "
          f"Mode S at rho=0: {0.50*cfg.P_static_frac*p_max_sample:.2f}kW", flush=True)
    print("-" * 72, flush=True)
    return rep



def export_parameter_table(inputs: Dict[str, pd.DataFrame], cfg: SimConfig, out_dir: Path) -> pd.DataFrame:
    """Export a compact parameter table for the paper/reproducibility package."""
    rows = [
        ("Monte Carlo scenarios", cfg.n_scenarios, "Main stochastic sample size"),
        ("Time step Δt [h]", cfg.dt_h, "Simulation discretisation"),
        ("Initial SoC", cfg.initial_soc, "Initial backup-battery state"),
        ("Minimum SoC", cfg.soc_min, "Battery reserve constraint"),
        ("Battery capacity scale", cfg.battery_scale, "Global multiplier applied to all BS backup-battery capacities"),
        ("Discharge efficiency", cfg.eta_dis, "Battery discharge efficiency"),
        ("V2G efficiency", cfg.eta_v2g, "EV-to-BS conversion efficiency"),
        ("Capacity margin", cfg.capacity_margin, "Nominal capacity / peak demand"),
        ("Interference alpha", cfg.interference_alpha, "Load-dependent capacity penalty"),
        ("Interference gamma", cfg.interference_gamma, "Nonlinear interference exponent"),
        ("P_static fraction", cfg.P_static_frac, "Always-on share of BS nominal power"),
        ("Emergency reassociation min success", cfg.emergency_reassoc_min_success, "Minimum Aji*handover success required for failed-cell reassociation"),
        ("Emergency reassociation max distance [m]", cfg.emergency_reassoc_max_distance_m, "Maximum source-receiver distance allowed for failed-cell reassociation"),
        ("Critical slice fraction", cfg.critical_slice_fraction, "Share of BS traffic treated as resilience-critical during outage"),
        ("Fill missing traffic from reference", cfg.traffic_fill_missing_from_reference, "Missing BS traffic profiles reconstructed from measured reference BS"),
        ("Traffic reference BS", cfg.traffic_reference_bs, "Measured BS used as temporal reference when profiles are missing"),
        ("Traffic site scale range", f"{cfg.traffic_site_scale_min}-{cfg.traffic_site_scale_max}", "Bounds on reconstructed BS intensity factors"),
        ("Traffic context variation", cfg.traffic_context_variation, "Deterministic site-level variation around context scaling"),
        ("Traffic context shape strength", cfg.traffic_context_shape_strength, "Mean-preserving diurnal reshaping strength for reconstructed BS profiles"),
        ("EV penetration", cfg.ev_penetration, "Global parked-EV availability multiplier"),
        ("V2G participation", cfg.v2g_participation, "Share of parked EVs that are bidirectional/enrolled"),
        ("V2G recharge enabled", cfg.v2g_recharge_enabled, "Whether unused V2G energy may recharge anchor backup batteries"),
        ("V2G recharge target SoC", cfg.v2g_recharge_target_soc, "Upper SoC target for opportunistic anchor-battery recharge"),
        ("EV battery capacity [kWh]", cfg.ev_battery_capacity_kwh, "Representative EV battery capacity for flexibility model"),
        ("EV arrival/current SoC mean", cfg.ev_arrival_soc_mean, "Mean SoC of connected V2G participants"),
        ("EV arrival/current SoC std", cfg.ev_arrival_soc_std, "SoC heterogeneity of connected V2G participants"),
        ("EV required departure SoC", cfg.ev_required_soc, "Driver mobility reserve"),
        ("EV energy per vehicle [kWh]", cfg.ev_energy_per_vehicle_kwh, "Legacy fallback; baseline equals battery*(arrival SoC - reserve)"),
        ("EV power per vehicle [kW]", cfg.ev_power_per_vehicle_kw, "Per-participant discharge power"),
        ("EV demand-conditioning coefficient", cfg.ev_demand_conditioning, "Negative value lowers the explicit parked-EV mean at high-demand hours while preserving the expected daily total"),
        ("Lyapunov V", cfg.lyap_V, "Drift-plus-penalty service/energy tradeoff"),
        ("Lyapunov budget rule", cfg.lyap_budget_rule, "Online DPP energy-budget rule; fixed_autonomy is distribution-free"),
        ("Lyapunov residual quantile", cfg.lyap_residual_quantile, "Conditional residual-duration quantile used when rule=conditional_quantile"),
        ("Lyapunov fixed fallback horizon [h]", cfg.lyap_budget_horizon_h, "Used only when rule=fixed or for fixed-horizon sensitivity"),
        ("Lyapunov prior sample size", cfg.lyap_prior_sample_size, "Prior-only duration sample used only by prior-based sensitivity variants"),
        ("Lyapunov prior duration scale", cfg.lyap_prior_duration_scale, "Misspecification factor for prior-based sensitivity variants"),
        ("MILP solver", "Gurobi", "Load-dependent exact MILP implementation"),
        ("MILP time limit [s]", cfg.milp_time_limit_s, "Gurobi per-scenario solve budget"),
        ("MILP relative gap", cfg.milp_mip_gap, "Requested Gurobi MIPGap"),
        ("Certified-gap numerical tolerance", cfg.gap_numerical_tol, "Solver-scale MTR-gap noise clipped to zero"),
        ("MILP certification feasibility tolerance", cfg.milp_cert_feas_tol, "Post-solve constraint and bound residual audit"),
        ("MILP certification integrality tolerance", cfg.milp_cert_int_tol, "Post-solve integrality residual audit"),
        ("MILP objective", "lexicographic" if cfg.milp_lexicographic else "weighted", "Service is strictly primary by default"),
        ("MILP horizon cap [steps]", cfg.milp_horizon_cap_steps, "Maximum MILP outage horizon"),
        ("Outage lognormal mu", cfg.lognormal_mu, "Duration-body parameter"),
        ("Outage lognormal sigma", cfg.lognormal_sigma, "Duration-body spread"),
        ("GPD shape kappa", cfg.gpd_kappa, "Tail shape"),
        ("GPD scale sigma", cfg.gpd_sigma, "Tail scale"),
        ("Stress-scenario fraction", cfg.stress_fraction, "Injected long daytime stress-event share"),
        ("Receiver weight Aji", cfg.rx_w_aji, "Lyapunov migration ranking"),
        ("Receiver weight capacity", cfg.rx_w_cap, "Lyapunov migration ranking"),
        ("Receiver weight EV", cfg.rx_w_ev, "Lyapunov migration ranking"),
        ("Receiver weight usable battery", cfg.rx_w_soc, "Lyapunov migration ranking"),
        ("Receiver weight queue", cfg.rx_w_queue, "Lyapunov migration ranking"),
        ("Receiver EV normalisation [kWh]", cfg.rx_ev_reference_kwh, "Reference energy used to normalise remaining local EV support"),
        ("Static receiver weight Aji", cfg.static_rx_w_aji, "Static migration ranking"),
        ("Static receiver weight centrality", cfg.static_rx_w_centrality, "Static migration ranking"),
    ]
    table = pd.DataFrame(rows, columns=["parameter", "value", "note"])
    ensure_dir(out_dir / "tables")
    table.to_csv(out_dir / "simulation_parameters.csv", index=False)
    table.to_csv(out_dir / "tables" / "simulation_parameters.csv", index=False)
    try:
        tex = table.to_latex(index=False, escape=True, caption="Simulation parameters", label="tab:sim_params")
        ensure_dir(out_dir / "latex")
        (out_dir / "latex" / "tab_simulation_parameters.tex").write_text(tex, encoding="utf-8")
    except Exception:
        pass
    return table


def export_dataset_stats(inputs: Dict[str, pd.DataFrame], cfg: SimConfig, out_dir: Path) -> pd.DataFrame:
    """Export per-BS demand, power, battery and anchor descriptors for Table 1."""
    model = ClusterModel(inputs, cfg)
    rows = []
    for b in model.bs_ids:
        demand = model.demand[b].to_numpy(float)
        rows.append({
            "bs_id": b,
            "is_anchor": int(b in model.anchor_ids),
            "anchor_type": model.anchor_type.get(b, "none"),
            "mean_demand": float(np.mean(demand)),
            "peak_demand": float(np.max(demand)),
            "p_max_kw": float(model.P_max_kw[b]),
            "battery_kwh_assumed": float(model.battery_kwh[b]),
            "centrality": float(model.centrality.get(b, 0.0)),
            "traffic_source": model.traffic_source.get(b, "unknown"),
            "traffic_context": model.traffic_context.get(b, "unknown"),
            "traffic_scale": float(model.traffic_scale.get(b, float("nan"))),
        })
    table = pd.DataFrame(rows)
    ensure_dir(out_dir / "tables")
    table.to_csv(out_dir / "dataset_bs_summary.csv", index=False)
    table.to_csv(out_dir / "tables" / "dataset_bs_summary.csv", index=False)
    try:
        tex = table.to_latex(index=False, escape=True, caption="Base-station dataset summary", label="tab:bs_summary", float_format="%.3f")
        ensure_dir(out_dir / "latex")
        (out_dir / "latex" / "tab_dataset_bs_summary.tex").write_text(tex, encoding="utf-8")
    except Exception:
        pass
    return table

def run_lyapunov_v_sweep(inputs: Dict[str, pd.DataFrame],
                         scenarios: pd.DataFrame, cfg: SimConfig,
                         out_dir: Path, jobs: int = 1) -> pd.DataFrame:
    """Sweep the DPP weight V to expose the empirical service/energy
    tradeoff.  Uses ONLY extended-outage scenarios (where the
    tradeoff is active) for speed.  Writes lyapunov_v_sweep.csv and a
    figure.  Does not alter the main results.
    """
    ensure_dir(out_dir / "figures")
    hilf = scenarios[scenarios["is_hilf"].astype(bool)].copy()
    if hilf.empty:
        print("  (V-sweep skipped: no extended-outage scenarios)", flush=True)
        return pd.DataFrame()
    sc_dicts = [r.to_dict() for _, r in hilf.iterrows()]
    Vs = list(cfg.lyap_V_sweep)
    print(f"\nLyapunov V-sweep over {Vs} on {len(sc_dicts)} extended-outage scenarios ...", flush=True)

    rows = []
    for V in Vs:
        cfg_v = SimConfig(**{**cfg.__dict__, "lyap_V": float(V)})
        model = ClusterModel(inputs, cfg_v)
        sim = ClusterSimulator(model, cfg_v)
        qos_list, surv_list, early_list, v2g_list = [], [], [], []
        for sd in sc_dicts:
            sc = pd.Series(sd)
            ev = model.sample_ev_availability(int(sc["scenario_index"]))
            ts, _, k = sim.simulate_scenario(sc, POLICY_MAP["lyapunov_anchor"], ev)
            qos_list.append(k["qos"])
            surv_list.append(k["survival_critical_h"])
            v2g_list.append(k["v2g_kwh"])
            if not ts.empty:
                early_list.append(float(ts["cluster_qos"].to_numpy()[:8].mean()))
        qos_arr = np.asarray(qos_list, dtype=float)
        qos_arr = qos_arr[np.isfinite(qos_arr)]
        pt, ci_lo, ci_hi = bootstrap_bca(
            qos_arr,
            np.mean,
            cfg.n_bootstrap,
            cfg.ci_level,
            np.random.default_rng(cfg.seed + 9001 + int(round(1000 * V))),
        )
        loss_arr = 1.0 - qos_arr
        if loss_arr.size:
            loss_q = float(np.quantile(loss_arr, cfg.cvar_alpha))
            loss_tail = loss_arr[loss_arr >= loss_q - 1e-12]
            cvar_loss = float(np.mean(loss_tail)) if loss_tail.size else loss_q
        else:
            cvar_loss = float("nan")
        rows.append({
            "lyap_V": V,
            "policy": "lyapunov_anchor",
            "n_eval_scenarios": int(qos_arr.size),
            "mean_qos": float(pt),
            "mean_qos_hilf": float(pt),
            "mean_qos_hilf_ci_lo": float(ci_lo),
            "mean_qos_hilf_ci_hi": float(ci_hi),
            "p10_qos_hilf": (
                float(np.percentile(qos_arr, 10))
                if qos_arr.size else float("nan")
            ),
            "cvar95_loss_hilf": cvar_loss,
            "mean_service_loss": float(1 - pt),
            "mean_early_service": float(np.mean(early_list)) if early_list else float("nan"),
            "mean_survival_crit_h": float(np.mean(surv_list)),
            "mean_v2g_kwh": float(np.mean(v2g_list)),
        })
        print(f"    V={V:6.2f}: loss={1-np.mean(qos_list):.4f} "
              f"early={np.mean(early_list) if early_list else float('nan'):.3f} "
              f"surv={np.mean(surv_list):.2f}h", flush=True)

    sweep = pd.DataFrame(rows)
    sweep.to_csv(out_dir / "lyapunov_v_sweep.csv", index=False)
    ensure_dir(out_dir / "tables")
    sweep.to_csv(out_dir / "tables" / "lyapunov_v_sweep.csv", index=False)

    # Figure: service-loss vs V (log-x) with survival on twin axis.
    try:
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        _ax(ax)
        x = sweep["lyap_V"].to_numpy(float)
        ax.plot(x, 100 * sweep["mean_service_loss"], "-o", color="#b03a2e",
                lw=1.8, ms=5, label="Mean service loss")
        ax.set_xscale("log")
        ax.set_xlabel("Lyapunov weight  V  (log scale)", fontsize=AXIS_LABEL_FS)
        ax.set_ylabel("Mean service loss [%]", color="#b03a2e", fontsize=AXIS_LABEL_FS)
        ax.tick_params(axis="y", labelcolor="#b03a2e")
        ax2 = ax.twinx()
        ax2.plot(x, sweep["mean_survival_crit_h"], "-s", color="#2f6f9f",
                 lw=1.8, ms=5, label="Time above 80% cumulative MTR")
        ax2.set_ylabel("Survival time [h]", color="#2f6f9f", fontsize=AXIS_LABEL_FS_SMALL)
        ax2.tick_params(axis="y", labelcolor="#2f6f9f")
        ax2.spines["top"].set_visible(False)
        ax.axvline(cfg.lyap_V, color="#555555", ls=":", lw=0.8)
        ax.text(
            cfg.lyap_V, 0.985, f"pre-specified $V={cfg.lyap_V:g}$",
            transform=ax.get_xaxis_transform(), rotation=90,
            ha="right", va="top", fontsize=7.2, color="#444444",
        )
        _save(fig, out_dir / "figures" / "fig09_lyapunov_tradeoff", cfg)
        print("  V-sweep figure saved: figures/fig09_lyapunov_tradeoff", flush=True)
    except Exception as e:
        print(f"  (V-sweep figure failed: {e})", flush=True)
    return sweep


def run_lyapunov_horizon_sweep(inputs: Dict[str, pd.DataFrame],
                               scenarios: pd.DataFrame, cfg: SimConfig,
                               out_dir: Path,
                               values: Tuple[float, ...] = (2.0, 4.0, 6.0, 8.0, 12.0)) -> pd.DataFrame:
    """Sensitivity of the headline fixed-autonomy pacing horizon."""
    ensure_dir(out_dir / "figures")
    hilf = scenarios[scenarios["is_hilf"].astype(bool)].copy()
    if hilf.empty:
        hilf = scenarios.copy()
    print(f"\nLyapunov online-horizon sensitivity over {values} h on {len(hilf)} scenarios ...", flush=True)

    rows = []
    for hor in values:
        cfg_h = SimConfig(**{**cfg.__dict__,
                             "lyap_budget_rule": "fixed_autonomy",
                             "lyap_budget_horizon_h": float(hor)})
        validate_config(cfg_h)
        r = _evaluate_policy_on_hilf(inputs, hilf, cfg_h, POLICY_MAP["lyapunov_anchor"])
        r["lyap_budget_horizon_h"] = float(hor)
        rows.append(r)
        print(f"    horizon={hor:4.1f}h: extended-outage MTR={r['mean_qos_hilf']:.4f} | "
              f"survival={r['mean_survival_critical_h']:.2f}h | "
              f"V2G={r['mean_v2g_kwh']:.2f} kWh", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "lyapunov_horizon_sensitivity.csv", index=False)
    ensure_dir(out_dir / "tables")
    out.to_csv(out_dir / "tables" / "lyapunov_horizon_sensitivity.csv", index=False)

    try:
        fig, ax = plt.subplots(figsize=(5.9, 3.5))
        _ax(ax, "y")
        x = out["lyap_budget_horizon_h"].to_numpy(float)
        ax.plot(x, 100 * out["mean_qos_hilf"], "-o", color=_col("lyapunov_anchor"),
                lw=1.9, ms=5, label="Mean extended-outage MTR")
        _thr(ax, cfg)
        ax.set_xlabel("Fixed online planning horizon [h]", fontsize=AXIS_LABEL_FS)
        ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
        ax.set_ylim(0, 105)
        ax2 = ax.twinx()
        ax2.plot(x, out["mean_survival_critical_h"], "--s", color="#2f6f9f",
                 lw=1.5, ms=4, label="Time above critical MTR")
        ax2.set_ylabel("Survival time [h]", fontsize=AXIS_LABEL_FS_SMALL)
        ax2.set_ylim(bottom=0)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="lower right", frameon=True, framealpha=0.96, fontsize=9)
        _save(fig, out_dir / "figures" / "fig16_lyapunov_horizon_sensitivity", cfg)
    except Exception as e:
        print(f"  (Lyapunov horizon figure failed: {e})", flush=True)
    return out


def run_anchor_count_sweep(inputs: Dict[str, pd.DataFrame],
                           scenarios: pd.DataFrame, cfg: SimConfig,
                           out_dir: Path, make_figure: bool = False) -> pd.DataFrame:
    """Evaluate Static (multi) and Proposed for nested sets of 1..K anchors."""
    ensure_dir(out_dir / "figures")
    base_model = ClusterModel(inputs, cfg)
    candidates = list(base_model.anchor_ids)
    if not candidates:
        print("  (anchor sweep skipped: no anchors in dataset)", flush=True)
        return pd.DataFrame()
    ranked = sorted(candidates, key=lambda b: base_model.centrality.get(b, 0.0),
                    reverse=True)
    ext = scenarios[scenarios["is_hilf"].astype(bool)].copy()
    if ext.empty:
        ext = scenarios.copy()
    scenario_rows = [row.to_dict() for _, row in ext.iterrows()]
    policies = [POLICY_MAP["static_anchor"], POLICY_MAP["lyapunov_anchor"]]
    print(f"\nAnchor-count sensitivity ({len(scenario_rows)} extended-outage scenarios) ...",
          flush=True)
    rows = []
    for count in range(1, len(ranked) + 1):
        active = set(ranked[:count])
        bs_mod = inputs["bs"].copy()
        bs_mod["bs_id"] = bs_mod["bs_id"].astype(str)
        bs_mod["is_anchor"] = bs_mod["bs_id"].map(lambda b: int(b in active))
        modified = dict(inputs); modified["bs"] = bs_mod
        model = ClusterModel(modified, cfg)
        sim = ClusterSimulator(model, cfg)
        for policy in policies:
            values = []
            for sd in scenario_rows:
                sc = pd.Series(sd)
                ev = model.sample_ev_availability(int(sc["scenario_index"]))
                _, _, kpi = sim.simulate_scenario(sc, policy, ev)
                values.append(float(kpi["qos"]))
            arr = np.asarray(values, float)
            pt, lo, hi = bootstrap_bca(arr, np.mean, cfg.n_bootstrap,
                                       cfg.ci_level,
                                       np.random.default_rng(cfg.seed + count * 31 +
                                                             (1 if policy.name == "static_anchor" else 2)))
            rows.append({
                "policy": policy.name,
                "n_anchors": count,
                "anchors": ",".join(ranked[:count]),
                "n_scenarios": int(arr.size),
                "mean_mtr": float(pt),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "p10_mtr": float(np.percentile(arr, 10)) if arr.size else np.nan,
            })
            print(f"    {policy.name:18s} | {count} anchor(s): mean MTR={pt:.4f}",
                  flush=True)
    sweep = pd.DataFrame(rows)
    sweep.to_csv(out_dir / "anchor_count_sweep.csv", index=False)
    ensure_dir(out_dir / "tables")
    sweep.to_csv(out_dir / "tables" / "anchor_count_sweep.csv", index=False)

    if make_figure and _HAVE_MPL and not sweep.empty:
        try:
            fig, ax = plt.subplots(figsize=(5.4, 3.4))
            _ax(ax, "y")
            for p in ["static_anchor", "lyapunov_anchor"]:
                g = sweep[sweep["policy"] == p].sort_values("n_anchors")
                xx = g["n_anchors"].to_numpy(int)
                yy = 100 * g["mean_mtr"].to_numpy(float)
                ax.plot(xx, yy, label=_short(p), **_line_kw(p, lw=1.7))
                ax.fill_between(xx, 100*g["ci_lo"], 100*g["ci_hi"],
                                color=_col(p), alpha=0.12, linewidth=0)
            ax.set_xlabel("Number of V2G-enabled anchors")
            ax.set_ylabel("Mean extended-outage MTR [%]")
            ax.set_xticks(sorted(sweep["n_anchors"].unique()))
            bound_vals = 100 * sweep[[c for c in ["ci_lo", "mean_mtr", "ci_hi"] if c in sweep.columns]].to_numpy(float).ravel()
            bound_vals = bound_vals[np.isfinite(bound_vals)]
            if bound_vals.size:
                lo_v, hi_v = float(bound_vals.min()), float(bound_vals.max())
                margin = max(3.0, 0.20 * max(hi_v - lo_v, 1.0))
                ax.set_ylim(max(0.0, 5.0 * math.floor((lo_v - margin) / 5.0)),
                            min(100.0, 5.0 * math.ceil((hi_v + margin) / 5.0)))
            else:
                ax.set_ylim(0, 105)
            _leg(ax, loc="lower right")
            _save(fig, out_dir / "figures" / "fig10_anchor_count", cfg)
        except Exception as exc:
            print(f"  (anchor-count figure failed: {exc})", flush=True)
    return sweep

# ----------------------------------------------------------------------
# Hardware detection and parallel execution (v4.4)
# ----------------------------------------------------------------------
def detect_hardware() -> Dict[str, float]:
    """Logical/physical cores and total RAM (GiB), without extra packages."""
    logical = int(os.cpu_count() or 1)
    physical = None
    ram_gb = None
    try:
        import psutil  # optional
        physical = psutil.cpu_count(logical=False)
        ram_gb = psutil.virtual_memory().total / 2**30
    except Exception:
        pass
    if ram_gb is None:
        try:
            if os.name == "nt":
                import ctypes

                class _MS(ctypes.Structure):
                    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
                ms = _MS()
                ms.dwLength = ctypes.sizeof(_MS)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
                ram_gb = ms.ullTotalPhys / 2**30
            else:
                ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        except Exception:
            ram_gb = 8.0
    if not physical:
        physical = logical // 2 if logical >= 8 else logical
    return {"logical": logical, "physical": int(physical), "ram_gb": float(ram_gb)}


def resolve_parallel_settings(args: argparse.Namespace) -> Dict[str, int]:
    """Fill --jobs / --milp-jobs / --gurobi-threads when left at 0 (auto).

    Online simulation and sensitivities: one worker per logical core minus
    one (at most one worker per 0.75 GiB of RAM).  MILP: several scenario
    solves in parallel, each with an equal share of the physical cores
    (about 3 threads per solve, at most one solve per 3 GiB of RAM).
    """
    hw = detect_hardware()
    if int(getattr(args, "jobs", 0) or 0) <= 0:
        args.jobs = max(1, min(hw["logical"] - 1, int(hw["ram_gb"] / 0.75)))
    if int(getattr(args, "milp_jobs", 0) or 0) <= 0:
        args.milp_jobs = max(1, min(6, hw["physical"] // 3, int(hw["ram_gb"] // 3)))
    if int(getattr(args, "gurobi_threads", 0) or 0) <= 0 and int(args.milp_jobs) > 1:
        args.gurobi_threads = max(1, hw["physical"] // int(args.milp_jobs))
    return {"logical_cores": hw["logical"], "physical_cores": hw["physical"],
            "ram_gb": round(hw["ram_gb"], 1), "jobs": int(args.jobs),
            "milp_jobs": int(args.milp_jobs), "gurobi_threads": int(args.gurobi_threads)}


_SENS_POOL = None
_SENS_JOBS = 1


def _sens_pool():
    global _SENS_POOL
    if _SENS_POOL is None and _SENS_JOBS > 1:
        _SENS_POOL = ProcessPoolExecutor(max_workers=_SENS_JOBS)
    return _SENS_POOL


def _shutdown_sens_pool() -> None:
    global _SENS_POOL
    if _SENS_POOL is not None:
        try:
            _SENS_POOL.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass
        _SENS_POOL = None


def _sens_chunk_worker(inputs, cfg, policy, rows):
    model = ClusterModel(inputs, cfg)
    sim = ClusterSimulator(model, cfg)
    out = []
    for r in rows:
        row = pd.Series(r)
        ev = model.sample_ev_availability(int(row["scenario_index"]))
        t0 = time.perf_counter()
        _, _, k = sim.simulate_scenario(row, policy, ev)
        out.append((int(row["scenario_index"]), k, time.perf_counter() - t0))
    return out


def _evaluate_policy_on_hilf(inputs: Dict[str, pd.DataFrame], scenarios: pd.DataFrame,
                             cfg: SimConfig, policy: Policy) -> Dict[str, float]:
    """Evaluate one policy on the common extended-outage subset.

    Besides the point estimates used by the original sensitivity figures, this
    helper reports a BCa 95% confidence interval for mean MTR.  Consequently,
    every sensitivity table generated from this helper contains the sample
    size and uncertainty needed for the Results section, rather than only a
    plotted mean.
    """
    model = ClusterModel(inputs, cfg)
    sim = ClusterSimulator(model, cfg)
    hilf = scenarios[scenarios["is_hilf"].astype(bool)].copy()
    if hilf.empty:
        hilf = scenarios.copy()
    qos_list, full_equiv_list, loss_list, surv_list, v2g_list, mig_list, rt_list = [], [], [], [], [], [], []
    audit_viol = 0
    pool = _sens_pool()
    if pool is not None and len(hilf) >= 2 * _SENS_JOBS:
        # Parallel over scenarios; results are put back in the serial order,
        # so every statistic (including bootstrap CIs) is identical.
        recs = hilf.to_dict("records")
        n_chunks = min(len(recs), 2 * _SENS_JOBS)
        chunks = [recs[c::n_chunks] for c in range(n_chunks)]
        futs = [pool.submit(_sens_chunk_worker, inputs, cfg, policy, ch) for ch in chunks]
        by_idx = {}
        for f in futs:
            for sidx, k, rt in f.result():
                by_idx[sidx] = (k, rt)
        results_iter = [by_idx[int(r["scenario_index"])] for r in recs]
    else:
        results_iter = None
    for pos, (_, row) in enumerate(hilf.iterrows()):
        if results_iter is not None:
            k, rt = results_iter[pos]
        else:
            ev = model.sample_ev_availability(int(row["scenario_index"]))
            t0 = time.perf_counter()
            _, _, k = sim.simulate_scenario(row, policy, ev)
            rt = time.perf_counter() - t0
        qos_list.append(k.get("qos", np.nan))
        full_equiv_list.append(k.get("full_traffic_equivalent_qos", np.nan))
        loss_list.append(k.get("loss_ratio", np.nan))
        surv_list.append(k.get("survival_critical_h", np.nan))
        v2g_list.append(k.get("v2g_kwh", np.nan))
        mig_list.append(k.get("migration_share", np.nan))
        rt_list.append(rt)
        audit_viol += int(k.get("audit_total_violations", 0))
    qos_arr = np.asarray(qos_list, dtype=float)
    qos_clean = qos_arr[np.isfinite(qos_arr)]
    loss_arr = np.asarray(loss_list, dtype=float)
    loss_clean = loss_arr[np.isfinite(loss_arr)]
    if qos_clean.size:
        # Use a policy-specific deterministic stream so repeated sensitivity
        # runs are reproducible without coupling their bootstrap samples.
        policy_offset = sum((idx + 1) * ord(ch)
                            for idx, ch in enumerate(str(policy.name)))
        mean_qos, mean_qos_lo, mean_qos_hi = bootstrap_bca(
            qos_clean,
            np.mean,
            cfg.n_bootstrap,
            cfg.ci_level,
            np.random.default_rng(cfg.seed + 7001 + policy_offset),
        )
    else:
        mean_qos = mean_qos_lo = mean_qos_hi = float("nan")
    if loss_clean.size:
        # CVaR_alpha of service loss: mean of the worst (1-alpha) tail.
        q = float(np.nanquantile(loss_clean, cfg.cvar_alpha))
        tail = loss_clean[loss_clean >= q - 1e-12]
        cvar_loss = float(np.nanmean(tail)) if tail.size else float(q)
    else:
        cvar_loss = float("nan")
    return {
        "policy": policy.name,
        "kind": policy.kind,
        "n_eval_scenarios": int(len(hilf)),
        "n_finite_mtr": int(qos_clean.size),
        "mean_qos_hilf": float(mean_qos),
        "mean_qos_hilf_ci_lo": float(mean_qos_lo),
        "mean_qos_hilf_ci_hi": float(mean_qos_hi),
        "p10_qos_hilf": float(np.nanpercentile(qos_arr, 10)) if np.isfinite(qos_arr).any() else float("nan"),
        "mean_full_traffic_equivalent_qos_hilf": float(np.nanmean(full_equiv_list)),
        "mean_loss_hilf": float(np.nanmean(loss_arr)),
        "cvar95_loss_hilf": cvar_loss,
        "mean_survival_critical_h": float(np.nanmean(surv_list)),
        "mean_v2g_kwh": float(np.nanmean(v2g_list)),
        "mean_migration_share": float(np.nanmean(mig_list)),
        "median_runtime_s": float(np.nanmedian(rt_list)),
        "audit_total_violations": int(audit_viol),
    }


SENSITIVITY_TABLE_SPECS: Dict[str, Dict[str, object]] = {
    "outage_start_window": {
        "variant_cols": ("subset", "window"),
        "caption": "Sensitivity to the outage start window.",
    },
    "outage_duration": {
        "variant_cols": ("dur_bin",),
        "caption": "Sensitivity to outage duration.",
    },
    "outage_start_duration_grid": {
        "variant_cols": ("start_h_int", "dur_bin_h"),
        "caption": "Joint sensitivity to outage start time and duration.",
        "latex": False,
    },
    "anchor_count": {
        "variant_cols": ("n_anchors", "anchors"),
        "caption": "Sensitivity to the number of installed V2G-enabled anchors.",
    },
    "controller_V": {
        "variant_cols": ("lyap_V",),
        "caption": "Sensitivity to the drift-plus-penalty controller weight.",
    },
    "controller_horizon": {
        "variant_cols": ("lyap_budget_horizon_h",),
        "caption": "Sensitivity to the fixed controller energy-pacing horizon.",
    },
    "static_power_fraction": {
        "variant_cols": ("P_static_frac",),
        "caption": "Sensitivity to the static share of base-station power.",
    },
    "battery_capacity": {
        "variant_cols": ("battery_scale", "median_autonomy_h_at_nominal"),
        "caption": "Sensitivity to stationary backup-battery capacity.",
    },
    "traffic_reconstruction": {
        "variant_cols": ("traffic_variant", "traffic_scale_min", "traffic_scale_max"),
        "caption": "Robustness to the reconstructed traffic envelope.",
    },
    "v2g_participation": {
        "variant_cols": ("v2g_participation",),
        "caption": "Sensitivity to the share of parked EVs enrolled in V2G.",
    },
    "v2g_flexibility": {
        "variant_cols": (
            "variant", "ev_arrival_soc_mean", "ev_required_soc",
            "ev_demand_conditioning", "ev_overdispersion",
        ),
        "caption": "Robustness to aggregate EV-flexibility assumptions.",
    },
    "reassociation_feasibility": {
        "variant_cols": (
            "Aji_variant", "emergency_reassoc_max_distance_m",
            "emergency_reassoc_min_success",
        ),
        "caption": "Robustness to emergency-reassociation feasibility assumptions.",
    },
    "baseline_thresholds": {
        "variant_cols": (
            "threshold_set", "theta_N", "theta_C1", "theta_C2", "theta_S",
        ),
        "caption": "Sensitivity of heuristic baselines to their SoC thresholds.",
    },
    "critical_slice": {
        "variant_cols": ("critical_slice_fraction",),
        "caption": "Sensitivity to the protected resilience-critical traffic share.",
    },
    "prior_misspecification": {
        "variant_cols": ("variant", "prior_duration_scale", "lyap_budget_rule"),
        "caption": "Sensitivity to outage-duration-prior misspecification.",
    },
    "controller_ablation": {
        "variant_cols": ("ablation",),
        "caption": "Ablation of the proposed controller.",
    },
    "reviewer_robustness": {
        "variant_cols": ("dimension", "variant"),
        "caption": "Condensed reviewer-facing robustness results.",
    },
    "receiver_weights": {
        "variant_cols": ("weight_set",),
        "caption": "Sensitivity to the receiver-score weights.",
    },
    "controller_lambda_delta": {
        "variant_cols": ("lyap_lambda_delta",),
        "caption": "Sensitivity to the mode-degradation weight.",
    },
    "reassociation_order": {
        "variant_cols": ("reassoc_source_order", "reassoc_order_seed"),
        "caption": "Sensitivity to the source processing order of greedy reassociation.",
    },
    "battery_charge_rate": {
        "variant_cols": ("charge_limit_label",),
        "caption": "Sensitivity to the stationary-battery charge-power limit.",
    },
    "anchor_placement": {
        "variant_cols": ("placement", "anchors"),
        "caption": "Sensitivity to the placement of the three V2G anchors.",
    },
}

FINAL_REQUIRED_SENSITIVITIES: Tuple[str, ...] = (
    "outage_start_window",
    "outage_duration",
    "outage_start_duration_grid",
    "anchor_count",
    "controller_V",
    "controller_horizon",
    "static_power_fraction",
    "battery_capacity",
    "traffic_reconstruction",
    "v2g_participation",
    "v2g_flexibility",
    "reassociation_feasibility",
    "baseline_thresholds",
    "controller_ablation",
)


def _first_finite(row: pd.Series, candidates: Tuple[str, ...]) -> float:
    """Return the first finite numeric value among candidate columns."""
    for col in candidates:
        if col not in row.index:
            continue
        value = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
        if np.isfinite(value):
            return float(value)
    return float("nan")


def _variant_description(row: pd.Series, columns: Tuple[str, ...]) -> str:
    parts: List[str] = []
    for col in columns:
        if col not in row.index or pd.isna(row[col]):
            continue
        value = row[col]
        if isinstance(value, (float, np.floating)):
            text_value = f"{float(value):.6g}"
        else:
            text_value = str(value)
        parts.append(f"{col}={text_value}")
    return "; ".join(parts) if parts else "baseline"


def _paper_sensitivity_table(analysis: str, df: pd.DataFrame) -> pd.DataFrame:
    """Convert one detailed sweep output into a compact, paper-facing table.

    The detailed CSV remains untouched.  This compact view standardizes units
    across analyses so the complete Results section can be written directly
    from the ``tables`` directory.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    spec = SENSITIVITY_TABLE_SPECS.get(analysis, {})
    variant_cols = tuple(c for c in spec.get("variant_cols", ()) if c in df.columns)
    rows: List[Dict[str, object]] = []
    for _, row in df.iterrows():
        mean_metric_col = ""
        mean_mtr = float("nan")
        for candidate in (
            "mean_qos_hilf", "mean_mtr", "mean_qos",
            "mean_critical_qos_hilf", "proposed_hilf_qos_pct",
        ):
            if candidate not in row.index:
                continue
            value = pd.to_numeric(
                pd.Series([row[candidate]]), errors="coerce"
            ).iloc[0]
            if np.isfinite(value):
                mean_metric_col = candidate
                mean_mtr = float(value)
                break
        ci_lo = _first_finite(
            row,
            (
                "mean_qos_hilf_ci_lo", "mean_mtr_ci_lo",
                "ci_lo", "mean_qos_ci_lo",
            ),
        )
        ci_hi = _first_finite(
            row,
            (
                "mean_qos_hilf_ci_hi", "mean_mtr_ci_hi",
                "ci_hi", "mean_qos_ci_hi",
            ),
        )
        p10_mtr = _first_finite(
            row,
            ("p10_qos_hilf", "p10_mtr", "p10_qos"),
        )
        cvar_loss = _first_finite(
            row,
            ("cvar95_loss_hilf", "cvar95_loss"),
        )
        migration = _first_finite(
            row,
            ("mean_migration_share", "mean_migration_share_hilf"),
        )
        # ``proposed_hilf_qos_pct`` is already expressed as percent in the
        # condensed reviewer table; all other MTR fields are fractions.
        already_pct = (
            "proposed_hilf_qos_pct" in row.index
            and np.isfinite(pd.to_numeric(
                pd.Series([row.get("proposed_hilf_qos_pct")]),
                errors="coerce",
            ).iloc[0])
            and not any(
                col in row.index and np.isfinite(pd.to_numeric(
                    pd.Series([row.get(col)]), errors="coerce",
                ).iloc[0])
                for col in (
                    "mean_qos_hilf", "mean_mtr", "mean_qos",
                    "mean_critical_qos_hilf",
                )
            )
        )
        scale = 1.0 if already_pct else 100.0
        n_candidates = (
            ("n_eval_scenarios", "n_hilf", "n_scenarios", "n")
            if "hilf" in mean_metric_col
            else ("n_eval_scenarios", "n_scenarios", "n", "n_hilf")
        )
        n_value = _first_finite(row, n_candidates)
        rows.append({
            "analysis": analysis,
            "setting": _variant_description(row, variant_cols),
            "policy": str(row.get("policy", "all")),
            "metric_source": mean_metric_col,
            "n_scenarios": int(n_value) if np.isfinite(n_value) else np.nan,
            "mean_mtr_pct": scale * mean_mtr if np.isfinite(mean_mtr) else np.nan,
            "ci95_lo_pct": scale * ci_lo if np.isfinite(ci_lo) else np.nan,
            "ci95_hi_pct": scale * ci_hi if np.isfinite(ci_hi) else np.nan,
            "p10_mtr_pct": scale * p10_mtr if np.isfinite(p10_mtr) else np.nan,
            "cvar95_loss_pct": 100.0 * cvar_loss if np.isfinite(cvar_loss) else np.nan,
            "survival_h": _first_finite(
                row,
                ("mean_survival_critical_h", "mean_survival_crit_h",
                 "mean_survival_crit"),
            ),
            "v2g_kwh": _first_finite(
                row,
                ("mean_v2g_kwh", "mean_v2g_kwh_hilf"),
            ),
            "migration_pct": 100.0 * migration if np.isfinite(migration) else np.nan,
        })
    return pd.DataFrame(rows)


def _latex_escape_text(value: object) -> str:
    """Escape a scalar for a plain LaTeX tabular cell."""
    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return "--"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(float(value)):
            return "--"
        return f"{float(value):.3f}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    text_value = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text_value)


def _write_plain_latex_table(
        df: pd.DataFrame,
        path: Path,
        caption: str,
        label: str) -> None:
    """Write a booktabs table without pandas/Jinja2.

    Recent pandas releases route ``DataFrame.to_latex`` through Styler and
    therefore require Jinja2.  The simulation should not lose its paper tables
    merely because that optional formatting dependency is absent.
    """
    columns = list(df.columns)
    alignment = (
        "l" * min(2, len(columns))
        + "r" * max(0, len(columns) - 2)
    )
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        rf"\caption{{{_latex_escape_text(caption)}}}",
        rf"\label{{{label}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(_latex_escape_text(c) for c in columns) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(
            " & ".join(_latex_escape_text(row[c]) for c in columns) + r" \\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def export_sensitivity_table_collection(
        out_dir: Path,
        cfg: SimConfig,
        sensitivity_outputs: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Save every sensitivity output in one consistent table package.

    For each analysis this function writes:
      1. the complete dataframe to ``tables/sensitivity_<name>.csv``;
      2. a compact Results-facing CSV with harmonized units;
      3. a LaTeX table when the result is small enough for a manuscript or
         supplementary table.

    It also writes a master long-form table, an index/manifest, and a short
    guide.  Existing legacy filenames are intentionally retained by the
    individual sweep functions for backward compatibility.
    """
    tables_dir = ensure_dir(out_dir / "tables")
    latex_dir = ensure_dir(out_dir / "latex")
    manifest_rows: List[Dict[str, object]] = []
    compact_frames: List[pd.DataFrame] = []

    for analysis, df in sensitivity_outputs.items():
        if df is None or df.empty:
            continue
        safe_name = "".join(
            ch if (ch.isalnum() or ch == "_") else "_"
            for ch in str(analysis)
        ).strip("_")
        detailed_name = f"sensitivity_{safe_name}.csv"
        paper_name = f"sensitivity_{safe_name}_paper.csv"
        latex_name = f"tab_sensitivity_{safe_name}.tex"

        detailed_path = tables_dir / detailed_name
        paper_path = tables_dir / paper_name
        latex_path = latex_dir / latex_name
        df.to_csv(detailed_path, index=False)

        compact = _paper_sensitivity_table(analysis, df)
        if not compact.empty:
            compact.to_csv(paper_path, index=False)
            compact_frames.append(compact)

        spec = SENSITIVITY_TABLE_SPECS.get(analysis, {})
        allow_latex = bool(spec.get("latex", True))
        latex_written = False
        # Very large start-duration grids remain CSV-only; forcing hundreds of
        # rows into LaTeX would not be a useful paper table.
        if allow_latex and not compact.empty and len(compact) <= 80:
            cols = [
                c for c in (
                    "setting", "policy", "n_scenarios", "mean_mtr_pct",
                    "ci95_lo_pct", "ci95_hi_pct", "p10_mtr_pct",
                    "cvar95_loss_pct", "survival_h", "v2g_kwh",
                    "migration_pct",
                )
                if c in compact.columns and (
                    c in ("setting", "policy", "n_scenarios")
                    or pd.to_numeric(compact[c], errors="coerce").notna().any()
                )
            ]
            caption = str(spec.get(
                "caption",
                f"Sensitivity results for {analysis.replace('_', ' ')}.",
            ))
            label = f"tab:sensitivity_{safe_name}"
            try:
                tex = compact[cols].to_latex(
                    index=False,
                    escape=True,
                    caption=caption,
                    label=label,
                    float_format="%.3f",
                )
                latex_path.write_text(tex, encoding="utf-8")
            except Exception:
                _write_plain_latex_table(
                    compact[cols],
                    latex_path,
                    caption,
                    label,
                )
            latex_written = True

        manifest_rows.append({
            "analysis": analysis,
            "rows_detailed": int(len(df)),
            "columns_detailed": int(len(df.columns)),
            "rows_paper": int(len(compact)),
            "detailed_csv": str(detailed_path.relative_to(out_dir)),
            "paper_csv": (
                str(paper_path.relative_to(out_dir))
                if not compact.empty else ""
            ),
            "latex_table": (
                str(latex_path.relative_to(out_dir))
                if latex_written else ""
            ),
            "version": VERSION,
            "n_main_scenarios": int(cfg.n_scenarios),
            "seed": int(cfg.seed),
        })

    master = (
        pd.concat(compact_frames, ignore_index=True, sort=False)
        if compact_frames else pd.DataFrame()
    )
    manifest = pd.DataFrame(manifest_rows)

    if not master.empty:
        master.to_csv(out_dir / "sensitivity_results_master.csv", index=False)
        master.to_csv(tables_dir / "sensitivity_results_master.csv", index=False)
    if not manifest.empty:
        manifest.to_csv(out_dir / "sensitivity_table_manifest.csv", index=False)
        manifest.to_csv(tables_dir / "sensitivity_table_manifest.csv", index=False)

    guide_lines = [
        "# Sensitivity-table guide",
        "",
        f"Build: `{VERSION}`; main scenarios: {cfg.n_scenarios}; seed: {cfg.seed}.",
        "",
        "- `sensitivity_results_master.csv` is the harmonized long-form table "
        "for writing the Results section.",
        "- `sensitivity_<analysis>.csv` contains every column returned by that "
        "analysis.",
        "- `sensitivity_<analysis>_paper.csv` contains the compact common "
        "metrics in paper units.",
        "- Corresponding LaTeX tables are stored in `../latex/` when the "
        "result is compact enough to typeset.",
        "- `sensitivity_table_manifest.csv` records exactly which analyses "
        "were executed; absent analyses were not silently treated as results.",
        "",
        "MTR, confidence bounds, tail loss, and migration are expressed in "
        "percent in the paper/master tables. V2G energy is in kWh per evaluated "
        "scenario and survival is in hours.",
    ]
    (tables_dir / "SENSITIVITY_TABLE_GUIDE.md").write_text(
        "\n".join(guide_lines),
        encoding="utf-8",
    )
    print(
        f"  Sensitivity tables saved: {len(manifest)} analyses, "
        f"{len(master)} harmonized rows",
        flush=True,
    )
    return master, manifest


def validate_final_run_package(
        out_dir: Path,
        cfg: SimConfig,
        scenario_results: pd.DataFrame,
        selected_policy_names: List[str],
        sensitivity_outputs: Dict[str, pd.DataFrame],
        sensitivity_manifest: pd.DataFrame,
        milp_audit: pd.DataFrame,
        sanity: pd.DataFrame,
        figures_expected: bool,
        strict: bool = True) -> pd.DataFrame:
    """Technical completion gate for the one-run manuscript package."""
    rows: List[Dict[str, object]] = []

    def add(check: str, passed: bool, value: object,
            expected: object, blocking: bool = True) -> None:
        rows.append({
            "check": check,
            "passed": bool(passed),
            "blocking": bool(blocking),
            "value": str(value),
            "expected": str(expected),
        })

    n_unique = (
        int(scenario_results["scenario_index"].nunique())
        if "scenario_index" in scenario_results.columns else 0
    )
    add(
        "main_unique_scenario_count",
        n_unique == int(cfg.n_scenarios),
        n_unique,
        int(cfg.n_scenarios),
    )
    observed_policies = set(
        scenario_results.get("policy", pd.Series(dtype=str)).astype(str)
    )
    add(
        "selected_policies_present",
        set(selected_policy_names) == observed_policies,
        sorted(observed_policies),
        sorted(selected_policy_names),
    )
    if "scenario_index" in scenario_results.columns and "policy" in scenario_results.columns:
        counts = scenario_results.groupby("policy")["scenario_index"].nunique()
        policy_counts_ok = all(
            int(counts.get(policy, 0)) == int(cfg.n_scenarios)
            for policy in selected_policy_names
        )
        add(
            "every_policy_has_every_scenario",
            policy_counts_ok,
            counts.to_dict(),
            f"{cfg.n_scenarios} unique scenarios per selected policy",
        )
    else:
        add(
            "every_policy_has_every_scenario",
            False,
            "missing columns",
            "policy and scenario_index columns",
        )

    mtr = pd.to_numeric(
        scenario_results.get("qos", pd.Series(dtype=float)),
        errors="coerce",
    )
    add(
        "main_mtr_complete_and_bounded",
        bool(
            len(mtr) == len(scenario_results)
            and mtr.notna().all()
            and ((mtr >= -1.0e-9) & (mtr <= 1.0 + 1.0e-9)).all()
        ),
        f"rows={len(mtr)}, finite={int(mtr.notna().sum())}",
        "all main MTR values finite and in [0,1]",
    )

    missing_sensitivity = [
        name for name in FINAL_REQUIRED_SENSITIVITIES
        if name not in sensitivity_outputs
        or sensitivity_outputs[name] is None
        or sensitivity_outputs[name].empty
    ]
    add(
        "all_final_sensitivities_executed",
        not missing_sensitivity,
        missing_sensitivity or "none missing",
        list(FINAL_REQUIRED_SENSITIVITIES),
    )
    manifest_names = set(
        sensitivity_manifest.get(
            "analysis", pd.Series(dtype=str)
        ).astype(str)
    )
    add(
        "manifest_contains_all_final_sensitivities",
        set(FINAL_REQUIRED_SENSITIVITIES).issubset(manifest_names),
        sorted(manifest_names),
        list(FINAL_REQUIRED_SENSITIVITIES),
    )

    missing_table_files: List[str] = []
    for name in FINAL_REQUIRED_SENSITIVITIES:
        for suffix in ("", "_paper"):
            path = out_dir / "tables" / f"sensitivity_{name}{suffix}.csv"
            if not path.exists() or path.stat().st_size <= 1:
                missing_table_files.append(str(path.relative_to(out_dir)))
    add(
        "all_detailed_and_paper_sensitivity_csvs_exist",
        not missing_table_files,
        missing_table_files or "none missing",
        "two non-empty CSVs per final sensitivity",
    )

    start_table = sensitivity_outputs.get(
        "outage_start_window", pd.DataFrame()
    )
    start_ok = (
        not start_table.empty
        and {"subset", "window", "n_eval_scenarios", "mean_mtr"}
        .issubset(start_table.columns)
        and {"all", "extended", "organic_extended"}.issubset(
            set(start_table["subset"].astype(str))
        )
        and (
            pd.to_numeric(
                start_table["n_eval_scenarios"], errors="coerce"
            ) > 0
        ).all()
        and pd.to_numeric(
            start_table["mean_mtr"], errors="coerce"
        ).notna().all()
    )
    add(
        "outage_start_rows_use_explicit_consistent_subsets",
        start_ok,
        (
            sorted(set(start_table["subset"].astype(str)))
            if "subset" in start_table.columns else "missing subset"
        ),
        "separate all, extended, and organic-extended rows with their own n and metrics",
    )

    if "milp_clairvoyant" in selected_policy_names:
        certified_count = (
            int(milp_audit["certified"].astype(bool).sum())
            if not milp_audit.empty and "certified" in milp_audit.columns
            else 0
        )
        add(
            "milp_certification_audit_complete",
            (
                not milp_audit.empty
                and len(milp_audit) == int(cfg.n_scenarios)
                and "certified" in milp_audit.columns
                and "milp_certification_reason" in milp_audit.columns
                and certified_count > 0
            ),
            f"rows={len(milp_audit)}, certified={certified_count}",
            f"{cfg.n_scenarios} scenario-level audit rows and at least one certified optimum",
        )
    else:
        add(
            "milp_certification_audit_complete",
            True,
            "MILP not selected",
            "not required for this diagnostic run",
        )

    required_root = [
        "scenario_results.csv",
        "outage_scenarios.csv",
        "policy_summary.csv",
        "policy_subset_summary.csv",
        "paired_policy_comparisons.csv",
        "outage_subset_gains.csv",
        "proposed_vs_myopic_paired.csv",
        "representative_selection.csv",
        "paper_numbers_canonical.csv",
        "simulation_parameters.csv",
        "dataset_bs_summary.csv",
        "input_file_checksums.csv",
        "sensitivity_results_master.csv",
        "sensitivity_table_manifest.csv",
        "run_metadata.json",
        "summary_report.md",
    ]
    if "milp_clairvoyant" in selected_policy_names:
        required_root += [
            "optimality_gap.csv",
            "milp_status_summary.csv",
            "milp_certification_summary.csv",
            "milp_certification_by_subset.csv",
            "milp_certification_audit.csv",
            "milp_certification_reason_summary.csv",
            "computational_performance.csv",
            "runtime_audit.csv",
        ]
    missing_root = [
        name for name in required_root
        if not (out_dir / name).exists()
    ]
    add(
        "all_results_facing_root_files_exist",
        not missing_root,
        missing_root or "none missing",
        required_root,
    )
    if figures_expected:
        pdf_count = len(list((out_dir / "figures").glob("*.pdf")))
        png_count = len(list((out_dir / "figures").glob("*.png")))
        add(
            "figure_exports_exist",
            pdf_count > 0 and png_count > 0,
            f"pdf={pdf_count}, png={png_count}",
            "at least one PDF and one PNG figure",
        )
        figure_manifest = out_dir / "figures" / "FIGURE_MANIFEST.md"
        manifest_text = (
            figure_manifest.read_text(encoding="utf-8")
            if figure_manifest.exists() else ""
        )
        publication_safe_milp = (
            POLICY_LABELS.get("milp_clairvoyant") == "MILP incumbent"
            and "MILP incumbent" in manifest_text
            and "certified full-horizon MILP optima" in manifest_text
        )
        add(
            "publication_safe_milp_figure_semantics",
            publication_safe_milp,
            POLICY_LABELS.get("milp_clairvoyant", "missing"),
            "descriptive figures say MILP incumbent; exact gaps say certified optimum",
        )

    required_hashes = pd.read_csv(out_dir / "input_file_checksums.csv")
    required_hashes = required_hashes[required_hashes["required"].astype(bool)]
    hash_ok = (
        len(required_hashes) == len(REQUIRED_FILES)
        and required_hashes["present"].astype(bool).all()
        and required_hashes["sha256"].astype(str).str.len().eq(64).all()
    )
    add(
        "all_required_inputs_hashed",
        hash_ok,
        f"{int(required_hashes['present'].astype(bool).sum())}/{len(REQUIRED_FILES)}",
        f"{len(REQUIRED_FILES)}/{len(REQUIRED_FILES)}",
    )

    sanity_pass = (
        bool(sanity["passed"].astype(bool).all())
        if sanity is not None and not sanity.empty and "passed" in sanity.columns
        else False
    )
    add(
        "scientific_sanity_checks",
        sanity_pass,
        (
            f"{int(sanity['passed'].astype(bool).sum())}/{len(sanity)} passed"
            if sanity is not None and not sanity.empty and "passed" in sanity.columns
            else "no sanity table"
        ),
        "all pass; non-blocking so numerical results are still preserved",
        blocking=False,
    )

    checklist = pd.DataFrame(rows)
    checklist.to_csv(out_dir / "FINAL_RUN_CHECKLIST.csv", index=False)
    ensure_dir(out_dir / "tables")
    checklist.to_csv(
        out_dir / "tables" / "FINAL_RUN_CHECKLIST.csv", index=False
    )
    blocking_failures = checklist[
        checklist["blocking"].astype(bool)
        & ~checklist["passed"].astype(bool)
    ]
    report = {
        "version": VERSION,
        "technical_package_complete": bool(blocking_failures.empty),
        "blocking_failures": blocking_failures["check"].tolist(),
        "scientific_sanity_all_passed": sanity_pass,
        "required_sensitivities": list(FINAL_REQUIRED_SENSITIVITIES),
        "n_main_scenarios": int(cfg.n_scenarios),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "FINAL_RUN_CHECKLIST.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    if strict and not blocking_failures.empty:
        raise RuntimeError(
            "Final-run completion gate failed: "
            + ", ".join(blocking_failures["check"].astype(str))
            + ". All partial outputs were preserved for diagnosis."
        )
    return checklist


def build_results_bundle(out_dir: Path) -> Path:
    """Create one upload-friendly archive containing every Results artifact."""
    bundle = out_dir / "FINAL_RESULTS_PACKAGE.zip"
    include_root_suffixes = {".csv", ".json", ".md", ".tex"}
    root_files = [
        p for p in out_dir.iterdir()
        if p.is_file()
        and p != bundle
        and p.suffix.lower() in include_root_suffixes
        and p.name != "scenario_timeseries.csv"
    ]
    nested_files: List[Path] = []
    for dirname in ("tables", "latex", "figures"):
        directory = out_dir / dirname
        if directory.exists():
            nested_files.extend(p for p in directory.rglob("*") if p.is_file())
    files = sorted(set(root_files + nested_files), key=lambda p: str(p))
    with zipfile.ZipFile(
            bundle, "w", compression=zipfile.ZIP_DEFLATED,
            compresslevel=6) as archive:
        archive.writestr(
            "BUNDLE_CONTENTS.txt",
            "\n".join([
                f"Build: {VERSION}",
                "The full scenario_timeseries.csv remains beside this archive "
                "because it can be very large.",
                "",
            ] + [str(p.relative_to(out_dir)) for p in files]),
        )
        for path in files:
            archive.write(path, arcname=str(path.relative_to(out_dir)))
        script_path = Path(__file__).resolve()
        if script_path.exists():
            archive.write(
                script_path,
                arcname=f"code/{script_path.name}",
            )
    return bundle


def run_v2g_participation_sensitivity(inputs: Dict[str, pd.DataFrame], scenarios: pd.DataFrame,
                                      cfg: SimConfig, out_dir: Path,
                                      values: Tuple[float, ...] = (0.10, 0.20, 0.30, 0.50, 0.80, 1.00)) -> pd.DataFrame:
    """Reviewer experiment: sensitivity to the share of parked EVs that are
    actually bidirectional/enrolled for V2G.  This prevents the paper from
    implicitly assuming that every parked EV can provide V2G.
    """
    ensure_dir(out_dir / "figures")
    print(f"\nV2G participation sensitivity over {values} ...", flush=True)
    rows = []
    policies = [POLICY_MAP["local_v2g_only"], POLICY_MAP["static_anchor"], POLICY_MAP["lyapunov_anchor"]]
    for part in values:
        cfg_s = SimConfig(**{**cfg.__dict__, "v2g_participation": float(part)})
        validate_config(cfg_s)
        # Use one model sample to report the resulting aggregate flexibility.
        mtmp = ClusterModel(inputs, cfg_s)
        ev0 = mtmp.sample_ev_availability(0)
        avg_parked = np.mean([v.get("ev_count", 0.0) for v in ev0.values()]) if ev0 else 0.0
        avg_v2g_count = np.mean([v.get("v2g_count", 0.0) for v in ev0.values()]) if ev0 else 0.0
        avg_ev_energy = np.mean([v.get("energy", 0.0) for v in ev0.values()]) if ev0 else 0.0
        avg_ev_power = np.mean([v.get("power", 0.0) for v in ev0.values()]) if ev0 else 0.0
        for pol in policies:
            r = _evaluate_policy_on_hilf(inputs, scenarios, cfg_s, pol)
            r["v2g_participation"] = float(part)
            r["sample_avg_parked_ev_per_anchor_hour"] = float(avg_parked)
            r["sample_avg_v2g_ev_per_anchor_hour"] = float(avg_v2g_count)
            r["sample_avg_ev_energy_kwh_per_anchor_hour"] = float(avg_ev_energy)
            r["sample_avg_ev_power_kw_per_anchor_hour"] = float(avg_ev_power)
            rows.append(r)
            print(f"    V2G share={part:.2f} | {pol.name}: extended-outage MTR={r['mean_qos_hilf']:.4f} | "
                  f"V2G={r['mean_v2g_kwh']:.2f} kWh", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "v2g_participation_sensitivity.csv", index=False)
    ensure_dir(out_dir / "tables")
    out.to_csv(out_dir / "tables" / "v2g_participation_sensitivity.csv", index=False)
    try:
        fig, ax = plt.subplots(figsize=(6.2, 3.5))
        _ax(ax, "y")
        for pol in ["local_v2g_only", "static_anchor", "lyapunov_anchor"]:
            d = out[out["policy"] == pol].sort_values("v2g_participation")
            ax.plot(100*d["v2g_participation"], 100*d["mean_qos_hilf"], "-o", lw=1.8, ms=5,
                    color=_col(pol), label=f"{_short(pol)} MTR")
        _thr(ax, cfg)
        ax.set_xlabel("V2G participation among parked EVs [%]", fontsize=AXIS_LABEL_FS)
        ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
        ax.set_ylim(0, 105)
        ax2 = ax.twinx()
        d2 = out[out["policy"] == "lyapunov_anchor"].sort_values("v2g_participation")
        if not d2.empty:
            ax2.plot(100*d2["v2g_participation"], d2["mean_v2g_kwh"], "--s", lw=1.5, ms=4,
                     color="#444444", label="Lyapunov V2G energy")
            ax2.set_ylabel("Mean V2G energy in extended outages [kWh/scenario]", fontsize=AXIS_LABEL_FS_SMALL)
            ax2.set_ylim(bottom=0)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="lower right", frameon=True, framealpha=0.96, fontsize=9)
        _save(fig, out_dir / "figures" / "fig14_v2g_participation_sensitivity", cfg)
    except Exception as e:
        print(f"  (V2G participation figure failed: {e})", flush=True)
    return out


def run_v2g_model_uncertainty(inputs: Dict[str, pd.DataFrame], scenarios: pd.DataFrame,
                              cfg: SimConfig, out_dir: Path) -> pd.DataFrame:
    """Reviewer experiment: robustness to aggregate V2G model assumptions."""
    ensure_dir(out_dir / "figures")
    variants = [
        ("low_flex", {"ev_arrival_soc_mean": 0.52, "ev_required_soc": 0.45,
                      "ev_arrival_soc_std": 0.08, "ev_demand_conditioning": -0.65,
                      "ev_overdispersion": 0.55}),
        ("baseline", {}),
        ("high_flex", {"ev_arrival_soc_mean": 0.68, "ev_required_soc": 0.35,
                       "ev_arrival_soc_std": 0.12, "ev_demand_conditioning": -0.25,
                       "ev_overdispersion": 0.20}),
    ]
    print(f"\nV2G model-uncertainty sensitivity over {[v[0] for v in variants]} ...", flush=True)
    rows = []
    policies = [POLICY_MAP["local_v2g_only"], POLICY_MAP["static_anchor"], POLICY_MAP["lyapunov_anchor"]]
    for name, overrides in variants:
        cfg_s = SimConfig(**{**cfg.__dict__, **overrides})
        validate_config(cfg_s)
        for pol in policies:
            r = _evaluate_policy_on_hilf(inputs, scenarios, cfg_s, pol)
            r.update({
                "variant": name,
                "ev_arrival_soc_mean": cfg_s.ev_arrival_soc_mean,
                "ev_arrival_soc_std": cfg_s.ev_arrival_soc_std,
                "ev_required_soc": cfg_s.ev_required_soc,
                "ev_demand_conditioning": cfg_s.ev_demand_conditioning,
                "ev_overdispersion": cfg_s.ev_overdispersion,
            })
            rows.append(r)
            print(f"    {name:9s} | {pol.name}: extended-outage MTR={r['mean_qos_hilf']:.4f} | "
                  f"V2G={r['mean_v2g_kwh']:.2f} kWh", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "v2g_model_uncertainty.csv", index=False)
    ensure_dir(out_dir / "tables")
    out.to_csv(out_dir / "tables" / "v2g_model_uncertainty.csv", index=False)
    try:
        fig, ax = plt.subplots(figsize=(6.4, 3.5))
        _ax(ax, "y")
        labels = [v[0] for v in variants]
        x = np.arange(len(labels))
        w = 0.24
        for k, pol in enumerate(["local_v2g_only", "static_anchor", "lyapunov_anchor"]):
            d = out[out["policy"] == pol].set_index("variant").reindex(labels)
            ax.bar(x + (k - 1) * w, 100*d["mean_qos_hilf"], width=w,
                   color=_col(pol), edgecolor="#222", linewidth=0.45, label=_short(pol))
        _thr(ax, cfg)
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
        ax.set_xlabel("V2G uncertainty scenario", fontsize=AXIS_LABEL_FS)
        ax.legend(loc="lower right", frameon=True, fontsize=9)
        _save(fig, out_dir / "figures" / "fig19_v2g_model_uncertainty", cfg)
    except Exception as e:
        print(f"  (V2G model-uncertainty figure failed: {e})", flush=True)
    return out


def run_prior_misspecification_sensitivity(inputs: Dict[str, pd.DataFrame], scenarios: pd.DataFrame,
                                           cfg: SimConfig, out_dir: Path,
                                           scales: Tuple[float, ...] = (0.50, 0.75, 1.00, 1.25, 1.50)) -> pd.DataFrame:
    """Reviewer experiment: how much prior-based Lyapunov degrades when the
    outage-duration prior is mis-specified.  The headline fixed_autonomy
    controller is included as a distribution-free reference.
    """
    ensure_dir(out_dir / "figures")
    print(f"\nOutage-prior misspecification sensitivity over scales={scales} ...", flush=True)
    rows = []
    fixed_cfg = SimConfig(**{**cfg.__dict__, "lyap_budget_rule": "fixed_autonomy"})
    r0 = _evaluate_policy_on_hilf(inputs, scenarios, fixed_cfg, POLICY_MAP["lyapunov_anchor"])
    r0.update({"variant": "fixed_autonomy", "prior_duration_scale": np.nan,
               "lyap_budget_rule": "fixed_autonomy"})
    rows.append(r0)
    for scale in scales:
        cfg_s = SimConfig(**{**cfg.__dict__, "lyap_budget_rule": "conditional_quantile",
                             "lyap_prior_duration_scale": float(scale)})
        validate_config(cfg_s)
        r = _evaluate_policy_on_hilf(inputs, scenarios, cfg_s, POLICY_MAP["lyapunov_anchor"])
        r.update({"variant": f"prior_x{scale:.2f}", "prior_duration_scale": float(scale),
                  "lyap_budget_rule": "conditional_quantile"})
        rows.append(r)
        print(f"    prior scale={scale:.2f}: extended-outage MTR={r['mean_qos_hilf']:.4f} | "
              f"survival={r['mean_survival_critical_h']:.2f} h", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "prior_misspecification_sensitivity.csv", index=False)
    ensure_dir(out_dir / "tables")
    out.to_csv(out_dir / "tables" / "prior_misspecification_sensitivity.csv", index=False)
    try:
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        _ax(ax, "y")
        d = out[out["lyap_budget_rule"] == "conditional_quantile"].sort_values("prior_duration_scale")
        ax.plot(d["prior_duration_scale"], 100*d["mean_qos_hilf"], "-o",
                color=_col("lyapunov_anchor"), lw=1.8, ms=5, label="Prior-based")
        ax.axhline(100*r0["mean_qos_hilf"], color="#444", ls="--", lw=1.2,
                   label="Fixed-autonomy headline")
        _thr(ax, cfg)
        ax.set_xlabel("Assumed outage-duration scale / true scale", fontsize=AXIS_LABEL_FS)
        ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
        ax.legend(loc="lower right", frameon=True, fontsize=9)
        _save(fig, out_dir / "figures" / "fig20_prior_misspecification", cfg)
    except Exception as e:
        print(f"  (prior-misspecification figure failed: {e})", flush=True)
    return out


def run_baseline_threshold_tuning(inputs: Dict[str, pd.DataFrame], scenarios: pd.DataFrame,
                                  cfg: SimConfig, out_dir: Path) -> pd.DataFrame:
    """Reviewer experiment: tune simple baseline SoC thresholds so the proposed
    controller is not compared only against arbitrary default baselines.
    """
    ensure_dir(out_dir / "figures")
    threshold_sets = [
        ("aggressive", (0.40, 0.25, 0.12, 0.05)),
        ("default", (cfg.theta_N, cfg.theta_C1, cfg.theta_C2, cfg.theta_S)),
        ("balanced", (0.60, 0.40, 0.22, 0.08)),
        ("conservative", (0.75, 0.55, 0.35, 0.12)),
    ]
    print(f"\nBaseline threshold tuning over {[t[0] for t in threshold_sets]} ...", flush=True)
    rows = []
    for name, (thN, thC1, thC2, thS) in threshold_sets:
        cfg_s = SimConfig(**{**cfg.__dict__, "theta_N": thN, "theta_C1": thC1,
                             "theta_C2": thC2, "theta_S": thS})
        validate_config(cfg_s)
        for pol in [POLICY_MAP["independent"], POLICY_MAP["static_anchor"]]:
            r = _evaluate_policy_on_hilf(inputs, scenarios, cfg_s, pol)
            r.update({"threshold_set": name, "theta_N": thN, "theta_C1": thC1,
                      "theta_C2": thC2, "theta_S": thS})
            rows.append(r)
            print(f"    {name:12s} | {pol.name}: extended-outage MTR={r['mean_qos_hilf']:.4f}", flush=True)
    # Proposed controller is included once; it does not use these thresholds.
    r = _evaluate_policy_on_hilf(inputs, scenarios, cfg, POLICY_MAP["lyapunov_anchor"])
    r.update({"threshold_set": "proposed", "theta_N": np.nan, "theta_C1": np.nan,
              "theta_C2": np.nan, "theta_S": np.nan})
    rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "baseline_threshold_tuning.csv", index=False)
    ensure_dir(out_dir / "tables")
    out.to_csv(out_dir / "tables" / "baseline_threshold_tuning.csv", index=False)
    try:
        fig, ax = plt.subplots(figsize=(6.8, 3.5))
        _ax(ax, "y")
        labels = [t[0] for t in threshold_sets]
        x = np.arange(len(labels))
        w = 0.34
        for k, pol in enumerate(["independent", "static_anchor"]):
            d = out[out["policy"] == pol].set_index("threshold_set").reindex(labels)
            ax.bar(x + (k - 0.5)*w, 100*d["mean_qos_hilf"], width=w,
                   color=_col(pol), edgecolor="#222", linewidth=0.45, label=_short(pol))
        ax.axhline(100*r["mean_qos_hilf"], color=_col("lyapunov_anchor"), ls="--", lw=1.5,
                   label="Lyapunov")
        _thr(ax, cfg)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=12)
        ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
        ax.set_xlabel("Baseline SoC-threshold setting", fontsize=AXIS_LABEL_FS)
        ax.legend(loc="lower right", frameon=True, fontsize=9)
        _save(fig, out_dir / "figures" / "fig21_baseline_threshold_tuning", cfg)
    except Exception as e:
        print(f"  (baseline-threshold figure failed: {e})", flush=True)
    return out



def run_critical_slice_sensitivity(inputs: Dict[str, pd.DataFrame], scenarios: pd.DataFrame,
                                   cfg: SimConfig, out_dir: Path,
                                   values: Tuple[float, ...] = (0.20, 0.30, 0.50, 0.80, 1.00)) -> pd.DataFrame:
    """Reviewer experiment: sensitivity to the size of the outage-critical slice.

    The main paper configuration remains full-demand restoration
    (critical_slice_fraction=1.0). This experiment varies alpha_R only as a
    network-slicing sensitivity analysis and evaluates extended-outage scenarios, matching
    the other sensitivity helpers.
    """
    ensure_dir(out_dir / "figures")
    print(f"\nCritical-slice sensitivity over {values} ...", flush=True)
    rows = []
    hilf = scenarios[scenarios["is_hilf"].astype(bool)].copy()
    if hilf.empty:
        hilf = scenarios.copy()
    policies = [POLICY_MAP[p] for p in ["independent", "local_v2g_only", "static_anchor", "lyapunov_anchor"]
                if p in POLICY_MAP]
    for alpha in values:
        cfg_s = SimConfig(**{**cfg.__dict__, "critical_slice_fraction": float(alpha)})
        validate_config(cfg_s)
        for pol in policies:
            r = _evaluate_policy_on_hilf(inputs, hilf, cfg_s, pol)
            rows.append({
                "critical_slice_fraction": float(alpha),
                "policy": pol.name,
                "mean_critical_qos_hilf": r.get("mean_qos_hilf", np.nan),
                "mean_full_traffic_equivalent_qos_hilf": r.get("mean_full_traffic_equivalent_qos_hilf", np.nan),
                "mean_v2g_kwh_hilf": r.get("mean_v2g_kwh", np.nan),
                "mean_survival_critical_h": r.get("mean_survival_critical_h", np.nan),
                "mean_migration_share_hilf": r.get("mean_migration_share", np.nan),
                "median_runtime_s": r.get("median_runtime_s", np.nan),
                "n_eval_scenarios": r.get("n_eval_scenarios", len(hilf)),
            })
    out = pd.DataFrame(rows)
    ensure_dir(out_dir / "tables")
    out.to_csv(out_dir / "critical_slice_sensitivity.csv", index=False)
    out.to_csv(out_dir / "tables" / "critical_slice_sensitivity.csv", index=False)
    try:
        fig, ax = plt.subplots(figsize=(6.4, 3.7))
        _ax(ax, "y")
        for pol in ["independent", "local_v2g_only", "static_anchor", "lyapunov_anchor"]:
            d = out[out["policy"] == pol].sort_values("critical_slice_fraction")
            if d.empty:
                continue
            ax.plot(100*d["critical_slice_fraction"], 100*d["mean_critical_qos_hilf"],
                    "-o", lw=1.8, ms=5, color=_col(pol), label=f"{_short(pol)} critical-traffic MTR")
        _thr(ax, cfg)
        ax.set_xlabel(r"Protected resilience-critical traffic slice $\alpha_R$ [% of total traffic]", fontsize=AXIS_LABEL_FS)
        ax.set_ylabel("Mean extended-outage critical-traffic MTR [%]", fontsize=AXIS_LABEL_FS)
        ax.set_ylim(0, 105)
        ax2 = ax.twinx()
        d2 = out[out["policy"] == "lyapunov_anchor"].sort_values("critical_slice_fraction")
        if not d2.empty:
            ax2.plot(100*d2["critical_slice_fraction"], 100*d2["mean_full_traffic_equivalent_qos_hilf"],
                     "--s", lw=1.5, ms=4, color="#444444", label="Lyapunov full-traffic equivalent")
            ax2.set_ylabel("Mean served share of total traffic [%]", fontsize=AXIS_LABEL_FS_SMALL)
            ax2.set_ylim(0, 105)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="lower left", frameon=True, framealpha=0.96, fontsize=7.2)
        _save(fig, out_dir / "figures" / "fig15_critical_slice_sensitivity", cfg)
    except Exception as e:
        print(f"  (Critical-slice sensitivity figure failed: {e})", flush=True)
    return out


def run_p_static_sensitivity(inputs: Dict[str, pd.DataFrame], scenarios: pd.DataFrame,
                             cfg: SimConfig, out_dir: Path,
                             values: Tuple[float, ...] = (0.40, 0.55, 0.70)) -> pd.DataFrame:
    """Reviewer experiment: sensitivity to the static share of BS power."""
    ensure_dir(out_dir / "figures")
    print(f"\nP_static_frac sensitivity over {values} ...", flush=True)
    rows = []
    for psf in values:
        cfg_s = SimConfig(**{**cfg.__dict__, "P_static_frac": float(psf)})
        validate_config(cfg_s)
        for pol in [POLICY_MAP["independent"], POLICY_MAP["lyapunov_anchor"]]:
            r = _evaluate_policy_on_hilf(inputs, scenarios, cfg_s, pol)
            r["P_static_frac"] = float(psf)
            rows.append(r)
            print(f"    P_static={psf:.2f} | {pol.name}: extended-outage MTR={r['mean_qos_hilf']:.4f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "p_static_sensitivity.csv", index=False)
    ensure_dir(out_dir / "tables")
    out.to_csv(out_dir / "tables" / "p_static_sensitivity.csv", index=False)
    try:
        fig, ax = plt.subplots(figsize=(5.7, 3.4))
        _ax(ax, "y")
        for pol in ["independent", "lyapunov_anchor"]:
            d = out[out["policy"] == pol].sort_values("P_static_frac")
            ax.plot(d["P_static_frac"], 100*d["mean_qos_hilf"], "-o", lw=1.8, ms=5,
                    color=_col(pol), label=_short(pol))
        _thr(ax, cfg)
        ax.set_xlabel("Static power fraction $P_{static}/P_{nom}$", fontsize=AXIS_LABEL_FS)
        ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
        ax.set_ylim(0, 105)
        _leg(ax, loc="lower left")
        _save(fig, out_dir / "figures" / "fig11_p_static_sensitivity", cfg)
    except Exception as e:
        print(f"  (P-static figure failed: {e})", flush=True)
    return out


def run_battery_autonomy_sensitivity(inputs: Dict[str, pd.DataFrame], scenarios: pd.DataFrame,
                                     cfg: SimConfig, out_dir: Path,
                                     values: Tuple[float, ...] = (0.50, 0.75, 1.00, 1.25, 1.50)) -> pd.DataFrame:
    """Reviewer experiment: sensitivity to installed BS backup-battery capacity.

    This directly tests the physical story: short outages are covered by
    ordinary batteries; long outages deplete non-anchor cells; V2G-supported
    anchors preserve service longer.
    """
    ensure_dir(out_dir / "figures")
    print(f"\nBattery-autonomy sensitivity over battery_scale={values} ...", flush=True)
    rows = []
    policies = [POLICY_MAP[p] for p in ["independent", "static_anchor", "lyapunov_anchor"]
                if p in POLICY_MAP]
    for scale in values:
        cfg_s = SimConfig(**{**cfg.__dict__, "battery_scale": float(scale)})
        validate_config(cfg_s)
        mtmp = ClusterModel(inputs, cfg_s)
        autonomies = []
        for b in mtmp.bs_ids:
            p_nom = float(np.mean(mtmp.power[b].to_numpy(float)))
            usable = (cfg_s.initial_soc - cfg_s.soc_min) * mtmp.battery_kwh[b]
            autonomies.append(usable / max(p_nom, EPS))
        for pol in policies:
            r = _evaluate_policy_on_hilf(inputs, scenarios, cfg_s, pol)
            r["battery_scale"] = float(scale)
            r["median_autonomy_h_at_nominal"] = float(np.median(autonomies))
            r["min_autonomy_h_at_nominal"] = float(np.min(autonomies))
            rows.append(r)
            print(f"    scale={scale:.2f} | {pol.name}: extended-outage MTR={r['mean_qos_hilf']:.4f} | "
                  f"median autonomy={np.median(autonomies):.2f}h", flush=True)
    out = pd.DataFrame(rows)
    ensure_dir(out_dir / "tables")
    out.to_csv(out_dir / "battery_autonomy_sensitivity.csv", index=False)
    out.to_csv(out_dir / "tables" / "battery_autonomy_sensitivity.csv", index=False)
    try:
        fig, ax = plt.subplots(figsize=(6.4, 3.7))
        _ax(ax, "y")
        for pol in ["independent", "static_anchor", "lyapunov_anchor"]:
            d = out[out["policy"] == pol].sort_values("battery_scale")
            if d.empty:
                continue
            ax.plot(d["median_autonomy_h_at_nominal"], 100*d["mean_qos_hilf"],
                    "-o", lw=1.9, ms=5, color=_col(pol), label=_short(pol))
        _thr(ax, cfg)
        ax.set_xlabel("Median BS backup autonomy at nominal power [h]", fontsize=AXIS_LABEL_FS)
        ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
        ax.set_ylim(0, 105)
        ax2 = ax.twinx()
        d2 = out[out["policy"] == "lyapunov_anchor"].sort_values("battery_scale")
        if not d2.empty:
            ax2.plot(d2["median_autonomy_h_at_nominal"], d2["mean_survival_critical_h"],
                     "--s", lw=1.5, ms=4, color="#444444", label="Lyapunov survival >80%")
            ax2.set_ylabel("Survival time [h]", fontsize=AXIS_LABEL_FS_SMALL)
            ax2.set_ylim(bottom=0)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="lower right", frameon=True, framealpha=0.96, fontsize=7.2)
        _save(fig, out_dir / "figures" / "fig17_battery_autonomy_sensitivity", cfg)
    except Exception as e:
        print(f"  (Battery-autonomy sensitivity figure failed: {e})", flush=True)
    return out


def run_traffic_reconstruction_sensitivity(inputs: Dict[str, pd.DataFrame], scenarios: pd.DataFrame,
                                           cfg: SimConfig, out_dir: Path) -> pd.DataFrame:
    """Reviewer experiment: robustness to missing-BS traffic reconstruction.

    Only the reconstruction envelope changes; the measured reference BS and
    controller logic are unchanged. This prevents overclaiming from a single
    measured traffic profile.
    """
    ensure_dir(out_dir / "figures")
    variants = [
        ("narrow", 0.85, 1.15, 0.06),
        ("baseline", cfg.traffic_site_scale_min, cfg.traffic_site_scale_max, cfg.traffic_context_variation),
        ("wide", 0.55, 1.55, 0.20),
    ]
    print(f"\nTraffic-reconstruction sensitivity over {[v[0] for v in variants]} ...", flush=True)
    rows = []
    policies = [POLICY_MAP[p] for p in ["independent", "static_anchor", "lyapunov_anchor"]
                if p in POLICY_MAP]
    for name, smin, smax, cvar_ in variants:
        cfg_s = SimConfig(**{**cfg.__dict__,
                             "traffic_site_scale_min": float(smin),
                             "traffic_site_scale_max": float(smax),
                             "traffic_context_variation": float(cvar_)})
        validate_config(cfg_s)
        mtmp = ClusterModel(inputs, cfg_s)
        scales = np.array([mtmp.traffic_scale.get(b, np.nan) for b in mtmp.bs_ids], float)
        for pol in policies:
            r = _evaluate_policy_on_hilf(inputs, scenarios, cfg_s, pol)
            r["traffic_variant"] = name
            r["traffic_scale_min"] = float(np.nanmin(scales))
            r["traffic_scale_max"] = float(np.nanmax(scales))
            r["traffic_scale_std"] = float(np.nanstd(scales))
            rows.append(r)
            print(f"    {name:8s} | {pol.name}: extended-outage MTR={r['mean_qos_hilf']:.4f} | "
                  f"scale range={np.nanmin(scales):.2f}-{np.nanmax(scales):.2f}", flush=True)
    out = pd.DataFrame(rows)
    ensure_dir(out_dir / "tables")
    out.to_csv(out_dir / "traffic_reconstruction_sensitivity.csv", index=False)
    out.to_csv(out_dir / "tables" / "traffic_reconstruction_sensitivity.csv", index=False)
    try:
        fig, ax = plt.subplots(figsize=(6.5, 3.7))
        _ax(ax, "y")
        order = [v[0] for v in variants]
        x = np.arange(len(order))
        width = 0.24
        pols = ["independent", "static_anchor", "lyapunov_anchor"]
        for k, pol in enumerate(pols):
            vals = []
            for name in order:
                d = out[(out["policy"] == pol) & (out["traffic_variant"] == name)]
                vals.append(100*float(d["mean_qos_hilf"].iloc[0]) if not d.empty else np.nan)
            ax.bar(x + (k - 1)*width, vals, width, color=_col(pol),
                   edgecolor="#111", lw=0.45, alpha=0.88, label=_short(pol))
        _thr(ax, cfg)
        ax.set_xticks(x)
        ax.set_xticklabels(["Narrow\ntraffic", "Baseline\ntraffic", "Wide\ntraffic"])
        ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
        ax.set_ylim(0, 105)
        _leg(ax, loc="lower right", fontsize=7.2)
        _save(fig, out_dir / "figures" / "fig18_traffic_reconstruction_sensitivity", cfg)
    except Exception as e:
        print(f"  (Traffic-reconstruction sensitivity figure failed: {e})", flush=True)
    return out


def run_ablation_study(inputs: Dict[str, pd.DataFrame], scenarios: pd.DataFrame,
                       cfg: SimConfig, out_dir: Path) -> pd.DataFrame:
    """Reviewer experiment: isolate the main components of the controller."""
    ensure_dir(out_dir / "figures")
    print("\nAblation study on extended-outage scenarios ...", flush=True)
    ablations = [
        ("full_lyapunov",
         Policy("full_lyapunov", True, True, "lyapunov",
                "Full controller: virtual queue + dynamic receiver score + safeguarded migration"),
         {}),
        ("no_v2g",
         Policy("no_v2g", True, True, "lyapunov",
                "Same Lyapunov logic, but no enrolled bidirectional EVs"),
         {"v2g_participation": 0.0}),
        ("no_v2g_recharge",
         Policy("no_v2g_recharge", True, True, "lyapunov",
                "V2G may support instantaneous load but cannot recharge BS backup batteries"),
         {"v2g_recharge_enabled": False}),
        ("no_migration",
         Policy("no_migration", True, False, "lyapunov",
                "Virtual-queue mode selection but no neighbour traffic migration"),
         {}),
        ("no_dynamic_receiver_score",
         Policy("no_dynamic_receiver_score", True, True, "lyapunov_static_score",
                "Virtual-queue mode selection with static/topological receiver score"),
         {}),
        ("no_virtual_queue",
         Policy("no_virtual_queue", True, True, "static",
                "SoC-threshold modes with static migration ranking"),
         {}),
    ]
    rows = []
    for name, pol, overrides in ablations:
        cfg_a = SimConfig(**{**cfg.__dict__, **overrides})
        validate_config(cfg_a)
        r = _evaluate_policy_on_hilf(inputs, scenarios, cfg_a, pol)
        r["ablation"] = name
        r["description"] = pol.description
        r["v2g_participation"] = float(cfg_a.v2g_participation)
        r["v2g_recharge_enabled"] = bool(cfg_a.v2g_recharge_enabled)
        rows.append(r)
        print(f"    {name}: extended-outage MTR={r['mean_qos_hilf']:.4f} | "
              f"migration={100*r['mean_migration_share']:.3f}%", flush=True)
    out = pd.DataFrame(rows)
    base = float(out.loc[out["ablation"] == "full_lyapunov", "mean_qos_hilf"].iloc[0]) if not out.empty else np.nan
    out["delta_qos_vs_full"] = out["mean_qos_hilf"] - base
    out.to_csv(out_dir / "ablation_study.csv", index=False)
    ensure_dir(out_dir / "tables")
    out.to_csv(out_dir / "tables" / "ablation_study.csv", index=False)
    try:
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        _ax(ax, "y")
        labels = [p.replace("_", "\n") for p in out["ablation"]]
        vals = 100*out["mean_qos_hilf"].to_numpy(float)
        colors = ["#228b63", "#b03a2e", "#d9d9d9", "#7bbcde", "#d18f00", "#7e57a3"][:len(vals)]
        bars = ax.bar(np.arange(len(vals)), vals, color=colors, edgecolor="#111", lw=0.55, alpha=0.88)
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        _thr(ax, cfg)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels(labels, fontsize=7.6)
        ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
        ax.set_ylim(0, 105)
        _save(fig, out_dir / "figures" / "fig12_ablation_study", cfg)
    except Exception as e:
        print(f"  (ablation figure failed: {e})", flush=True)
    return out


# ----------------------------------------------------------------------
# REVISION SENSITIVITY ANALYSES (COMNET-D-26-07429)
# ----------------------------------------------------------------------
def _eval_variant(inputs, scenarios, cfg_v, policy, extra: Dict[str, object]) -> Dict[str, object]:
    validate_config(cfg_v)
    r = _evaluate_policy_on_hilf(inputs, scenarios, cfg_v, policy)
    r.update(extra)
    return r


def _save_revision_table(out: pd.DataFrame, out_dir: Path, name: str) -> pd.DataFrame:
    ensure_dir(out_dir / "tables")
    out.to_csv(out_dir / f"{name}.csv", index=False)
    out.to_csv(out_dir / "tables" / f"{name}.csv", index=False)
    return out


def run_receiver_weight_sensitivity(inputs, scenarios, cfg, out_dir) -> pd.DataFrame:
    """Comment 4.3: robustness to the receiver-score weights (Eq. 35)."""
    base = (cfg.rx_w_aji, cfg.rx_w_cap, cfg.rx_w_ev, cfg.rx_w_soc, cfg.rx_w_queue)
    names = ("alpha", "capacity", "ev", "battery", "queue")
    sets = [("baseline", base), ("equal", (0.2,) * 5),
            ("delivery_only", (1.0, 0.0, 0.0, 0.0, 0.0)),
            ("delivery_heavy", (0.60, 0.10, 0.10, 0.10, 0.10)),
            ("energy_heavy", (0.15, 0.15, 0.30, 0.20, 0.20))]
    for k, nm in enumerate(names):
        w = list(base)
        w[k] = 0.0
        s = sum(w)
        sets.append((f"without_{nm}", tuple(x / s for x in w)))
    print("\nReceiver-weight sensitivity ...", flush=True)
    rows = []
    for label, w in sets:
        cfg_v = SimConfig(**{**cfg.__dict__, "rx_w_aji": w[0], "rx_w_cap": w[1],
                             "rx_w_ev": w[2], "rx_w_soc": w[3], "rx_w_queue": w[4]})
        r = _eval_variant(inputs, scenarios, cfg_v, POLICY_MAP["lyapunov_anchor"], {
            "weight_set": label, "w_alpha": w[0], "w_capacity": w[1],
            "w_ev": w[2], "w_battery": w[3], "w_queue": w[4]})
        rows.append(r)
        print(f"    {label:20s}: extended-outage MTR={r['mean_qos_hilf']:.4f}", flush=True)
    out = pd.DataFrame(rows)
    out["delta_vs_baseline_pp"] = 100 * (out["mean_qos_hilf"] - float(
        out.loc[out["weight_set"] == "baseline", "mean_qos_hilf"].iloc[0]))
    return _save_revision_table(out, out_dir, "receiver_weight_sensitivity")


def run_lambda_delta_sensitivity(inputs, scenarios, cfg, out_dir) -> pd.DataFrame:
    """Comment 4.3: robustness to the mode-degradation weight lambda_delta."""
    print("\nlambda_delta sensitivity ...", flush=True)
    rows = []
    for lam in (0.0, 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1):
        cfg_v = SimConfig(**{**cfg.__dict__, "lyap_lambda_delta": float(lam)})
        r = _eval_variant(inputs, scenarios, cfg_v, POLICY_MAP["lyapunov_anchor"],
                          {"lyap_lambda_delta": float(lam)})
        rows.append(r)
        print(f"    lambda_delta={lam:g}: extended-outage MTR={r['mean_qos_hilf']:.4f}", flush=True)
    return _save_revision_table(pd.DataFrame(rows), out_dir, "lambda_delta_sensitivity")


def run_reassociation_order_sensitivity(inputs, scenarios, cfg, out_dir,
                                        n_random: int = 10) -> pd.DataFrame:
    """Comment 4.4: dependence of greedy reassociation on processing order."""
    print("\nReassociation-order sensitivity ...", flush=True)
    variants = [("largest_residual", 0), ("smallest_residual", 0), ("index", 0)]
    variants += [("random", s) for s in range(1, n_random + 1)]
    rows = []
    for pol_name in ("static_anchor", "lyapunov_anchor"):
        for order, seed in variants:
            cfg_v = SimConfig(**{**cfg.__dict__, "reassoc_source_order": order,
                                 "reassoc_order_seed": int(seed)})
            r = _eval_variant(inputs, scenarios, cfg_v, POLICY_MAP[pol_name], {
                "reassoc_source_order": order, "reassoc_order_seed": int(seed)})
            rows.append(r)
        g = pd.DataFrame([x for x in rows if x["policy"] == pol_name])
        rnd = g[g["reassoc_source_order"] == "random"]["mean_qos_hilf"]
        print(f"    {pol_name:16s}: default={g.iloc[0]['mean_qos_hilf']:.4f} | "
              f"random min/max={rnd.min():.4f}/{rnd.max():.4f}", flush=True)
    out = pd.DataFrame(rows)
    base = out[out["reassoc_source_order"] == "largest_residual"].set_index("policy")["mean_qos_hilf"]
    out["delta_vs_default_pp"] = 100 * (out["mean_qos_hilf"] - out["policy"].map(base))
    return _save_revision_table(out, out_dir, "reassociation_order_sensitivity")


def run_charge_rate_sensitivity(inputs, scenarios, cfg, out_dir) -> pd.DataFrame:
    """Battery charge-power limit (C-rate) of the stationary battery."""
    print("\nBattery charge C-rate sensitivity ...", flush=True)
    rows = []
    pols = ["independent", "local_v2g_only", "static_anchor", "myopic_anchor", "lyapunov_anchor"]
    for c in (0.0, 2.0, 1.0, 0.5, 0.25):
        cfg_v = SimConfig(**{**cfg.__dict__, "batt_charge_c_rate": float(c)})
        for p in pols:
            r = _eval_variant(inputs, scenarios, cfg_v, POLICY_MAP[p], {
                "batt_charge_c_rate": float(c),
                "charge_limit_label": "unlimited" if c <= 0 else f"{c:g}C"})
            rows.append(r)
        prop = rows[-1]
        print(f"    charge limit {('unlimited' if c <= 0 else f'{c:g}C'):9s}: "
              f"proposed extended-outage MTR={prop['mean_qos_hilf']:.4f}", flush=True)
    return _save_revision_table(pd.DataFrame(rows), out_dir, "charge_rate_sensitivity")


def _anchor_placement_inputs(inputs: Dict[str, pd.DataFrame], base_model: "ClusterModel",
                             new_anchors: List[str]) -> Dict[str, pd.DataFrame]:
    """Move the three parking/EV profiles to another set of BS sites.

    Traffic is unchanged: only ``is_anchor`` is toggled (the anchor_type
    column, which feeds the traffic reconstruction, is left as in the input).
    The EV profile of the k-th most central original anchor is assigned to
    the k-th most central new anchor.
    """
    old = sorted(base_model.anchor_ids, key=lambda b: base_model.centrality.get(b, 0.0), reverse=True)
    new = sorted(new_anchors, key=lambda b: base_model.centrality.get(b, 0.0), reverse=True)
    mapping = dict(zip(new, old))
    bs = inputs["bs"].copy()
    bs["bs_id"] = bs["bs_id"].astype(str)
    bs["is_anchor"] = bs["bs_id"].map(lambda b: int(b in set(new)))
    es = inputs["ev_summary"].copy()
    es["bs_id"] = es["bs_id"].astype(str)
    parts = []
    for nb, ob in mapping.items():
        sub = es[es["bs_id"] == ob].copy()
        sub["bs_id"] = nb
        parts.append(sub)
    es_new = pd.concat(parts, ignore_index=True) if parts else es.iloc[0:0]
    out = dict(inputs)
    out["bs"] = bs
    out["ev_summary"] = es_new
    return out


def run_anchor_placement_sensitivity(inputs, scenarios, cfg, out_dir,
                                     n_random: int = 5) -> pd.DataFrame:
    """Comment 2.5: alternative placements of the three V2G anchors."""
    base_model = ClusterModel(inputs, cfg)
    k = len(base_model.anchor_ids)
    if k == 0:
        return pd.DataFrame()
    allb = list(base_model.bs_ids)
    # centrality over ALL BSs (incoming transfer feasibility)
    ranked = sorted(allb, key=lambda b: base_model.centrality.get(b, 0.0), reverse=True)
    placements = [("baseline", list(base_model.anchor_ids)),
                  ("most_central", ranked[:k]),
                  ("least_central", ranked[-k:])]
    rng = np.random.default_rng(cfg.seed + 9091)
    seen = {tuple(sorted(p)) for _, p in placements}
    tries = 0
    while len(placements) < 3 + n_random and tries < 1000:
        tries += 1
        cand = sorted(rng.choice(allb, size=k, replace=False).tolist())
        if tuple(cand) in seen:
            continue
        seen.add(tuple(cand))
        placements.append((f"random_{len(placements) - 2}", cand))
    print(f"\nAnchor-placement sensitivity ({len(placements)} placements) ...", flush=True)
    rows = []
    pols = ["independent", "local_v2g_only", "static_anchor", "lyapunov_anchor"]
    for label, anchors in placements:
        inp = inputs if label == "baseline" else _anchor_placement_inputs(inputs, base_model, anchors)
        m_chk = ClusterModel(inp, cfg)
        n_pairs = sum(1 for j in m_chk.bs_ids for i in m_chk.anchor_ids
                      if i != j and m_chk.transfer_efficiency(j, i) > 0)
        for p in pols:
            r = _eval_variant(inp, scenarios, cfg, POLICY_MAP[p], {
                "placement": label, "anchors": ",".join(sorted(anchors)),
                "n_feasible_reassociation_pairs": int(n_pairs),
                "mean_anchor_centrality": float(np.mean([base_model.centrality.get(b, 0.0)
                                                         for b in anchors]))})
            rows.append(r)
        prop = rows[-1]
        print(f"    {label:14s} {','.join(sorted(anchors)):22s}: proposed MTR="
              f"{prop['mean_qos_hilf']:.4f} | pairs={n_pairs}", flush=True)
    out = pd.DataFrame(rows)
    bo = out[out["policy"] == "independent"].set_index("placement")["mean_qos_hilf"]
    out["gain_vs_battery_only_pp"] = 100 * (out["mean_qos_hilf"] - out["placement"].map(bo))
    return _save_revision_table(out, out_dir, "anchor_placement_sensitivity")


def _make_transfer_variant(inputs: Dict[str, pd.DataFrame], variant: str) -> Dict[str, pd.DataFrame]:
    """Create transfer-feasibility variants for robustness checks."""
    inp = dict(inputs)
    tf = inputs["transfer"].copy()
    if variant == "original":
        inp["transfer"] = tf
        return inp
    if variant == "strict":
        tf["A_ji"] = np.clip(tf["A_ji"].astype(float) * 0.75, 0.0, 1.0)
    elif variant == "lenient":
        tf["A_ji"] = np.clip(tf["A_ji"].astype(float) * 1.25, 0.0, 1.0)
    elif variant == "pathloss_proxy":
        # Compact propagation proxy using distance when a full SINR model is not available:
        # A_ji decays smoothly with log-distance, keeps A_jj=1, and truncates very weak links.
        dist = inputs.get("distance", pd.DataFrame()).copy()
        if dist.empty or "distance_m" not in dist.columns:
            tf["A_ji"] = np.clip(tf["A_ji"].astype(float), 0.0, 1.0)
        else:
            dist["from_bs"] = dist["from_bs"].astype(str)
            dist["to_bs"] = dist["to_bs"].astype(str)
            dist["key"] = dist["from_bs"] + "||" + dist["to_bs"]
            dmap = dict(zip(dist["key"], dist["distance_m"].astype(float)))
            vals = []
            for _, r in tf.iterrows():
                f, t = str(r["from_bs"]), str(r["to_bs"])
                if f == t:
                    vals.append(1.0)
                    continue
                d = max(1.0, float(dmap.get(f + "||" + t, 1000.0)))
                # 1 at 50 m, about 0.45 at 500 m, near 0 at 1000 m.
                val = 1.0 - math.log10(d / 50.0) / math.log10(1000.0 / 50.0)
                vals.append(float(np.clip(val, 0.0, 1.0)))
            tf["A_ji"] = vals
    else:
        raise ValueError(f"Unknown Aji variant: {variant}")
    inp["transfer"] = tf
    return inp


def run_aji_sensitivity(inputs: Dict[str, pd.DataFrame], scenarios: pd.DataFrame,
                        cfg: SimConfig, out_dir: Path) -> pd.DataFrame:
    """Reviewer experiment: robustness to transfer-feasibility assumptions.

    This version varies both the static transfer-feasibility matrix A_ji and
    the online handover gates.  That is closer to the reviewer question:
    does the result disappear if emergency reassociation is stricter?
    """
    ensure_dir(out_dir / "figures")
    ensure_dir(out_dir / "tables")
    variants = [
        ("strict", "strict", {
            "emergency_reassoc_max_distance_m": 500.0,
            "emergency_reassoc_min_success": 0.40,
            "ho_dist_decay": 0.0015,
            "ho_load_penalty": 0.06,
        }),
        ("baseline", "original", {}),
        ("lenient", "lenient", {
            "emergency_reassoc_max_distance_m": 900.0,
            "emergency_reassoc_min_success": 0.15,
            "ho_dist_decay": 0.0007,
            "ho_load_penalty": 0.03,
        }),
        ("pathloss_proxy", "pathloss_proxy", {}),
    ]
    print(f"\nReassociation robustness over {[v[0] for v in variants]} ...", flush=True)
    rows = []
    policies = [POLICY_MAP["independent"], POLICY_MAP["local_v2g_only"],
                POLICY_MAP["static_anchor"], POLICY_MAP["lyapunov_anchor"]]
    for label, transfer_variant, cfg_overrides in variants:
        inp_v = _make_transfer_variant(inputs, transfer_variant)
        cfg_v = SimConfig(**{**cfg.__dict__, **cfg_overrides})
        validate_config(cfg_v)
        for pol in policies:
            r = _evaluate_policy_on_hilf(inp_v, scenarios, cfg_v, pol)
            r.update({
                "Aji_variant": label,
                "transfer_matrix_variant": transfer_variant,
                "emergency_reassoc_max_distance_m": cfg_v.emergency_reassoc_max_distance_m,
                "emergency_reassoc_min_success": cfg_v.emergency_reassoc_min_success,
                "ho_dist_decay": cfg_v.ho_dist_decay,
                "ho_load_penalty": cfg_v.ho_load_penalty,
            })
            rows.append(r)
            print(f"    {label:14s} | {pol.name:18s}: extended-outage MTR={r['mean_qos_hilf']:.4f} | "
                  f"migration={100*r['mean_migration_share']:.3f}%", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "aji_sensitivity.csv", index=False)
    out.to_csv(out_dir / "tables" / "aji_sensitivity.csv", index=False)

    try:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
        ax, axm = axes
        _ax(ax, "y"); _ax(axm, "y")
        variants_order = [v[0] for v in variants]
        x = np.arange(len(variants_order)); w = 0.24
        show_pols = ["independent", "static_anchor", "lyapunov_anchor"]
        for idx, pol in enumerate(show_pols):
            d = out[out["policy"] == pol].set_index("Aji_variant").reindex(variants_order)
            ax.bar(x + (idx - 1)*w, 100*d["mean_qos_hilf"], w,
                   color=_col(pol), edgecolor="#111", lw=0.45, alpha=0.86,
                   label=_short(pol))
        _thr(ax, cfg)
        ax.set_xticks(x)
        ax.set_xticklabels([v.replace("_", "\n") for v in variants_order], fontsize=8)
        ax.set_ylabel("Mean extended-outage MTR [%]", fontsize=AXIS_LABEL_FS)
        ax.set_ylim(0, 105)
        _leg(ax, loc="lower left", fontsize=7.2)
        _lab(ax, "a")

        for pol in ["static_anchor", "lyapunov_anchor"]:
            d = out[out["policy"] == pol].set_index("Aji_variant").reindex(variants_order)
            axm.plot(x, 100*d["mean_migration_share"], label=_short(pol), **_line_kw(pol))
        axm.set_xticks(x)
        axm.set_xticklabels([v.replace("_", "\n") for v in variants_order], fontsize=8)
        axm.set_ylabel("Migrated demand [%]", fontsize=AXIS_LABEL_FS)
        axm.set_ylim(bottom=0)
        _leg(axm, loc="upper left", fontsize=7.2)
        _lab(axm, "b")
        _save(fig, out_dir / "figures" / "fig13_aji_sensitivity", cfg, pad=0.55, h_pad=1.1, w_pad=0.85)
    except Exception as e:
        print(f"  (Aji sensitivity figure failed: {e})", flush=True)
    return out




def _policy_value(df: pd.DataFrame, policy: str, variant_col: str, variant: str, metric: str) -> float:
    if df is None or df.empty or metric not in df.columns:
        return float("nan")
    d = df[(df["policy"].astype(str) == policy) & (df[variant_col].astype(str) == str(variant))]
    if d.empty:
        return float("nan")
    return float(pd.to_numeric(d[metric], errors="coerce").iloc[0])


def export_reviewer_robustness_package(out_dir: Path, cfg: SimConfig,
                                       traffic: Optional[pd.DataFrame] = None,
                                       aji: Optional[pd.DataFrame] = None,
                                       v2g_part: Optional[pd.DataFrame] = None,
                                       v2g_model: Optional[pd.DataFrame] = None,
                                       milp_cert: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Create one paper-ready robustness package from options 1--4.

    Outputs:
      * reviewer_robustness_summary.csv
      * tables/reviewer_robustness_summary.csv
      * latex/tab_reviewer_robustness_summary.tex
      * figures/fig22_reviewer_robustness_summary.{pdf,png}
      * reviewer_robustness_report.md
    """
    ensure_dir(out_dir / "figures")
    ensure_dir(out_dir / "tables")
    ensure_dir(out_dir / "latex")

    rows = []

    if traffic is not None and not traffic.empty:
        for variant in ["narrow", "baseline", "wide"]:
            indep = _policy_value(traffic, "independent", "traffic_variant", variant, "mean_qos_hilf")
            stat = _policy_value(traffic, "static_anchor", "traffic_variant", variant, "mean_qos_hilf")
            prop = _policy_value(traffic, "lyapunov_anchor", "traffic_variant", variant, "mean_qos_hilf")
            rows.append({
                "dimension": "traffic_reconstruction",
                "variant": variant,
                "independent_hilf_qos_pct": 100*indep,
                "static_anchor_hilf_qos_pct": 100*stat,
                "proposed_hilf_qos_pct": 100*prop,
                "gain_vs_independent_pp": 100*(prop - indep),
                "gain_vs_static_anchor_pp": 100*(prop - stat),
                "proposed_migration_pct": 100*_policy_value(traffic, "lyapunov_anchor", "traffic_variant", variant, "mean_migration_share"),
                "proposed_cvar95_loss_pct": 100*_policy_value(traffic, "lyapunov_anchor", "traffic_variant", variant, "cvar95_loss_hilf"),
            })

    if aji is not None and not aji.empty:
        for variant in ["strict", "baseline", "lenient", "pathloss_proxy"]:
            indep = _policy_value(aji, "independent", "Aji_variant", variant, "mean_qos_hilf")
            stat = _policy_value(aji, "static_anchor", "Aji_variant", variant, "mean_qos_hilf")
            prop = _policy_value(aji, "lyapunov_anchor", "Aji_variant", variant, "mean_qos_hilf")
            rows.append({
                "dimension": "reassociation_feasibility",
                "variant": variant,
                "independent_hilf_qos_pct": 100*indep,
                "static_anchor_hilf_qos_pct": 100*stat,
                "proposed_hilf_qos_pct": 100*prop,
                "gain_vs_independent_pp": 100*(prop - indep),
                "gain_vs_static_anchor_pp": 100*(prop - stat),
                "proposed_migration_pct": 100*_policy_value(aji, "lyapunov_anchor", "Aji_variant", variant, "mean_migration_share"),
                "proposed_cvar95_loss_pct": 100*_policy_value(aji, "lyapunov_anchor", "Aji_variant", variant, "cvar95_loss_hilf"),
            })

    if v2g_model is not None and not v2g_model.empty:
        for variant in ["low_flex", "baseline", "high_flex"]:
            loc = _policy_value(v2g_model, "local_v2g_only", "variant", variant, "mean_qos_hilf")
            stat = _policy_value(v2g_model, "static_anchor", "variant", variant, "mean_qos_hilf")
            prop = _policy_value(v2g_model, "lyapunov_anchor", "variant", variant, "mean_qos_hilf")
            rows.append({
                "dimension": "v2g_model_uncertainty",
                "variant": variant,
                "independent_hilf_qos_pct": float("nan"),
                "static_anchor_hilf_qos_pct": 100*stat,
                "local_v2g_hilf_qos_pct": 100*loc,
                "proposed_hilf_qos_pct": 100*prop,
                "gain_vs_local_v2g_pp": 100*(prop - loc),
                "gain_vs_static_anchor_pp": 100*(prop - stat),
                "proposed_migration_pct": 100*_policy_value(v2g_model, "lyapunov_anchor", "variant", variant, "mean_migration_share"),
                "proposed_cvar95_loss_pct": 100*_policy_value(v2g_model, "lyapunov_anchor", "variant", variant, "cvar95_loss_hilf"),
            })

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary.to_csv(out_dir / "reviewer_robustness_summary.csv", index=False)
        summary.to_csv(out_dir / "tables" / "reviewer_robustness_summary.csv", index=False)
        try:
            # Compact LaTeX table for the manuscript; keep only the most important columns.
            cols = [c for c in ["dimension", "variant", "proposed_hilf_qos_pct",
                                "gain_vs_independent_pp", "gain_vs_static_anchor_pp",
                                "proposed_migration_pct", "proposed_cvar95_loss_pct"]
                    if c in summary.columns]
            tex = summary[cols].to_latex(index=False, escape=True,
                                         caption="Reviewer robustness summary for traffic reconstruction, reassociation feasibility, and V2G availability.",
                                         label="tab:reviewer_robustness_summary",
                                         float_format="%.2f")
            (out_dir / "latex" / "tab_reviewer_robustness_summary.tex").write_text(tex, encoding="utf-8")
        except Exception:
            pass

    # One combined paper-ready figure for the three robustness dimensions.
    try:
        fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.6))
        ax1, ax2, ax3, ax4 = axes.ravel()
        for ax in axes.ravel():
            _ax(ax, "y")

        if traffic is not None and not traffic.empty:
            order = ["narrow", "baseline", "wide"]
            x = np.arange(len(order)); w = 0.25
            for k, pol in enumerate(["independent", "static_anchor", "lyapunov_anchor"]):
                vals = [100*_policy_value(traffic, pol, "traffic_variant", v, "mean_qos_hilf") for v in order]
                ax1.bar(x + (k-1)*w, vals, w, label=_short(pol), color=_col(pol), edgecolor="#222", lw=0.4, alpha=0.85)
            _thr(ax1, cfg)
            ax1.set_xticks(x); ax1.set_xticklabels(["Narrow", "Baseline", "Wide"], fontsize=8)
            ax1.set_ylabel("Mean extended-outage MTR [%]")
            ax1.set_ylim(0, 105)
            _leg(ax1, loc="lower right", fontsize=6.8)
            _lab(ax1, "a")

        if aji is not None and not aji.empty:
            order = ["strict", "baseline", "lenient", "pathloss_proxy"]
            x = np.arange(len(order)); w = 0.25
            for k, pol in enumerate(["independent", "static_anchor", "lyapunov_anchor"]):
                vals = [100*_policy_value(aji, pol, "Aji_variant", v, "mean_qos_hilf") for v in order]
                ax2.bar(x + (k-1)*w, vals, w, label=_short(pol), color=_col(pol), edgecolor="#222", lw=0.4, alpha=0.85)
            _thr(ax2, cfg)
            ax2.set_xticks(x); ax2.set_xticklabels(["Strict", "Base", "Lenient", "Path\nloss"], fontsize=8)
            ax2.set_ylim(0, 105)
            _lab(ax2, "b")

        if v2g_model is not None and not v2g_model.empty:
            order = ["low_flex", "baseline", "high_flex"]
            x = np.arange(len(order)); w = 0.25
            for k, pol in enumerate(["local_v2g_only", "static_anchor", "lyapunov_anchor"]):
                vals = [100*_policy_value(v2g_model, pol, "variant", v, "mean_qos_hilf") for v in order]
                ax3.bar(x + (k-1)*w, vals, w, label=_short(pol), color=_col(pol), edgecolor="#222", lw=0.4, alpha=0.85)
            _thr(ax3, cfg)
            ax3.set_xticks(x); ax3.set_xticklabels(["Low", "Base", "High"], fontsize=8)
            ax3.set_ylabel("Mean extended-outage MTR [%]")
            ax3.set_ylim(0, 105)
            _leg(ax3, loc="lower right", fontsize=6.8)
            _lab(ax3, "c")

        if v2g_part is not None and not v2g_part.empty:
            for pol in ["local_v2g_only", "static_anchor", "lyapunov_anchor"]:
                d = v2g_part[v2g_part["policy"] == pol].sort_values("v2g_participation")
                if not d.empty:
                    ax4.plot(100*d["v2g_participation"], 100*d["mean_qos_hilf"], label=_short(pol), **_line_kw(pol))
            _thr(ax4, cfg)
            ax4.set_xlabel("V2G participation [%]")
            ax4.set_ylabel("Mean extended-outage MTR [%]")
            ax4.set_ylim(0, 105)
            _leg(ax4, loc="lower right", fontsize=6.8)
            _lab(ax4, "d")

        _save(fig, out_dir / "figures" / "fig22_reviewer_robustness_summary", cfg, pad=0.55, h_pad=1.1, w_pad=0.85)
    except Exception as e:
        print(f"  (reviewer robustness summary figure failed: {e})", flush=True)

    lines = [
        "# Reviewer robustness package",
        "",
        "This package groups the four reviewer-facing checks: traffic reconstruction, reassociation feasibility, V2G availability, and MILP certification.",
        "",
    ]
    if not summary.empty:
        lines += ["## Robustness summary", _table_text(summary, floatfmt=".3f"), ""]
    if milp_cert is not None and not milp_cert.empty:
        lines += ["## MILP certification", _table_text(milp_cert, floatfmt=".3f"), ""]
    (out_dir / "reviewer_robustness_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def run_reviewer_robustness_suite(inputs: Dict[str, pd.DataFrame], scenarios: pd.DataFrame,
                                  cfg: SimConfig, out_dir: Path,
                                  milp_cert: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
    """Run exactly the four priority checks requested for the paper.

    1. traffic reconstruction robustness
    2. reassociation robustness
    3. EV/V2G availability sensitivity
    4. MILP certification package, if MILP was run in the main experiment
    """
    print("\n" + "="*72, flush=True)
    print("RUNNING REVIEWER ROBUSTNESS SUITE: traffic + reassociation + V2G + MILP certification", flush=True)
    print("="*72, flush=True)
    traffic = run_traffic_reconstruction_sensitivity(inputs, scenarios, cfg, out_dir)
    aji = run_aji_sensitivity(inputs, scenarios, cfg, out_dir)
    v2g_part = run_v2g_participation_sensitivity(inputs, scenarios, cfg, out_dir)
    v2g_model = run_v2g_model_uncertainty(inputs, scenarios, cfg, out_dir)
    summary = export_reviewer_robustness_package(out_dir, cfg, traffic, aji, v2g_part, v2g_model, milp_cert)
    return {
        "traffic": traffic,
        "aji": aji,
        "v2g_participation": v2g_part,
        "v2g_model": v2g_model,
        "summary": summary,
    }


# ----------------------------------------------------------------------
def regenerate_figures_from_existing_results(
        out_dir: Path,
        cfg: SimConfig) -> None:
    """Regenerate figures from a completed run without rerunning the model.

    The routine reads the canonical CSV outputs already present in ``out_dir``
    (or its ``tables`` subdirectory), restores plotting-related configuration
    from ``run_metadata.json`` when available, and overwrites only files under
    ``out_dir/figures``.  Scenario results and solver outputs are never changed.
    """
    metadata_path = out_dir / "run_metadata.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            saved_cfg = metadata.get("config", {})
            valid_fields = set(asdict(cfg))
            for name, value in saved_cfg.items():
                if name in valid_fields:
                    setattr(cfg, name, value)
        except Exception as exc:
            raise RuntimeError(
                f"Could not read plotting configuration from {metadata_path}: {exc}"
            ) from exc
    validate_config(cfg)

    def read_csv(name: str, *, required: bool = False) -> pd.DataFrame:
        candidates = [out_dir / name, out_dir / "tables" / name]
        for path in candidates:
            if path.exists():
                try:
                    return pd.read_csv(path)
                except pd.errors.EmptyDataError:
                    if required:
                        raise ValueError(f"Required result file is empty: {path}")
                    return pd.DataFrame()
        if required:
            locations = " or ".join(str(path) for path in candidates)
            raise FileNotFoundError(
                f"Figures-only mode requires {name}; expected {locations}."
            )
        return pd.DataFrame()

    df = read_csv("scenario_results.csv", required=True)
    ps = read_csv("policy_summary.csv")
    if ps.empty:
        ps = aggregate_policy_metrics(df, cfg)
    gaps = read_csv("optimality_gap.csv")
    if gaps.empty:
        gaps = aggregate_optimality_gap(df, cfg)
    tod = read_csv("time_of_day_summary.csv")
    if tod.empty:
        tod = aggregate_time_of_day(df, cfg)
    grid = read_csv("grid_summary.csv")
    if grid.empty:
        grid = aggregate_grid(df)
    severe_gains = read_csv("outage_subset_gains.csv")
    if severe_gains.empty:
        severe_gains = aggregate_subset_gains(df, cfg)
    anchor_sweep = read_csv("anchor_count_sweep.csv")

    results = {
        "scenario_results": df,
        "scenario_timeseries": read_csv("scenario_timeseries.csv"),
        "representative_ts": read_csv("representative_ts.csv"),
        "representative_bs": read_csv("representative_bs.csv"),
        "representative_selection": read_csv("representative_selection.csv"),
    }

    print("=" * 72, flush=True)
    print(f"V2G RAN FIGURE REFRESH  {VERSION}", flush=True)
    print("=" * 72, flush=True)
    print(f"Existing results: {out_dir}", flush=True)
    generate_all(
        {}, results, ps, gaps, tod, grid, out_dir, cfg,
        anchor_sweep=anchor_sweep,
        severe_gains=severe_gains,
    )
    print(
        "Figure refresh complete. Numerical simulation and MILP outputs were "
        "not rerun or modified.",
        flush=True,
    )


def parse_args():
    p = argparse.ArgumentParser(
        description="V2G RAN Resilience one-run final paper pipeline"
    )
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--outdir", type=str, default="results_v2gran")
    p.add_argument("--n-scenarios", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dt-h", type=float, default=0.25)
    p.add_argument("--jobs", type=int, default=0,
                   help="parallel workers for online simulation and sensitivities; 0 = automatic")
    p.add_argument("--quick", action="store_true", help="60 scenarios, fast")
    p.add_argument("--synth", action="store_true", help="use built-in synthetic dataset")
    p.add_argument("--no-milp", action="store_true", help="skip the offline MILP benchmark")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument(
        "--figures-only",
        action="store_true",
        help=(
            "regenerate figures from CSV files in --outdir without rerunning "
            "scenarios, sensitivities, or the MILP"
        ),
    )
    p.add_argument("--skip-tests", action="store_true")
    p.add_argument("--png-only", action="store_true")
    p.add_argument("--milp-time-limit", type=float, default=300.0,
                   help="per-scenario Gurobi time limit in seconds")
    p.add_argument("--milp-mip-gap", type=float, default=1.0e-6,
                   help="requested relative Gurobi MIP gap")
    p.add_argument("--gap-numerical-tol", type=float, default=1.0e-5,
                   help="numerical tolerance used to clip solver-scale certified MTR-gap noise")
    p.add_argument("--milp-cert-feas-tol", type=float, default=1.0e-5,
                   help="post-solve feasibility/bound-residual tolerance used by the certified MILP audit")
    p.add_argument("--milp-cert-int-tol", type=float, default=1.0e-5,
                   help="post-solve integrality-residual tolerance used by the certified MILP audit")
    p.add_argument("--gurobi-threads", type=int, default=0,
                   help="Gurobi threads per scenario; 0 lets Gurobi choose")
    p.add_argument("--gurobi-output", action="store_true",
                   help="show Gurobi progress logs")
    p.add_argument("--weighted-milp-objective", action="store_true",
                   help="use the legacy weighted MILP objective instead of the default lexicographic service-first objective")
    p.add_argument("--milp-jobs", type=int, default=0,
                   help="parallel Gurobi scenario workers; 0 = automatic (falls back to serial if a parallel solve fails)")
    p.add_argument("--non-strict-energy", action="store_true",
                   help="allow numerical energy shortage to scale service instead of raising")
    p.add_argument("--synthetic-battery-autonomy-h", type=float, default=1.6,
                   help="physical backup autonomy used only to size the built-in synthetic batteries")
    p.add_argument("--quick-milp", action="store_true",
                   help="cap MILP horizon at 16 steps (4 h when dt=0.25 h) for rapid experiments")
    p.add_argument("--ev-penetration", type=float, default=1.0)
    p.add_argument("--battery-scale", type=float, default=1.0,
                   help="global multiplier applied to all BS backup-battery capacities; used for autonomy sensitivity")
    p.add_argument("--v2g-participation", type=float, default=0.30,
                   help="share of parked EVs that are bidirectional/enrolled for V2G [0,1]")
    p.add_argument("--ev-required-soc", type=float, default=0.40,
                   help="driver-reserved minimum SoC at departure for V2G participants")
    p.add_argument("--ev-arrival-soc-mean", type=float, default=0.60,
                   help="mean current/arrival SoC of connected EVs")
    p.add_argument("--ev-arrival-soc-std", type=float, default=0.10,
                   help="standard deviation of connected-EV SoC")
    p.add_argument("--ev-demand-conditioning", type=float, default=-0.45,
                   help="mean-preserving exponential tilt of expected parked-EV counts versus standardized cluster demand; not a correlation coefficient")
    p.add_argument("--ev-battery-capacity-kwh", type=float, default=40.0,
                   help="representative EV battery capacity used by the aggregate flexibility model")
    p.add_argument("--v2g-recharge-target-soc", type=float, default=0.80,
                   help="maximum BS backup-battery SoC targeted by opportunistic V2G recharge")
    p.add_argument("--disable-v2g-recharge", action="store_true",
                   help="disable opportunistic V2G recharge; EVs only support instantaneous BS load")
    p.add_argument("--batt-charge-c-rate", type=float, default=1.0,
                   help="maximum stationary-battery charge rate in C (kW per kWh); 0 = unlimited (v4.3 behaviour)")
    p.add_argument("--batt-discharge-c-rate", type=float, default=1.0,
                   help="maximum stationary-battery discharge rate in C; 0 = unlimited (v4.3 behaviour)")
    p.add_argument("--lyap-lambda-delta", type=float, default=1.0e-3,
                   help="mode-degradation weight lambda_delta in the controller mode score")
    p.add_argument("--reassoc-source-order", type=str, default="largest_residual",
                   choices=["largest_residual", "smallest_residual", "index", "random"],
                   help="order in which greedy reassociation processes source cells")
    p.add_argument("--audit-tol", type=float, default=1.0e-7,
                   help="absolute tolerance of the online constraint audit")
    p.add_argument("--single-run", action="store_true",
                   help="run one pipeline pass into --outdir (v4.3 behaviour) instead of the "
                        "default revision package (pass A + pass B + FOR_REVIEW)")
    p.add_argument("--no-revision-sensitivity", dest="revision_sensitivity",
                   action="store_false", default=True,
                   help="skip the revision analyses (receiver weights, lambda_delta, reassociation order, charge C-rate, anchor placement)")
    p.add_argument("--p-static-frac", type=float, default=0.55,
                   help="representative static fraction of BS full-load power in the reduced-order affine model; not a Turin-site calibration")
    p.add_argument("--emergency-reassoc-min-success", type=float, default=0.25,
                   help="minimum Aji*handover success required to re-associate demand from an offline source cell")
    p.add_argument("--emergency-reassoc-max-distance-m", type=float, default=750.0,
                   help="maximum source-receiver distance for emergency reassociation from an offline source cell")
    p.add_argument("--critical-slice-fraction", type=float, default=1.00,
                   help="fraction of each BS traffic demand treated as resilience-critical slice [0,1]; default 1.0 reproduces full-demand paper results")
    p.add_argument("--traffic-reference-bs", type=str, default="BS01",
                   help="measured BS id used as the temporal reference when reconstructing missing BS traffic profiles")
    p.add_argument("--measured-traffic-bs", type=str, default="BS01",
                   help="comma-separated BS ids with truly measured traffic; default assumes only BS01 is measured")
    p.add_argument("--disable-reference-traffic-fill", action="store_true",
                   help="fail if any BS traffic profile is missing instead of reconstructing it from the measured reference")
    p.add_argument("--traffic-site-scale-min", type=float, default=0.70,
                   help="minimum site-intensity scale for reconstructed traffic profiles")
    p.add_argument("--traffic-site-scale-max", type=float, default=1.35,
                   help="maximum site-intensity scale for reconstructed traffic profiles")
    p.add_argument("--traffic-context-variation", type=float, default=0.12,
                   help="deterministic site-level variation around urban-context traffic scaling")
    p.add_argument("--traffic-context-shape-strength", type=float, default=0.55,
                   help="strength of context-specific diurnal reshaping for reconstructed missing BS traffic")
    p.add_argument("--rx-ev-reference-kwh", type=float, default=50.0,
                   help="reference EV energy used to normalise the dynamic receiver score")
    p.add_argument("--lyap-budget-horizon-h", type=float, default=6.0,
                   help="online Lyapunov battery-rationing horizon in hours; used by fixed_autonomy and fixed rules")
    p.add_argument("--lyap-budget-rule", type=str, default="fixed_autonomy",
                   choices=["fixed_autonomy", "conditional_quantile", "conditional_mean", "fixed"],
                   help="online DPP energy-budget rule; fixed_autonomy is distribution-free and used for reviewer-proof headline runs")
    p.add_argument("--lyap-residual-quantile", type=float, default=0.80,
                   help="conditional residual-duration quantile used by --lyap-budget-rule conditional_quantile")
    p.add_argument("--lyap-prior-sample-size", type=int, default=20000,
                   help="prior-only duration sample size used to estimate online conditional residual horizons")
    p.add_argument("--lyap-prior-duration-scale", type=float, default=1.00,
                   help="multiplicative misspecification factor for prior-based Lyapunov duration samples")
    p.add_argument("--representative-hilf-quantile", type=float, default=0.75,
                   help="fallback extended-outage duration quantile used only when a median-MTR injected-stress example cannot be selected")
    p.add_argument("--heatmap-vmin", type=float, default=0.0,
                   help="minimum MTR percent shown in sensitivity heatmaps; default 0 avoids hiding severe collapses")
    p.add_argument("--heatmap-vmax", type=float, default=100.0,
                   help="maximum MTR percent shown in sensitivity heatmaps")
    p.add_argument("--policies", type=str, default=None,
                   help="comma-separated policy names")
    p.add_argument("--v-sweep", action="store_true",
                   help="run the Lyapunov V tradeoff sweep (adds fig09)")
    p.add_argument("--horizon-sweep", action="store_true",
                   help="run fixed online Lyapunov horizon sensitivity (adds fig16)")
    p.add_argument("--anchor-sweep", action="store_true",
                   help="run the anchor-count sensitivity sweep (adds fig10)")
    p.add_argument("--p-static-sweep", action="store_true",
                   help="run P_static_frac sensitivity over {0.40, 0.55, 0.70} (adds fig11)")
    p.add_argument("--battery-autonomy-sweep", action="store_true",
                   help="run backup-battery autonomy sensitivity over {0.50, 0.75, 1.00, 1.25, 1.50} (adds fig17)")
    p.add_argument("--traffic-reconstruction-sweep", action="store_true",
                   help="run robustness check for reconstructed missing-BS traffic profiles (adds fig18)")
    p.add_argument("--v2g-participation-sweep", action="store_true",
                   help="run V2G participation sensitivity over {0.10, 0.20, 0.30, 0.50, 0.80, 1.00} (adds fig14)")
    p.add_argument("--v2g-model-sensitivity", action="store_true",
                   help="run robustness check for EV SoC, driver reserve, demand conditioning, and overdispersion assumptions (adds fig19)")
    p.add_argument("--prior-misspecification-sweep", action="store_true",
                   help="run outage-duration prior misspecification sensitivity for prior-based Lyapunov variants (adds fig20)")
    p.add_argument("--baseline-threshold-tuning", action="store_true",
                   help="run tuned-threshold sensitivity for simple battery baselines (adds fig21)")
    p.add_argument("--critical-slice-sweep", action="store_true",
                   help="run resilience-critical traffic-slice sensitivity over {0.20, 0.30, 0.50, 0.80, 1.00} (adds fig15)")
    p.add_argument("--ablation", action="store_true",
                   help="run controller ablation study (adds fig12)")
    p.add_argument("--aji-sensitivity", action="store_true",
                   help="run transfer-feasibility robustness experiment (adds fig13)")
    p.add_argument("--save-all-ts", action="store_true", default=True,
                   help="export all online per-step time series and use them for extended-outage uncertainty bands")
    p.add_argument("--all-extras", action="store_true",
                   help="run all extra experiments: v-sweep, horizon-sweep, anchor-sweep, p-static, battery autonomy, traffic reconstruction, V2G participation/model, prior misspecification, tuned baselines, critical-slice, ablation, Aji sensitivity")
    p.add_argument(
        "--paper-sensitivity",
        action="store_true",
        default=True,
        help=(
            "run the full sensitivity protocol declared in the Case Study "
            "(enabled by default in this final build): "
            "traffic reconstruction, static-power share, battery capacity, "
            "V2G participation/flexibility, reassociation feasibility, "
            "controller V and pacing horizon, baseline thresholds, anchor count, and controller "
            "ablation; export all "
            "results to tables/ plus paper-ready CSV and LaTeX tables"
        ),
    )
    p.add_argument(
        "--no-paper-sensitivity",
        dest="paper_sensitivity",
        action="store_false",
        help="development-only: skip the final sensitivity package",
    )
    p.add_argument("--reviewer-robustness", action="store_true",
                   help="run the four priority reviewer checks: traffic reconstruction, reassociation, V2G availability, and MILP certification package")
    return p.parse_args()



# ======================================================================
# ===  ONE-COMMAND REVISION PACKAGE (v4.4)
# ======================================================================
# Default behaviour of the script (without --single-run):
#   Pass A  run_A_no_power_limits/  online policies with the v4.3 setting
#           (no battery C-rate limits, no MILP).  Reference for how large the
#           battery charge rates were in the submitted results.
#   Pass B  run_B_main/             complete revision run: unit tests, all
#           policies, MILP, every sensitivity, revision analyses, figures.
#   FOR_REVIEW/ + FOR_REVIEW.zip    everything needed to check the run.
# ----------------------------------------------------------------------

class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except Exception:
                pass
        return len(data)

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


def _run_pass(label: str, args_pass: argparse.Namespace, log_path: Path) -> Dict[str, object]:
    import traceback
    ensure_dir(log_path.parent)
    t0 = time.time()
    status, err = "ok", ""
    old_out, old_err = sys.stdout, sys.stderr
    with open(log_path, "w", encoding="utf-8") as fh:
        sys.stdout = _Tee(old_out, fh)
        sys.stderr = _Tee(old_err, fh)
        try:
            print(f"\n##### {label} | outdir={args_pass.outdir} | "
                  f"{datetime.now().isoformat(timespec='seconds')}", flush=True)
            run_pipeline(args_pass)
        except BaseException as exc:          # keep going to build FOR_REVIEW
            status = "failed"
            err = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            print(f"\n!!!!! {label} FAILED:\n{err}", flush=True)
            if isinstance(exc, KeyboardInterrupt):
                status = "interrupted"
        finally:
            sys.stdout.flush(); sys.stderr.flush()
            sys.stdout, sys.stderr = old_out, old_err
    return {"pass": label, "status": status, "wall_time_min": (time.time() - t0) / 60.0,
            "outdir": str(args_pass.outdir), "log": str(log_path), "error": err}


def _md_table(df: pd.DataFrame, cols: Optional[List[str]] = None, digits: int = 3) -> str:
    if df is None or df.empty:
        return "_(not available)_\n"
    d = df[[c for c in (cols or list(df.columns)) if c in df.columns]].copy()
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            return "" if not np.isfinite(x) else f"{x:.{digits}f}"
        return str(x)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |",
             "|" + "---|" * len(d.columns)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in r.values) + " |")
    return "\n".join(lines) + "\n"


def _read_csv_safe(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def _review_figures(dir_a: Path, dir_b: Path, fig_dir: Path) -> List[str]:
    """Small diagnostic figures for the revision analyses."""
    made: List[str] = []
    if not _HAVE_MPL:
        return made
    ensure_dir(fig_dir)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(fig_dir / f"{name}.png", dpi=300)
        fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        made.append(f"{name}.png")

    # R1: proposed MTR per revision sensitivity
    specs = [
        ("charge_rate_sensitivity.csv", "charge_limit_label", "Battery charge limit"),
        ("receiver_weight_sensitivity.csv", "weight_set", "Receiver-score weights"),
        ("lambda_delta_sensitivity.csv", "lyap_lambda_delta", "lambda_delta"),
        ("anchor_placement_sensitivity.csv", "placement", "Anchor placement"),
    ]
    for fname, col, title in specs:
        d = _read_csv_safe(dir_b / fname)
        if d.empty or col not in d.columns:
            continue
        try:
            pols = [p for p in POLICY_ORDER if p in set(d["policy"])]
            variants = list(dict.fromkeys(d[col].astype(str)))
            fig, ax = plt.subplots(figsize=(max(6.0, 0.75 * len(variants) + 2), 3.6))
            w = 0.8 / max(1, len(pols))
            x = np.arange(len(variants))
            for k, p in enumerate(pols):
                g = d[d["policy"] == p].copy()
                g[col] = g[col].astype(str)
                g = g.set_index(col).reindex(variants)
                ax.bar(x + (k - (len(pols) - 1) / 2) * w, 100 * g["mean_qos_hilf"], w,
                       label=POLICY_LABELS.get(p, p), color=_col(p))
            ax.set_xticks(x)
            ax.set_xticklabels(variants, rotation=30, ha="right", fontsize=8)
            ax.set_ylabel("Mean extended-outage MTR [%]")
            ax.set_title(title, fontsize=10)
            ax.legend(fontsize=7)
            save(fig, "rev_" + fname.replace(".csv", ""))
        except Exception as exc:
            print(f"  (review figure {fname} failed: {exc})", flush=True)

    # reassociation order: default vs random spread
    d = _read_csv_safe(dir_b / "reassociation_order_sensitivity.csv")
    if not d.empty:
        try:
            fig, ax = plt.subplots(figsize=(6.0, 3.4))
            for k, p in enumerate(["static_anchor", "lyapunov_anchor"]):
                g = d[d["policy"] == p]
                rnd = g[g["reassoc_source_order"] == "random"]["mean_qos_hilf"] * 100
                ax.scatter(np.full(len(rnd), k) + np.linspace(-0.12, 0.12, len(rnd)), rnd,
                           s=14, color=_col(p), alpha=0.6, label=f"{POLICY_LABELS.get(p, p)} random")
                for o, mk in [("largest_residual", "D"), ("smallest_residual", "v"), ("index", "s")]:
                    v = g[g["reassoc_source_order"] == o]["mean_qos_hilf"] * 100
                    if len(v):
                        ax.scatter([k + 0.3], v, marker=mk, color="black", s=26,
                                   label=o if k == 0 else None)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Static anchors", "Proposed"])
            ax.set_ylabel("Mean extended-outage MTR [%]")
            ax.set_title("Greedy reassociation: source processing order", fontsize=10)
            ax.legend(fontsize=7)
            save(fig, "rev_reassociation_order")
        except Exception as exc:
            print(f"  (review figure order failed: {exc})", flush=True)

    # MTR distribution per scenario class (regular vs injected stress)
    bsr = _read_csv_safe(dir_b / "scenario_results.csv")
    if not bsr.empty:
        try:
            bsr["scenario_class"] = _scenario_class_series(bsr)
            classes = ["regular_short", "regular_extended", "injected_stress"]
            pols = [p for p in POLICY_ORDER if p in set(bsr["policy"])]
            fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), sharey=True)
            for ax, c in zip(axes, classes):
                g = bsr[bsr["scenario_class"] == c]
                data = [100 * g[g["policy"] == p]["qos"].dropna().to_numpy(float) for p in pols]
                bp = ax.boxplot(data, patch_artist=True, showmeans=True, widths=0.6)
                for patch, p in zip(bp["boxes"], pols):
                    patch.set_facecolor(_col(p)); patch.set_alpha(0.55)
                ax.set_xticks(range(1, len(pols) + 1))
                ax.set_xticklabels([POLICY_SHORT.get(p, p) for p in pols], rotation=35,
                                   ha="right", fontsize=7)
                ax.set_title(f"{c} (n={g['scenario_index'].nunique()})", fontsize=9)
            axes[0].set_ylabel("Scenario MTR [%]")
            save(fig, "rev_mtr_by_scenario_class")
        except Exception as exc:
            print(f"  (review figure class failed: {exc})", flush=True)

    # gap by certification subset (proposed)
    d = _read_csv_safe(dir_b / "gap_by_certification_subset.csv")
    if not d.empty:
        try:
            g = d[d["policy"] == "lyapunov_anchor"]
            fig, ax = plt.subplots(figsize=(7.0, 3.4))
            x = np.arange(len(g))
            ax.bar(x - 0.27, g["exact_gap_mean_pp"], 0.27, label="exact gap (certified only)")
            ax.bar(x, g["gap_to_incumbent_mean_pp"], 0.27, label="gap to MILP incumbent")
            ax.bar(x + 0.27, g["gap_upper_bound_mean_pp"], 0.27, label="gap to MILP upper bound")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{s}\n(n={n}, cert={c})" for s, n, c in
                                zip(g["subset"], g["n_scenarios"], g["n_certified"])],
                               fontsize=7)
            ax.set_ylabel("MTR gap [pp]")
            ax.set_title("Proposed controller vs full-information benchmark", fontsize=10)
            ax.legend(fontsize=7)
            save(fig, "rev_gap_by_certification_subset")
        except Exception as exc:
            print(f"  (review figure gap failed: {exc})", flush=True)

    # charge-rate distributions, pass A vs pass B
    a = _read_csv_safe(dir_a / "scenario_results.csv")
    b = _read_csv_safe(dir_b / "scenario_results.csv")
    if not a.empty and not b.empty and "max_battery_charge_c_rate" in a.columns:
        try:
            fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
            for ax, dd, ttl in [(axes[0], a, "Pass A: no power limits (v4.3)"),
                                (axes[1], b, "Pass B: with C-rate limits")]:
                for p in ["local_v2g_only", "static_anchor", "myopic_anchor", "lyapunov_anchor"]:
                    v = dd[dd["policy"] == p]["max_battery_charge_c_rate"].dropna()
                    v = v[v > 0]
                    if len(v):
                        ax.hist(v, bins=30, histtype="step", color=_col(p),
                                label=POLICY_LABELS.get(p, p))
                ax.set_xlabel("Max. charge rate per scenario [C]")
                ax.set_title(ttl, fontsize=9)
            axes[0].set_ylabel("Scenarios")
            axes[0].legend(fontsize=7)
            save(fig, "rev_charge_c_rate_passA_vs_passB")
        except Exception as exc:
            print(f"  (review figure C-rate failed: {exc})", flush=True)

    # MTR per scenario: pass A vs pass B (effect of the power limits)
    if not a.empty and not b.empty:
        try:
            m = a.merge(b, on=["scenario_index", "policy"], suffixes=("_A", "_B"))
            m = m[m["policy"] == "lyapunov_anchor"]
            if not m.empty:
                fig, ax = plt.subplots(figsize=(4.2, 4.0))
                ax.scatter(100 * m["qos_A"], 100 * m["qos_B"], s=8, alpha=0.6,
                           color=_col("lyapunov_anchor"))
                ax.plot([0, 100], [0, 100], color="black", lw=0.7)
                ax.set_xlabel("Proposed MTR, no limits [%]")
                ax.set_ylabel("Proposed MTR, with limits [%]")
                ax.set_title("Effect of battery power limits", fontsize=9)
                save(fig, "rev_mtr_passA_vs_passB")
        except Exception as exc:
            print(f"  (review figure A-vs-B failed: {exc})", flush=True)
    return made


def build_for_review(top: Path, dir_a: Path, dir_b: Path, passes: List[Dict[str, object]],
                     args: argparse.Namespace) -> Path:
    import hashlib as _hl
    review = top / "FOR_REVIEW"
    if review.exists():
        shutil.rmtree(review)
    ensure_dir(review)

    # 1) logs and the exact script used
    ensure_dir(review / "logs")
    for p in passes:
        lp = Path(p["log"])
        if lp.exists():
            shutil.copy2(lp, review / "logs" / lp.name)
    script = Path(__file__).resolve()
    shutil.copy2(script, review / script.name)
    sha = _hl.sha256(script.read_bytes()).hexdigest()

    # 2) pass B: everything except PDFs, archives and synthetic data
    rb = ensure_dir(review / "run_B_main")
    if dir_b.exists():
        for p in dir_b.iterdir():
            if p.name in {"_previous_runs", "_synth_data"} or p.suffix.lower() == ".zip":
                continue
            if p.is_file():
                shutil.copy2(p, rb / p.name)
            elif p.is_dir():
                shutil.copytree(p, rb / p.name,
                                ignore=shutil.ignore_patterns("*.pdf"))
    # 3) pass A: the files needed for the comparison
    ra = ensure_dir(review / "run_A_no_power_limits")
    for name in ["policy_summary.csv", "policy_subset_summary.csv", "scenario_results.csv",
                 "battery_rate_summary.csv", "constraint_audit_summary.csv",
                 "wilcoxon_details.csv", "run_metadata.json", "summary_report.md"]:
        if (dir_a / name).exists():
            shutil.copy2(dir_a / name, ra / name)

    # 4) A-vs-B comparison table
    psa = _read_csv_safe(dir_a / "policy_summary.csv")
    psb = _read_csv_safe(dir_b / "policy_summary.csv")
    cmp_tab = pd.DataFrame()
    if not psa.empty and not psb.empty:
        keep = ["policy", "mean_qos", "mean_qos_hilf", "p10_qos_hilf",
                "mean_worst_bs_mtr_hilf", "mean_v2g_kwh_hilf"]
        cmp_tab = psa[[c for c in keep if c in psa.columns]].merge(
            psb[[c for c in keep if c in psb.columns]], on="policy",
            suffixes=("_A_nolimit", "_B_main"), how="outer")
        for c in ["mean_qos", "mean_qos_hilf", "p10_qos_hilf"]:
            if f"{c}_A_nolimit" in cmp_tab and f"{c}_B_main" in cmp_tab:
                cmp_tab[f"delta_{c}_pp"] = 100 * (cmp_tab[f"{c}_B_main"] - cmp_tab[f"{c}_A_nolimit"])
        cmp_tab.to_csv(review / "comparison_passA_vs_passB.csv", index=False)

    # 5) diagnostic figures
    made = _review_figures(dir_a, dir_b, review / "review_figures")

    # 6) summary
    def log_grep(path: str, key: str) -> List[str]:
        try:
            return [ln.rstrip() for ln in open(path, encoding="utf-8", errors="ignore") if key in ln]
        except Exception:
            return []
    lines = ["# FOR_REVIEW — automatic summary", "",
             f"- created: {datetime.now().isoformat(timespec='seconds')}",
             f"- script: `{script.name}`  version `{VERSION}`  sha256 `{sha[:16]}…`",
             f"- python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__}"
             + (f" | gurobi {'.'.join(map(str, gp.gurobi.version()))}" if _HAVE_GUROBI else " | gurobi: not available"),
             f"- command line: `{' '.join(sys.argv)}`", "", "## Passes", ""]
    lines.append(_md_table(pd.DataFrame(passes)[["pass", "status", "wall_time_min", "outdir"]], digits=1))
    for p in passes:
        if p["status"] != "ok":
            lines += [f"### Error in {p['pass']}", "```", str(p["error"])[-4000:], "```", ""]
    tests = [ln for p in passes for ln in log_grep(p["log"], "Tests:")]
    fails = [ln for p in passes for ln in log_grep(p["log"], "FAIL ")]
    lines += ["## Unit tests", "", *(f"- `{t.strip()}`" for t in tests),
              *(f"- `{f.strip()}`" for f in fails), ""]
    lines += ["## Scenario composition (pass B)", "",
              _md_table(_read_csv_safe(dir_b / "scenario_composition.csv"), digits=2),
              "## Results by scenario class (pass B, MTR %)", "",
              _md_table(_read_csv_safe(dir_b / "results_by_scenario_class.csv"),
                        ["policy", "regular_all_n", "regular_all_mean_mtr_pct",
                         "regular_extended_n", "regular_extended_mean_mtr_pct",
                         "regular_extended_p10_mtr_pct", "regular_extended_gain_vs_battery_only_pp",
                         "injected_stress_n", "injected_stress_mean_mtr_pct",
                         "injected_stress_p10_mtr_pct", "injected_stress_gain_vs_battery_only_pp"], 2)]
    lines += ["## Main results (pass B)", "",
              _md_table(psb, ["policy", "n", "mean_qos", "mean_qos_hilf", "p10_qos_hilf",
                              "mean_worst_bs_mtr_hilf", "mean_v2g_kwh_hilf",
                              "mean_migration_share_hilf", "wilcoxon_hilf_pval",
                              "wilcoxon_hilf_n_pairs", "wilcoxon_hilf_n_zero_removed"], 4)]
    lines += ["## Pass A (no power limits) vs pass B", "", _md_table(cmp_tab, digits=4)]
    br_a = _read_csv_safe(dir_a / "battery_rate_summary.csv")
    br_b = _read_csv_safe(dir_b / "battery_rate_summary.csv")
    lines += ["## Battery C-rates", "", "Pass A:", "", _md_table(br_a), "Pass B:", "", _md_table(br_b)]
    ca = _read_csv_safe(dir_b / "constraint_audit_summary.csv")
    if not ca.empty:
        tot = ca.groupby("policy", as_index=False)[["n_checks", "n_violations"]].sum()
        worst = ca.sort_values("max_violation", ascending=False).head(10)
        lines += ["## Constraint audit (pass B)", "", _md_table(tot),
                  "Largest residuals:", "", _md_table(worst, ["policy", "constraint_class",
                                                               "n_violations", "max_violation"], 10)]
    lines += ["## MILP", "",
              _md_table(_read_csv_safe(dir_b / "milp_certification_by_subset.csv"),
                        ["subset", "n_milp_scenarios", "n_certified", "n_optimal_status",
                         "n_time_limited_or_nonoptimal", "median_duration_h"]),
              _md_table(_read_csv_safe(dir_b / "gap_by_certification_subset.csv").query(
                  "policy == 'lyapunov_anchor'") if not _read_csv_safe(
                  dir_b / "gap_by_certification_subset.csv").empty else pd.DataFrame(),
                        ["subset", "n_scenarios", "n_certified", "n_primary_objective_certified",
                         "policy_mean_mtr_pct", "milp_incumbent_mean_mtr_pct",
                         "milp_upper_bound_mean_mtr_pct", "exact_gap_mean_pp",
                         "gap_to_incumbent_mean_pp", "gap_upper_bound_mean_pp",
                         "gap_upper_bound_max_pp"])]
    lines += ["## Revision sensitivities (proposed controller, extended outages)", ""]
    for fname, col in [("charge_rate_sensitivity.csv", "charge_limit_label"),
                       ("receiver_weight_sensitivity.csv", "weight_set"),
                       ("lambda_delta_sensitivity.csv", "lyap_lambda_delta"),
                       ("reassociation_order_sensitivity.csv", "reassoc_source_order"),
                       ("anchor_placement_sensitivity.csv", "placement")]:
        d = _read_csv_safe(dir_b / fname)
        if d.empty:
            continue
        d = d[d["policy"] == "lyapunov_anchor"]
        extra = [c for c in ["reassoc_order_seed", "anchors", "audit_total_violations"] if c in d.columns]
        lines += [f"### {fname}", "", _md_table(d, [col, *extra, "mean_qos_hilf",
                                                   "mean_qos_hilf_ci_lo", "mean_qos_hilf_ci_hi",
                                                   "p10_qos_hilf"], 4)]
    lines += ["## Review figures", "", *(f"- review_figures/{m}" for m in made), "",
              "All paper figures (PNG) are in run_B_main/figures/.", ""]
    (review / "REVIEW_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")

    # 7) zip
    zip_path = top / "FOR_REVIEW.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in review.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(top))
    return zip_path


def run_revision_package(args: argparse.Namespace) -> None:
    from copy import copy as _copy
    top = ensure_dir(Path(args.outdir).expanduser().resolve())
    for old in ("FOR_REVIEW", "FOR_REVIEW.zip"):
        p = top / old
        if p.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            dst = ensure_dir(top / "_previous_runs" / stamp)
            shutil.move(str(p), str(dst / old))
    dir_a = top / "run_A_no_power_limits"
    dir_b = top / "run_B_main"
    t0 = time.time()
    print("=" * 72, flush=True)
    print(f"REVISION PACKAGE {VERSION}: pass A (no power limits, online only) -> "
          f"pass B (full run) -> FOR_REVIEW", flush=True)
    print("Keep this terminal open and the computer awake until the final line "
          "'SEND THIS FILE FOR REVIEW' appears.\nClosing the editor or terminal "
          "stops the run; every run starts from scratch.", flush=True)
    print("=" * 72, flush=True)

    a = _copy(args)
    a.outdir = str(dir_a)
    a.batt_charge_c_rate = 0.0
    a.batt_discharge_c_rate = 0.0
    a.no_milp = True
    a.no_figures = True
    a.paper_sensitivity = False
    a.revision_sensitivity = False
    a.reviewer_robustness = False
    a.skip_tests = True
    for flag in ["v_sweep", "horizon_sweep", "anchor_sweep", "p_static_sweep",
                 "battery_autonomy_sweep", "traffic_reconstruction_sweep",
                 "v2g_participation_sweep", "v2g_model_sensitivity",
                 "prior_misspecification_sweep", "baseline_threshold_tuning",
                 "critical_slice_sweep", "ablation", "aji_sensitivity", "all_extras"]:
        setattr(a, flag, False)
    b = _copy(args)
    b.outdir = str(dir_b)

    passes = [_run_pass("PASS A: no battery power limits (v4.3 setting), online only",
                        a, top / "logs" / "passA.log")]
    passes.append(_run_pass("PASS B: full revision run", b, top / "logs" / "passB.log"))
    print("\nBuilding FOR_REVIEW ...", flush=True)
    zip_path = build_for_review(top, dir_a, dir_b, passes, args)
    print("=" * 72, flush=True)
    for p in passes:
        print(f"  {p['pass']}: {p['status']} ({p['wall_time_min']:.1f} min)", flush=True)
    print(f"  Total wall time: {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"  SEND THIS FILE FOR REVIEW: {zip_path}", flush=True)
    print("=" * 72, flush=True)


def main():
    # Audit-only launcher. The simulation and validator are unchanged.
    args = parse_args()
    args.single_run = args.no_milp = args.no_figures = True
    args.figures_only = args.paper_sensitivity = args.revision_sensitivity = False
    args.skip_tests = False
    args.policies = ",".join(n for n in DEFAULT_POLICY_SET if n != "milp_clairvoyant")
    for flag in ("all_extras", "reviewer_robustness", "v_sweep", "horizon_sweep",
                 "anchor_sweep", "p_static_sweep", "battery_autonomy_sweep",
                 "traffic_reconstruction_sweep", "v2g_participation_sweep",
                 "v2g_model_sensitivity", "prior_misspecification_sweep",
                 "baseline_threshold_tuning", "critical_slice_sweep", "ablation",
                 "aji_sensitivity"):
        setattr(args, flag, False)
    if args.jobs <= 0:
        hw = detect_hardware()
        args.jobs = max(1, min(8, hw["logical"] - 1, int(hw["ram_gb"] / 0.75)))
    if args.outdir == "results_v2gran":
        args.outdir = "results_audit_v441"
    out = Path(args.outdir).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        out = out.with_name(out.name + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    ensure_dir(out)
    args.outdir = str(out)
    print(f"AUDIT ONLY | workers={args.jobs} | output={out}", flush=True)
    started = datetime.now(timezone.utc).isoformat()
    clock = time.perf_counter()
    run = _run_pass("AUDIT_ONLY", args, out / "audit_run.log")
    summary = {"status": run["status"], "started_utc": started,
               "finished_utc": datetime.now(timezone.utc).isoformat(),
               "pipeline_wall_time_s": time.perf_counter() - clock,
               "workers": int(args.jobs), "seed": int(args.seed),
               "synthetic": bool(args.synth),
               "requested_scenarios": 60 if args.quick else int(args.n_scenarios),
               "milp_executed": False, "sensitivity_sweeps_executed": False,
               "error": run["error"]}
    if run["status"] == "ok":
        try:
            audit = pd.read_csv(out / "constraint_audit_summary.csv")
            results = pd.read_csv(out / "scenario_results.csv")
            expected = set(args.policies.split(","))
            n = summary["requested_scenarios"]
            classes = set(ClusterSimulator.AUDIT_CLASSES)
            if (set(results["policy"]) != expected or len(results) != n * len(expected)
                    or results.duplicated(["policy", "scenario_index"]).any()
                    or not results.groupby("policy")["scenario_index"].nunique().eq(n).all()):
                raise RuntimeError("Incomplete or duplicate online policy/scenario results")
            if (set(audit["policy"]) != expected or set(audit["constraint_class"]) != classes
                    or len(audit) != len(expected)*len(classes)
                    or audit.duplicated(["policy", "constraint_class"]).any()
                    or not audit["n_scenarios"].eq(n).all()):
                raise RuntimeError("Incomplete constraint audit summary")
            if not np.isfinite(audit[["n_checks", "n_violations", "max_violation"]].to_numpy(dtype=float)).all():
                raise RuntimeError("Non-finite audit output")
            summary.update({"completed_policy_scenarios": int(len(results)),
                            "constraint_classes": len(classes),
                            "constraint_checks": int(audit["n_checks"].sum()),
                            "constraint_violations": int(audit["n_violations"].sum()),
                            "max_residual": float(audit["max_violation"].max())})
            summary["status"] = "completed_with_violations" if summary["constraint_violations"] else "completed_zero_violations"
        except Exception as exc:
            summary.update(status="failed_validation", error=repr(exc))
    (out / "AUDIT_RUN_STATUS.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    bundle = out / "AUDIT_RESULTS_FOR_REVIEW.zip"
    blocked = set(REQUIRED_FILES.values()) | set(OPTIONAL_FILES.values())
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(out.rglob("*")):
            rel = path.relative_to(out)
            if (path.is_file() and path != bundle and path.name not in blocked
                    and not any(part.startswith("_") for part in rel.parts)):
                z.write(path, str(rel))
        z.write(Path(__file__).resolve(), "code/" + Path(__file__).name)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Upload this ZIP: {bundle}", flush=True)
    if summary["status"] != "completed_zero_violations":
        raise SystemExit(2)


def run_pipeline(args):
    global _SENS_JOBS
    out_dir = ensure_dir(Path(args.outdir).expanduser().resolve())
    par = resolve_parallel_settings(args)
    _SENS_JOBS = int(args.jobs)
    print(f"Parallel settings: {par}", flush=True)
    try:
        _run_pipeline_body(args, out_dir)
    finally:
        _shutdown_sens_pool()


def _sort_ts(ts: pd.DataFrame, names) -> pd.DataFrame:
    """Deterministic row order for time series gathered from parallel workers."""
    if ts.empty or not {"policy", "scenario_index"}.issubset(ts.columns):
        return ts
    order = {n: i for i, n in enumerate(list(names) + ["milp_clairvoyant"])}
    keys = ["_po", "scenario_index"] + (["step"] if "step" in ts.columns else [])
    return (ts.assign(_po=ts["policy"].map(order).fillna(99))
              .sort_values(keys, kind="stable").drop(columns="_po").reset_index(drop=True))


def _run_pipeline_body(args, out_dir):

    cfg = SimConfig(
        n_scenarios=60 if args.quick else int(args.n_scenarios),
        seed=int(args.seed),
        dt_h=float(args.dt_h),
        export_pdf=not bool(args.png_only),
        export_png=True,
        milp_time_limit_s=float(args.milp_time_limit),
        milp_mip_gap=float(args.milp_mip_gap),
        gap_numerical_tol=float(args.gap_numerical_tol),
        milp_cert_feas_tol=float(args.milp_cert_feas_tol),
        milp_cert_int_tol=float(args.milp_cert_int_tol),
        milp_threads=int(args.gurobi_threads),
        milp_output_flag=1 if args.gurobi_output else 0,
        milp_lexicographic=not bool(args.weighted_milp_objective),
        strict_energy_feasibility=not bool(args.non_strict_energy),
        synthetic_battery_autonomy_h=float(args.synthetic_battery_autonomy_h),
        battery_scale=float(args.battery_scale),
        ev_penetration=float(args.ev_penetration),
        v2g_participation=float(args.v2g_participation),
        ev_required_soc=float(args.ev_required_soc),
        ev_arrival_soc_mean=float(args.ev_arrival_soc_mean),
        ev_arrival_soc_std=float(args.ev_arrival_soc_std),
        ev_demand_conditioning=float(args.ev_demand_conditioning),
        ev_battery_capacity_kwh=float(args.ev_battery_capacity_kwh),
        v2g_recharge_enabled=not bool(args.disable_v2g_recharge),
        v2g_recharge_target_soc=float(args.v2g_recharge_target_soc),
        batt_charge_c_rate=float(args.batt_charge_c_rate),
        batt_discharge_c_rate=float(args.batt_discharge_c_rate),
        lyap_lambda_delta=float(args.lyap_lambda_delta),
        reassoc_source_order=str(args.reassoc_source_order),
        audit_tol=float(args.audit_tol),
        P_static_frac=float(args.p_static_frac),
        emergency_reassoc_min_success=float(args.emergency_reassoc_min_success),
        emergency_reassoc_max_distance_m=float(args.emergency_reassoc_max_distance_m),
        critical_slice_fraction=float(args.critical_slice_fraction),
        traffic_reference_bs=str(args.traffic_reference_bs),
        traffic_measured_bs=str(args.measured_traffic_bs),
        traffic_fill_missing_from_reference=not bool(args.disable_reference_traffic_fill),
        traffic_site_scale_min=float(args.traffic_site_scale_min),
        traffic_site_scale_max=float(args.traffic_site_scale_max),
        traffic_context_variation=float(args.traffic_context_variation),
        traffic_context_shape_strength=float(args.traffic_context_shape_strength),
        rx_ev_reference_kwh=float(args.rx_ev_reference_kwh),
        lyap_budget_horizon_h=float(args.lyap_budget_horizon_h),
        lyap_budget_rule=str(args.lyap_budget_rule),
        lyap_residual_quantile=float(args.lyap_residual_quantile),
        lyap_prior_sample_size=int(args.lyap_prior_sample_size),
        lyap_prior_duration_scale=float(args.lyap_prior_duration_scale),
        representative_hilf_quantile=float(args.representative_hilf_quantile),
        heatmap_vmin=float(args.heatmap_vmin),
        heatmap_vmax=float(args.heatmap_vmax),
    )
    if args.quick_milp:
        cfg.milp_horizon_cap_steps = 16
    validate_config(cfg)

    if args.figures_only:
        if args.no_figures:
            raise ValueError("--figures-only and --no-figures cannot be used together")
        regenerate_figures_from_existing_results(out_dir, cfg)
        return

    print("=" * 72, flush=True)
    print(f"V2G RAN RESILIENCE PIPELINE  {VERSION}")
    print("=" * 72, flush=True)
    print(f"Output dir : {out_dir}", flush=True)

    previous_archive = archive_previous_generated_outputs(out_dir)
    if previous_archive is not None:
        print(
            f"Previous generated outputs archived under: {previous_archive}",
            flush=True,
        )

    # ---- data --------------------------------------------------------
    if args.synth:
        data_dir = synthesise_dataset(out_dir / "_synth_data", seed=cfg.seed, battery_autonomy_h=cfg.synthetic_battery_autonomy_h)
        print(f"Data dir   : {data_dir}  (SYNTHETIC)", flush=True)
    else:
        found = find_data_dir(args.data_dir, out_dir)
        if found is None:
            required = ", ".join(REQUIRED_FILES.values())
            raise FileNotFoundError(
                "No valid real-data directory was found. Synthetic fallback is "
                "disabled for reproducibility. Provide --data-dir containing: "
                f"{required}; or explicitly use --synth for a non-paper test run."
            )
        data_dir = found
        print(f"Data dir   : {data_dir}  (REAL INPUT FILES)", flush=True)
    inputs = load_inputs(data_dir)
    export_input_checksums(data_dir, out_dir)

    # ---- policy selection -------------------------------------------
    if args.policies:
        want = set(args.policies.split(","))
        names = [p.name for p in ALL_POLICIES if p.name in want]
        if not names:
            names = list(DEFAULT_POLICY_SET)
    else:
        names = list(DEFAULT_POLICY_SET)
    if args.no_milp and "milp_clairvoyant" in names:
        names.remove("milp_clairvoyant")
    if "milp_clairvoyant" in names and not _HAVE_GUROBI:
        raise ImportError("Gurobi is required for milp_clairvoyant. Install gurobipy, activate a valid Gurobi license, or run with --no-milp.")
    online_names = [n for n in names if n != "milp_clairvoyant"]
    do_milp = "milp_clairvoyant" in names
    if do_milp:
        validate_gurobi_runtime()

    print(f"Policies   : {names}", flush=True)
    print(f"Scenarios  : {cfg.n_scenarios}  dt={cfg.dt_h}h  seed={cfg.seed}  jobs={args.jobs}", flush=True)

    # ---- unit tests --------------------------------------------------
    if not args.skip_tests:
        if not run_unit_tests(inputs, cfg):
            raise RuntimeError("Pre-run unit tests failed; audit run stopped.")

    # ---- scenarios ---------------------------------------------------
    scenarios = OutageModel(cfg).generate(cfg.n_scenarios, cfg.seed)
    print(f"\nScenarios  : {len(scenarios)} | extended={int(scenarios['is_hilf'].sum())} | "
          f"injected-stress={int(scenarios['is_stress_hilf'].sum())} | "
          f"median_dur={scenarios['duration_h'].median():.2f}h", flush=True)

    model = ClusterModel(inputs, cfg)
    print(f"Cluster    : {len(model.bs_ids)} BSs | anchors={model.anchor_ids}", flush=True)

    # ---- calibration check (always runs; foundational to the result) ----
    calibration = calibration_report(scenarios, model, cfg, out_dir)
    if (
            args.paper_sensitivity
            and not args.synth
            and not bool(calibration.get("CALIBRATION_OK", False))
    ):
        raise RuntimeError(
            "Calibration checks failed; the final paper run was stopped "
            "before the expensive simulation. Inspect calibration_report.md."
        )

    sc_dicts = [r.to_dict() for _, r in scenarios.iterrows()]
    hilf_mask = scenarios.get(
        "is_hilf", pd.Series(False, index=scenarios.index)
    ).fillna(False).astype(bool)
    representative_candidates = set(
        scenarios.loc[hilf_mask, "scenario_index"].astype(int)
    )
    if not representative_candidates:
        representative_candidates = set(
            scenarios["scenario_index"].astype(int)
        )

    kpi_rows: List[Dict] = []
    representative_candidate_ts: List[pd.DataFrame] = []
    representative_candidate_bs: List[pd.DataFrame] = []
    all_ts: List[pd.DataFrame] = []

    t0 = time.time()

    # ---- run online policies ----------------------------------------
    online_jobs = [(sd, name) for name in online_names for sd in sc_dicts]
    print(f"\nSimulating online policies: {len(online_jobs)} jobs ...", flush=True)

    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs,
                                 initializer=_init_worker,
                                 initargs=(inputs, cfg)) as ex:
            futs = [ex.submit(_run_online_job, j) for j in online_jobs]
            done = 0
            for fut in as_completed(futs):
                name, sidx, kpi, ts, bs = fut.result()
                kpi_rows.append(kpi)
                if args.save_all_ts and ts is not None and not ts.empty:
                    all_ts.append(ts)
                elif (sidx in representative_candidates
                      and ts is not None and not ts.empty):
                    representative_candidate_ts.append(ts)
                if (sidx in representative_candidates
                        and name == "lyapunov_anchor"
                        and bs is not None and not bs.empty):
                    representative_candidate_bs.append(bs)
                done += 1
                if done % max(1, len(futs) // 20) == 0:
                    print(f"    online {done}/{len(futs)} ({100*done/len(futs):.0f}%)", flush=True)
    else:
        _init_worker(inputs, cfg)
        for k, j in enumerate(online_jobs, 1):
            name, sidx, kpi, ts, bs = _run_online_job(j)
            kpi_rows.append(kpi)
            if args.save_all_ts and ts is not None and not ts.empty:
                all_ts.append(ts)
            elif (sidx in representative_candidates
                  and ts is not None and not ts.empty):
                representative_candidate_ts.append(ts)
            if (sidx in representative_candidates
                    and name == "lyapunov_anchor"
                    and bs is not None and not bs.empty):
                representative_candidate_bs.append(bs)
            if k % max(1, len(online_jobs) // 20) == 0:
                print(f"    online {k}/{len(online_jobs)} ({100*k/len(online_jobs):.0f}%)", flush=True)

    # Select the displayed temporal example from online outcomes only.
    # This is the injected-stress scenario with Proposed MTR nearest the
    # stratum median; the simulator method supplies a deterministic fallback.
    online_df = pd.DataFrame(kpi_rows)
    rep_idx = ClusterSimulator(model, cfg).representative_idx(
        scenarios, online_df)
    rep_ts_source = (
        pd.concat(all_ts, ignore_index=True)
        if args.save_all_ts and all_ts else
        (pd.concat(representative_candidate_ts, ignore_index=True)
         if representative_candidate_ts else pd.DataFrame())
    )
    representative_ts = (
        rep_ts_source[
            rep_ts_source["scenario_index"].astype(int) == rep_idx
        ].copy()
        if not rep_ts_source.empty else pd.DataFrame()
    )
    rep_bs_source = (
        pd.concat(representative_candidate_bs, ignore_index=True)
        if representative_candidate_bs else pd.DataFrame()
    )
    representative_bs = (
        rep_bs_source[
            rep_bs_source["scenario_index"].astype(int) == rep_idx
        ].copy()
        if not rep_bs_source.empty else pd.DataFrame()
    )
    representative_selection = scenarios[
        scenarios["scenario_index"].astype(int) == rep_idx
    ].copy()
    prop_selected = online_df[
        (online_df["scenario_index"].astype(int) == rep_idx)
        & (online_df["policy"].astype(str) == "lyapunov_anchor")
    ]
    representative_selection["selection_rule"] = (
        "injected-stress Proposed MTR closest to stratum median"
        if (not prop_selected.empty
            and bool(prop_selected["is_stress_hilf"].iloc[0]))
        else "deterministic HILF duration fallback"
    )
    representative_selection["proposed_mtr"] = (
        float(prop_selected["managed_traffic_ratio"].iloc[0])
        if not prop_selected.empty else float("nan")
    )
    stress_prop = online_df[
        (online_df["policy"].astype(str) == "lyapunov_anchor")
        & online_df.get(
            "is_stress_hilf", pd.Series(False, index=online_df.index)
        ).fillna(False).astype(bool)
    ]
    representative_selection["stress_stratum_median_proposed_mtr"] = (
        float(stress_prop["managed_traffic_ratio"].median())
        if not stress_prop.empty else float("nan")
    )
    print(f"Representative scenario: index={rep_idx}", flush=True)

    # ---- run offline clairvoyant MILP benchmark ---------------------
    if do_milp:
        print(f"\nSolving offline MILP benchmark: {len(sc_dicts)} scenarios "
              f"with Gurobi (time limit {cfg.milp_time_limit_s}s, MIPGap {cfg.milp_mip_gap:g}) ...", flush=True)
        milp_jobs = max(1, int(args.milp_jobs))
        print(f"    MILP workers={milp_jobs}, Gurobi threads per solve="
              f"{cfg.milp_threads if cfg.milp_threads > 0 else 'auto'}", flush=True)
        # Longest outages first for load balance (row order is restored later).
        milp_order = sorted(sc_dicts, key=lambda d: -float(d.get("duration_h", 0.0)))
        checkpoint = out_dir / "_milp_checkpoint"
        paths = fr_parallel(milp_order, fr_full_milp_job, inputs, cfg, rep_idx,
                            milp_jobs, checkpoint, "FULL LEXICOGRAPHIC MILP")
        milp_done = {int(r['scenario_index']): r for r in map(fr_read_checkpoint, paths)}
        kpi_rows.extend(milp_done[int(sd["scenario_index"])] for sd in sc_dicts)

    print(f"\nSimulation wall-time: {time.time() - t0:.1f}s", flush=True)

    # ---- assemble ----------------------------------------------------
    df = pd.DataFrame(kpi_rows)
    if not df.empty:
        # Same row order as a serial run, independent of worker scheduling.
        _pord = {n: i for i, n in enumerate(list(online_names) + ["milp_clairvoyant"])}
        df = (df.assign(_po=df["policy"].map(_pord).fillna(99),
                        _si=df["scenario_index"].astype(int))
                .sort_values(["_po", "_si"], kind="stable")
                .drop(columns=["_po", "_si"]).reset_index(drop=True))
    results = {
        "scenario_results": df,
        "scenario_timeseries": _sort_ts(pd.concat(all_ts, ignore_index=True), online_names) if all_ts else pd.DataFrame(),
        "representative_ts": representative_ts,
        "representative_bs": representative_bs,
        "representative_selection": representative_selection,
    }

    # ---- aggregate ---------------------------------------------------
    print("\nAggregating ...", flush=True)
    ps = aggregate_policy_metrics(df, cfg)
    gaps = aggregate_optimality_gap(df, cfg)
    milp_status = aggregate_milp_status(df)
    milp_certification = aggregate_milp_certification(df, cfg)
    milp_certification_by_subset = aggregate_milp_certification_by_subset(
        df, cfg)
    if not milp_certification_by_subset.empty:
        results["milp_certification_by_subset"] = (
            milp_certification_by_subset
        )
    milp_cert_audit, milp_cert_reason_summary = (
        build_milp_certification_audit(df, cfg)
    )
    computational_performance = aggregate_computational_performance(df, cfg)
    runtime_audit = aggregate_runtime_audit(df, cfg)
    computational_environment = collect_computational_environment(cfg, args)
    improvements = aggregate_improvements(df, cfg)
    policy_subset_summary = aggregate_policy_subset_metrics(df, cfg)
    paired_policy_comparisons = aggregate_paired_policy_comparisons(df, cfg)
    tod = aggregate_time_of_day(df, cfg)
    dur_sum = aggregate_duration_bins(df, cfg)
    grid = aggregate_grid(df)
    severe_gains = aggregate_subset_gains(df, cfg)
    pacing_comparison = aggregate_pacing_comparison(df, cfg)
    sanity = sanity_checks(df, ps, gaps, cfg)
    # ---- revision outputs (COMNET-D-26-07429) -----------------------
    constraint_audit = aggregate_constraint_audit(df, cfg)
    battery_rates = aggregate_battery_rate_summary(df, cfg)
    milp_uncertified = aggregate_milp_uncertified_details(df)
    gap_by_subset = aggregate_gap_by_certification_subset(df, cfg)
    wilcoxon_details = aggregate_wilcoxon_details(df, cfg)
    scenario_composition = aggregate_scenario_composition(scenarios, df)
    headline_by_class = aggregate_headline_by_class(df, cfg)
    export_headline_by_class_latex(headline_by_class, scenario_composition, out_dir)
    ensure_dir(out_dir / "tables")
    for _name, _tab in [("constraint_audit_summary", constraint_audit),
                        ("battery_rate_summary", battery_rates),
                        ("milp_uncertified_details", milp_uncertified),
                        ("gap_by_certification_subset", gap_by_subset),
                        ("wilcoxon_details", wilcoxon_details),
                        ("scenario_composition", scenario_composition),
                        ("results_by_scenario_class", headline_by_class)]:
        if _tab is not None and not _tab.empty:
            _tab.to_csv(out_dir / f"{_name}.csv", index=False)
            _tab.to_csv(out_dir / "tables" / f"{_name}.csv", index=False)
    if representative_bs is not None and not representative_bs.empty:
        export_ev_transition_example(representative_bs, out_dir)
    export_parameter_table(inputs, cfg, out_dir)
    export_dataset_stats(inputs, cfg, out_dir)

    policies = [POLICY_MAP[n] for n in names]
    export_all(out_dir, cfg, data_dir, scenarios, results, ps, gaps,
               improvements, tod, dur_sum, grid, sanity, policies,
               milp_status, milp_certification,
               computational_performance, runtime_audit,
               computational_environment)

    # Paper-specific paired analyses required by the revised Results structure.
    severe_gains.to_csv(out_dir / "outage_subset_gains.csv", index=False)
    pacing_comparison.to_csv(out_dir / "proposed_vs_myopic_paired.csv", index=False)
    policy_subset_summary.to_csv(
        out_dir / "policy_subset_summary.csv", index=False
    )
    paired_policy_comparisons.to_csv(
        out_dir / "paired_policy_comparisons.csv", index=False
    )
    if not milp_cert_audit.empty:
        milp_cert_audit.to_csv(
            out_dir / "milp_certification_audit.csv", index=False
        )
    if not milp_cert_reason_summary.empty:
        milp_cert_reason_summary.to_csv(
            out_dir / "milp_certification_reason_summary.csv", index=False
        )
    ensure_dir(out_dir / "tables")
    severe_gains.to_csv(out_dir / "tables" / "outage_subset_gains.csv", index=False)
    pacing_comparison.to_csv(out_dir / "tables" / "proposed_vs_myopic_paired.csv", index=False)
    policy_subset_summary.to_csv(
        out_dir / "tables" / "policy_subset_summary.csv", index=False
    )
    paired_policy_comparisons.to_csv(
        out_dir / "tables" / "paired_policy_comparisons.csv", index=False
    )
    if not milp_cert_audit.empty:
        milp_cert_audit.to_csv(
            out_dir / "tables" / "milp_certification_audit.csv", index=False
        )
    if not milp_cert_reason_summary.empty:
        milp_cert_reason_summary.to_csv(
            out_dir / "tables" / "milp_certification_reason_summary.csv",
            index=False,
        )

    # Collect every sensitivity output in one dictionary.  At the end of the
    # run it is passed to a single exporter, which guarantees that all executed
    # analyses appear together under tables/ with consistent units and names.
    sensitivity_outputs: Dict[str, pd.DataFrame] = {
        "outage_start_window": tod,
        "outage_duration": dur_sum,
        "outage_start_duration_grid": grid,
    }

    # The anchor-count analysis is now part of the main mechanism figure, so it
    # is run automatically whenever figures are requested.  --anchor-sweep
    # still forces it for no-figure/table-only runs.
    anchor_sweep_df = pd.DataFrame()
    if "lyapunov_anchor" in names and (
            not args.no_figures
            or args.anchor_sweep
            or args.paper_sensitivity
            or args.all_extras):
        anchor_sweep_df = run_anchor_count_sweep(inputs, scenarios, cfg, out_dir,
                                                 make_figure=False)
        sensitivity_outputs["anchor_count"] = anchor_sweep_df

    if not args.no_figures:
        generate_all(inputs, results, ps, gaps, tod, grid, out_dir, cfg,
                     anchor_sweep=anchor_sweep_df,
                     severe_gains=severe_gains)

    # ---- optional paper-strengthening sweeps ------------------------
    if args.reviewer_robustness:
        reviewer = run_reviewer_robustness_suite(
            inputs, scenarios, cfg, out_dir, milp_certification)
        sensitivity_outputs["traffic_reconstruction"] = reviewer.get(
            "traffic", pd.DataFrame())
        sensitivity_outputs["reassociation_feasibility"] = reviewer.get(
            "aji", pd.DataFrame())
        sensitivity_outputs["v2g_participation"] = reviewer.get(
            "v2g_participation", pd.DataFrame())
        sensitivity_outputs["v2g_flexibility"] = reviewer.get(
            "v2g_model", pd.DataFrame())
        sensitivity_outputs["reviewer_robustness"] = reviewer.get(
            "summary", pd.DataFrame())

    if (
            args.v_sweep
            or args.paper_sensitivity
            or args.all_extras
    ) and "lyapunov_anchor" in names:
        sensitivity_outputs["controller_V"] = run_lyapunov_v_sweep(
            inputs, scenarios, cfg, out_dir, jobs=args.jobs)
    if (
            args.horizon_sweep
            or args.paper_sensitivity
            or args.all_extras
    ) and "lyapunov_anchor" in names:
        sensitivity_outputs["controller_horizon"] = run_lyapunov_horizon_sweep(
            inputs, scenarios, cfg, out_dir)
    # Anchor-count sensitivity is executed before figure generation because it
    # is embedded in the main mechanism figure.
    if args.p_static_sweep or args.paper_sensitivity or args.all_extras:
        sensitivity_outputs["static_power_fraction"] = run_p_static_sensitivity(
            inputs, scenarios, cfg, out_dir)
    if args.battery_autonomy_sweep or args.paper_sensitivity or args.all_extras:
        sensitivity_outputs["battery_capacity"] = run_battery_autonomy_sensitivity(
            inputs, scenarios, cfg, out_dir)
    if (
            args.traffic_reconstruction_sweep
            or args.paper_sensitivity
            or args.all_extras
    ) and "traffic_reconstruction" not in sensitivity_outputs:
        sensitivity_outputs["traffic_reconstruction"] = (
            run_traffic_reconstruction_sensitivity(
                inputs, scenarios, cfg, out_dir)
        )
    if (
            args.v2g_participation_sweep
            or args.paper_sensitivity
            or args.all_extras
    ) and "v2g_participation" not in sensitivity_outputs:
        sensitivity_outputs["v2g_participation"] = (
            run_v2g_participation_sensitivity(
                inputs, scenarios, cfg, out_dir)
        )
    if (
            args.v2g_model_sensitivity
            or args.paper_sensitivity
            or args.all_extras
    ) and "v2g_flexibility" not in sensitivity_outputs:
        sensitivity_outputs["v2g_flexibility"] = run_v2g_model_uncertainty(
            inputs, scenarios, cfg, out_dir)
    if args.prior_misspecification_sweep or args.all_extras:
        sensitivity_outputs["prior_misspecification"] = (
            run_prior_misspecification_sensitivity(
                inputs, scenarios, cfg, out_dir)
        )
    if args.baseline_threshold_tuning or args.paper_sensitivity or args.all_extras:
        sensitivity_outputs["baseline_thresholds"] = run_baseline_threshold_tuning(
            inputs, scenarios, cfg, out_dir)
    if args.critical_slice_sweep or args.all_extras:
        sensitivity_outputs["critical_slice"] = run_critical_slice_sensitivity(
            inputs, scenarios, cfg, out_dir)
    if args.ablation or args.paper_sensitivity or args.all_extras:
        sensitivity_outputs["controller_ablation"] = run_ablation_study(
            inputs, scenarios, cfg, out_dir)
    if (
            args.aji_sensitivity
            or args.paper_sensitivity
            or args.all_extras
    ) and "reassociation_feasibility" not in sensitivity_outputs:
        sensitivity_outputs["reassociation_feasibility"] = run_aji_sensitivity(
            inputs, scenarios, cfg, out_dir)

    if args.revision_sensitivity and "lyapunov_anchor" in names:
        sensitivity_outputs["receiver_weights"] = run_receiver_weight_sensitivity(
            inputs, scenarios, cfg, out_dir)
        sensitivity_outputs["controller_lambda_delta"] = run_lambda_delta_sensitivity(
            inputs, scenarios, cfg, out_dir)
        sensitivity_outputs["reassociation_order"] = run_reassociation_order_sensitivity(
            inputs, scenarios, cfg, out_dir)
        sensitivity_outputs["battery_charge_rate"] = run_charge_rate_sensitivity(
            inputs, scenarios, cfg, out_dir)
        sensitivity_outputs["anchor_placement"] = run_anchor_placement_sensitivity(
            inputs, scenarios, cfg, out_dir)

    if args.paper_sensitivity:
        missing = sorted(
            name for name in FINAL_REQUIRED_SENSITIVITIES
            if name not in sensitivity_outputs
            or sensitivity_outputs[name] is None
            or sensitivity_outputs[name].empty
        )
        if missing:
            raise RuntimeError(
                "--paper-sensitivity did not produce all required analyses: "
                + ", ".join(missing)
            )

    # Always export the core outage-start/duration tables.  With
    # --paper-sensitivity this same package additionally contains every
    # robustness experiment declared in the revised Case Study.
    # This combined reviewer-facing table is derived from already-computed
    # sweeps, so it adds no simulation time.
    if args.paper_sensitivity and all(
            key in sensitivity_outputs for key in (
                "traffic_reconstruction", "reassociation_feasibility",
                "v2g_participation", "v2g_flexibility",
            )):
        reviewer_summary = export_reviewer_robustness_package(
            out_dir,
            cfg,
            traffic=sensitivity_outputs["traffic_reconstruction"],
            aji=sensitivity_outputs["reassociation_feasibility"],
            v2g_part=sensitivity_outputs["v2g_participation"],
            v2g_model=sensitivity_outputs["v2g_flexibility"],
            milp_cert=milp_certification,
        )
        if not reviewer_summary.empty:
            sensitivity_outputs["reviewer_robustness"] = reviewer_summary

    sensitivity_master, sensitivity_manifest = (
        export_sensitivity_table_collection(
            out_dir, cfg, sensitivity_outputs
        )
    )

    if args.paper_sensitivity:
        validate_final_run_package(
            out_dir=out_dir,
            cfg=cfg,
            scenario_results=df,
            selected_policy_names=names,
            sensitivity_outputs=sensitivity_outputs,
            sensitivity_manifest=sensitivity_manifest,
            milp_audit=milp_cert_audit,
            sanity=sanity,
            figures_expected=not args.no_figures,
            strict=True,
        )
        bundle_path = build_results_bundle(out_dir)
        print(f"\nFinal upload package: {bundle_path}", flush=True)

    # ---- console summary --------------------------------------------
    print("\n" + "=" * 72, flush=True)
    print("SIMULATION COMPLETE", flush=True)
    print("=" * 72, flush=True)
    show = [c for c in ["policy", "critical_slice_fraction", "mean_qos", "mean_qos_hilf",
                        "mean_full_traffic_equivalent_qos_hilf", "cvar95_loss",
                        "prob_below_critical", "mean_migration_share",
                        "mean_migration_from_off_share", "mean_v2g_kwh_hilf",
                        "mean_unavailable_bs_hilf", "mean_unavailable_non_anchor_bs_hilf",
                        "mean_worst_bs_mtr_hilf", "mean_jain_bs_mtr_hilf",
                        "median_runtime_s", "wilcoxon_pval", "wilcoxon_effective_n",
                        "wilcoxon_hilf_pval", "wilcoxon_hilf_effective_n"] if c in ps.columns]
    print("\nPolicy summary (primary metric = managed traffic ratio; legacy column = qos):")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(ps[show].to_string(index=False))

    if not gaps.empty:
        print("\nGap to certified MILP optimum (Optimal + full-horizon solves only):")
        gshow = [c for c in ["policy", "mean_rel_gap_pct", "mean_abs_gap_pp",
                             "frac_within_5pct", "frac_within_1pct",
                             "valid_gap_fraction", "n_bound_violations"] if c in gaps.columns]
        print(gaps[gshow].to_string(index=False))

    print("\nSanity checks:")
    print(sanity[["check", "passed", "value"]].to_string(index=False))

    if not scenario_composition.empty:
        print("\nScenario composition:")
        print(scenario_composition[["scenario_class", "n_scenarios", "duration_median_h",
                                    "duration_max_h", "n_milp_certified"]].to_string(index=False))
    if not headline_by_class.empty:
        print("\nResults by scenario class (MTR %):")
        print(headline_by_class[["policy", "regular_all_mean_mtr_pct",
                                 "regular_extended_mean_mtr_pct", "regular_extended_p10_mtr_pct",
                                 "injected_stress_mean_mtr_pct", "injected_stress_p10_mtr_pct"]
                                ].to_string(index=False))
    if not constraint_audit.empty:
        tot = constraint_audit.groupby("policy")[["n_checks", "n_violations"]].sum()
        print(f"\nConstraint audit (tolerance {cfg.audit_tol:g}); violations per policy:")
        print(tot.to_string())
    if not battery_rates.empty:
        print("\nStationary-battery C-rates (limits: charge "
              f"{cfg.batt_charge_c_rate:g}C, discharge {cfg.batt_discharge_c_rate:g}C; 0 = unlimited):")
        print(battery_rates.to_string(index=False))
    if not gap_by_subset.empty:
        gs = gap_by_subset[gap_by_subset["policy"] == "lyapunov_anchor"]
        print("\nProposed controller vs full-information benchmark by subset:")
        print(gs[["subset", "n_scenarios", "n_certified", "exact_gap_mean_pp",
                  "gap_to_incumbent_mean_pp", "gap_upper_bound_mean_pp"]].to_string(index=False))

    print("\nKey output files:")
    for f in ["constraint_audit_summary.csv", "battery_rate_summary.csv",
              "milp_uncertified_details.csv", "gap_by_certification_subset.csv",
              "wilcoxon_details.csv", "tables/ev_state_transition_example.csv",
              "policy_summary.csv", "optimality_gap.csv", "milp_status_summary.csv",
              "milp_certification_summary.csv",
              "milp_certification_by_subset.csv",
              "milp_certification_audit.csv",
              "milp_certification_reason_summary.csv",
              "computational_performance.csv",
              "runtime_audit.csv", "reviewer_robustness_summary.csv",
              "scenario_results.csv", "policy_subset_summary.csv",
              "paired_policy_comparisons.csv", "anchor_count_sweep.csv",
              "outage_subset_gains.csv", "proposed_vs_myopic_paired.csv",
              "FINAL_RUN_CHECKLIST.csv", "FINAL_RESULTS_PACKAGE.zip",
              "summary_report.md",
              "reviewer_robustness_report.md", "run_metadata.json"]:
        path = out_dir / f
        if path.exists():
            print(f"  {path}")
    if not args.no_figures:
        print(f"  Figures: {out_dir / 'figures'}")
    print(flush=True)


# ======================================================================
# FINAL REVIEW: one launch, frozen reference, checkpointed experiments
# ======================================================================
import gzip
import traceback

FR_MAIN_POLICIES = [p for p in DEFAULT_POLICY_SET if p != 'milp_clairvoyant']
FR_NO_PACING = Policy('matched_no_pacing', True, True, 'lyapunov',
                      'Proposed controller with virtual queue identically zero; same mode score and receiver score otherwise.')
POLICY_MAP[FR_NO_PACING.name] = FR_NO_PACING
FR_VARIANT_POLICIES = [p for p in FR_MAIN_POLICIES if p!='independent']+[FR_NO_PACING.name]
FR_TURNOVER = [0.0, 0.5]  # hypothetical fraction of otherwise retainable vehicles replaced at each hour


def fr_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def fr_fleet(model, sc, original, turnover):
    """Paired counterfactual fleet: preserve original hourly participant counts;
    retain vehicle identity and entry surplus, with independent random turnover.
    Counts come from the original NB/binomial samples, NOT observed journeys.
    Both models see precisely the same exogenous no-dispatch fleet envelope.
    """
    cfg=model.cfg; idx=int(sc['scenario_index']); start=int(math.floor(sc['start_hour']))
    # Generate only the hours the realised outage intersects. Future state is not passed to decisions.
    end=int(math.floor(float(sc['start_hour'])+(math.ceil(float(sc['duration_h'])/cfg.dt_h)-1)*cfg.dt_h))
    schedule={}; envelope=deepcopy(original); manifest=[]
    for ai,b in enumerate(model.anchor_ids):
        rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,idx,ai,73189]))
        active={}; nextid=0
        for h in range(start,end+1):
            target=int(original[b,h%24]['v2g_count'])
            keep=min(len(active),target)
            # Same random stream seed across turnover cases; schedules differ intentionally.
            if keep and turnover>0: keep=int(rng.binomial(keep,1-turnover))
            ids=list(active)
            kept=set(rng.choice(ids,size=keep,replace=False).tolist()) if keep else set()
            departed=set(active)-kept
            new={k:active[k] for k in sorted(kept)}
            for _ in range(target-keep):
                soc=float(np.clip(rng.normal(cfg.ev_arrival_soc_mean,cfg.ev_arrival_soc_std),cfg.ev_soc_floor,cfg.ev_soc_ceiling))
                new[nextid]=cfg.ev_battery_capacity_kwh*max(0.,soc-cfg.ev_required_soc)
                nextid+=1
            active=new; schedule[b,h]=dict(active)
            rec=envelope[b,h%24]; rec['energy']=sum(active.values()); rec['power']=target*cfg.ev_power_per_vehicle_kw
            rec['avg_usable_kwh_per_v2g']=safe_div(rec['energy'],target)
            manifest.append(dict(scenario_index=idx,turnover=turnover,bs_id=b,hour_abs=h,connected=target,
                                 retained=keep,arrived=target-keep,departed=len(departed),envelope_kwh=rec['energy'],
                                 vehicle_ids=';'.join(str(k) for k in sorted(active)),
                                 arrival_surplus_kwh=';'.join(format(active[k],'.17g') for k in sorted(active))))
    return envelope,schedule,manifest


def fr_job(sc_dict):
    model,sim,cfg=_W['model'],_W['sim'],_W['cfg']; sc=pd.Series(sc_dict)
    idx=int(sc['scenario_index']); start=time.perf_counter(); original=model.sample_ev_availability(idx)
    results=[]; temporal=[]; stations=[]; ledger=[]; fleets=[]; individual=[]; site_totals=[]
    def evaluate(group,p,ev,fleet=None):
        t=time.perf_counter(); ts,bs,k=sim.simulate_scenario(sc,POLICY_MAP[p],ev,fleet_schedule=fleet)
        k.update(experiment=group,runtime_s=time.perf_counter()-t)
        results.append(k)
        # Full time-series for all new methods. Per-BS series for fixed reference example only.
        ts['experiment']=group; temporal.extend(ts.to_dict('records'))
        if idx==_W['representative']:
            bs['experiment']=group; stations.extend(bs.to_dict('records'))
        for row in sim.final_review_vehicle_ledger:
            ledger.append(dict(row,experiment=group))
        for row in sim.final_review_individual_ledger:
            individual.append(dict(row,experiment=group))
        bs['demand_h']=bs.demand*bs.slot_duration_h; bs['served_h']=bs.served*bs.slot_duration_h
        for b,g in bs.groupby('bs_id'):
            site_totals.append(dict(scenario_index=idx,experiment=group,policy=p,bs_id=b,
                demand_h=float(g.demand_h.sum()),served_h=float(g.served_h.sum()),mtr=safe_div(g.served_h.sum(),g.demand_h.sum(),1.),
                battery_draw_kwh=float(g.battery_kwh.sum()),ev_raw_kwh=float(g.v2g_raw_kwh.sum())))
    for p in FR_MAIN_POLICIES+[FR_NO_PACING.name]: evaluate('original_aggregate',p,original)
    for turnover in FR_TURNOVER:
        env,schedule,manifest=fr_fleet(model,sc,original,turnover); fleets.extend(manifest)
        for p in FR_VARIANT_POLICIES:
            evaluate(f'paired_aggregate_turnover_{turnover:g}',p,env)
            evaluate(f'vehicle_level_turnover_{turnover:g}',p,env,schedule)
    return dict(scenario_index=idx,results=results,temporal=temporal,stations=stations,ledger=ledger,fleets=fleets,
                scenario_wall_s=time.perf_counter()-start,individual=individual,site_totals=site_totals)


def fr_init(inputs,cfg,representative):
    _init_worker(inputs,cfg); _W['representative']=representative


def fr_full_milp_job(sc_dict):
    idx,kpi=_run_milp_job(sc_dict)
    if int(kpi['scenario_index']) != idx:
        raise RuntimeError('MILP scenario identity mismatch')
    return kpi


def fr_bound_job(sc_dict):
    sc=pd.Series(sc_dict); model,cfg=_W['model'],_W['cfg']
    return solve_milp_scenario(model,sc,model.sample_ev_availability(int(sc['scenario_index'])),cfg,primary_only=True)


def fr_write_checkpoint(path,obj):
    temp=path.with_suffix('.tmp')
    with gzip.open(temp,'wt',encoding='utf-8',compresslevel=3) as f: json.dump(obj,f,allow_nan=True,default=lambda x: x.item() if isinstance(x,np.generic) else (_ for _ in ()).throw(TypeError(type(x).__name__)))
    os.replace(temp,path)


def fr_read_checkpoint(path):
    with gzip.open(path,'rt',encoding='utf-8') as f: return json.load(f)


def fr_parallel(tasks,fn,inputs,cfg,rep,workers,checkpoint,tag):
    checkpoint.mkdir(parents=True,exist_ok=True)
    pending=[]; ids=[]
    for row in tasks:
        idx=int(row['scenario_index']); ids.append(idx)
        f=checkpoint/f'{idx:05d}.json.gz'
        if not f.exists(): pending.append(row)
    print(f'{tag}: {len(ids)-len(pending)}/{len(ids)} resumed; workers={workers}',flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=workers,initializer=fr_init,initargs=(inputs,cfg,rep)) as pool:
            fs={pool.submit(fn,r):int(r['scenario_index']) for r in pending}
            count=len(ids)-len(pending); clock=time.perf_counter()
            for future in as_completed(fs):
                idx=fs[future]
                try:
                    obj=future.result(); assert obj['scenario_index']==idx
                    fr_write_checkpoint(checkpoint/f'{idx:05d}.json.gz',obj)
                except Exception:
                    print(f'{tag} failed at scenario {idx}',flush=True); raise
                count+=1
                if count%10==0 or count==len(ids):
                    print(f'{tag}: {count}/{len(ids)} ({100*count/len(ids):.1f}%) | elapsed {time.perf_counter()-clock:.1f} s',flush=True)
    return [checkpoint/f'{i:05d}.json.gz' for i in ids]


def fr_masks(df):
    return {'all':np.ones(len(df),dtype=bool),'extended':df.is_hilf.astype(bool),
            'regular_all':~df.is_stress_hilf.astype(bool),
            'regular_extended':df.is_hilf.astype(bool)&~df.is_stress_hilf.astype(bool),
            'stress':df.is_stress_hilf.astype(bool)}


def fr_stats(diff,seed=42):
    d=np.asarray(diff,dtype=float); n=len(d)
    if not n:return dict(n=0)
    rng=np.random.default_rng(seed); boot=rng.choice(d,size=(5000,n),replace=True).mean(axis=1)
    p=None
    if _HAVE_SCIPY:
        p=1.0 if np.all(np.abs(d)<1e-12) else float(sp_stats.wilcoxon(np.where(np.abs(d)<1e-12,0,d)).pvalue)
    return dict(n=n,mean_delta_pp=float(d.mean()),median_delta_pp=float(np.median(d)),
                ci95_low_pp=float(np.quantile(boot,.025)),ci95_high_pp=float(np.quantile(boot,.975)),
                wins=int((d>.001).sum()),ties=int((np.abs(d)<=.001).sum()),losses=int((d<-.001).sum()),
                wilcoxon_p=p,nonzero_pairs=int((np.abs(d)>=1e-12).sum()))


def fr_compare(df,out):
    comp=[]; pairs=[]; summary=[]
    for (exp,p),g in df.groupby(['experiment','policy']):
        for sub,mask in fr_masks(g).items():
            a=g.loc[mask]
            if len(a): summary.append(dict(experiment=exp,policy=p,subset=sub,n=len(a),mean_mtr_pct=100*a.qos.mean(),
                p10_mtr_pct=100*a.qos.quantile(.1),worst_bs_mtr_pct=100*a.worst_bs_mtr.mean(),
                ev_raw_kwh=a.v2g_raw_kwh.mean(),ev_effective_kwh=a.v2g_kwh.mean(),battery_draw_kwh=a.bat_kwh.mean(),
                median_runtime_s=a.runtime_s.median(),p95_runtime_s=a.runtime_s.quantile(.95)))
    specs=[]
    for e in df.experiment.unique():
        specs.extend([(e,'lyapunov_anchor',e,'matched_no_pacing','pacing'),(e,'lyapunov_anchor',e,'myopic_anchor','myopic')])
    for t in FR_TURNOVER:
        for p in FR_VARIANT_POLICIES:
            specs.append((f'vehicle_level_turnover_{t:g}',p,f'paired_aggregate_turnover_{t:g}',p,'vehicle_minus_aggregate'))
    for e in df.experiment.unique():
        specs.append((e,'lyapunov_anchor','original_aggregate','independent','architecture'))
        for p in ['local_v2g_only','static_anchor']:
            specs.append((e,'lyapunov_anchor',e,p,'architecture_component_comparison'))
    for ea,pa,eb,pb,kind in specs:
        a=df[(df.experiment==ea)&(df.policy==pa)]; b=df[(df.experiment==eb)&(df.policy==pb)]
        if a.empty or b.empty: continue
        j=a.merge(b,on='scenario_index',suffixes=('_a','_b'),validate='one_to_one')
        j['is_hilf']=j.is_hilf_a; j['is_stress_hilf']=j.is_stress_hilf_a
        j['delta_pp']=100*(j.qos_a-j.qos_b)
        label=f'{ea}:{pa} minus {eb}:{pb}'
        for sub,mask in fr_masks(j).items():
            g=j.loc[mask]
            if len(g): comp.append(dict(comparison=label,kind=kind,subset=sub,**fr_stats(g.delta_pp)))
        # Direct difference in group mean gains, descriptive (stress design differs from regular).
        x=j.loc[j.is_stress_hilf,'delta_pp'].to_numpy(); y=j.loc[j.is_hilf&~j.is_stress_hilf,'delta_pp'].to_numpy()
        if len(x) and len(y):
            rng=np.random.default_rng(42); boot=rng.choice(x,(5000,len(x))).mean(1)-rng.choice(y,(5000,len(y))).mean(1)
            comp.append(dict(comparison=label,kind=kind,subset='stress_minus_regular_extended',n=len(x)+len(y),
                             mean_delta_pp=x.mean()-y.mean(),ci95_low_pp=np.quantile(boot,.025),ci95_high_pp=np.quantile(boot,.975)))
        for _,r in j.iterrows(): pairs.append(dict(comparison=label,kind=kind,scenario_index=r.scenario_index,
            is_hilf=r.is_hilf,is_stress_hilf=r.is_stress_hilf,delta_pp=r.delta_pp,
            mtr_a=r.qos_a,mtr_b=r.qos_b,delta_ev_raw_kwh=r.v2g_raw_kwh_a-r.v2g_raw_kwh_b,
            delta_battery_kwh=r.bat_kwh_a-r.bat_kwh_b))
    ss=pd.DataFrame(summary); cc=pd.DataFrame(comp); pp=pd.DataFrame(pairs)
    ss.to_csv(out/'policy_experiment_summary.csv',index=False); cc.to_csv(out/'paired_statistics.csv',index=False); pp.to_csv(out/'paired_scenario_results.csv',index=False)
    return ss,cc,pp


def fr_reproduce(df,old,out):
    a=df[(df.experiment=='original_aggregate')&df.policy.isin(FR_MAIN_POLICIES)]
    b=old[old.policy.isin(FR_MAIN_POLICIES)]
    j=a.merge(b,on=['scenario_index','policy'],suffixes=('_new','_old'),validate='one_to_one')
    metrics=['qos','served_h','demand_h','worst_bs_mtr','p10_bs_mtr','jain_bs_mtr','v2g_raw_kwh','v2g_kwh','bat_kwh','migration_share','energy_shortage_kwh']
    rows=[]
    for p,g in j.groupby('policy'):
        for c in metrics:
            x=g[c+'_new'].to_numpy(); y=g[c+'_old'].to_numpy(); delta=x-y
            rows.append(dict(policy=p,metric=c,n=len(g),max_absolute_difference=np.max(np.abs(delta)),
                             mean_difference=np.mean(delta),n_outside_tolerance=int((~np.isclose(x,y,atol=1e-8,rtol=1e-12)).sum())))
    checks=pd.DataFrame(rows); checks.to_csv(out/'baseline_reproduction.csv',index=False)
    j[['scenario_index','policy','qos_new','qos_old','v2g_kwh_new','v2g_kwh_old','bat_kwh_new','bat_kwh_old']].to_csv(out/'baseline_reproduction_scenarios.csv',index=False)
    return bool(len(j)==len(b)==len(a) and not checks.n_outside_tolerance.any())


def fr_bounds(df,old,raw,out):
    prop=df[(df.experiment=='original_aggregate')&(df.policy=='lyapunov_anchor')].set_index('scenario_index')
    if old is None:return pd.DataFrame()
    rows=[]
    for _,r in old[old.policy=='milp_clairvoyant'].iterrows():
        idx=int(r.scenario_index); d=raw.get(idx,{}); inc=float(r.qos)
        if idx not in prop.index: continue
        q=float(prop.loc[idx,'qos'])
        # Old callback bound valid only where the primary pass was NOT replaced by its incumbent.
        candidates=[(1.,'trivial_MTR_le_1')]
        if (str(r.milp_primary_bound_source) in ('ObjPassN','callback')
                and bool(r.milp_full_horizon) and math.isfinite(float(r.milp_mtr_upper_bound))):
            candidates.append((float(r.milp_mtr_upper_bound),'fresh_lexicographic_'+str(r.milp_primary_bound_source)))
        denominator_ok=not d or np.isclose(d.get('demand_h',np.nan),r.demand_h,rtol=1e-10,atol=1e-8)
        if d.get('valid_solver_bound') and denominator_ok:
            candidates.append((float(d['upper_bound']),'new_primary_only_ObjBound'))
        best_inc=max(inc,float(d['incumbent'])) if d.get('feasible_incumbent') and denominator_ok and d.get('incumbent') is not None else inc
        # Never silently clip a contradictory bound to the online result; flag it and exclude.
        ub,source=min(candidates,key=lambda x:x[0]); conflict=ub+1e-5<max(q,best_inc)
        rows.append(dict(scenario_index=idx,scenario_id=r.scenario_id,is_hilf=bool(r.is_hilf),is_stress_hilf=bool(r.is_stress_hilf),
                         reference_certified=bool(r.milp_certified),reference_incumbent=inc,new_primary_incumbent=d.get('incumbent'),
                         duration_h=float(r.duration_h),new_denominator_matches=bool(denominator_ok),
                         best_feasible_incumbent=best_inc,proposed=q,upper_bound=ub,bound_source=source,bound_conflict=conflict,
                         gap_to_reference_incumbent_pp=100*(inc-q),gap_to_best_incumbent_pp=100*(best_inc-q),
                         gap_to_upper_bound_pp=100*(ub-q) if not conflict else np.nan,**{'new_'+k:v for k,v in d.items() if k not in ('scenario_id','scenario_index','incumbent')}))
    b=pd.DataFrame(rows); b.to_csv(out/'milp_bounds_verified.csv',index=False)
    s=[]
    for sub,mask in fr_masks(b).items():
        for cert,mask2 in [('all',np.ones(len(b),dtype=bool)),('reference_certified',b.reference_certified),('reference_uncertified',~b.reference_certified)]:
            g=b[mask&mask2]
            if len(g): s.append(dict(subset=sub,certification=cert,n=len(g),n_conflicts=int(g.bound_conflict.sum()),
                mean_gap_to_reference_incumbent_pp=g.gap_to_reference_incumbent_pp.mean(),mean_gap_to_best_incumbent_pp=g.gap_to_best_incumbent_pp.mean(),
                mean_gap_to_upper_bound_pp=g.gap_to_upper_bound_pp.mean(),max_gap_to_upper_bound_pp=g.gap_to_upper_bound_pp.max(),
                p95_gap_to_upper_bound_pp=g.gap_to_upper_bound_pp.quantile(.95),n_trivial_bounds=int((g.bound_source=='trivial_MTR_le_1').sum())))
    pd.DataFrame(s).to_csv(out/'milp_gap_summary_verified.csv',index=False)
    return b


def fr_plots(ss,cc,pp,bounds,out):
    if not _HAVE_MPL: raise RuntimeError('matplotlib required for final paper figures')
    fd=out/'figures_new'; fd.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    def save(fig,name):
        fig.tight_layout(); fig.savefig(fd/(name+'.pdf'),bbox_inches='tight'); fig.savefig(fd/(name+'.png'),dpi=300,bbox_inches='tight'); plt.close(fig)
    a=ss[(ss.experiment=='original_aggregate')&ss.subset.isin(['extended','regular_extended','stress'])]
    order=FR_MAIN_POLICIES+[FR_NO_PACING.name]; labels=['Battery-only','Local V2G','Single anchor','Static anchors','Myopic','Proposed','No pacing']
    fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(len(order)); w=.24
    for k,sub in enumerate(['extended','regular_extended','stress']):
        v=a[a.subset==sub].set_index('policy').reindex(order).mean_mtr_pct
        ax.bar(x+(k-1)*w,v,w,label=sub.replace('_',' '))
    ax.set_xticks(x,labels,rotation=25,ha='right'); ax.set_ylabel('Mean MTR (%)'); ax.set_ylim(0,100); ax.legend(frameon=False); save(fig,'matched_pacing_ablation')
    a=cc[(cc.kind=='pacing')&cc.subset.isin(['extended','regular_extended','stress'])&cc.comparison.str.startswith('original_aggregate:')]
    fig,ax=plt.subplots(figsize=(6,3)); y=np.arange(len(a)); x=a.mean_delta_pp.to_numpy(); ax.errorbar(x,y,xerr=np.maximum(0,np.vstack([x-a.ci95_low_pp,a.ci95_high_pp-x])),fmt='o',capsize=4); ax.axvline(0,color='gray',ls='--'); ax.set_yticks(y,a.subset.str.replace('_',' ')); ax.set_xlabel('Proposed − matched no pacing (pp), 95% bootstrap CI'); save(fig,'pacing_paired_ci')
    a=ss[(ss.subset=='extended')&ss.experiment.str.contains('turnover')]; fig,ax=plt.subplots(figsize=(10,4)); x=np.arange(len(FR_VARIANT_POLICIES)); w=.19
    for i,e in enumerate(sorted(a.experiment.unique())):
        v=a[a.experiment==e].set_index('policy').reindex(FR_VARIANT_POLICIES).mean_mtr_pct; ax.bar(x+(i-1.5)*w,v,w,label=e.replace('_',' '))
    ax.set_xticks(x,['Local V2G','Single anchor','Static anchors','Myopic','Proposed','No pacing'],rotation=15,ha='right'); ax.set_ylabel('Mean extended MTR (%)'); ax.set_ylim(0,100); ax.legend(frameon=False,fontsize=8); save(fig,'vehicle_level_sensitivity')
    a=pp[(pp.kind=='vehicle_minus_aggregate')&pp.comparison.str.contains('lyapunov_anchor|myopic_anchor|matched_no_pacing')]; fig,ax=plt.subplots(figsize=(8,4)); vals=[]; labels=[]
    for k,g in a.groupby('comparison'):
        vals.append(g.loc[g.is_hilf,'delta_pp'].to_numpy()); labels.append(k.split(' minus ')[0].replace('vehicle_level_turnover_','').replace('lyapunov_anchor','Proposed').replace('myopic_anchor','Myopic').replace('matched_no_pacing','No pacing'))
    if vals and all(len(v) for v in vals):
        ax.boxplot(vals,showfliers=True); ax.set_xticks(np.arange(1,len(labels)+1),labels)
    ax.axhline(0,color='gray',ls='--'); ax.tick_params(axis='x',rotation=25); ax.set_ylabel('Vehicle-level − aggregate MTR (pp)'); save(fig,'vehicle_model_paired_differences')
    if not bounds.empty:
        fig,ax=plt.subplots(figsize=(7,4));
        for label,g in bounds.groupby('is_stress_hilf'):
            ax.scatter(g.duration_h if 'duration_h' in g else g.scenario_index,g.gap_to_upper_bound_pp,s=10,alpha=.6,label='Stress' if label else 'Regular')
        ax.set_xlabel('Outage duration (h)'); ax.set_ylabel('Gap to verified upper bound (pp)'); ax.legend(frameon=False); save(fig,'verified_milp_bound_gaps')


def fr_find_inputs(explicit,root):
    required=set(REQUIRED_FILES.values()); known=required|set(OPTIONAL_FILES.values())
    def extract(path):
        with zipfile.ZipFile(path) as z:
            entries={}
            for name in z.namelist():
                parts=Path(name.replace(chr(92),'/')).parts
                if parts and parts[-1] in known:
                    entries.setdefault(parts[:-1],{})[parts[-1]]=name
            for files in entries.values():
                if required.issubset(files):
                    dest=ensure_dir(root/'_input_extracted')
                    for f in known:
                        if f in files:
                            with z.open(files[f]) as src, open(dest/f,'wb') as dst: shutil.copyfileobj(src,dst)
                        else: (dest/f).unlink(missing_ok=True)
                    return dest
        return None
    if explicit:
        q=Path(explicit).expanduser().resolve()
        if q.is_file() and q.suffix.lower()=='.zip': return extract(q)
        if q.is_dir():
            for d in [q]+[d for d in q.iterdir() if d.is_dir()]+[d for d in q.glob('*/*') if d.is_dir()]:
                if all((d/f).is_file() for f in required): return d
            for f in ZIP_NAMES:
                if (q/f).is_file():
                    found=extract(q/f)
                    if found: return found
        return None
    cwd=Path.cwd().resolve(); here=Path(__file__).resolve().parent
    for base in dict.fromkeys([cwd,here,here.parent,here.parent.parent]):
        for d in [base,base/'data',base/'simulation_input_csv_files',base/'ran_anchor_dataset',base/'ran_anchor_dataset_v3_stochastic_ev']:
            if all((d/f).is_file() for f in required): return d
        for f in ZIP_NAMES:
            if (base/f).is_file():
                found=extract(base/f)
                if found: return found
    return None


def fr_main():
    args=parse_args()
    if args.outdir == "results_v2gran": args.outdir="results_FINAL_REVIEW_v46"
    root=Path(args.outdir).expanduser().resolve(); root.mkdir(parents=True,exist_ok=True)
    if args.figures_only or args.quick_milp or args.weighted_milp_objective or args.non_strict_energy or args.policies:
        raise ValueError("Final runner requires the full policy set, strict energy feasibility and service-first full-horizon MILP; do not use partial pipeline switches.")
    if args.quick: args.n_scenarios=60; args.quick=False
    if not args.synth and not args.no_milp and not _HAVE_GUROBI:
        raise RuntimeError("Gurobi unavailable: use your existing licensed Python environment.")
    clock=time.perf_counter(); status={'version':VERSION,'status':'incomplete','synthetic':args.synth,'full_milp_requested':not args.no_milp,'prior_results_required':False}
    bundle=root/'FOR_REVIEWER_FINAL_AUDIT.zip'; partial=root/'FOR_REVIEWER_INCOMPLETE.zip'
    log=open(root/'final_review_run.log','a',encoding='utf-8'); stdout,stderr=sys.stdout,sys.stderr
    sys.stdout=_Tee(stdout,log); sys.stderr=_Tee(stderr,log)
    success=False
    try:
        hw=resolve_parallel_settings(args); status['parallel']=hw; print('PARALLEL SETTINGS',hw,flush=True)
        if not _HAVE_SCIPY: raise RuntimeError("SciPy is required for the statistical analysis: pip install scipy")
        if not args.no_figures and not _HAVE_MPL: raise RuntimeError("Matplotlib is required for figures: pip install matplotlib")
        if not args.no_milp: validate_gurobi_runtime()
        if args.synth:
            data=synthesise_dataset(root/'_synthetic_input',seed=args.seed,battery_autonomy_h=args.synthetic_battery_autonomy_h)
        else:
            data=fr_find_inputs(args.data_dir,root)
            if data is None: raise FileNotFoundError('Original input CSVs not found. Use --data-dir with the six required input CSV files. No previous results ZIP is required.')
        data=Path(data).resolve(); inputs=load_inputs(data)
        # Use the same input directory for both passes and new experiments.
        args.data_dir=str(data)
        signature={'version':VERSION,'code_sha256':fr_hash(Path(__file__)),'args':{k:v for k,v in vars(args).items() if k not in ('outdir','data_dir')},'inputs':{f:fr_hash(data/f) for f in list(REQUIRED_FILES.values())+list(OPTIONAL_FILES.values()) if (data/f).exists()}}
        signature=json.loads(json.dumps(signature)); sigpath=root/'run_signature.json'
        if sigpath.exists() and json.loads(sigpath.read_text())!=signature:
            raise RuntimeError('Output directory belongs to a different configuration; choose a NEW --outdir (prevents mixing checkpoints).')
        sigpath.write_text(json.dumps(signature,indent=2),encoding='utf-8')
        current_hashes=export_input_checksums(data,root)
        # Prior paper's non-sensitive input fingerprints are embedded only for
        # provenance comparison; no prior result files are needed or read.
        previous_hashes={'01_bs_sites_1km_cluster.csv': '0eeba2a03d88f76a801df5d85c1c1d0d99fc64a4d94060b6d6820527ca13ea47', '02_distance_matrix.csv': 'bd23e5c269952badba50331e563a8172d1dc82189578bc805f9f02cc1f3bf144', '03_transfer_feasibility_matrix.csv': 'f47a617e6bc19817768f117fe3c721b37c83416eb652d926cb4765cf0a2a750f', '04_bs_mode_parameters.csv': 'd7f109da4b1a81c0505d825db3a4aafa4a2b03e3fc86c721cfcc5a01c06eafa5', '07_bs_hourly_traffic_profiles.csv': 'cb2911c2b4a244e59f0254cfea8c7f853f507b977d8a9ee4d2eec4ac70a8f906', '08b_anchor_ev_availability_stochastic_summary.csv': 'f1bdc2d9ac261ddb82ffa3ff54a8aaefeb72589a95b07771ad4a584b670e3a85', '08_anchor_ev_availability_stochastic_scenarios.csv': '6ee7e80a53af147461a0823f6b79f2647684e65035cace008c81d96ef9c610b2'}
        current_hashes['previous_paper_sha256']=current_hashes.filename.map(previous_hashes)
        current_hashes['matches_previous_paper']=current_hashes.sha256.eq(current_hashes.previous_paper_sha256)
        current_hashes.to_csv(root/'input_provenance_comparison.csv',index=False)
        status['required_inputs_match_previous_paper']=bool(current_hashes.loc[current_hashes.required,'matches_previous_paper'].all())
        if not args.synth and not status['required_inputs_match_previous_paper']:
            print('WARNING: input files differ from original paper fingerprints; results will be regenerated and flagged.',flush=True)
        a=deepcopy(args); b=deepcopy(args)
        dir_a=root/'run_A_no_power_limits'; dir_b=root/'run_B_main'
        a.outdir=str(dir_a); b.outdir=str(dir_b)
        a.batt_charge_c_rate=a.batt_discharge_c_rate=0.0; a.no_milp=True; a.no_figures=True
        a.paper_sensitivity=a.revision_sensitivity=a.reviewer_robustness=False; a.skip_tests=True
        for flag in ('v_sweep','horizon_sweep','anchor_sweep','p_static_sweep','battery_autonomy_sweep','traffic_reconstruction_sweep','v2g_participation_sweep','v2g_model_sensitivity','prior_misspecification_sweep','baseline_threshold_tuning','critical_slice_sweep','ablation','aji_sensitivity','all_extras'):
            setattr(a,flag,False)
        b.skip_tests=False
        for label,opt,directory in [('PASS A — no battery power limits',a,dir_a),('PASS B — main paper, full MILP, sensitivities and figures',b,dir_b)]:
            marker=directory/'_stage_complete.json'
            if marker.exists():
                if not (directory/'scenario_results.csv').exists(): raise RuntimeError('Completed stage is missing its results: '+str(directory))
                print(label+' | resumed completed stage',flush=True)
            else:
                report=_run_pass(label,opt,root/'logs'/(directory.name+'.log'))
                if report['status']!='ok': raise RuntimeError(label+' failed; inspect log: '+report['error'])
                marker.write_text(json.dumps(report,indent=2),encoding='utf-8')
        status['stage_reports']=[json.loads((dr/'_stage_complete.json').read_text(encoding='utf-8')) for dr in (dir_a,dir_b)]
        # All comparisons below use freshly generated Pass B, not an external ZIP.
        cfg=SimConfig(**json.loads((dir_b/'run_metadata.json').read_text(encoding='utf-8'))['config'])
        scenarios=pd.read_csv(dir_b/'outage_scenarios.csv',float_precision='round_trip')
        old=pd.read_csv(dir_b/'scenario_results.csv',float_precision='round_trip')
        rep=int(pd.read_csv(dir_b/'representative_selection.csv').iloc[0].scenario_index)
        if len(scenarios)!=cfg.n_scenarios or len(old)!=cfg.n_scenarios*(6 if args.no_milp else 7): raise RuntimeError('Incomplete fresh main run')
        # CSV round-trip scenarios must equal regenerated scenarios (same seed).
        expected_scenarios=OutageModel(cfg).generate(cfg.n_scenarios,cfg.seed)
        pd.testing.assert_frame_equal(scenarios,expected_scenarios,check_dtype=False,check_exact=False,rtol=1e-14,atol=1e-14)
        sa=pd.read_csv(dir_a/'policy_summary.csv'); sb=pd.read_csv(dir_b/'policy_summary.csv')
        cmp=sa.merge(sb,on='policy',suffixes=('_A_nolimit','_B_main'),validate='one_to_one')
        for c in ('mean_qos','mean_qos_hilf','p10_qos_hilf'):
            if c+'_A_nolimit' in cmp: cmp['delta_'+c+'_pp']=100*(cmp[c+'_B_main']-cmp[c+'_A_nolimit'])
        cmp.to_csv(root/'comparison_passA_vs_passB.csv',index=False)
        if not args.no_figures: _review_figures(dir_a,dir_b,ensure_dir(root/'review_figures'))
        out=ensure_dir(root/'run_C_final_validation'); scenarios.to_csv(out/'outage_scenarios.csv',index=False)
        print('PASS C — independent online audit, matched ablation, paired vehicle-level sensitivity, and verified bounds',flush=True)
        status['fresh_main_rows']=len(old); status['stages_A_B_complete']=True
        if args.paper_sensitivity and args.revision_sensitivity:
            mani=pd.read_csv(dir_b/'sensitivity_table_manifest.csv')
            expected_analyses=set(FINAL_REQUIRED_SENSITIVITIES)|{'receiver_weights','controller_lambda_delta','reassociation_order','battery_charge_rate','anchor_placement'}
            missing=expected_analyses-set(mani.analysis)
            if missing: raise RuntimeError('Missing sensitivity outputs: '+str(sorted(missing)))
            status['sensitivity_analyses']=list(mani.analysis)
        for dr in (dir_a,dir_b):
            chk=pd.read_csv(dr/'constraint_audit_summary.csv')
            if set(chk.constraint_class)!=set(ClusterSimulator.AUDIT_CLASSES): raise RuntimeError('Constraint classes incomplete in '+dr.name)
        status['pass_A_violations']=int(pd.read_csv(dir_a/'constraint_audit_summary.csv').n_violations.sum())
        status['pass_B_violations']=int(pd.read_csv(dir_b/'constraint_audit_summary.csv').n_violations.sum())

        if not run_unit_tests(inputs,cfg): raise RuntimeError('Existing unit tests failed')
        assert abs(sum(min(e,3.3*.25) for e in [.1,8])-.925)<1e-12
        model=ClusterModel(inputs,cfg); ex=scenarios.iloc[0]; ev=model.sample_ev_availability(int(ex.scenario_index)); env,fleet,manifest=fr_fleet(model,ex,ev,.5)
        for (b,h),members in fleet.items():
            assert len(members)==int(ev[b,h%24]['v2g_count']) and abs(sum(members.values())-env[b,h%24]['energy'])<1e-9
        (out/'new_unit_tests.json').write_text(json.dumps({'two_vehicle_counterexample':'passed','fleet_counts_and_envelope':'passed','existing_tests':'passed'},indent=2))
        tasks=scenarios.to_dict('records'); paths=fr_parallel(tasks,fr_job,inputs,cfg,rep,args.jobs,out/'_online_checkpoint','ONLINE + MATCHED ABLATION + FLEET')
        rows=[]; timing=[]
        # Stream wide trace tables from each checkpoint; never hold all per-slot outputs in RAM.
        for name in ['temporal','stations','ledger','fleets','individual','site_totals']:
            f=out/(name+'.csv.gz'); first=True
            with gzip.open(f,'wt',encoding='utf-8',newline='') as stream:
                for p in paths:
                    block=fr_read_checkpoint(p); d=pd.DataFrame(block[name])
                    if not d.empty: d.to_csv(stream,index=False,header=first); first=False
        for p in paths:
            block=fr_read_checkpoint(p); rows.extend(block['results']); timing.append(dict(scenario_index=block['scenario_index'],scenario_wall_s=block['scenario_wall_s']))
        df=pd.DataFrame(rows).sort_values(['experiment','policy','scenario_index']); expected=len(scenarios)*(7+2*len(FR_TURNOVER)*len(FR_VARIANT_POLICIES))
        assert len(df)==expected and not df.duplicated(['experiment','policy','scenario_index']).any() and np.isfinite(df.qos).all() and df.qos.between(0,1).all()
        assert df.groupby(['experiment','policy']).scenario_index.nunique().eq(len(scenarios)).all()
        assert len(ClusterSimulator.AUDIT_CLASSES)==36
        # All core metrics finite, and every physical fleet run has vehicle checks.
        assert np.isfinite(df[['qos','demand_h','served_h','v2g_raw_kwh','bat_kwh','runtime_s']]).all().all()
        df.to_csv(out/'scenario_results_all_experiments.csv',index=False); pd.DataFrame(timing).to_csv(out/'scenario_runtime.csv',index=False)
        audit=pd.concat([aggregate_constraint_audit(g,cfg).assign(experiment=e) for e,g in df.groupby('experiment')],ignore_index=True); audit.to_csv(out/'constraint_audit_all.csv',index=False)
        physical=df[df.experiment.str.startswith('vehicle_level')]; va=physical.groupby(['experiment','policy'])[['vehicle_checks','vehicle_violations']].sum(); va['vehicle_max_residual']=physical.groupby(['experiment','policy']).vehicle_max_residual.max(); va.to_csv(out/'vehicle_constraint_audit.csv')
        ss,cc,pp=fr_compare(df,out); reproduction=fr_reproduce(df,old,out)
        raw={}; bounds=pd.DataFrame()
        # Keep the original lexicographic incumbent and secondary metrics; solve only primary objective where needed.
        if not args.no_milp:
            m=old[old.policy=='milp_clairvoyant']
            # Existing callback bounds for unfinished primary passes are retained.
            # For near-unity incumbents the analytical bound MTR<=1 is already tight
            # to 0.001 pp; independently re-solve only the remaining scenarios.
            recoverable=(m.milp_primary_bound_source.isin(['ObjPassN','callback'])
                         & m.milp_full_horizon.astype(bool) & np.isfinite(m.milp_mtr_upper_bound)
                         & (m.milp_mtr_upper_bound>=m.qos-1e-8))
            todo=set(m.loc[(~recoverable)&(m.qos<1-1e-5),'scenario_index'].astype(int))
            status['new_primary_solves_requested']=len(todo)
            if not args.no_milp:
                bp=fr_parallel([r for r in tasks if int(r['scenario_index']) in todo],fr_bound_job,inputs,cfg,rep,args.milp_jobs,out/'_bound_checkpoint','MILP PRIMARY BOUND')
                raw={int(d['scenario_index']):d for d in map(fr_read_checkpoint,bp)}
            bounds=fr_bounds(df,old,raw,out)
            if raw: pd.DataFrame(raw.values()).to_csv(out/'primary_only_solver_results.csv',index=False)
        if not args.no_milp:
            prev=old[old.policy=='milp_clairvoyant']; paper=[]
            for sub,mask in fr_masks(prev).items():
                g=prev.loc[mask]
                if len(g):paper.append(dict(experiment='fresh_lexicographic',policy='milp_clairvoyant',subset=sub,n=len(g),
                    mean_mtr_pct=100*g.qos.mean(),p10_mtr_pct=100*g.qos.quantile(.1),worst_bs_mtr_pct=100*g.worst_bs_mtr.mean(),
                    ev_raw_kwh=g.v2g_raw_kwh.mean(),ev_effective_kwh=g.v2g_kwh.mean(),battery_draw_kwh=g.bat_kwh.mean(),
                    median_runtime_s=g.runtime_s.median(),p95_runtime_s=g.runtime_s.quantile(.95)))
            canonical=pd.concat([ss[ss.experiment=='original_aggregate'],pd.DataFrame(paper)],ignore_index=True)
            canonical.to_csv(out/'paper_main_table_updated.csv',index=False)
        if not args.no_figures: fr_plots(ss,cc,pp,bounds,out)
        (out/'METHOD_AND_INTERPRETATION.md').write_text('''# Final revision evidence

The aggregate benchmark, all original sensitivities and the lexicographic MILP are generated afresh in run_B_main. The fresh lexicographic incumbent remains the comparator for secondary metrics. Additional primary-only solves are solely for verifying a service bound when a usable primary bound was not captured; never mix secondary metrics from these solves. The analytical MTR <= 1 bound is used for near-unity incumbents (within 0.001 pp) and as a conservative fallback. Vehicle-resolved sensitivity is a hypothetical fleet experiment, not measured validation.

Matched no-pacing keeps Proposed mode selection, degradation penalty, tie-breaking, receiver-ranking weights, and dispatch, but forces the queue to zero in both decision functions.

Vehicle experiments preserve the original hourly participant counts and generate a persistent synthetic fleet with independent entry surplus, retained identity, and hourly turnover fractions 0 and 0.5. Both paired models see the same exogenous no-dispatch envelope. The physical model retains actual surplus of continuing vehicles, removes departing vehicles, and constrains individual discharge by remaining energy and charger power. The equivalent cap is conservative for truncated final slots. The 0 and 0.5 turnover fractions are design sensitivities, not empirical dwell-time estimates. Paired fleet tests use new synthetic realizations; do not attribute differences from the original snapshots solely to the physical model. Only within-pair differences isolate the change in EV abstraction. No vehicle-resolved MILP bound is claimed.

For manuscript upper-bound results use run_C_final_validation/milp_gap_summary_verified.csv and milp_bounds_verified.csv (the final verification can improve bounds from run_B_main). Legacy exact_gap column names denote solver-certified incumbent comparisons, not mathematical exactness.

Bootstrap intervals quantify scenario sampling variation conditional on this scenario generation design, not uncertainty in real outage or parking populations. Stress-minus-regular contrast is descriptive; subsets differ in duration and sampling design.

Audit counts are counts of computational checks, not independent samples or proof of field feasibility. Constraint classes have different units. Zero violations is conditional on numerical tolerances.
''',encoding='utf-8')
        status.update(completed_online_runs=len(df),expected_online_runs=expected,aggregate_constraint_checks=int(audit.n_checks.sum()),
                      aggregate_violations=int(audit.n_violations.sum()),vehicle_checks=int(va.vehicle_checks.sum()),vehicle_violations=int(va.vehicle_violations.sum()),
                      baseline_reproduced=reproduction,new_primary_solves=len(raw),bound_conflicts=int(bounds.bound_conflict.sum()) if len(bounds) else None,
                      n_milp_invalid_new_solver_bounds=sum(not d.get('valid_solver_bound',False) for d in raw.values()),
                      n_reference_scenarios=len(scenarios),status='completed')
        issues=[]
        if status['aggregate_violations'] or status['vehicle_violations'] or status['pass_A_violations'] or status['pass_B_violations']:issues.append('constraint violations detected; inspect CSV')
        if reproduction is False:issues.append('independently repeated fresh main online outputs differ; inspect reproduction tables')
        if status['bound_conflicts']:issues.append('MILP bound conflicts')
        if len(bounds) and not bounds.new_denominator_matches.all():issues.append('new MILP demand denominator differs from reference')
        if args.no_milp and not args.synth:issues.append('MILP skipped by user; diagnostic only')
        if status['n_milp_invalid_new_solver_bounds']:issues.append('some new solver bounds unavailable; conservative fallback used')
        if args.synth:issues.append('synthetic test; not paper evidence')
        if not args.synth and not status['required_inputs_match_previous_paper']:issues.append('input fingerprints differ from previous paper; inspect input_provenance_comparison.csv')
        if not args.paper_sensitivity or not args.revision_sensitivity or args.no_figures: issues.append('some paper outputs deliberately disabled; diagnostic only')
        if not args.no_milp and len(bounds)!=len(scenarios): issues.append('MILP bound rows incomplete')
        if not args.no_milp and not old.loc[old.policy=='milp_clairvoyant','milp_full_horizon'].astype(bool).all(): issues.append('some MILP horizons incomplete')
        if not args.no_milp and not old.loc[old.policy=='milp_clairvoyant','milp_solution_count'].gt(0).all(): issues.append('some MILP scenarios lack incumbents')
        for name in ('FINAL_RUN_CHECKLIST.csv','sanity_checks.csv'):
            path=dir_b/name
            if path.exists():
                chk=pd.read_csv(path)
                if 'passed' in chk and not chk.passed.astype(bool).all(): issues.append('main run checklist/sanity flag: '+name)
        success=True
        status['issues']=issues
        status['status']='completed_with_flags' if issues else 'completed_no_detected_violations'
    except BaseException as e:
        status['status']='failed_or_interrupted'; status['error']=repr(e)
        (root/'ERROR_TRACEBACK.txt').write_text(traceback.format_exc(),encoding='utf-8'); raise
    finally:
        status['wall_time_this_invocation_s']=time.perf_counter()-clock
        (root/'FINAL_REVIEW_STATUS.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
        if success: (root/'ERROR_TRACEBACK.txt').unlink(missing_ok=True)
        print(json.dumps(status,indent=2),flush=True); log.flush()
        target=bundle if success else partial
        # Never label a failed run as final. Exclude source data, checkpoints,
        # intermediate bundles, archived outputs, and the previous final ZIP.
        tmp=root/'_bundle.tmp'
        blocked=set(REQUIRED_FILES.values())|set(OPTIONAL_FILES.values())
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for path in sorted(root.rglob('*')):
                rel=path.relative_to(root)
                if (path.is_file() and path.suffix.lower() not in ('.zip','.tmp') and path.name not in blocked
                    and not any(part.startswith('_') for part in rel.parts)):
                    z.write(path,str(rel))
            z.write(Path(__file__).resolve(),'code/'+Path(__file__).name)
        os.replace(tmp,target)
        if success:
            partial.unlink(missing_ok=True); print('SEND THIS ZIP:',bundle,flush=True)
        else:
            print('INCOMPLETE — diagnostic ZIP only:',partial,flush=True)
        sys.stdout,sys.stderr=stdout,stderr; log.close()

if __name__=='__main__':
    from multiprocessing import freeze_support
    freeze_support()
    fr_main()

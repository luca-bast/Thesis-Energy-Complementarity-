"""
38-region Gurobi temporally aggregated energy system model.

38 regions, 3 VRES per region (onshore wind, offshore wind, PV), Li-ion storage,
DC links (losses=0). Optional hydrogen: electrolyzer, CCGT, salt caverns, H2 pipelines.

Default settings (run_38region_tsa_and_solve):
  - use_hydrogen=True, use_seasonal_storage=True when cluster_order is passed
  - Kotzur seasonal storage: inter + intra SoC, total SoC bounded [0, cap]
  - H2 cavern max capacity loaded from CSV when available
  - TSA: k_means, 20 typical periods, 24 h per period

Seasonal: s_inter(seg+1)=s_inter(seg)+w*s_intra(k,T), s_intra(k,0)=0, cyclic inter;
0<=s_inter+w*s_intra<=cap each t.
Electricity balance: Li-ion via intra SoC difference (soc_{p,t}-soc_{p,t+1}) in GWh.
H2 cavern: SoC update uses η^ELY and η^CCGT; no extra cavern charge/discharge efficiencies.

Technology costs are defined in this module. Capacities and power rates in GW;
per-segment energies use dt [h]. VRES capacity maxima are required (n_loc×3 array).
Offshore wind variables are omitted when that region's offshore max cap is 0.
Transmission (DC, H2): objective uses cap * dist_km * (investPerCapacity/ccf + opexPerCapacity).
"""

from __future__ import annotations

from pathlib import Path

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from source_code.paths import ensure_project_on_path

ensure_project_on_path()
# -----------------------------------------------------------------------------
# 38-region model configuration (inlined to keep "build+solve" in one module)
# -----------------------------------------------------------------------------

# 38 regions (NUTS2 Germany, fixed order)
LOCATIONS_38: List[str] = [
    "DEF0", "DE60", "DE91", "DE92", "DE93", "DE94", "DE50",
    "DEA1", "DEA2", "DEA3", "DEA4", "DEA5",
    "DE71", "DE72", "DE73",
    "DEB1", "DEB2", "DEB3",
    "DE11", "DE12", "DE13", "DE14",
    "DE21", "DE22", "DE23", "DE24", "DE25", "DE26", "DE27",
    "DEC0", "DE30", "DE40", "DE80",
    "DED4", "DED2", "DED5",
    "DEE0", "DEG0",
]

# Set to False to use a subset of regions for faster testing.
use_all_regions: bool = True

# Subset used when use_all_regions is False (hardcoded for quick adjustment).
LOCATIONS_SUBSET: List[str] = [
    "DE27", "DE26", "DE80", "DEA1", "DED2", "DE91", "DE23",
]


def get_locations() -> List[str]:
    """Return LOCATIONS_38 if use_all_regions else LOCATIONS_SUBSET."""
    return list(LOCATIONS_38) if use_all_regions else list(LOCATIONS_SUBSET)


# One PV capacity per region = open field + rooftop (combined). Profile = max(open_field_cf, rooftop_cf) per hour.
VRES_NAMES: List[str] = [
    "Wind (onshore)",
    "Wind (offshore)",
    "PV",
]
# Index in VRES_NAMES / vres_capacity_max columns for offshore wind.
VRES_OFFSHORE_INDEX: int = 1

# Investment costs taken from GIT of Kebrich et al. 2025
# Technology cost tables (investment, OPEX, lifetime, interest rate)
VRES_COSTS: Dict[str, Dict[str, float]] = {
    "Wind (onshore)": {"investPerCapacity": 1.0, "opexPerCapacity": 0.025, "interestRate": 0.08, "economicLifetime": 20},
    "Wind (offshore)": {"investPerCapacity": 2.99, "opexPerCapacity": 0.75, "interestRate": 0.08, "economicLifetime": 20},
    "PV": {"investPerCapacity": 0.32, "opexPerCapacity": 0.32 * 0.017, "interestRate": 0.08, "economicLifetime": 20},
}

# Li-ion: investment/opex only (intra SoC enters the electricity balance as soc[p,t]-soc[p,t+1]).
LIION_COSTS: Dict[str, float] = {
    "investPerCapacity": 0.131,
    "opexPerCapacity": 0.00328,
    "interestRate": 0.08,
    "economicLifetime": 15,
}

# DC cables: transmission losses set to 0.
# investPerCapacity / opexPerCapacity: per GW of capacity per km of length.
DC_COSTS: Dict[str, float] = {
    "investPerCapacity": 0.000860,  # one-time cost per GW per km
    "opexPerCapacity": 0.00003,     # annual O&M per GW per km
    "interestRate": 0.08,
    "economicLifetime": 40,
    "losses": 0.0,
}

# --- Hydrogen conversion efficiencies ---
# η^ELY: GW H2 (energy) produced per GW electricity consumed (here 70%).
ELECTROLYZER_COSTS: Dict[str, float] = {
    "investPerCapacity": 0.350,
    "opexPerCapacity": 0.350 * 0.03,
    "interestRate": 0.08,
    "economicLifetime": 10,
    "eta_h2_from_el": 0.7,
}

# η^CCGT: GW electricity produced per GW H2 (energy) consumed — thesis "1 GW H2 -> η GW electricity" (here 60%).
CCGT_COSTS: Dict[str, float] = {
    "investPerCapacity": 0.76,
    "opexPerCapacity": 0.76 * 0.03,
    "interestRate": 0.08,
    "economicLifetime": 20,
    "eta_el_from_h2": 0.6,
}

# Salt caverns (H2): economic fields only; storage dynamics use ELY/CCGT η above + pipe flows.
H2CAVERN_COSTS: Dict[str, float] = {
    "investPerCapacity": 0.0007,
    "opexPerCapacity": 0.0007 * 0.02,
    "interestRate": 0.08,
    "economicLifetime": 40,
}

# Artificial per-node capacity ceilings (min with demand heuristic or salt CSV where applicable).
LI_CAP_MAX_ARTIFICIAL_GWH = 200.0
# Not a physical limit: large numeric ceiling so cap_h2 UB stays finite when salt CSV is absent or raw cap is huge.
# Effective per-region storage UB is min(salt_input_gwh, this) from CSV when salt is present; 0 omits H2 storage.
H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH = 200_000.0
ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW = 200.0
CCGT_CAP_MAX_ARTIFICIAL_GW = 200.0

# Temporary study switch: False disables all artificial numeric capacity ceilings / heuristic UBs.
USE_ARTIFICIAL_CAPACITY_BOUNDS = True

# H2 pipelines: losses=0.
H2PIPELINE_COSTS: Dict[str, float] = {
    "investPerCapacity": 185e-6,   # one-time cost per GW per km
    "opexPerCapacity": 0.000001,  # annual O&M per GW per km
    "interestRate": 0.08,
    "economicLifetime": 40,
    "losses": 0.0,
}

try:
    import gurobipy as gp
    from gurobipy import GRB
    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False
    gp = None
    GRB = None


# Capacity-cost arithmetic is single-sourced in model_costs (shared with Full_gurobi_model).
from source_code.solver.model_costs import (  # noqa: E402
    ccf as _ccf,
    unit_rate as _unit_rate,
    pair_capacity_cost_expr as _shared_pair_cost_expr,
    node_capacity_cost_expr as _shared_node_cost_expr,
)


def _grb_bounds_finite(lb: float, ub: float) -> Tuple[bool, bool]:
    """Return (lb_finite, ub_finite) using Gurobi infinity conventions when available."""
    if GRB is not None:
        # gurobipy exposes GRB.INFINITY only; there is no GRB.NEGATIVE_INFINITY.
        lb_f = lb > -GRB.INFINITY * 0.5
        ub_f = ub < GRB.INFINITY * 0.5
        return lb_f, ub_f
    return abs(lb) < 1e99, abs(ub) < 1e99


def _var_tight_against_bounds(
    x: float,
    lb: float,
    ub: float,
    *,
    tol_abs: float,
    tol_rel: float,
) -> Tuple[bool, bool]:
    """(tight_ub, tight_lb). LB tight only reported when lb > 0 (skip trivial x�0 for lb=0)."""
    lb_f, ub_f = _grb_bounds_finite(lb, ub)
    tol_u = max(tol_abs, tol_rel * max(1.0, abs(ub))) if ub_f else tol_abs
    tol_l = max(tol_abs, tol_rel * max(1.0, abs(lb))) if lb_f else tol_abs
    tight_ub = bool(ub_f and x >= ub - tol_u)
    tight_lb = bool(lb_f and lb > 1e-12 and x <= lb + tol_l)
    return tight_ub, tight_lb


def collect_tight_investment_decisions_gurobi_tsa(
    *,
    cap_vres: Dict[Tuple[int, int], Any],
    cap_li: Any,
    cap_dc: Any,
    cap_h2: Optional[Any] = None,
    cap_h2pipe: Optional[Any] = None,
    cap_h2_store_locs: Optional[List[int]] = None,
    cap_ely: Optional[Any] = None,
    cap_ccgt: Optional[Any] = None,
    locs: List[str],
    loc_pairs: List[Tuple[int, int]],
    n_loc: int,
    n_vres: int,
    use_hydrogen: bool,
    tol_abs: float = 1e-6,
    tol_rel: float = 1e-5,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    After an optimal solve, list capacity variables that sit on a finite LB or UB (within tolerance).
    VRES, Li-ion, DC, H2 cavern (only built storage sites), H2 pipeline, electrolyzer, CCGT.
    LB-tight is omitted when variable lower bound is 0 (would flag every unused site).
    """
    rows: List[Dict[str, Any]] = []
    for (i, v), var in cap_vres.items():
        x, lb, ub = float(var.X), float(var.LB), float(var.UB)
        tu, tl = _var_tight_against_bounds(x, lb, ub, tol_abs=tol_abs, tol_rel=tol_rel)
        if tu or tl:
            rows.append(
                {
                    "group": "cap_vres",
                    "unit": "GW",
                    "location": locs[i],
                    "technology": VRES_NAMES[v],
                    "value": x,
                    "lb": lb,
                    "ub": ub,
                    "tight_ub": tu,
                    "tight_lb": tl,
                }
            )
    for i in range(n_loc):
        var_li = cap_li[i]
        x, lb, ub = float(var_li.X), float(var_li.LB), float(var_li.UB)
        tu, tl = _var_tight_against_bounds(x, lb, ub, tol_abs=tol_abs, tol_rel=tol_rel)
        if tu or tl:
            rows.append(
                {
                    "group": "cap_li",
                    "unit": "GWh",
                    "location": locs[i],
                    "value": x,
                    "lb": lb,
                    "ub": ub,
                    "tight_ub": tu,
                    "tight_lb": tl,
                }
            )
        if use_hydrogen and cap_ely is not None:
            x, lb, ub = float(cap_ely[i].X), float(cap_ely[i].LB), float(cap_ely[i].UB)
            tu, tl = _var_tight_against_bounds(x, lb, ub, tol_abs=tol_abs, tol_rel=tol_rel)
            if tu or tl:
                rows.append(
                    {
                        "group": "cap_ely",
                        "unit": "GW",
                        "location": locs[i],
                        "value": x,
                        "lb": lb,
                        "ub": ub,
                        "tight_ub": tu,
                        "tight_lb": tl,
                    }
                )
        if use_hydrogen and cap_ccgt is not None:
            x, lb, ub = float(cap_ccgt[i].X), float(cap_ccgt[i].LB), float(cap_ccgt[i].UB)
            tu, tl = _var_tight_against_bounds(x, lb, ub, tol_abs=tol_abs, tol_rel=tol_rel)
            if tu or tl:
                rows.append(
                    {
                        "group": "cap_ccgt",
                        "unit": "GW",
                        "location": locs[i],
                        "value": x,
                        "lb": lb,
                        "ub": ub,
                        "tight_ub": tu,
                        "tight_lb": tl,
                    }
                )
    if use_hydrogen and cap_h2 is not None and cap_h2_store_locs:
        for hi, i in enumerate(cap_h2_store_locs):
            x, lb, ub = float(cap_h2[hi].X), float(cap_h2[hi].LB), float(cap_h2[hi].UB)
            tu, tl = _var_tight_against_bounds(x, lb, ub, tol_abs=tol_abs, tol_rel=tol_rel)
            if tu or tl:
                rows.append(
                    {
                        "group": "cap_h2",
                        "unit": "GWh",
                        "location": locs[i],
                        "value": x,
                        "lb": lb,
                        "ub": ub,
                        "tight_ub": tu,
                        "tight_lb": tl,
                    }
                )
    for idx_pair, (a, b) in enumerate(loc_pairs):
        var_dc = cap_dc[idx_pair]
        x, lb, ub = float(var_dc.X), float(var_dc.LB), float(var_dc.UB)
        tu, tl = _var_tight_against_bounds(x, lb, ub, tol_abs=tol_abs, tol_rel=tol_rel)
        if tu or tl:
            rows.append(
                {
                    "group": "cap_dc",
                    "unit": "GW",
                    "end_a": locs[a],
                    "end_b": locs[b],
                    "value": x,
                    "lb": lb,
                    "ub": ub,
                    "tight_ub": tu,
                    "tight_lb": tl,
                }
            )
        if use_hydrogen and cap_h2pipe is not None:
            var = cap_h2pipe[idx_pair]
            x, lb, ub = float(var.X), float(var.LB), float(var.UB)
            tu, tl = _var_tight_against_bounds(x, lb, ub, tol_abs=tol_abs, tol_rel=tol_rel)
            if tu or tl:
                rows.append(
                    {
                        "group": "cap_h2pipe",
                        "unit": "GW",
                        "end_a": locs[a],
                        "end_b": locs[b],
                        "value": x,
                        "lb": lb,
                        "ub": ub,
                        "tight_ub": tu,
                        "tight_lb": tl,
                    }
                )
    summary: Dict[str, int] = {}
    for r in rows:
        g = str(r["group"])
        summary[g] = summary.get(g, 0) + 1
    return rows, summary


def load_regional_tsa_data(
    project_root: str,
    year: int = 2018,
    input_folder: str = "_01InputData",
    locations: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Load regional hourly data and return (8760, n_cols) array and column names.
    Columns: for each location, Wind (onshore), Wind (offshore), PV (combined); then demand per location.
    PV profile = max(open_field_cf, rooftop_cf) per hour so one capacity can produce up to the better of the two.
    CSVs unchanged: we read one PV file (or two if present) and combine in code. Units: GW scale (not MW).
    If locations is None, uses get_locations() (full 38 or subset from config).
    """
    base = os.path.join(project_root, input_folder)
    locs = list(locations) if locations is not None else get_locations()

    wind_onshore = pd.read_csv(os.path.join(base, "WindOnshore", f"Winddata{year}.csv"), index_col=0)
    wind_offshore = pd.read_csv(os.path.join(base, "WindOffshore", f"Offshoredata{year}.csv"), index_col=0)
    pv = pd.read_csv(os.path.join(base, "PV", f"PVdata{year}.csv"), index_col=0)
    demand = pd.read_csv(os.path.join(base, "Demand", "El_demand_2050_DE_processed.csv"), index_col=0)

    def align_38(df: pd.DataFrame, name: str) -> pd.DataFrame:
        common = [c for c in locs if c in df.columns]
        out = pd.DataFrame(index=df.index, columns=locs, dtype=float)
        for c in common:
            out[c] = df[c].values
        missing = [c for c in locs if c not in common or out[c].isna().any()]
        if missing:
            raise ValueError(
                f"Regional data '{name}' has missing or invalid values for locations: {missing[:20]}{'...' if len(missing) > 20 else ''}. "
                f"Fix input data; do not use dummy data."
            )
        return out

    wind_onshore = align_38(wind_onshore, "WindOnshore")
    wind_offshore = align_38(wind_offshore, "WindOffshore")
    pv = align_38(pv, "PV")
    demand = align_38(demand, "Demand")

    # One PV column per region: same CSV column used for both open field and rooftop -> use as single profile
    cols = []
    parts = []
    for loc in locs:
        parts.append(wind_onshore[loc].values)
        cols.append(f"{loc}_Wind (onshore)")
        parts.append(wind_offshore[loc].values)
        cols.append(f"{loc}_Wind (offshore)")
        parts.append(pv[loc].values)
        cols.append(f"{loc}_PV")
    for loc in locs:
        parts.append(demand[loc].values)
        cols.append(f"{loc}_demand")

    T = min(len(p) for p in parts)
    data = np.column_stack([p[:T] for p in parts])
    return data, cols


def load_transmission_eligible_loc_pairs(
    project_root: str,
    locations: List[str],
    input_folder: str = "_01InputData",
    eligibility_filename: str = "EligibilityNUTS2.csv",
) -> List[Tuple[int, int]]:
    """
    Pairs (i, j) with i < j allowed for DC and H2 pipeline links when restricting to the
    neighbour/eligibility graph (clustering eligibility matrix).
    """
    path = os.path.join(project_root, input_folder, "Distances", eligibility_filename)
    df = pd.read_csv(path, index_col=0)
    df = df.reindex(index=locations, columns=locations)
    n = len(locations)
    pairs: List[Tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            v = df.iloc[i, j]
            if pd.notna(v) and float(v) != 0.0:
                pairs.append((i, j))
    return pairs


def build_typical_periods_regional(
    hourly_data: np.ndarray,
    column_names: List[str],
    cluster_order: np.ndarray,
    hours_per_period: int = 24,
) -> Tuple[List[np.ndarray], List[int]]:
    """
    From full hourly (T, 190) and cluster_order (length N = T/24), build typical_periods list and period_occurrences.
    For regular (e.g. k-means) TSA: each typical period is the mean of all periods in that cluster.
    Note: mean aggregation can under-represent VRES (average CF < peak CF), which can make the optimizer prefer H2.
    """
    T, n_cols = hourly_data.shape
    N = T // hours_per_period
    K = int(np.max(cluster_order)) + 1
    typical_profiles = []
    for k in range(K):
        mask = cluster_order == k
        if not np.any(mask):
            typical_profiles.append(np.zeros((hours_per_period, n_cols)))
            continue
        blocks = []
        for period_id in np.where(mask)[0]:
            start = period_id * hours_per_period
            blocks.append(hourly_data[start : start + hours_per_period])
        typical_profiles.append(np.mean(blocks, axis=0))
    period_occurrences = [int(np.sum(cluster_order == k)) for k in range(K)]
    return typical_profiles, period_occurrences


def build_segment_profiles_from_reference_typical_periods(
    reference_typical_periods: List[np.ndarray],
    segment_typical_period: np.ndarray,
    segment_lengths: List[int],
    reference_hours: Optional[int] = None,
    reference_typical_lengths: Optional[List[int]] = None,
) -> List[np.ndarray]:
    """
    Build one profile per chronological segment. Each segment s keeps its length L_s
    (no interpolation). The typical period k_s replaces this segment in order.
    So that seasonal storage behaves as if the time horizon did not change, demand
    and supply are scaled by (L_s / T_typical): for a segment of length 10 represented
    by a typical of length 30, scale by 10/30; for length 5, scale by 5/30.
    So: segment_profiles[s][t, :] = ref[k_s][t % T_k, :] * (L_s / T_k).
    ref[k_s] is used cyclically if L_s > T_k. No resampling or interpolation.
    reference_typical_lengths: if provided, T_k = reference_typical_lengths[k];
    else T_k = reference_typical_periods[k].shape[0]. reference_hours is ignored
    when reference_typical_lengths is provided.
    Returns list of arrays, segment_profiles[s].shape = (L_s, n_cols).
    """
    N_seg = len(segment_lengths)
    if len(segment_typical_period) != N_seg:
        raise ValueError("segment_typical_period length must equal segment_lengths length")
    K = len(reference_typical_periods)
    segment_profiles = []
    for s in range(N_seg):
        k = int(segment_typical_period[s])
        k = max(0, min(k, K - 1))
        L_s = int(segment_lengths[s])
        if L_s <= 0:
            L_s = 1
        ref = np.asarray(reference_typical_periods[k])
        T_k = (
            int(reference_typical_lengths[k])
            if reference_typical_lengths is not None and k < len(reference_typical_lengths)
            else ref.shape[0]
        )
        if T_k <= 0:
            T_k = 1
        scale = L_s / float(T_k)
        # Segment has L_s timesteps; use ref cyclically (by ref length) and scale so energy ~ L_s
        L_ref = ref.shape[0]
        prof = np.zeros((L_s, ref.shape[1]))
        for t in range(L_s):
            prof[t] = ref[t % L_ref] * scale
        segment_profiles.append(prof)
    return segment_profiles


def build_typical_periods_regional_from_calendar_days(
    hourly_data: np.ndarray,
    typical_calendar_day_indices: List[int],
    hours_per_period: int = 24,
) -> List[np.ndarray]:
    """
    Build 38-region typical profiles from fixed calendar-day medoids (K slices of length 24h).
    """
    T = int(hourly_data.shape[0])
    if hours_per_period <= 0:
        raise ValueError("hours_per_period must be positive.")
    n_days = T // hours_per_period
    if T % hours_per_period != 0:
        raise ValueError(
            f"hourly_data length T={T} must be divisible by hours_per_period={hours_per_period}."
        )
    out: List[np.ndarray] = []
    for day_idx in typical_calendar_day_indices:
        d = int(day_idx)
        if d < 0 or d >= n_days:
            raise ValueError(
                f"typical_calendar_day_indices contains invalid day {d}; expected 0..{n_days - 1}."
            )
        start = d * hours_per_period
        end = start + hours_per_period
        out.append(np.asarray(hourly_data[start:end], dtype=float).copy())
    return out


def prepare_irregular_solver_mapping(
    typical_profiles: List[np.ndarray],
    segment_typical_period: np.ndarray,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    For irregular Kotz TSA: pass unscaled 24h typical profiles and segment→typical mapping.
    Duration enters via inter_link_scale = L_o/L_k on inter storage links only.
    """
    K = len(typical_profiles)
    segment_typical = np.asarray(segment_typical_period, dtype=int)
    cluster_order = np.clip(segment_typical, 0, max(K - 1, 0))
    out = [np.asarray(p, dtype=float).copy() for p in typical_profiles]
    return out, cluster_order


def compute_typical_timestep_weights(
    cluster_order: np.ndarray,
    n_typical: int,
    hours_per_period: int,
    segment_lengths: Optional[List[int]] = None,
) -> List[float]:
    """
    Per-typical timestep weight for post-processing (LOLP, dashboard energy totals).

    Regular (segment_lengths None): count of calendar slots mapped to k (legacy day counts).
    Irregular: sum of segment hours mapped to k, divided by L_k (= sum of L_o/L_k).
    """
    k_n = int(max(0, n_typical))
    if k_n == 0:
        return []
    L_k = float(hours_per_period)
    if L_k <= 0:
        raise ValueError(f"hours_per_period must be > 0 (got {hours_per_period}).")
    dur_h = [0.0] * k_n
    co = np.asarray(cluster_order, dtype=int).ravel()
    if segment_lengths is not None:
        seg_lens = [float(x) for x in segment_lengths]
        if len(seg_lens) != len(co):
            raise ValueError(
                f"compute_typical_timestep_weights: len(segment_lengths)={len(seg_lens)} "
                f"!= len(cluster_order)={len(co)}."
            )
        for s in range(len(co)):
            ki = int(co[s])
            if 0 <= ki < k_n:
                dur_h[ki] += seg_lens[s]
    else:
        for s in range(len(co)):
            ki = int(co[s])
            if 0 <= ki < k_n:
                dur_h[ki] += L_k
    return [dur_h[i] / L_k for i in range(k_n)]


def build_and_solve_gurobi_tsa_38regions(
    typical_periods: List[np.ndarray],
    column_names: List[str],
    hours_per_period: int,
    distances_km: pd.DataFrame,
    locations: Optional[List[str]] = None,
    hours_per_timestep: float = 1.0,
    typical_period_nominal_hours: Optional[float] = None,
    use_hydrogen: bool = True,
    h2_cavern_max_cap: Optional[Union[pd.Series, Dict[str, float]]] = None,
    vres_capacity_max: Optional[np.ndarray] = None,  # required at runtime; see validation below
    cluster_order: Optional[np.ndarray] = None,
    segment_lengths: Optional[List[int]] = None,
    regular: bool = True,
    verbose: bool = True,
    mip_gap: Optional[float] = None,
    method: Optional[int] = None,
    crossover: Optional[int] = None,
    numeric_focus: Optional[int] = None,
    scale_flag: Optional[int] = None,
    aggregate: Optional[int] = None,
    use_seasonal_storage_override: Optional[bool] = None,
    loc_pairs: Optional[List[Tuple[int, int]]] = None,
    simple_formulation: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Build and solve 38-region TSA model.
    VRES (38×3), demand, Li-ion (Kotzur intra SoC in power balance as soc_{p,t}-soc_{p,t+1}; lossless), DC (losses=0).
    Electricity balance is in GWh per segment: VRES generation uses mean power × dt; demand uses mean power × dt;
    DC/H2 flows are energy per segment with |flow| ≤ cap × dt.
    Default use_hydrogen=True: Electrolyzer, CCGT, Salt caverns (H2), H2 pipelines (losses=0).
    Seasonal (Kotzur) when use_seasonal_storage=True: inter + intra dynamics, year-cyclic inter, and combined
    capacity on soc_inter + soc_intra (no L_o/L_k weight on capacity for now). If simple_formulation (default): use intra-period max/min envelope
    variables per (region, typical period) and bind total SoC via soc_inter + soc_intra_max/min.
    If not simple_formulation (precise): enforce bounds at every intra timestep t in 0..T.
    Non-seasonal when use_seasonal_storage=False: single Li & H2 state per typical period (cyclic soc[T]=soc[0]),
    no inter variables (only when cluster_order is empty or use_seasonal_storage_override=False).

    regular: True = regular TSA (N equal-length segments, one per period). If segment_lengths is None,
    segment_lengths is set to [hours_per_period] * N so that L_i/L_k = 1. False = irregular TSA;
    segment_lengths must be provided by the caller (variable-length segments).
    Capacity bounds (Li-ion and H2): soc_inter + intra (unweighted); Kotz L_o/L_k remains on inter links only.
    Commodity balances (seasonal): unscaled electricity over l=1..L_k per typical k (no L_o/L_k);
    Kotz weights apply only on inter storage links (not on storage capacity envelopes).
    Post-processing weights: ``compute_typical_timestep_weights``.

    Salt cavern (h2_cavern_max_cap): with artificial bounds on, each region uses UB [GWh] =
    min(100000 artificial numerics ceiling, finite salt value from input); salt 0 or missing finite cell →
    no H2 storage variables there. With artificial bounds off, UB [GWh] = finite salt input per region (no artificial cap).
    When no salt CSV is passed (h2_cavern_max_cap None): with artificial bounds on every region gets UB = 100000 GWh;
    with artificial bounds off every region gets UB = infinity.
    Electrolyzer/CCGT and Li-ion: fixed artificial caps only when artificial bounds are on; infinity when off.
    H2 conversion: η^ELY = eta_h2_from_el; η^CCGT = eta_el_from_h2; H2 withdrawal = P_ccgt*dt/η^CCGT.

    vres_capacity_max: Required (n_loc, 3) array of finite GW caps per region and VRES technology.
    No curtailment/spill variable is used in the thesis-aligned power balance.
    Heuristic capacity boxes (numerics / Big-M): DC and H2 pipeline GW ≤ 2 × global peak demand [GW];
    Li/H2 storage variable boxes follow the Li and H2 effective caps above.

    loc_pairs: If None, all unordered region pairs get DC (and H2 pipeline if hydrogen on).
    If a list of (i, j) with 0 <= i < j < n_loc, only those pairs get transmission variables
    (e.g. from load_transmission_eligible_loc_pairs / EligibilityNUTS2.csv).

    Solver params: a fixed base preset is always applied (Method=2 barrier, BarConvTol=1e-5,
    BarHomogeneous=1, Crossover=0, AggFill=1, Presolve=2). Optional arguments from CSV/CLI overlay
    only when set to a non-default value for Method/Crossover, or when set at all for MIPGap /
    NumericFocus (>=0 only; -1 or None omits NumericFocus) / ScaleFlag (>=0 only; -1 or None omits) /
    Aggregate (when aggregate is not None).

    Model size (order of magnitude): n_loc=38, n_pairs=len(loc_pairs) (703 if full), K=typical periods, T=hours_per_period, N=len(cluster_order).
    """
    if not GUROBI_AVAILABLE:
        return None, {"status": "ERROR", "message": "gurobipy not installed"}

    # Kotz TSA paper alignment: fixed formulation choices (no legacy toggles).
    use_hydrogen = True
    simple_formulation = True

    locs = locations or list(LOCATIONS_38)
    n_loc = len(locs)
    if loc_pairs is None:
        _loc_pairs: List[Tuple[int, int]] = [
            (i, j) for i in range(n_loc) for j in range(n_loc) if i < j
        ]
    else:
        _loc_pairs = list(loc_pairs)
        for i, j in _loc_pairs:
            if not (0 <= i < j < n_loc):
                raise ValueError(
                    f"Invalid loc_pair ({i}, {j}) for n_loc={n_loc}; expected 0 <= i < j < n_loc."
                )
        if not _loc_pairs:
            raise ValueError("loc_pairs is empty; need at least one transmission edge.")
    loc_pairs = _loc_pairs
    n_vres = len(VRES_NAMES)
    K = len(typical_periods)
    T = int(hours_per_period)
    if typical_periods:
        T = int(np.asarray(typical_periods[0]).shape[0])
    for k in range(K):
        if int(np.asarray(typical_periods[k]).shape[0]) != T:
            raise ValueError("All typical_periods must have identical timestep counts.")
    dt_by_k_t: List[List[float]] = [[float(hours_per_timestep)] * T for _ in range(K)]
    max_dt = max(max(row) for row in dt_by_k_t) if dt_by_k_t else float(hours_per_timestep)
    use_seasonal_storage = cluster_order is not None and len(cluster_order) > 0
    if use_seasonal_storage_override is not None:
        use_seasonal_storage = bool(use_seasonal_storage_override)
    if use_seasonal_storage:
        cluster_order = np.asarray(cluster_order, dtype=int)
        N = len(cluster_order)
        cluster_order = np.clip(cluster_order, 0, K - 1)  # ensure indices in 0..K-1
        # Regular TSA: N equal-length segments; infer segment_lengths if not provided.
        if regular and (segment_lengths is None or len(segment_lengths) != N):
            segment_lengths = [hours_per_period] * N
        # Weight L_i/L_k (segment length / typical period length) for inter linking and combined bounds (PDF formulation).
        if segment_lengths is not None and len(segment_lengths) == N:
            L_k = float(typical_period_nominal_hours if typical_period_nominal_hours is not None else hours_per_period)
            inter_link_scale = [float(segment_lengths[seg]) / L_k for seg in range(N)]
        else:
            inter_link_scale = [1.0] * N
    else:
        N = 0
        inter_link_scale = []

    # Loose box on intra SoC (paper bounds total SoC = inter + w*intra); scale when w<1.
    _intra_box_scale = 1.0
    if use_seasonal_storage and N > 0 and inter_link_scale:
        w_min_tr = min(float(x) for x in inter_link_scale)
        _intra_box_scale = max(1.0, 1.0 / max(w_min_tr, 1e-12))

    def col_vres(loc_idx: int, tech_idx: int) -> int:
        return loc_idx * n_vres + tech_idx
    def col_demand(loc_idx: int) -> int:
        return n_loc * n_vres + loc_idx

    # --- Required VRES capacity max (GW): every (region, tech) must be finite and >= 0 ---
    if vres_capacity_max is None:
        raise ValueError(
            "vres_capacity_max is required: ndarray of shape (n_loc, n_vres) with finite, non-negative GW caps "
            "(use load_vres_capacity_max_caps after ensuring all MaxCap CSVs cover every region)."
        )
    vcm = np.asarray(vres_capacity_max, dtype=float)
    if vcm.shape != (n_loc, n_vres):
        raise ValueError(
            f"vres_capacity_max must have shape ({n_loc}, {n_vres}), got {vcm.shape}."
        )
    if not np.all(np.isfinite(vcm)):
        raise ValueError(
            "vres_capacity_max contains non-finite values (inf/nan). "
            "Fix _01InputData MaxCap CSVs so each region has finite caps for onshore, offshore, and PV."
        )
    if np.any(vcm < 0):
        raise ValueError("vres_capacity_max must be >= 0 for all entries.")

    # --- Demand statistics: peak [GW], regional weighted energy ∑_p w_p ∑_t d Δt [GWh] (same units as GW·h) ---
    SPILL_BOUND_DEMAND_FACTOR = 5.0
    DC_TRANSMISSION_CAP_PEAK_DEMAND_FACTOR = 2.0
    H2_PIPE_TRANSMISSION_CAP_PEAK_DEMAND_FACTOR = 2.0
    DC_TRANSMISSION_CAP_FLAT_UB_GW = 100.0
    H2_PIPE_TRANSMISSION_CAP_FLAT_UB_GW = 100.0

    global_max_demand_gw = 0.0
    D_i_max_demand_energy = np.zeros(n_loc, dtype=float)
    for p in range(K):
        block = np.asarray(typical_periods[p], dtype=float)
        for t in range(T):
            dt = float(dt_by_k_t[p][t])
            for i in range(n_loc):
                d = float(block[t, col_demand(i)])
                if not np.isfinite(d):
                    raise ValueError(f"Non-finite electricity demand at typical period {p}, t={t}, region index {i}.")
                if d > global_max_demand_gw:
                    global_max_demand_gw = d
                D_i_max_demand_energy[i] = max(D_i_max_demand_energy[i], d * dt)

    if USE_ARTIFICIAL_CAPACITY_BOUNDS:
        spill_upper_bound_gw = float(GRB.INFINITY)
        dc_transmission_cap_ub_gw = float(DC_TRANSMISSION_CAP_FLAT_UB_GW)
        h2_pipe_transmission_cap_ub_gw = float(H2_PIPE_TRANSMISSION_CAP_FLAT_UB_GW)
    else:
        spill_upper_bound_gw = float(GRB.INFINITY)
        dc_transmission_cap_ub_gw = float(GRB.INFINITY)
        h2_pipe_transmission_cap_ub_gw = float(GRB.INFINITY)
    li_max_regional_weighted_demand_energy = float(np.max(D_i_max_demand_energy))
    # Li-ion: fixed artificial UB only (no demand-derived cap), unless deactivated.
    li_cap_ub_gwh = (
        np.full(n_loc, float(LI_CAP_MAX_ARTIFICIAL_GWH), dtype=float)
        if USE_ARTIFICIAL_CAPACITY_BOUNDS
        else np.full(n_loc, float(GRB.INFINITY), dtype=float)
    )

    h2_cap_ub_gwh: Optional[np.ndarray] = None
    h2_has_storage = np.zeros(n_loc, dtype=bool)
    h2_store_locs: List[int] = []
    if use_hydrogen:
        # Raw salt max [GWh] from CSV when provided (nan = missing cell).
        h2_input_raw = np.full(n_loc, np.nan, dtype=float)
        if h2_cavern_max_cap is not None:
            _h2_max_d = h2_cavern_max_cap if isinstance(h2_cavern_max_cap, dict) else h2_cavern_max_cap.to_dict()
            for i in range(n_loc):
                val = _h2_max_d.get(locs[i])
                if val is not None and pd.notna(val):
                    vf = float(val)
                    if np.isfinite(vf):
                        h2_input_raw[i] = vf
        h2_cap_ub_gwh = np.zeros(n_loc, dtype=float)
        for i in range(n_loc):
            if h2_cavern_max_cap is None:
                # No salt CSV: artificial UB only (numerics), not a physical capacity.
                h2_cap_ub_gwh[i] = (
                    float(H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH)
                    if USE_ARTIFICIAL_CAPACITY_BOUNDS
                    else float(GRB.INFINITY)
                )
                h2_has_storage[i] = True
                h2_store_locs.append(i)
                continue
            raw = h2_input_raw[i]
            if not np.isfinite(raw):
                # CSV provided but no finite value for this region: no min(50k, input) → omit storage vars.
                h2_has_storage[i] = False
                h2_cap_ub_gwh[i] = 0.0
                continue
            if raw <= 1e-12:
                h2_has_storage[i] = False
                h2_cap_ub_gwh[i] = 0.0
                continue
            # Actual cap from input; optional clipping to artificial 50k GWh ceiling for numerics.
            h2_cap_ub_gwh[i] = (
                min(float(raw), float(H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH))
                if USE_ARTIFICIAL_CAPACITY_BOUNDS
                else float(raw)
            )
            h2_has_storage[i] = True
            h2_store_locs.append(i)

    t_build_start = time.perf_counter()
    m = gp.Model("TSA_38regions")

    def _apply_params(params: Dict[str, Any]) -> Dict[str, Any]:
        applied: Dict[str, Any] = {}
        for k, v in params.items():
            try:
                m.setParam(str(k), v)
                applied[str(k)] = v
            except Exception:
                # Ignore unknown/unsupported params across Gurobi versions.
                pass
        return applied

    # --- Gurobi parameters: fixed base preset + optional CSV/CLI overrides ---
    _BASE_SOLVER: Dict[str, Any] = {
        "Method": 2,
        "BarConvTol": 1e-5,
        "BarHomogeneous": 1,
        "Crossover": 0,
        "AggFill": 1,
        "Presolve": 2,
    }
    solver_params = dict(_BASE_SOLVER)
    if method is not None and int(method) != int(_BASE_SOLVER["Method"]):
        solver_params["Method"] = int(method)
    if crossover is not None and int(crossover) != int(_BASE_SOLVER["Crossover"]):
        solver_params["Crossover"] = int(crossover)
    if mip_gap is not None:
        solver_params["MIPGap"] = float(mip_gap)
    if numeric_focus is not None:
        _nf = int(numeric_focus)
        if _nf >= 0:
            solver_params["NumericFocus"] = _nf
    if scale_flag is not None:
        _sf = int(scale_flag)
        if _sf >= 0:
            solver_params["ScaleFlag"] = _sf
    if aggregate is not None:
        solver_params["Aggregate"] = int(aggregate)

    if verbose:
        _apply_params({"OutputFlag": 1, "LogToConsole": 1})
    else:
        _apply_params({"OutputFlag": 0, "LogToConsole": 0})

    applied_stage1 = _apply_params(solver_params)
    if verbose:
        print(
            "Gurobi: solver params — "
            + ", ".join(f"{k}={v}" for k, v in sorted(solver_params.items()))
        )

    # --- Variables ---
    # Finite variable bounds where implied by cap UBs (|flow|≤cap_link) improve numerics.
    # Omit cap_vres for offshore wind when regional max cap is 0 (no redundant variable).
    cap_vres: Dict[Tuple[int, int], Any] = {}
    n_vres_omitted_offshore_zero = 0
    for i in range(n_loc):
        for v in range(n_vres):
            if v == VRES_OFFSHORE_INDEX and float(vcm[i, v]) <= 1e-12:
                n_vres_omitted_offshore_zero += 1
                continue
            cap_vres[(i, v)] = m.addVar(
                lb=0.0,
                ub=float(vcm[i, v]),
                name=f"cap_vres_{i}_{v}",
            )

    cap_li = m.addVars(
        n_loc,
        lb=0,
        ub=[float(li_cap_ub_gwh[i]) for i in range(n_loc)],
        name="cap_li",
    )

    # Li-ion intra SoC: seasonal Kotzur (can be negative); bounds are loose boxes—capacity is on (inter + w*intra).
    soc = m.addVars(n_loc, K, T + 1, name="soc")
    for i in range(n_loc):
        ub_i = float(li_cap_ub_gwh[i])
        if use_seasonal_storage:
            span = float(ub_i * _intra_box_scale)
            lb_i, ub_s = -span, span
        else:
            lb_i, ub_s = 0.0, ub_i
        for p in range(K):
            for tt in range(T + 1):
                soc[i, p, tt].lb = lb_i
                soc[i, p, tt].ub = ub_s
    soc_intra_li_max: Optional[Any] = None
    soc_intra_li_min: Optional[Any] = None
    if use_seasonal_storage:
        soc_inter_li = m.addVars(n_loc, N + 1, lb=0, name="soc_inter_li")
        for i in range(n_loc):
            u = float(li_cap_ub_gwh[i])
            for s in range(N + 1):
                soc_inter_li[i, s].ub = u
        if simple_formulation:
            # Intra extrema sign convention:
            # - max envelope should be non-negative
            # - min envelope should be non-positive
            soc_intra_li_max = m.addVars(n_loc, K, lb=0.0, name="soc_intra_li_max")
            soc_intra_li_min = m.addVars(n_loc, K, lb=-GRB.INFINITY, ub=0.0, name="soc_intra_li_min")
    cap_dc = m.addVars(len(loc_pairs), lb=0, ub=float(dc_transmission_cap_ub_gw), name="cap_dc")
    if USE_ARTIFICIAL_CAPACITY_BOUNDS:
        _flow_energy_box = float(dc_transmission_cap_ub_gw) * float(max_dt)
        flow_dc = m.addVars(
            len(loc_pairs),
            K,
            T,
            lb=-_flow_energy_box,
            ub=_flow_energy_box,
            name="flow_dc",
        )
    else:
        flow_dc = m.addVars(
            len(loc_pairs),
            K,
            T,
            lb=-GRB.INFINITY,
            ub=GRB.INFINITY,
            name="flow_dc",
        )

    nh2 = len(h2_store_locs) if use_hydrogen else 0
    i_to_hi: Dict[int, int] = {reg_i: jj for jj, reg_i in enumerate(h2_store_locs)} if use_hydrogen else {}
    cap_h2: Optional[Any] = None
    soc_intra_h2: Optional[Any] = None
    soc_inter_h2: Optional[Any] = None
    soc_intra_h2_max: Optional[Any] = None
    soc_intra_h2_min: Optional[Any] = None
    flow_h2pipe_inter: Optional[Any] = None
    if use_hydrogen:
        cap_ely = m.addVars(
            n_loc,
            lb=0,
            ub=float(ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW) if USE_ARTIFICIAL_CAPACITY_BOUNDS else GRB.INFINITY,
            name="cap_ely",
        )
        op_ely = m.addVars(n_loc, K, T, lb=0, name="op_ely")  # electricity in [GW_el]
        cap_ccgt = m.addVars(
            n_loc,
            lb=0,
            ub=float(CCGT_CAP_MAX_ARTIFICIAL_GW) if USE_ARTIFICIAL_CAPACITY_BOUNDS else GRB.INFINITY,
            name="cap_ccgt",
        )
        op_ccgt = m.addVars(n_loc, K, T, lb=0, name="op_ccgt")  # electricity out [GW_el]
        if nh2 > 0:
            cap_h2 = m.addVars(
                nh2,
                lb=0,
                ub=[float(h2_cap_ub_gwh[h2_store_locs[hi]]) for hi in range(nh2)],
                name="cap_h2",
            )
            if use_seasonal_storage:
                soc_inter_h2 = m.addVars(nh2, N + 1, lb=0, name="soc_inter_h2")
                for hi in range(nh2):
                    u = float(h2_cap_ub_gwh[h2_store_locs[hi]])
                    for s in range(N + 1):
                        soc_inter_h2[hi, s].ub = u
            else:
                soc_intra_h2 = m.addVars(nh2, K, T + 1, name="soc_intra_h2")
                for hi in range(nh2):
                    u = float(h2_cap_ub_gwh[h2_store_locs[hi]])
                    span = u
                    for p in range(K):
                        for tt in range(T + 1):
                            soc_intra_h2[hi, p, tt].lb = -span
                            soc_intra_h2[hi, p, tt].ub = span
        cap_h2pipe = m.addVars(len(loc_pairs), lb=0, ub=float(h2_pipe_transmission_cap_ub_gw), name="cap_h2pipe")
        if use_seasonal_storage:
            # Coarse seasonal H2 transmission at original-period level (paper-style inter recursion).
            if USE_ARTIFICIAL_CAPACITY_BOUNDS:
                _h2_flow_energy_box = float(h2_pipe_transmission_cap_ub_gw) * float(max(hours_per_period, 1))
                flow_h2pipe_inter = m.addVars(
                    len(loc_pairs),
                    N,
                    lb=-_h2_flow_energy_box,
                    ub=_h2_flow_energy_box,
                    name="flow_h2pipe_inter",
                )
            else:
                flow_h2pipe_inter = m.addVars(
                    len(loc_pairs),
                    N,
                    lb=-GRB.INFINITY,
                    ub=GRB.INFINITY,
                    name="flow_h2pipe_inter",
                )
        else:
            flow_h2pipe = m.addVars(
                len(loc_pairs),
                K,
                T,
                lb=-GRB.INFINITY,
                ub=GRB.INFINITY,
                name="flow_h2pipe",
            )

    loc_pair_to_idx = {p: i for i, p in enumerate(loc_pairs)}
    # For each node i, (pair_idx, coeff) such that net DC/H2 import from links = sum coeff * flow[pair_idx].
    # Same signs as the former full-graph loop: lower index a sees -flow, higher index b sees +flow (pair a<b).
    pair_flow_incident: List[List[Tuple[int, float]]] = [[] for _ in range(n_loc)]
    for idx_pair, (a, b) in enumerate(loc_pairs):
        pair_flow_incident[a].append((idx_pair, -1.0))
        pair_flow_incident[b].append((idx_pair, 1.0))

    def _add_pair_flow_energy_limits(flow_var: Any, cap_var: Any, name_prefix: str) -> None:
        """Energy moved per segment: |flow| ≤ cap [GW] × dt [h] → GWh."""
        for idx, (i, j) in enumerate(loc_pairs):
            for p in range(K):
                for t in range(T):
                    dt = float(dt_by_k_t[p][t])
                    m.addConstr(
                        flow_var[idx, p, t] <= cap_var[idx] * dt,
                        name=f"{name_prefix}_ub_{i}_{j}_p{p}_t{t}",
                    )
                    m.addConstr(
                        flow_var[idx, p, t] >= -cap_var[idx] * dt,
                        name=f"{name_prefix}_lb_{i}_{j}_p{p}_t{t}",
                    )

    def _read_pair_distance_km(i: int, j: int, carrier_label: str) -> float:
        try:
            dist_km = float(distances_km.loc[locs[i], locs[j]])
        except Exception as e:
            raise ValueError(
                f"{carrier_label} distance read error for ({locs[i]}, {locs[j]}): {e}. "
                "Do not use dummy data; fix distance matrix or input."
            ) from e
        if np.isnan(dist_km) or dist_km <= 0:
            raise ValueError(
                f"{carrier_label} distance for ({locs[i]}, {locs[j]}) is missing or non-positive: {dist_km}. "
                "Do not use dummy data; fix distance matrix."
            )
        return dist_km

    def _pair_capacity_cost_expr(cap_var: Any, costs: Dict[str, float], carrier_label: str):
        return _shared_pair_cost_expr(
            cap_var, costs, carrier_label,
            loc_pairs=loc_pairs, read_distance_km=_read_pair_distance_km,
        )

    def _pair_capacity_cost_value(cap_var: Any, costs: Dict[str, float], carrier_label: str) -> float:
        rate = _unit_rate(costs)
        return float(
            sum(
                cap_var[idx].X * _read_pair_distance_km(i, j, carrier_label) * 0.5 * rate
                for idx, (i, j) in enumerate(loc_pairs)
            )
        )

    def _node_capacity_cost_expr(cap_var: Any, costs: Dict[str, float]):
        return _shared_node_cost_expr(cap_var, costs, n_nodes=n_loc)

    def _h2_storage_capacity_cost_expr(cap_h2_var: Any, n_h2: int) -> Any:
        return _shared_node_cost_expr(cap_h2_var, H2CAVERN_COSTS, n_nodes=n_h2)

    def _node_capacity_cost_value(cap_var: Any, costs: Dict[str, float]) -> float:
        rate = _unit_rate(costs)
        return float(sum(cap_var[i].X * rate for i in range(n_loc)))

    def _h2_storage_capacity_cost_value(cap_h2_var: Any, n_h2: int) -> float:
        rate = _unit_rate(H2CAVERN_COSTS)
        return float(sum(cap_h2_var[hi].X * rate for hi in range(n_h2)))

    # --- VRES capacity max (required): enforced via cap_vres UB [GW] ---
    if verbose:
        print(
            f"VRES capacity variables: {len(cap_vres)} of {n_loc * n_vres} (offshore omitted when max cap=0: "
            f"{n_vres_omitted_offshore_zero}); UBs from input min={float(np.min(vcm)):.4f} GW, "
            f"max={float(np.max(vcm)):.4f} GW."
        )
        if USE_ARTIFICIAL_CAPACITY_BOUNDS:
            print(
                f"DC transmission cap UB: {dc_transmission_cap_ub_gw:.6f} GW "
                "(fixed artificial bound)."
            )
            print(
                f"H2 pipeline cap UB: {h2_pipe_transmission_cap_ub_gw:.6f} GW "
                "(fixed artificial bound)."
            )
        else:
            print("DC transmission cap UB: infinity (artificial bounds disabled).")
            print("H2 pipeline cap UB: infinity (artificial bounds disabled).")
        if USE_ARTIFICIAL_CAPACITY_BOUNDS:
            print(f"Li-ion cap UB: {LI_CAP_MAX_ARTIFICIAL_GWH} GWh per region (fixed artificial bound).")
        else:
            print("Li-ion cap UB: infinity (artificial bounds disabled).")
        if use_hydrogen and h2_cap_ub_gwh is not None:
            _nz = h2_has_storage.astype(bool)
            if bool(np.any(_nz)):
                if USE_ARTIFICIAL_CAPACITY_BOUNDS:
                    print(
                        f"H2 cavern: {int(np.sum(_nz))} regions with storage vars; when salt CSV is loaded, "
                        f"UB [GWh] = min({H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH}, salt input per region). "
                        f"Effective min={float(np.min(h2_cap_ub_gwh[_nz])):.4f}, "
                        f"max={float(np.max(h2_cap_ub_gwh[_nz])):.4f}."
                    )
                else:
                    print(
                        f"H2 cavern: {int(np.sum(_nz))} regions with storage vars; when salt CSV is loaded, "
                        "UB [GWh] = salt input per region (no artificial cap). "
                        f"Effective min={float(np.min(h2_cap_ub_gwh[_nz])):.4f}, "
                        f"max={float(np.max(h2_cap_ub_gwh[_nz])):.4f}."
                    )
            if USE_ARTIFICIAL_CAPACITY_BOUNDS:
                print(
                    f"H2 conversion caps: electrolyzer ≤ {ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW} GW, "
                    f"CCGT ≤ {CCGT_CAP_MAX_ARTIFICIAL_GW} GW per region."
                )
            else:
                print("H2 conversion caps: infinity (artificial bounds disabled).")
            if h2_cavern_max_cap is None and nh2 > 0:
                if USE_ARTIFICIAL_CAPACITY_BOUNDS:
                    print(
                        f"H2 cavern: no salt CSV passed — {nh2} regions, UB = {H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH} GWh "
                        f"each (artificial numerics ceiling only, not min with input)."
                    )
                else:
                    print(f"H2 cavern: no salt CSV passed — {nh2} regions, UB = infinity (artificial bounds disabled).")
            if nh2 == 0:
                print(
                    "H2 cavern: no storage variables (salt CSV on but every region missing/zero finite salt "
                    "or no CSV path)."
                )

    # --- Li-ion: Kotzur when seasonal; otherwise single combined SoC per period with cyclic end ---
    # Intra dynamics implicit in electricity balance via (soc_{p,t} - soc_{p,t+1}); thesis Eq. (3.22) style.
    if use_seasonal_storage:
        for i in range(n_loc):
            for p in range(K):
                m.addConstr(soc[i, p, 0] == 0, name=f"soc_ref_{i}_p{p}")
    if not use_seasonal_storage:
        for i in range(n_loc):
            for p in range(K):
                m.addConstr(soc[i, p, T] == soc[i, p, 0], name=f"soc_cyclic_{i}_p{p}")
    if use_seasonal_storage:
        # Inter link (Kotzur): soc_inter(seg+1) = soc_inter(seg) + w*soc_intra(k,T); year-cyclic inter.
        for i in range(n_loc):
            for seg in range(N):
                k = int(cluster_order[seg])
                w = float(inter_link_scale[seg])
                m.addConstr(
                    soc_inter_li[i, seg + 1] == soc_inter_li[i, seg] + w * soc[i, k, T],
                    name=f"connect_inter_li_{i}_seg{seg}",
                )
            m.addConstr(soc_inter_li[i, 0] == soc_inter_li[i, N], name=f"soc_inter_cyclic_li_{i}")
        # Total SoC envelope: soc_inter + soc_intra (no L_o/L_k on capacity for now).
        # simple -> max/min intra envelope per (i,k); precise -> bounds at every t.
        if simple_formulation:
            for i in range(n_loc):
                for p in range(K):
                    for t in range(T + 1):
                        m.addConstr(
                            soc[i, p, t] <= soc_intra_li_max[i, p],
                            name=f"soc_li_intra_max_{i}_p{p}_t{t}",
                        )
                        m.addConstr(
                            soc[i, p, t] >= soc_intra_li_min[i, p],
                            name=f"soc_li_intra_min_{i}_p{p}_t{t}",
                        )
            for i in range(n_loc):
                for seg in range(N):
                    k = int(cluster_order[seg])
                    m.addConstr(
                        soc_inter_li[i, seg] + soc_intra_li_max[i, k] <= cap_li[i],
                        name=f"soc_li_total_ub_env_{i}_seg{seg}",
                    )
                    m.addConstr(
                        soc_inter_li[i, seg] + soc_intra_li_min[i, k] >= 0,
                        name=f"soc_li_total_lb_env_{i}_seg{seg}",
                    )
        else:
            for i in range(n_loc):
                for seg in range(N):
                    k = int(cluster_order[seg])
                    for t in range(T + 1):
                        tot = soc_inter_li[i, seg] + soc[i, k, t]
                        m.addConstr(tot >= 0, name=f"soc_li_total_lb_{i}_seg{seg}_t{t}")
                        m.addConstr(tot <= cap_li[i], name=f"soc_li_total_ub_{i}_seg{seg}_t{t}")
    else:
        for i in range(n_loc):
            for p in range(K):
                for t in range(T + 1):
                    # Capacity is modeled directly as usable energy capacity (no SoC fraction parameters).
                    m.addConstr(soc[i, p, t] <= cap_li[i], name=f"soc_cap_{i}_p{p}_t{t}")
                    m.addConstr(soc[i, p, t] >= 0, name=f"soc_lb_{i}_p{p}_t{t}")

    # --- DC flow limit and balance ---
    for i in range(n_loc):
        for p in range(K):
            for t in range(T):
                _ = float(dt_by_k_t[p][t])

    _add_pair_flow_energy_limits(flow_dc, cap_dc, "flow")

    # --- Hydrogen: electrolyzer op <= cap; CCGT op <= cap; H2 cavern (only salt>0 regions); H2 pipeline ---
    if use_hydrogen:
        eta_h2_from_el = float(ELECTROLYZER_COSTS["eta_h2_from_el"])
        eta_el_from_h2 = float(CCGT_COSTS["eta_el_from_h2"])
        for i in range(n_loc):
            for p in range(K):
                for t in range(T):
                    m.addConstr(op_ely[i, p, t] <= cap_ely[i], name=f"op_ely_{i}_p{p}_t{t}")
                    m.addConstr(op_ccgt[i, p, t] <= cap_ccgt[i], name=f"op_ccgt_{i}_p{p}_t{t}")
        if use_seasonal_storage and nh2 > 0 and cap_h2 is not None and soc_inter_h2 is not None:
            for hi in range(nh2):
                loc_i = h2_store_locs[hi]
                for seg in range(N):
                    k = int(cluster_order[seg])
                    w = float(inter_link_scale[seg])
                    h2_net_in = gp.LinExpr()
                    for idx_e, coeff in pair_flow_incident[loc_i]:
                        h2_net_in += coeff * flow_h2pipe_inter[idx_e, seg]
                    prod_sum = gp.LinExpr()
                    cons_sum = gp.LinExpr()
                    for t in range(T):
                        dt = float(dt_by_k_t[k][t])
                        prod_sum += eta_h2_from_el * op_ely[loc_i, k, t] * dt
                        cons_sum += (op_ccgt[loc_i, k, t] * dt) / eta_el_from_h2
                    # Kotzur inter link: w = L_o/L_k on intra-day prod/cons and inter-pipe import.
                    m.addConstr(
                        soc_inter_h2[hi, seg + 1]
                        == soc_inter_h2[hi, seg] - w * cons_sum + w * prod_sum + w * h2_net_in,
                        name=f"connect_inter_h2_{loc_i}_seg{seg}",
                    )
                    m.addConstr(
                        soc_inter_h2[hi, seg] + prod_sum <= cap_h2[hi],
                        name=f"soc_h2_total_ub_daily_{loc_i}_seg{seg}",
                    )
                    m.addConstr(
                        soc_inter_h2[hi, seg] - cons_sum >= 0,
                        name=f"soc_h2_total_lb_daily_{loc_i}_seg{seg}",
                    )
                m.addConstr(
                    soc_inter_h2[hi, 0] == soc_inter_h2[hi, N],
                    name=f"soc_inter_cyclic_h2_{loc_i}",
                )
            # Coarse H2 transmission capacity: |F_{edge,o}| <= cap_edge * duration_o.
            for idx, (i, j) in enumerate(loc_pairs):
                for seg in range(N):
                    seg_hours = (
                        float(segment_lengths[seg])
                        if (segment_lengths is not None and len(segment_lengths) == N)
                        else float(hours_per_period)
                    )
                    m.addConstr(
                        flow_h2pipe_inter[idx, seg] <= cap_h2pipe[idx] * seg_hours,
                        name=f"flow_h2_inter_ub_{i}_{j}_seg{seg}",
                    )
                    m.addConstr(
                        flow_h2pipe_inter[idx, seg] >= -cap_h2pipe[idx] * seg_hours,
                        name=f"flow_h2_inter_lb_{i}_{j}_seg{seg}",
                    )
        elif nh2 > 0 and cap_h2 is not None and soc_intra_h2 is not None:
            for hi in range(nh2):
                loc_i = h2_store_locs[hi]
                for p in range(K):
                    for t in range(T):
                        dt = float(dt_by_k_t[p][t])
                        net_h2 = gp.LinExpr()
                        for idx_e, coeff in pair_flow_incident[loc_i]:
                            net_h2 += coeff * flow_h2pipe[idx_e, p, t]
                        m.addConstr(
                            soc_intra_h2[hi, p, t + 1]
                            == soc_intra_h2[hi, p, t]
                            + eta_h2_from_el * op_ely[loc_i, p, t] * dt
                            - (op_ccgt[loc_i, p, t] * dt) / eta_el_from_h2
                            + net_h2,
                            name=f"soc_intra_h2_{loc_i}_p{p}_t{t}",
                        )
                for p in range(K):
                    m.addConstr(
                        soc_intra_h2[hi, p, T] == soc_intra_h2[hi, p, 0],
                        name=f"soc_intra_h2_cyclic_{loc_i}_p{p}",
                    )
                    for tt in range(T + 1):
                        m.addConstr(
                            soc_intra_h2[hi, p, tt] <= cap_h2[hi],
                            name=f"soc_intra_h2_cap_{loc_i}_p{p}_t{tt}",
                        )
                        m.addConstr(
                            soc_intra_h2[hi, p, tt] >= 0,
                            name=f"soc_intra_h2_lb_{loc_i}_p{p}_t{tt}",
                        )
            _add_pair_flow_energy_limits(flow_h2pipe, cap_h2pipe, "flow_h2")

    # --- Commodity balance (electricity). Unscaled over l=1..L_k per typical k (Definition kotz irreg). ---
    if use_seasonal_storage and N > 0:
        for i in range(n_loc):
            for p in range(K):
                for t in range(T):
                    dt = float(dt_by_k_t[p][t])
                    dem = float(typical_periods[p][t, col_demand(i)]) * dt
                    gen = gp.LinExpr(0.0)
                    for v in range(n_vres):
                        _vk = (i, v)
                        if _vk in cap_vres:
                            gen += cap_vres[_vk] * float(typical_periods[p][t, col_vres(i, v)]) * dt
                    dc_in = gp.LinExpr()
                    for idx_e, coeff in pair_flow_incident[i]:
                        dc_in += coeff * flow_dc[idx_e, p, t]
                    expr = gen + dc_in + (soc[i, p, t] - soc[i, p, t + 1])
                    if use_hydrogen:
                        expr -= op_ely[i, p, t] * dt
                        expr += op_ccgt[i, p, t] * dt
                    m.addConstr(expr >= dem, name=f"balance_{i}_p{p}_t{t}")
    else:
        for i in range(n_loc):
            for p in range(K):
                for t in range(T):
                    dt = float(dt_by_k_t[p][t])
                    dem = float(typical_periods[p][t, col_demand(i)]) * dt
                    gen = gp.LinExpr(0.0)
                    for v in range(n_vres):
                        _vk = (i, v)
                        if _vk in cap_vres:
                            gen += cap_vres[_vk] * float(typical_periods[p][t, col_vres(i, v)]) * dt
                    dc_in = gp.LinExpr()
                    for idx_e, coeff in pair_flow_incident[i]:
                        dc_in += coeff * flow_dc[idx_e, p, t]
                    expr = gen + dc_in + (soc[i, p, t] - soc[i, p, t + 1])
                    if use_hydrogen:
                        expr -= op_ely[i, p, t] * dt
                        expr += op_ccgt[i, p, t] * dt
                    m.addConstr(expr >= dem, name=f"balance_{i}_p{p}_t{t}")

    # --- Hydrogen balance ---
    if use_hydrogen:
        if use_seasonal_storage:
            # Regions without H2 storage: daily H2 mass balance per segment (unscaled; no inter SoC).
            for i in range(n_loc):
                if nh2 > 0 and i in i_to_hi:
                    continue
                for seg in range(N):
                    k = int(cluster_order[seg])
                    h2_net_in = gp.LinExpr()
                    for idx_e, coeff in pair_flow_incident[i]:
                        h2_net_in += coeff * flow_h2pipe_inter[idx_e, seg]
                    prod_sum = gp.LinExpr()
                    cons_sum = gp.LinExpr()
                    for t in range(T):
                        dt = float(dt_by_k_t[k][t])
                        prod_sum += eta_h2_from_el * op_ely[i, k, t] * dt
                        cons_sum += (op_ccgt[i, k, t] * dt) / eta_el_from_h2
                    m.addConstr(
                        -cons_sum + prod_sum + h2_net_in == 0,
                        name=f"balance_h2_daily_nostor_{i}_seg{seg}",
                    )
        else:
            for i in range(n_loc):
                if nh2 > 0 and i in i_to_hi:
                    continue
                for p in range(K):
                    for t in range(T):
                        dt = float(dt_by_k_t[p][t])
                        h2_net_in = gp.LinExpr()
                        for idx_e, coeff in pair_flow_incident[i]:
                            h2_net_in += coeff * flow_h2pipe[idx_e, p, t]
                        m.addConstr(
                            h2_net_in
                            + eta_h2_from_el * op_ely[i, p, t] * dt
                            - (op_ccgt[i, p, t] * dt) / eta_el_from_h2
                            == 0,
                            name=f"balance_h2_{i}_p{p}_t{t}",
                        )

    # --- Objective: TAC (capacity costs only) ---
    obj = gp.LinExpr()
    for (i, v), _vr in cap_vres.items():
        cost = VRES_COSTS[VRES_NAMES[v]]
        ccf = _ccf(cost["interestRate"], int(cost["economicLifetime"]))
        obj += _vr * (cost["investPerCapacity"] / ccf + cost["opexPerCapacity"])
    for i in range(n_loc):
        ccf = _ccf(LIION_COSTS["interestRate"], int(LIION_COSTS["economicLifetime"]))
        obj += cap_li[i] * (LIION_COSTS["investPerCapacity"] / ccf + LIION_COSTS["opexPerCapacity"])
    obj += _pair_capacity_cost_expr(cap_dc, DC_COSTS, "DC")
    if use_hydrogen:
        obj += _node_capacity_cost_expr(cap_ely, ELECTROLYZER_COSTS)
        obj += _node_capacity_cost_expr(cap_ccgt, CCGT_COSTS)
        if nh2 > 0 and cap_h2 is not None:
            obj += _h2_storage_capacity_cost_expr(cap_h2, nh2)
        obj += _pair_capacity_cost_expr(cap_h2pipe, H2PIPELINE_COSTS, "H2 pipeline")
    # Redundant with nonnegative capacities and nonnegative cost coefficients, but encodes TAC >= 0 explicitly.
    m.addConstr(obj >= 0, name="tac_nonneg")
    m.setObjective(obj, GRB.MINIMIZE)
    model_build_time_s = float(time.perf_counter() - t_build_start)

    if verbose:
        print("Gurobi: optimizing (solver progress below)...")
    t_opt_start = time.perf_counter()
    m.optimize()

    applied_stage2 = None
    if verbose:
        print(f"Gurobi: finished. Status={m.Status}  Obj={m.ObjVal if m.Status == GRB.OPTIMAL else 'N/A'}")
    # Status 13 = SUBOPTIMAL (e.g. time limit, node limit, or gap limit): report best bound and incumbent cost
    solution = {
        "status": m.Status,
        "gurobi_params_stage1": applied_stage1,
        "gurobi_params_stage2": applied_stage2,
        "model_build_time_s": model_build_time_s,
        "optimize_wall_time_s": float(time.perf_counter() - t_opt_start),
        "global_max_demand_gw": global_max_demand_gw,
        "spill_upper_bound_gw": None,
        "spill_bound_demand_factor": None,
        "vres_capacity_max_enforced": True,
        "dc_transmission_cap_ub_gw": float(dc_transmission_cap_ub_gw),
        "h2_pipe_transmission_cap_ub_gw": float(h2_pipe_transmission_cap_ub_gw),
        "dc_transmission_cap_peak_demand_factor": float(DC_TRANSMISSION_CAP_PEAK_DEMAND_FACTOR),
        "h2_pipe_transmission_cap_peak_demand_factor": float(H2_PIPE_TRANSMISSION_CAP_PEAK_DEMAND_FACTOR),
        "li_cap_ub_gwh_min": float(np.min(li_cap_ub_gwh)),
        "li_cap_ub_gwh_max": float(np.max(li_cap_ub_gwh)),
        "li_max_regional_weighted_demand_energy_gwh": float(li_max_regional_weighted_demand_energy),
        # Per-region H2 storage energy UB [GWh] used in the build: min/max over all n_loc (0 where no H2 vars).
        "h2_cap_ub_gwh_min": float(np.min(h2_cap_ub_gwh)) if h2_cap_ub_gwh is not None else None,
        "h2_cap_ub_gwh_max": float(np.max(h2_cap_ub_gwh)) if h2_cap_ub_gwh is not None else None,
        "h2_cap_ub_source": (
            (
                "with_salt_csv:min(100000_artificial_UB,salt_gwh_per_region);missing_or_nan_cell:no_storage_var;"
                "salt_zero:no_storage_var;no_csv_file:100000_artificial_UB_all_regions"
            )
            if USE_ARTIFICIAL_CAPACITY_BOUNDS
            else (
                "with_salt_csv:salt_gwh_per_region(no_artificial_UB);missing_or_nan_cell:no_storage_var;"
                "salt_zero:no_storage_var;no_csv_file:infinity"
            )
            if use_hydrogen
            else None
        ),
        "li_cap_max_artificial_gwh": float(LI_CAP_MAX_ARTIFICIAL_GWH),
        "h2_cavern_cap_max_artificial_gwh": float(H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH),
        "electrolyzer_cap_max_artificial_gw": float(ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW),
        "ccgt_cap_max_artificial_gw": float(CCGT_CAP_MAX_ARTIFICIAL_GW),
        "n_vres_cap_vars": int(len(cap_vres)),
        "n_vres_omitted_offshore_zero_ub": int(n_vres_omitted_offshore_zero),
        "barrier_conv_tol": 1e-5,
        "use_seasonal_storage": bool(use_seasonal_storage),
        "simple_formulation": bool(simple_formulation),
        "storage_capacity_envelope": "simple_intra_minmax_envelope" if simple_formulation else "precise_all_t",
        # Backward-compatible field above refers to Li-ion intra envelope mode.
        "liion_storage_capacity_envelope": "simple_intra_minmax_envelope" if simple_formulation else "precise_all_t",
        "hydrogen_storage_formulation": (
            "seasonal_inter_daily_no_intra_soc"
            if (use_hydrogen and use_seasonal_storage)
            else ("hourly_intra_soc_nonseasonal" if use_hydrogen else "disabled")
        ),
    }
    if m.Status == GRB.OPTIMAL:
        solution["objective_value"] = m.ObjVal
        solution["TAC"] = m.ObjVal
        solution["capacities_vres"] = {}
        for i in range(n_loc):
            for v in range(n_vres):
                _vk = (i, v)
                if _vk in cap_vres:
                    solution["capacities_vres"][(locs[i], VRES_NAMES[v])] = float(cap_vres[_vk].X)
                else:
                    solution["capacities_vres"][(locs[i], VRES_NAMES[v])] = 0.0
        solution["capacities_li"] = {locs[i]: cap_li[i].X for i in range(n_loc)}
        solution["capacities_dc"] = {
            (locs[i], locs[j]): cap_dc[loc_pair_to_idx[(i, j)]].X for (i, j) in loc_pairs
        }
        if use_hydrogen:
            solution["capacities_ely"] = {locs[i]: cap_ely[i].X for i in range(n_loc)}
            solution["capacities_ccgt"] = {locs[i]: cap_ccgt[i].X for i in range(n_loc)}
            solution["capacities_h2"] = {locs[i]: 0.0 for i in range(n_loc)}
            if nh2 > 0 and cap_h2 is not None:
                for hi, reg_i in enumerate(h2_store_locs):
                    solution["capacities_h2"][locs[reg_i]] = float(cap_h2[hi].X)
            solution["capacities_h2pipe"] = {
                (locs[i], locs[j]): cap_h2pipe[loc_pair_to_idx[(i, j)]].X for (i, j) in loc_pairs
            }
        # Cost breakdown for dashboard pie (VRES, Li-ion, Transmission, H2 storage & conversion)
        cost_vres = sum(
            cap_vres[(i, v)].X
            * (
                VRES_COSTS[VRES_NAMES[v]]["investPerCapacity"]
                / _ccf(VRES_COSTS[VRES_NAMES[v]]["interestRate"], int(VRES_COSTS[VRES_NAMES[v]]["economicLifetime"]))
                + VRES_COSTS[VRES_NAMES[v]]["opexPerCapacity"]
            )
            for (i, v) in cap_vres.keys()
        )
        ccf_li = _ccf(LIION_COSTS["interestRate"], int(LIION_COSTS["economicLifetime"]))
        cost_li = sum(cap_li[i].X * (LIION_COSTS["investPerCapacity"] / ccf_li + LIION_COSTS["opexPerCapacity"]) for i in range(n_loc))
        cost_dc = _pair_capacity_cost_value(cap_dc, DC_COSTS, "DC")
        cost_h2pipe = 0.0
        if use_hydrogen:
            cost_h2pipe = _pair_capacity_cost_value(cap_h2pipe, H2PIPELINE_COSTS, "H2 pipeline")
            cost_ely = _node_capacity_cost_value(cap_ely, ELECTROLYZER_COSTS)
            cost_ccgt = _node_capacity_cost_value(cap_ccgt, CCGT_COSTS)
            cost_h2 = _h2_storage_capacity_cost_value(cap_h2, nh2) if nh2 > 0 and cap_h2 is not None else 0.0
            solution["cost_breakdown"] = {
                "VRES": cost_vres,
                "Li-ion": cost_li,
                "Transmission": cost_dc + cost_h2pipe,
                "H2 (storage & conversion)": cost_ely + cost_ccgt + cost_h2,
            }
        else:
            solution["cost_breakdown"] = {
                "VRES": cost_vres,
                "Li-ion": cost_li,
                "Transmission": cost_dc,
                "H2 (storage & conversion)": 0.0,
            }
        # Inter-period SoC for dashboard (segment boundaries; aggregated over regions by consumer)
        if use_seasonal_storage:
            solution["soc_inter_li"] = np.array(
                [[soc_inter_li[i, seg].X for seg in range(N + 1)] for i in range(n_loc)]
            )
            if use_hydrogen and nh2 > 0 and soc_inter_h2 is not None:
                _mat = np.zeros((n_loc, N + 1), dtype=float)
                for hi, reg_i in enumerate(h2_store_locs):
                    for seg in range(N + 1):
                        _mat[reg_i, seg] = float(soc_inter_h2[hi, seg].X)
                solution["soc_inter_h2"] = _mat
            else:
                solution["soc_inter_h2"] = None
        else:
            solution["soc_inter_li"] = None
            solution["soc_inter_h2"] = None

        _ti_tol_abs, _ti_tol_rel = 1e-6, 1e-5
        if use_hydrogen:
            _cap_h2_ref, _cap_h2pipe_ref = cap_h2, cap_h2pipe
            _h2_sl = list(h2_store_locs) if nh2 > 0 else None
            _ely_ref, _ccgt_ref = cap_ely, cap_ccgt
        else:
            _cap_h2_ref, _cap_h2pipe_ref = None, None
            _h2_sl = None
            _ely_ref, _ccgt_ref = None, None
        try:
            tight_rows, tight_summary = collect_tight_investment_decisions_gurobi_tsa(
                cap_vres=cap_vres,
                cap_li=cap_li,
                cap_dc=cap_dc,
                cap_h2=_cap_h2_ref,
                cap_h2pipe=_cap_h2pipe_ref,
                cap_h2_store_locs=_h2_sl,
                cap_ely=_ely_ref,
                cap_ccgt=_ccgt_ref,
                locs=locs,
                loc_pairs=loc_pairs,
                n_loc=n_loc,
                n_vres=n_vres,
                use_hydrogen=use_hydrogen,
                tol_abs=_ti_tol_abs,
                tol_rel=_ti_tol_rel,
            )
            solution["tight_investments"] = tight_rows
            solution["tight_investments_summary"] = tight_summary
            solution["tight_investments_tolerance"] = {"tol_abs": _ti_tol_abs, "tol_rel": _ti_tol_rel}
        except Exception as e:
            solution["tight_investments"] = None
            solution["tight_investments_summary"] = None
            solution["tight_investments_tolerance"] = None
            solution["tight_investments_error"] = str(e)
            if verbose:
                print(f"Gurobi: tight investment diagnostics skipped after optimal solve: {e}")

        _soc_step = 24
        _t_sample = list(range(0, T + 1, _soc_step))
        _x_coord: List[int] = []
        _li_trace: List[float] = []
        _h2_list: Optional[List[float]] = None
        if use_hydrogen:
            _h2_list = []
        for p in range(K):
            for t in _t_sample:
                _x_coord.append(p * (T + 1) + t)
                _li_trace.append(float(sum(soc[i, p, t].X for i in range(n_loc))))
                if _h2_list is not None:
                    if nh2 > 0 and soc_intra_h2 is not None:
                        _h2_list.append(float(sum(soc_intra_h2[hi, p, t].X for hi in range(nh2))))
                    else:
                        _h2_list.append(0.0)
        _soc_sub: Dict[str, Any] = {
            "formulation": (
                "seasonal_inter_daily_no_intra_soc"
                if use_seasonal_storage
                else "combined_single_soc"
            ),
            "simple_formulation": bool(simple_formulation),
            "every_nth_timestep": _soc_step,
            "timestep_within_period_zero_based": _t_sample,
            "note": (
                "Subsample at t=0,24,48,... (0-based hour indices within each typical period). "
                "Li-ion: Kotzur intra in power balance as soc[p,t]-soc[p,t+1]; seasonal inter is soc_inter_li. "
                "H2 cavern: seasonal formulation uses inter-period daily recursion (no intra-H2 SoC variable)."
            ),
            "soc_time_levels_per_period": T + 1,
            "n_typical_periods": K,
            "x_coord_cumulative": _x_coord,
            "li_sum_gwh": _li_trace,
            "h2_sum_gwh": _h2_list,
        }
        # Li-ion intra SoC diagnostics for utilization checks (compact: per typical period + global extrema).
        try:
            li_intra_sum_per_k = []
            li_intra_min_per_k = []
            li_intra_max_per_k = []
            li_global_min = float("inf")
            li_global_max = float("-inf")
            li_global_argmin: Optional[Dict[str, int]] = None
            li_global_argmax: Optional[Dict[str, int]] = None
            for p in range(K):
                sum_min = 0.0
                sum_max = 0.0
                for i in range(n_loc):
                    vals = [float(soc[i, p, t].X) for t in range(T + 1)]
                    vmin = float(min(vals))
                    vmax = float(max(vals))
                    sum_min += vmin
                    sum_max += vmax
                    if vmin < li_global_min:
                        li_global_min = vmin
                        tmin = int(np.argmin(vals))
                        li_global_argmin = {"region_index": int(i), "typical_period": int(p), "t": tmin}
                    if vmax > li_global_max:
                        li_global_max = vmax
                        tmax = int(np.argmax(vals))
                        li_global_argmax = {"region_index": int(i), "typical_period": int(p), "t": tmax}
                li_intra_sum_per_k.append({
                    "typical_period": int(p),
                    "sum_min_gwh": float(sum_min),
                    "sum_max_gwh": float(sum_max),
                })
                li_intra_min_per_k.append(float(sum_min))
                li_intra_max_per_k.append(float(sum_max))
            _soc_sub["li_intra_min_max"] = {
                "sum_min_gwh_by_typical_period": li_intra_min_per_k,
                "sum_max_gwh_by_typical_period": li_intra_max_per_k,
                "sum_min_max_table": li_intra_sum_per_k,
                "global_min_gwh": float(li_global_min) if li_global_min != float("inf") else None,
                "global_max_gwh": float(li_global_max) if li_global_max != float("-inf") else None,
                "global_min_arg": li_global_argmin,
                "global_max_arg": li_global_argmax,
            }
        except Exception:
            _soc_sub["li_intra_min_max"] = None
        if use_hydrogen and use_seasonal_storage:
            # No intra-H2 trace exists in seasonal daily-recursion formulation.
            _soc_sub["h2_sum_gwh"] = None
        solution["soc_storage_subsample_24h"] = _soc_sub
    elif m.Status == GRB.SUBOPTIMAL:
        # Incumbent objective from Gurobi (not derived from bounds); may be unproven vs. best bound.
        try:
            _ov = float(m.ObjVal)
            solution["objective_value"] = _ov
            solution["TAC"] = _ov
        except Exception:
            solution["objective_value"] = None
            solution["TAC"] = None
        solution["capacities_vres"] = {}
        solution["capacities_li"] = {}
        solution["capacities_dc"] = {}
        if use_hydrogen:
            solution["capacities_ely"] = {}
            solution["capacities_ccgt"] = {}
            solution["capacities_h2"] = {}
            solution["capacities_h2pipe"] = {}
        solution["soc_inter_li"] = None
        solution["soc_inter_h2"] = None
        solution["tight_investments"] = None
        solution["tight_investments_summary"] = None
        solution["tight_investments_tolerance"] = None
        solution["soc_storage_subsample_24h"] = None
        solution["li_intra_min_max"] = None
        try:
            solution["obj_bound"] = m.ObjBound
            solution["message"] = (
                f"Suboptimal (status 13) treated as non-optimal. "
                f"Best bound={m.ObjBound}; incumbent objective={m.ObjVal}."
            )
            if verbose:
                print(
                    "Gurobi: suboptimal (status 13) treated as non-optimal. "
                    f"Best bound={m.ObjBound}; incumbent objective={m.ObjVal}."
                )
        except Exception:
            solution["message"] = "Suboptimal (status 13) treated as non-optimal."
            if verbose:
                print("Gurobi: suboptimal (status 13) treated as non-optimal.")
    else:
        solution["objective_value"] = None
        solution["TAC"] = None
        solution["capacities_vres"] = {}
        solution["capacities_li"] = {}
        solution["capacities_dc"] = {}
        if use_hydrogen:
            solution["capacities_ely"] = {}
            solution["capacities_ccgt"] = {}
            solution["capacities_h2"] = {}
            solution["capacities_h2pipe"] = {}
        solution["soc_inter_li"] = None
        solution["soc_inter_h2"] = None
        solution["tight_investments"] = None
        solution["tight_investments_summary"] = None
        solution["tight_investments_tolerance"] = None
        solution["soc_storage_subsample_24h"] = None
        solution["li_intra_min_max"] = None
        solution["message"] = "Model not solved to optimality"
        if m.Status == GRB.INFEASIBLE and verbose:
            try:
                m.computeIIS()
                m.write("gurobi_38regions_infeasible.ilp")
                print("Infeasible: wrote gurobi_38regions_infeasible.ilp (IIS). Inspect to see which constraints conflict.")
            except Exception as e:
                if verbose:
                    print(f"IIS computation failed: {e}")
    try:
        solution["num_vars"] = m.getAttr("NumVars")
        solution["num_constrs"] = m.getAttr("NumConstrs")
        solution["num_nz"] = m.getAttr("NumNZs")
        solution["runtime_s"] = float(m.Runtime)
        solution["iter_count"] = float(m.IterCount)
        solution["bar_iter_count"] = float(m.BarIterCount)
        solution["node_count"] = float(m.NodeCount)
        solution["sol_count"] = int(m.SolCount)
    except Exception:
        solution["num_vars"] = None
        solution["num_constrs"] = None
        solution["num_nz"] = None
        solution["runtime_s"] = None
        solution["iter_count"] = None
        solution["bar_iter_count"] = None
        solution["node_count"] = None
        solution["sol_count"] = None
    return m, solution


def load_h2_cavern_max_cap(
    project_root: str,
    input_folder: str = "_01InputData",
    path: Optional[str] = None,
    locations: Optional[List[str]] = None,
) -> Optional[pd.Series]:
    """
    Load H2 cavern max capacity per NUTS2 region from CSV.
    CSV values are in GWh (energy storage capacity). Used as-is; no conversion.
    Returns Series index = location code, value = max capacity [GWh], or None if file missing.
    If locations is None, uses get_locations().
    """
    if path is None:
        path = os.path.join(project_root, input_folder, "Salt caverns", "Hydrogencaverns_NUTS2_maxCap.csv")
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    if len(df) == 0:
        return None
    s = df.iloc[0].astype(float)
    locs = list(locations) if locations is not None else get_locations()
    return s.reindex(locs)


def load_vres_capacity_max_caps(
    project_root: str,
    input_folder: str = "_01InputData",
    locations: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Load VRES capacity maxima (GW). Order: Wind (onshore), Wind (offshore), PV (combined).
    PV combined = Open field max + RoofTop max per region (one capacity variable).
    Returns array of shape (n_loc, 3). Missing entries remain np.inf; the38-region solver requires
    all entries finite — ensure MaxCap CSVs cover every location before optimizing.
    """
    locs = list(locations) if locations is not None else get_locations()
    n_loc = len(locs)
    base = os.path.join(project_root, input_folder)
    cap_col = "Cap_max_GW"
    out = np.full((n_loc, 3), np.inf, dtype=float)
    # Wind onshore, wind offshore
    for v, path in enumerate([
        os.path.join(base, "WindOnshore", "MaxCap_NUTS2_WindOnshore.csv"),
        os.path.join(base, "WindOffshore", "MaxCap_NUTS2_WindOffshore.csv"),
    ]):
        if not os.path.isfile(path):
            continue
        df = pd.read_csv(path, index_col=0)
        if cap_col not in df.columns:
            continue
        s = df[cap_col].reindex(locs)
        for i, loc in enumerate(locs):
            val = s.loc[loc] if loc in s.index else np.nan
            if pd.notna(val) and np.isfinite(val):
                out[i, v] = float(val)
    # PV combined = open field + rooftop (sum of max caps)
    open_path = os.path.join(base, "PV", "MaxCap_NUTS2_OpenfieldPV.csv")
    roof_path = os.path.join(base, "PV", "MaxCap_NUTS2_RoofTopPV.csv")
    for path in (open_path, roof_path):
        if not os.path.isfile(path):
            continue
        df = pd.read_csv(path, index_col=0)
        if cap_col not in df.columns:
            continue
        s = df[cap_col].reindex(locs)
        for i, loc in enumerate(locs):
            val = s.loc[loc] if loc in s.index else np.nan
            if pd.notna(val) and np.isfinite(val):
                if np.isfinite(out[i, 2]):
                    out[i, 2] += float(val)
                else:
                    out[i, 2] = float(val)
    return out


def run_38region_tsa_and_solve(
    project_root: str,
    year: int = 2018,
    no_typical_periods: int = 20,
    hours_per_period: int = 24,
    clustering_algorithm: str = "k_means",
    input_folder: str = "_01InputData",
    distances_path: Optional[str] = None,
    use_hydrogen: bool = True,
    use_seasonal_storage: bool = True,
    h2_cavern_max_cap_path: Optional[str] = None,
    locations: Optional[List[str]] = None,
    verbose: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Load regional data, run TSA, build typical periods, then build and solve 38-region Gurobi model.
    Defaults: use_hydrogen=True, use_seasonal_storage=True (inter+intra SoC when cluster_order passed),
    H2 cavern max capacity loaded from CSV when available (k_means, 20 typical periods by default).
    If locations is None, uses get_locations() (full 38 or subset from config).
    """
    from source_code.aggregation.standalone_tsa_pipeline import run_regular_tsa_pipeline
    from source_code.aggregation.standalone_tsa_pipeline import load_default_data

    locs = list(locations) if locations is not None else get_locations()

    # Load regional hourly (T, n_cols) and column names
    hourly_data, column_names = load_regional_tsa_data(
        project_root, year=year, input_folder=input_folder, locations=locs
    )
    T_total, n_cols = hourly_data.shape
    N = T_total // hours_per_period

    # Run TSA on aggregated (national) to get cluster_order
    vres, demands, _ = load_default_data(year=year, input_folder=input_folder, project_root=project_root)
    from source_code.aggregation.standalone_tsa_pipeline import _hourly_df_from_vres_demands
    ts_agg = _hourly_df_from_vres_demands(vres, demands)
    result = run_regular_tsa_pipeline(
        time_series=ts_agg,
        hours_per_period=hours_per_period,
        no_typical_periods=no_typical_periods,
        clustering_algorithm=clustering_algorithm,
        return_representation=False,
        verbose=verbose,
    )
    cluster_order = result.cluster_order
    if len(cluster_order) != N:
        raise ValueError(
            f"run_38region_tsa_and_solve: cluster_order length mismatch (len={len(cluster_order)} vs expected N={N}). "
            "Automatic resizing is disabled."
        )
    typical_profiles, _ = build_typical_periods_regional(
        hourly_data, column_names, cluster_order, hours_per_period
    )

    if distances_path is None:
        distances_path = os.path.join(project_root, input_folder, "Distances", "Distances_NUTS2_DE.csv")
    distances_km = pd.read_csv(distances_path, index_col=0)
    distances_km = distances_km.reindex(index=locs, columns=locs)
    n = len(locs)
    missing_pairs = [(locs[i], locs[j]) for i in range(n) for j in range(n) if i != j and pd.isna(distances_km.iloc[i, j])]
    if missing_pairs:
        raise ValueError(
            f"Distance matrix has missing or invalid values. Missing/NaN for (row,col): {missing_pairs[:20]}{'...' if len(missing_pairs) > 20 else ''}. "
            f"Fix or provide distances for all location pairs in {distances_path}; do not use dummy data."
        )
    bad_pairs = [(locs[i], locs[j], float(distances_km.iloc[i, j])) for i in range(n) for j in range(n) if i != j and distances_km.iloc[i, j] <= 0]
    if bad_pairs:
        raise ValueError(
            f"Distance matrix has non-positive values (must be > 0). Examples: {bad_pairs[:10]}. "
            f"Fix {distances_path}; do not use dummy data."
        )

    h2_cavern_max = None
    if use_hydrogen and h2_cavern_max_cap_path is not None:
        h2_cavern_max = load_h2_cavern_max_cap(
            project_root, input_folder=input_folder, path=h2_cavern_max_cap_path, locations=locs
        )
    elif use_hydrogen:
        h2_cavern_max = load_h2_cavern_max_cap(project_root, input_folder=input_folder, locations=locs)

    vres_cap_max = load_vres_capacity_max_caps(project_root, input_folder=input_folder, locations=locs)

    return build_and_solve_gurobi_tsa_38regions(
        typical_periods=typical_profiles,
        column_names=column_names,
        hours_per_period=hours_per_period,
        distances_km=distances_km,
        locations=locs,
        use_hydrogen=use_hydrogen,
        h2_cavern_max_cap=h2_cavern_max,
        vres_capacity_max=vres_cap_max,
        cluster_order=cluster_order if use_seasonal_storage else None,
        segment_lengths=None,
        regular=True,
        verbose=verbose,
    )


def run_38region_solve_with_representation(
    *,
    project_root: str,
    year: int,
    representation: "str | dict",
    input_folder: str = "_01InputData",
    distances_path: Optional[str] = None,
    use_hydrogen: bool = True,
    use_seasonal_storage: bool = True,
    h2_cavern_max_cap_path: Optional[str] = None,
    locations: Optional[List[str]] = None,
    verbose: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Solve the 38-region model using a fixed TSA representation (copy/pasted JSON).
    This bypasses running TSA/clustering so you can rerun the solver repeatedly with
    an identical cluster_order / mapping.
    """
    from source_code.aggregation.standalone_tsa_pipeline import parse_representation

    locs = list(locations) if locations is not None else get_locations()
    rep = parse_representation(representation)
    hours_per_period_rep = int(rep["hours_per_period"])
    cluster_order = np.asarray(rep["cluster_order"], dtype=int)

    # Load regional hourly (T, n_cols) and column names
    hourly_data, column_names = load_regional_tsa_data(
        project_root, year=year, input_folder=input_folder, locations=locs
    )
    T_total, _n_cols = hourly_data.shape
    N = T_total // hours_per_period_rep
    if hours_per_period_rep <= 0:
        raise ValueError(f"Invalid hours_per_period in representation: {hours_per_period_rep}")
    if len(cluster_order) != N:
        raise ValueError(
            f"run_38region_solve_with_representation: cluster_order length mismatch (len={len(cluster_order)} vs expected N={N}). "
            "Automatic resizing is disabled."
        )

    typical_profiles, _ = build_typical_periods_regional(
        hourly_data, column_names, cluster_order, hours_per_period_rep
    )

    if distances_path is None:
        distances_path = os.path.join(project_root, input_folder, "Distances", "Distances_NUTS2_DE.csv")
    distances_km = pd.read_csv(distances_path, index_col=0)
    distances_km = distances_km.reindex(index=locs, columns=locs)

    n = len(locs)
    missing_pairs = [
        (locs[i], locs[j])
        for i in range(n)
        for j in range(n)
        if i != j and pd.isna(distances_km.iloc[i, j])
    ]
    if missing_pairs:
        raise ValueError(
            f"Distance matrix has missing or invalid values. Missing/NaN for (row,col): {missing_pairs[:20]}{'...' if len(missing_pairs) > 20 else ''}. "
            f"Fix or provide distances for all location pairs in {distances_path}; do not use dummy data."
        )
    bad_pairs = [
        (locs[i], locs[j], float(distances_km.iloc[i, j]))
        for i in range(n)
        for j in range(n)
        if i != j and distances_km.iloc[i, j] <= 0
    ]
    if bad_pairs:
        raise ValueError(
            f"Distance matrix has non-positive values (must be > 0). Examples: {bad_pairs[:10]}. "
            f"Fix {distances_path}; do not use dummy data."
        )

    h2_cavern_max = None
    if use_hydrogen and h2_cavern_max_cap_path is not None:
        h2_cavern_max = load_h2_cavern_max_cap(
            project_root, input_folder=input_folder, path=h2_cavern_max_cap_path, locations=locs
        )
    elif use_hydrogen:
        h2_cavern_max = load_h2_cavern_max_cap(project_root, input_folder=input_folder, locations=locs)

    vres_cap_max = load_vres_capacity_max_caps(project_root, input_folder=input_folder, locations=locs)

    return build_and_solve_gurobi_tsa_38regions(
        typical_periods=typical_profiles,
        column_names=column_names,
        hours_per_period=hours_per_period_rep,
        distances_km=distances_km,
        locations=locs,
        use_hydrogen=use_hydrogen,
        h2_cavern_max_cap=h2_cavern_max,
        vres_capacity_max=vres_cap_max,
        cluster_order=cluster_order if use_seasonal_storage else None,
        segment_lengths=None,
        regular=True,
        verbose=verbose,
    )

"""
Full-horizon hourly LP (no TSA): thesis-style multi-region electricity + hydrogen.

Electricity (per region r, hour t, dt = 1 h, energies in GWh):
  sum_{g in G^r} (cf_{g,t} * C_g^VRES) + (SoC_{r,t}^el - SoC_{r,t+1}^el) + P_{r,t}^CCGT * dt
  - P_{r,t}^ELY * dt + net electricity import >= d_{r,t} * dt.

Li-ion: lossless, no self-discharge; SoC cyclic (t=0 equals t=T); 0 <= SoC^el <= C^el,stor.

Hydrogen cavern (regions with salt capacity from input):
  Daily-style inter-period recursion over original periods o (default 24 h):
  SoC_{r,o+1}^H2 = SoC_{r,o}^H2 + Σ_t η^ELY * P^ELY - Σ_t P^CCGT / η^CCGT + net H2 import.
  Net import uses F_o (same period index convention as electricity flows).
  Non-precise mode uses conservative daily envelope bounds; precise mode adds prefix-extrema auxiliaries.
  η^ELY = eta_h2_from_el, η^CCGT = eta_el_from_h2 in ELECTROLYZER_COSTS / CCGT_COSTS.
  Regions without cavern: daily net balance equals zero.

Transmission: |F^el|, |F^H2| <= C^tr * dt on eligible links; capacity costs as in gurobi_tsa_38regions.

Variable names aligned with gurobi_tsa_38regions: cap_vres, cap_li, soc, cap_dc, flow_dc,
cap_ely, op_ely, cap_ccgt, op_ccgt, cap_h2, soc_inter_h2, cap_h2pipe, flow_h2pipe_inter.
"""

from __future__ import annotations

from pathlib import Path

import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from source_code.paths import ensure_project_on_path, project_root as repo_root

ensure_project_on_path()

from source_code.solver.gurobi_tsa_38regions import (  # noqa: E402
    CCGT_CAP_MAX_ARTIFICIAL_GW,
    CCGT_COSTS,
    DC_COSTS,
    ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW,
    ELECTROLYZER_COSTS,
    GUROBI_AVAILABLE,
    H2PIPELINE_COSTS,
    H2CAVERN_COSTS,
    H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH,
    LIION_COSTS,
    LI_CAP_MAX_ARTIFICIAL_GWH,
    VRES_COSTS,
    VRES_NAMES,
    VRES_OFFSHORE_INDEX,
    get_locations,
    load_h2_cavern_max_cap,
    load_regional_tsa_data,
    load_transmission_eligible_loc_pairs,
    load_vres_capacity_max_caps,
)

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:
    gp = None
    GRB = None

_DT_H = 1.0


# Capacity-cost arithmetic is single-sourced in model_costs (shared with gurobi_tsa_38regions).
from source_code.solver.model_costs import (  # noqa: E402
    ccf as _ccf,
    unit_rate as _pair_unit_rate,
    pair_capacity_cost_expr as _shared_pair_cost_expr,
)


def extract_soc_storage_subsample_full_horizon(
    soc: Any,
    soc_inter_h2: Any,
    *,
    n_loc: int,
    T: int,
    nh2: int,
    n_o: int,
) -> Dict[str, Any]:
    """
    Compact Li-ion / H2 SoC traces for dashboards and ``plot_soc_from_results``.

    Li-ion: sum over regions at every 24th hourly SoC level (K=1 full horizon).
    H2: sum over cavern regions at each daily inter-period boundary (no intra-H2 SoC).
    """
    _soc_step = 24
    _t_sample = list(range(0, T + 1, _soc_step))
    K = 1
    _x_coord: List[int] = []
    _li_trace: List[float] = []
    for p in range(K):
        for t in _t_sample:
            _x_coord.append(p * (T + 1) + t)
            _li_trace.append(float(sum(soc[i, t].X for i in range(n_loc))))

    h2_inter_sum: Optional[List[float]] = None
    if nh2 > 0 and soc_inter_h2 is not None:
        h2_inter_sum = [
            float(sum(soc_inter_h2[hi, o].X for hi in range(nh2)))
            for o in range(n_o + 1)
        ]

    _soc_sub: Dict[str, Any] = {
        "formulation": "seasonal_inter_daily_no_intra_soc",
        "every_nth_timestep": _soc_step,
        "timestep_within_period_zero_based": _t_sample,
        "note": (
            "Full-horizon model: Li-ion subsampled every 24 h (sum over regions). "
            "H2 uses inter-period daily SoC only (h2_inter_sum_gwh); no intra-period H2 trace."
        ),
        "soc_time_levels_per_period": T + 1,
        "n_typical_periods": K,
        "x_coord_cumulative": _x_coord,
        "li_sum_gwh": _li_trace,
        "h2_sum_gwh": None,
        "h2_inter_sum_gwh": h2_inter_sum,
    }

    try:
        li_intra_min_per_k: List[float] = []
        li_intra_max_per_k: List[float] = []
        li_global_min = float("inf")
        li_global_max = float("-inf")
        sum_min = 0.0
        sum_max = 0.0
        for i in range(n_loc):
            vals = [float(soc[i, t].X) for t in range(T + 1)]
            vmin = float(min(vals))
            vmax = float(max(vals))
            sum_min += vmin
            sum_max += vmax
            if vmin < li_global_min:
                li_global_min = vmin
            if vmax > li_global_max:
                li_global_max = vmax
        li_intra_min_per_k.append(float(sum_min))
        li_intra_max_per_k.append(float(sum_max))
        _soc_sub["li_intra_min_max"] = {
            "sum_min_gwh_by_typical_period": li_intra_min_per_k,
            "sum_max_gwh_by_typical_period": li_intra_max_per_k,
            "global_min_gwh": float(li_global_min) if li_global_min != float("inf") else None,
            "global_max_gwh": float(li_global_max) if li_global_max != float("-inf") else None,
        }
    except Exception:
        _soc_sub["li_intra_min_max"] = None

    out: Dict[str, Any] = {
        "soc_storage_subsample_24h": _soc_sub,
    }
    if h2_inter_sum is not None:
        out["soc_h2_inter_sum_gwh"] = h2_inter_sum
    return out


def _parse_pair_key(key: Any) -> Optional[Tuple[str, str]]:
    if isinstance(key, (tuple, list)) and len(key) == 2:
        return (str(key[0]), str(key[1]))
    if isinstance(key, str):
        if "|" in key:
            a, b = key.split("|", 1)
            return (a, b)
        if "," in key:
            a, b = key.split(",", 1)
            return (a.strip(), b.strip())
    return None


def _fix_var_to_value(var: Any, value: float, *, var_name: str, tol_abs: float = 1e-6, tol_rel: float = 1e-8) -> None:
    v = float(value)
    old_lb = float(var.LB)
    old_ub = float(var.UB)
    scale = max(1.0, abs(old_lb), abs(old_ub), abs(v))
    tol = max(float(tol_abs), float(tol_rel) * scale)
    if v < old_lb - tol or v > old_ub + tol:
        raise ValueError(
            f"Cannot fix {var_name}={v:.9g}: outside existing bounds [{old_lb:.9g}, {old_ub:.9g}]."
        )
    # Avoid false bound violations from tiny serialization/solver rounding drift.
    if abs(v - old_lb) <= tol:
        v = old_lb
    elif abs(v - old_ub) <= tol:
        v = old_ub
    var.LB = v
    var.UB = v


def _narrow_var_to_max_based_band(
    var: Any,
    x_star: float,
    epsilon: float,
    cap_max: float,
    *,
    var_name: str,
    tol_abs: float = 1e-6,
    tol_rel: float = 1e-8,
) -> None:
    """
    Restrict var to [x* - ε·M, x* + ε·M] intersected with existing variable bounds,
    where M is the technology capacity ceiling (input max or artificial UB).
    """
    xs = float(x_star)
    old_lb = float(var.LB)
    old_ub = float(var.UB)
    scale = max(1.0, abs(old_lb), abs(old_ub), abs(xs))
    tol = max(float(tol_abs), float(tol_rel) * scale)
    if xs < old_lb - tol or xs > old_ub + tol:
        raise ValueError(
            f"Cannot band {var_name} around reference {xs:.9g}: outside existing bounds "
            f"[{old_lb:.9g}, {old_ub:.9g}]."
        )
    cm = float(cap_max)
    if not np.isfinite(cm) or cm < 0.0:
        raise ValueError(f"{var_name}: cap_max must be finite and non-negative (got {cm}).")
    eps = float(epsilon)
    if eps < 0.0:
        raise ValueError(f"{var_name}: epsilon must be non-negative (got {eps}).")
    half_width = eps * cm
    lo = xs - half_width
    hi = xs + half_width
    new_lb = max(old_lb, lo)
    new_ub = min(old_ub, hi)
    if new_lb > new_ub + tol:
        raise ValueError(
            f"Inconsistent investment band for {var_name}: reference={xs:.9g}, epsilon={eps:g}, cap_max={cm:g} "
            f"-> interval [{lo:.9g}, {hi:.9g}] does not overlap variable bounds [{old_lb:.9g}, {old_ub:.9g}]."
        )
    var.LB = new_lb
    var.UB = new_ub


def _apply_fixed_investments(
    *,
    fixed_investments: Dict[str, Dict[Any, float]],
    locs: List[str],
    loc_pairs: List[Tuple[int, int]],
    cap_vres: Dict[Tuple[int, int], Any],
    cap_li: Any,
    cap_dc: Any,
    cap_h2: Optional[Any],
    h2_store_locs: List[int],
    cap_ely: Any,
    cap_ccgt: Any,
    cap_h2pipe: Any,
    vres_capacity_max: np.ndarray,
    li_cap_ub_gwh: np.ndarray,
    dc_cap_ub_gw: float,
    ely_cap_ub_gw: float,
    ccgt_cap_ub_gw: float,
    h2_cap_ub_gwh: np.ndarray,
    h2pipe_cap_ub_gw: float,
    band_epsilon: Optional[float] = None,
    band_epsilon_salt: Optional[float] = None,
) -> None:
    if not fixed_investments:
        return

    vcm = np.asarray(vres_capacity_max, dtype=float)
    li_ub = np.asarray(li_cap_ub_gwh, dtype=float)
    h2_ub = np.asarray(h2_cap_ub_gwh, dtype=float)

    def _non_salt_band_eps() -> Optional[float]:
        if band_epsilon is None:
            return None
        e = float(band_epsilon)
        return e if e > 0.0 else None

    def _salt_band_eps() -> Optional[float]:
        if band_epsilon_salt is not None:
            e = float(band_epsilon_salt)
            return e if e > 0.0 else None
        return _non_salt_band_eps()

    eps_n = _non_salt_band_eps()
    eps_h2 = _salt_band_eps()

    loc_to_i = {str(loc): i for i, loc in enumerate(locs)}
    pair_to_idx: Dict[Tuple[str, str], int] = {}
    for idx, (i, j) in enumerate(loc_pairs):
        a, b = str(locs[i]), str(locs[j])
        pair_to_idx[(a, b)] = idx
        pair_to_idx[(b, a)] = idx
    tech_to_v = {name: v for v, name in enumerate(VRES_NAMES)}
    h2_loc_to_hi = {str(locs[i]): hi for hi, i in enumerate(h2_store_locs)}

    for k, val in (fixed_investments.get("capacities_vres") or {}).items():
        if not isinstance(k, str) or "|" not in k:
            continue
        loc, tech = k.split("|", 1)
        i = loc_to_i.get(str(loc))
        v = tech_to_v.get(str(tech))
        if i is None or v is None:
            continue
        vk = (i, v)
        if vk not in cap_vres:
            if abs(float(val)) <= 1e-9:
                continue
            raise ValueError(f"Requested fixed cap for missing variable cap_vres[{loc}|{tech}]={val}.")
        cap_max = float(vcm[i, v])
        if eps_n is None:
            _fix_var_to_value(cap_vres[vk], float(val), var_name=f"cap_vres[{loc}|{tech}]")
        else:
            _narrow_var_to_max_based_band(
                cap_vres[vk], float(val), eps_n, cap_max, var_name=f"cap_vres[{loc}|{tech}]"
            )

    for loc, val in (fixed_investments.get("capacities_li") or {}).items():
        i = loc_to_i.get(str(loc))
        if i is not None:
            cap_max = float(li_ub[i])
            if eps_n is None:
                _fix_var_to_value(cap_li[i], float(val), var_name=f"cap_li[{loc}]")
            else:
                _narrow_var_to_max_based_band(cap_li[i], float(val), eps_n, cap_max, var_name=f"cap_li[{loc}]")

    dc_map = fixed_investments.get("capacities_dc") or fixed_investments.get("capacities_transmission") or {}
    for k, val in dc_map.items():
        pair = _parse_pair_key(k)
        if pair is None:
            continue
        idx = pair_to_idx.get((pair[0], pair[1]))
        if idx is not None:
            cm = float(dc_cap_ub_gw)
            if eps_n is None:
                _fix_var_to_value(cap_dc[idx], float(val), var_name=f"cap_dc[{pair[0]}|{pair[1]}]")
            else:
                _narrow_var_to_max_based_band(
                    cap_dc[idx], float(val), eps_n, cm, var_name=f"cap_dc[{pair[0]}|{pair[1]}]"
                )

    for loc, val in (fixed_investments.get("capacities_ely") or {}).items():
        i = loc_to_i.get(str(loc))
        if i is not None:
            cm = float(ely_cap_ub_gw)
            if eps_n is None:
                _fix_var_to_value(cap_ely[i], float(val), var_name=f"cap_ely[{loc}]")
            else:
                _narrow_var_to_max_based_band(cap_ely[i], float(val), eps_n, cm, var_name=f"cap_ely[{loc}]")

    for loc, val in (fixed_investments.get("capacities_ccgt") or {}).items():
        i = loc_to_i.get(str(loc))
        if i is not None:
            cm = float(ccgt_cap_ub_gw)
            if eps_n is None:
                _fix_var_to_value(cap_ccgt[i], float(val), var_name=f"cap_ccgt[{loc}]")
            else:
                _narrow_var_to_max_based_band(cap_ccgt[i], float(val), eps_n, cm, var_name=f"cap_ccgt[{loc}]")

    for loc, val in (fixed_investments.get("capacities_h2") or {}).items():
        hi = h2_loc_to_hi.get(str(loc))
        if hi is None:
            if abs(float(val)) <= 1e-9:
                continue
            raise ValueError(f"Requested fixed cap_h2 for non-cavern location {loc}: {val}.")
        if cap_h2 is not None:
            reg_i = int(h2_store_locs[hi])
            cap_max = float(h2_ub[reg_i])
            if eps_h2 is None:
                _fix_var_to_value(cap_h2[hi], float(val), var_name=f"cap_h2[{loc}]")
            else:
                _narrow_var_to_max_based_band(cap_h2[hi], float(val), eps_h2, cap_max, var_name=f"cap_h2[{loc}]")

    for k, val in (fixed_investments.get("capacities_h2pipe") or {}).items():
        pair = _parse_pair_key(k)
        if pair is None:
            continue
        idx = pair_to_idx.get((pair[0], pair[1]))
        if idx is not None:
            cm = float(h2pipe_cap_ub_gw)
            if eps_n is None:
                _fix_var_to_value(cap_h2pipe[idx], float(val), var_name=f"cap_h2pipe[{pair[0]}|{pair[1]}]")
            else:
                _narrow_var_to_max_based_band(
                    cap_h2pipe[idx], float(val), eps_n, cm, var_name=f"cap_h2pipe[{pair[0]}|{pair[1]}]"
                )


def build_and_solve_full_horizon_gurobi(
    hourly_data: np.ndarray,
    distances_km: pd.DataFrame,
    vres_capacity_max: np.ndarray,
    h2_cavern_max_cap: Optional[Union[pd.Series, Dict[str, float]]],
    locations: Optional[List[str]] = None,
    loc_pairs: Optional[List[Tuple[int, int]]] = None,
    use_full_neighbours: bool = False,
    hydrogen_original_period_hours: int = 24,
    mga_enabled: bool = False,
    mga_optimal_tac: Optional[float] = None,
    mga_epsilon: Optional[float] = None,
    mga_objective: Optional[str] = None,
    mga_direction: Optional[str] = None,
    fixed_investments: Optional[Dict[str, Dict[Any, float]]] = None,
    fixed_investment_band_epsilon: Optional[float] = None,
    fixed_investment_band_epsilon_salt: Optional[float] = None,
    feasibility_only: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Build and solve. ``hourly_data`` from ``load_regional_tsa_data``; one timestep = 1 h.
    If ``h2_cavern_max_cap`` is None, every region gets the artificial H2 storage ceiling (same as TSA model).
    MGA mode is optional and off by default. When enabled, TAC is constrained to
    z* <= TAC <= (1+eps)*z* and a user-selected MGA objective is optimized.

    When ``fixed_investments`` is set, each capacity is usually fixed to the reference value.
    If ``fixed_investment_band_epsilon`` is positive, non-salt investments are restricted to
    [x* - ε·M, x* + ε·M] intersected with the variable bounds, where M is the per-variable
    capacity ceiling (regional max for VRES, or artificial UB for technologies without a
    dedicated input max). Salt cavern uses ``fixed_investment_band_epsilon_salt`` when
    provided; otherwise it uses the same ε as other technologies.
    """
    if not GUROBI_AVAILABLE:
        return None, {"status": "ERROR", "message": "gurobipy not installed"}

    locs = list(locations) if locations is not None else get_locations()
    n_loc = len(locs)
    n_vres = len(VRES_NAMES)
    if loc_pairs is None:
        loc_pairs = load_transmission_eligible_loc_pairs(
            str(repo_root()), locs, input_folder="_01InputData"
        )
    for i, j in loc_pairs:
        if not (0 <= i < j < n_loc):
            raise ValueError(f"Invalid loc_pair ({i}, {j}) for n_loc={n_loc}.")

    hourly_data = np.asarray(hourly_data, dtype=float)
    T = int(hourly_data.shape[0])
    if int(hydrogen_original_period_hours) <= 0:
        raise ValueError(
            "hydrogen_original_period_hours must be a positive integer "
            f"(got {hydrogen_original_period_hours!r})."
        )
    period_h = int(hydrogen_original_period_hours)
    n_o = int((T + period_h - 1) // period_h)
    period_start_t = [o * period_h for o in range(n_o)]
    period_end_t = [min((o + 1) * period_h, T) for o in range(n_o)]
    period_len_h = [period_end_t[o] - period_start_t[o] for o in range(n_o)]

    vcm = np.asarray(vres_capacity_max, dtype=float)
    if vcm.shape != (n_loc, n_vres):
        raise ValueError(f"vres_capacity_max must be shape ({n_loc}, {n_vres}), got {vcm.shape}.")
    if not np.all(np.isfinite(vcm)) or np.any(vcm < 0):
        raise ValueError(
            "vres_capacity_max must be finite and nonnegative (load MaxCap CSVs for all regions)."
        )

    def col_vres(loc_idx: int, tech_idx: int) -> int:
        return loc_idx * n_vres + tech_idx

    def col_demand(loc_idx: int) -> int:
        return n_loc * n_vres + loc_idx

    global_max_demand_gw = 0.0
    for t in range(T):
        for i in range(n_loc):
            d = float(hourly_data[t, col_demand(i)])
            if np.isfinite(d) and d > global_max_demand_gw:
                global_max_demand_gw = d

    dc_transmission_cap_ub_gw = float(2.0 * global_max_demand_gw)
    h2_pipe_transmission_cap_ub_gw = float(2.0 * global_max_demand_gw)
    li_cap_ub_gwh = np.full(n_loc, float(LI_CAP_MAX_ARTIFICIAL_GWH), dtype=float)

    h2_store_locs: List[int] = []
    h2_cap_ub_gwh = np.zeros(n_loc, dtype=float)
    if h2_cavern_max_cap is not None:
        _h2_max_d = h2_cavern_max_cap if isinstance(h2_cavern_max_cap, dict) else h2_cavern_max_cap.to_dict()
        for i in range(n_loc):
            val = _h2_max_d.get(locs[i])
            if val is not None and pd.notna(val):
                vf = float(val)
                if np.isfinite(vf) and vf > 1e-12:
                    h2_cap_ub_gwh[i] = min(vf, float(H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH))
                    h2_store_locs.append(i)
    else:
        for i in range(n_loc):
            h2_cap_ub_gwh[i] = float(H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH)
            h2_store_locs.append(i)

    nh2 = len(h2_store_locs)
    i_to_hi: Dict[int, int] = {reg_i: jj for jj, reg_i in enumerate(h2_store_locs)}

    m = gp.Model("Full_horizon_38regions")
    m.setParam("OutputFlag", 1)
    m.setParam("LogToConsole", 1)
    for k, v in {
        "Method": 2,
        "BarConvTol": 1e-5,
        "BarHomogeneous": 1,
        "Crossover": 0,
        "AggFill": 1,
        "Presolve": 2,
    }.items():
        try:
            m.setParam(k, v)
        except Exception:
            pass

    t_build_start = time.perf_counter()

    cap_vres: Dict[Tuple[int, int], Any] = {}
    for i in range(n_loc):
        for v in range(n_vres):
            if v == VRES_OFFSHORE_INDEX and float(vcm[i, v]) <= 1e-12:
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
    soc = m.addVars(n_loc, T + 1, lb=0, name="soc")

    cap_dc = m.addVars(len(loc_pairs), lb=0, ub=float(dc_transmission_cap_ub_gw), name="cap_dc")
    _flow_box = float(dc_transmission_cap_ub_gw) * _DT_H
    flow_dc = m.addVars(
        len(loc_pairs),
        T,
        lb=-_flow_box,
        ub=_flow_box,
        name="flow_dc",
    )

    cap_ely = m.addVars(n_loc, lb=0, ub=float(ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW), name="cap_ely")
    op_ely = m.addVars(n_loc, T, lb=0, name="op_ely")
    cap_ccgt = m.addVars(n_loc, lb=0, ub=float(CCGT_CAP_MAX_ARTIFICIAL_GW), name="cap_ccgt")
    op_ccgt = m.addVars(n_loc, T, lb=0, name="op_ccgt")
    cap_h2pipe = m.addVars(len(loc_pairs), lb=0, ub=float(h2_pipe_transmission_cap_ub_gw), name="cap_h2pipe")
    _h2_flow_box = float(h2_pipe_transmission_cap_ub_gw) * _DT_H
    flow_h2pipe_inter = m.addVars(
        len(loc_pairs),
        n_o,
        lb=-_h2_flow_box * float(max(period_h, 1)),
        ub=_h2_flow_box * float(max(period_h, 1)),
        name="flow_h2pipe_inter",
    )

    cap_h2 = None
    soc_inter_h2 = None
    if nh2 > 0:
        cap_h2 = m.addVars(
            nh2,
            lb=0,
            ub=[float(h2_cap_ub_gwh[h2_store_locs[hi]]) for hi in range(nh2)],
            name="cap_h2",
        )
        soc_inter_h2 = m.addVars(nh2, n_o + 1, lb=0, name="soc_inter_h2")
        for hi in range(nh2):
            u = float(h2_cap_ub_gwh[h2_store_locs[hi]])
            for o in range(n_o + 1):
                soc_inter_h2[hi, o].ub = u

    pair_flow_incident: List[List[Tuple[int, float]]] = [[] for _ in range(n_loc)]
    for idx_pair, (a, b) in enumerate(loc_pairs):
        pair_flow_incident[a].append((idx_pair, -1.0))
        pair_flow_incident[b].append((idx_pair, 1.0))

    def _read_pair_distance_km(i: int, j: int, carrier_label: str) -> float:
        try:
            dist_km = float(distances_km.loc[locs[i], locs[j]])
        except Exception as e:
            raise ValueError(
                f"{carrier_label} distance read error for ({locs[i]}, {locs[j]}): {e}"
            ) from e
        if np.isnan(dist_km) or dist_km <= 0:
            raise ValueError(
                f"{carrier_label} distance for ({locs[i]}, {locs[j]}) invalid: {dist_km}"
            )
        return dist_km

    def _pair_capacity_cost_expr(cap_var: Any, costs: Dict[str, float], carrier_label: str):
        return _shared_pair_cost_expr(
            cap_var, costs, carrier_label,
            loc_pairs=loc_pairs, read_distance_km=_read_pair_distance_km,
        )

    if fixed_investments:
        # Materialize variable indices before reading LB/UB in fix-up routine.
        m.update()
        _apply_fixed_investments(
            fixed_investments=fixed_investments,
            locs=locs,
            loc_pairs=loc_pairs,
            cap_vres=cap_vres,
            cap_li=cap_li,
            cap_dc=cap_dc,
            cap_h2=cap_h2,
            h2_store_locs=h2_store_locs,
            cap_ely=cap_ely,
            cap_ccgt=cap_ccgt,
            cap_h2pipe=cap_h2pipe,
            vres_capacity_max=vcm,
            li_cap_ub_gwh=li_cap_ub_gwh,
            dc_cap_ub_gw=float(dc_transmission_cap_ub_gw),
            ely_cap_ub_gw=float(ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW),
            ccgt_cap_ub_gw=float(CCGT_CAP_MAX_ARTIFICIAL_GW),
            h2_cap_ub_gwh=h2_cap_ub_gwh,
            h2pipe_cap_ub_gw=float(h2_pipe_transmission_cap_ub_gw),
            band_epsilon=fixed_investment_band_epsilon,
            band_epsilon_salt=fixed_investment_band_epsilon_salt,
        )

    for i in range(n_loc):
        m.addConstr(soc[i, 0] == soc[i, T], name=f"soc_cyclic_{i}")
        for tt in range(T + 1):
            m.addConstr(soc[i, tt] <= cap_li[i], name=f"soc_cap_{i}_t{tt}")

    eta_h2_from_el = float(ELECTROLYZER_COSTS["eta_h2_from_el"])
    eta_el_from_h2 = float(CCGT_COSTS["eta_el_from_h2"])

    if nh2 > 0 and soc_inter_h2 is not None and cap_h2 is not None:
        for hi in range(nh2):
            loc_i = h2_store_locs[hi]
            m.addConstr(soc_inter_h2[hi, 0] == soc_inter_h2[hi, n_o], name=f"soc_h2_cyclic_{loc_i}")
            for o in range(n_o):
                net_h2 = gp.LinExpr()
                for idx_e, coeff in pair_flow_incident[loc_i]:
                    net_h2 += coeff * flow_h2pipe_inter[idx_e, o]
                prod_sum = gp.LinExpr()
                cons_sum = gp.LinExpr()
                for t in range(period_start_t[o], period_end_t[o]):
                    prod_sum += eta_h2_from_el * op_ely[loc_i, t] * _DT_H
                    cons_sum += (op_ccgt[loc_i, t] * _DT_H) / eta_el_from_h2
                m.addConstr(
                    soc_inter_h2[hi, o + 1]
                    == soc_inter_h2[hi, o] - cons_sum + prod_sum + net_h2,
                    name=f"soc_h2_inter_{loc_i}_o{o}",
                )
                m.addConstr(
                    soc_inter_h2[hi, o] + prod_sum <= cap_h2[hi],
                    name=f"soc_h2_total_ub_daily_{loc_i}_o{o}",
                )
                m.addConstr(
                    soc_inter_h2[hi, o] - cons_sum >= 0,
                    name=f"soc_h2_total_lb_daily_{loc_i}_o{o}",
                )

    for idx, (i, j) in enumerate(loc_pairs):
        for t in range(T):
            m.addConstr(flow_dc[idx, t] <= cap_dc[idx] * _DT_H, name=f"flow_ub_{i}_{j}_t{t}")
            m.addConstr(flow_dc[idx, t] >= -cap_dc[idx] * _DT_H, name=f"flow_lb_{i}_{j}_t{t}")
        for o in range(n_o):
            seg_hours = float(period_len_h[o])
            m.addConstr(
                flow_h2pipe_inter[idx, o] <= cap_h2pipe[idx] * seg_hours,
                name=f"flow_h2_inter_ub_{i}_{j}_o{o}",
            )
            m.addConstr(
                flow_h2pipe_inter[idx, o] >= -cap_h2pipe[idx] * seg_hours,
                name=f"flow_h2_inter_lb_{i}_{j}_o{o}",
            )

    for i in range(n_loc):
        for t in range(T):
            m.addConstr(op_ely[i, t] <= cap_ely[i], name=f"op_ely_{i}_t{t}")
            m.addConstr(op_ccgt[i, t] <= cap_ccgt[i], name=f"op_ccgt_{i}_t{t}")

    for i in range(n_loc):
        for t in range(T):
            dem = float(hourly_data[t, col_demand(i)]) * _DT_H
            gen = gp.LinExpr(0.0)
            for v in range(n_vres):
                if (i, v) in cap_vres:
                    gen += cap_vres[(i, v)] * float(hourly_data[t, col_vres(i, v)]) * _DT_H
            dc_in = gp.LinExpr()
            for idx_e, coeff in pair_flow_incident[i]:
                dc_in += coeff * flow_dc[idx_e, t]
            lhs = (
                gen
                + (soc[i, t] - soc[i, t + 1])
                + dc_in
                - op_ely[i, t] * _DT_H
                + op_ccgt[i, t] * _DT_H
            )
            m.addConstr(lhs >= dem, name=f"balance_{i}_t{t}")

    for i in range(n_loc):
        if i in i_to_hi:
            continue
        for o in range(n_o):
            net_h2 = gp.LinExpr()
            for idx_e, coeff in pair_flow_incident[i]:
                net_h2 += coeff * flow_h2pipe_inter[idx_e, o]
            prod_sum = gp.LinExpr()
            cons_sum = gp.LinExpr()
            for t in range(period_start_t[o], period_end_t[o]):
                prod_sum += eta_h2_from_el * op_ely[i, t] * _DT_H
                cons_sum += (op_ccgt[i, t] * _DT_H) / eta_el_from_h2
            m.addConstr(prod_sum - cons_sum + net_h2 == 0, name=f"balance_h2_{i}_o{o}")

    tac_expr = gp.LinExpr()
    for (i, v), _vr in cap_vres.items():
        cost = VRES_COSTS[VRES_NAMES[v]]
        ccf = _ccf(cost["interestRate"], int(cost["economicLifetime"]))
        tac_expr += _vr * (cost["investPerCapacity"] / ccf + cost["opexPerCapacity"])
    ccf_li = _ccf(LIION_COSTS["interestRate"], int(LIION_COSTS["economicLifetime"]))
    for i in range(n_loc):
        tac_expr += cap_li[i] * (LIION_COSTS["investPerCapacity"] / ccf_li + LIION_COSTS["opexPerCapacity"])
    tac_expr += _pair_capacity_cost_expr(cap_dc, DC_COSTS, "DC")
    ccf_e = _ccf(ELECTROLYZER_COSTS["interestRate"], int(ELECTROLYZER_COSTS["economicLifetime"]))
    ccf_c = _ccf(CCGT_COSTS["interestRate"], int(CCGT_COSTS["economicLifetime"]))
    for i in range(n_loc):
        tac_expr += cap_ely[i] * (ELECTROLYZER_COSTS["investPerCapacity"] / ccf_e + ELECTROLYZER_COSTS["opexPerCapacity"])
        tac_expr += cap_ccgt[i] * (CCGT_COSTS["investPerCapacity"] / ccf_c + CCGT_COSTS["opexPerCapacity"])
    if nh2 > 0 and cap_h2 is not None:
        ccf_h2 = _ccf(H2CAVERN_COSTS["interestRate"], int(H2CAVERN_COSTS["economicLifetime"]))
        for hi in range(nh2):
            tac_expr += cap_h2[hi] * (H2CAVERN_COSTS["investPerCapacity"] / ccf_h2 + H2CAVERN_COSTS["opexPerCapacity"])
    tac_expr += _pair_capacity_cost_expr(cap_h2pipe, H2PIPELINE_COSTS, "H2 pipeline")

    if bool(feasibility_only):
        m.setObjective(0.0, GRB.MINIMIZE)
    elif not bool(mga_enabled):
        m.setObjective(tac_expr, GRB.MINIMIZE)
    else:
        if mga_optimal_tac is None or mga_epsilon is None or mga_objective is None or mga_direction is None:
            raise ValueError(
                "MGA mode requires mga_optimal_tac, mga_epsilon, mga_objective, and mga_direction."
            )
        eps = float(mga_epsilon)
        z_star = float(mga_optimal_tac)
        if not (0.0 <= eps < 1.0):
            raise ValueError(f"mga_epsilon must satisfy 0 <= epsilon < 1 (got {eps}).")
        if z_star < 0.0:
            raise ValueError(f"mga_optimal_tac must be non-negative (got {z_star}).")
        dir_norm = str(mga_direction).strip().lower()
        if dir_norm not in {"min", "max"}:
            raise ValueError(f"mga_direction must be 'min' or 'max' (got {mga_direction!r}).")
        m.addConstr(tac_expr >= z_star, name="mga_tac_lb")
        m.addConstr(tac_expr <= (1.0 + eps) * z_star, name="mga_tac_ub")

        objective_map = {
            "total_vres_capacity_installed": gp.quicksum(var for var in cap_vres.values()),
            "total_pv_installed": gp.quicksum(var for (i, v), var in cap_vres.items() if VRES_NAMES[v] == "PV"),
            "total_onshore_wind_installed": gp.quicksum(
                var for (i, v), var in cap_vres.items() if VRES_NAMES[v] == "Wind (onshore)"
            ),
            "total_offshore_wind_installed": gp.quicksum(
                var for (i, v), var in cap_vres.items() if VRES_NAMES[v] == "Wind (offshore)"
            ),
            "total_liion_capacity_installed": gp.quicksum(cap_li[i] for i in range(n_loc)),
            "total_link_capacity_installed": gp.quicksum(cap_dc[idx] for idx in range(len(loc_pairs)))
            + gp.quicksum(cap_h2pipe[idx] for idx in range(len(loc_pairs))),
        }
        if nh2 > 0 and cap_h2 is not None:
            objective_map["total_salt_cavern_storage_installed"] = gp.quicksum(cap_h2[hi] for hi in range(nh2))

        if mga_objective not in objective_map:
            raise ValueError(
                "Unknown mga_objective. Supported: "
                + ", ".join(sorted(objective_map.keys()))
                + f" (got {mga_objective!r})."
            )
        mga_obj_expr = objective_map[mga_objective]
        m.setObjective(mga_obj_expr, GRB.MINIMIZE if dir_norm == "min" else GRB.MAXIMIZE)

    model_build_time_s = float(time.perf_counter() - t_build_start)
    print(
        f"Full model: {T} h, {n_loc} regions, {len(loc_pairs)} transmission pairs, "
        f"build {model_build_time_s:.2f}s"
    )

    m.update()
    m.optimize()

    solution: Dict[str, Any] = {
        "status": int(m.Status) if m.Status is not None else None,
        "model_build_time_s": model_build_time_s,
        "T": T,
        "N_o": n_o,
        "K": 1,
        "hydrogen_original_period_hours": int(period_h),
        "use_seasonal_storage": True,
        "hydrogen_storage_formulation": "seasonal_inter_daily_no_intra_soc",
        "n_transmission_pairs": int(len(loc_pairs)),
        "transmission_eligibility_only": (not bool(use_full_neighbours)),
        "n_loc": n_loc,
        "mga_enabled": bool(mga_enabled),
        "mga_objective": str(mga_objective) if mga_enabled else None,
        "mga_direction": str(mga_direction).lower() if mga_enabled and mga_direction is not None else None,
        "mga_optimal_tac": float(mga_optimal_tac) if mga_enabled and mga_optimal_tac is not None else None,
        "mga_epsilon": float(mga_epsilon) if mga_enabled and mga_epsilon is not None else None,
        "mga_tac_lower_bound": (
            float(mga_optimal_tac)
            if mga_enabled and mga_epsilon is not None and mga_optimal_tac is not None
            else None
        ),
        "mga_tac_upper_bound": (
            float((1.0 + float(mga_epsilon)) * float(mga_optimal_tac))
            if mga_enabled and mga_epsilon is not None and mga_optimal_tac is not None
            else None
        ),
        "fixed_investment_band_epsilon": (
            float(fixed_investment_band_epsilon)
            if fixed_investment_band_epsilon is not None
            else None
        ),
        "fixed_investment_band_epsilon_salt": (
            float(fixed_investment_band_epsilon_salt)
            if fixed_investment_band_epsilon_salt is not None
            else None
        ),
    }
    if m.Status == GRB.OPTIMAL or m.Status == GRB.SUBOPTIMAL:
        solution["objective_value"] = float(m.ObjVal)
        solution["mga_objective_value"] = float(m.ObjVal) if bool(mga_enabled) else None
        solution["TAC"] = None
        solution["capacities_vres"] = {
            (locs[i], VRES_NAMES[v]): float(var.X)
            for (i, v), var in cap_vres.items()
        }
        solution["capacities_li"] = {
            locs[i]: float(cap_li[i].X) for i in range(n_loc)
        }
        solution["capacities_dc"] = {
            (locs[i], locs[j]): float(cap_dc[idx].X)
            for idx, (i, j) in enumerate(loc_pairs)
        }
        solution["capacities_ely"] = {
            locs[i]: float(cap_ely[i].X) for i in range(n_loc)
        }
        solution["capacities_ccgt"] = {
            locs[i]: float(cap_ccgt[i].X) for i in range(n_loc)
        }
        solution["capacities_h2pipe"] = {
            (locs[i], locs[j]): float(cap_h2pipe[idx].X)
            for idx, (i, j) in enumerate(loc_pairs)
        }
        if nh2 > 0 and cap_h2 is not None:
            solution["capacities_h2"] = {
                locs[h2_store_locs[hi]]: float(cap_h2[hi].X) for hi in range(nh2)
            }
        else:
            solution["capacities_h2"] = {}

        ccf_li = _ccf(LIION_COSTS["interestRate"], int(LIION_COSTS["economicLifetime"]))
        ccf_e = _ccf(ELECTROLYZER_COSTS["interestRate"], int(ELECTROLYZER_COSTS["economicLifetime"]))
        ccf_c = _ccf(CCGT_COSTS["interestRate"], int(CCGT_COSTS["economicLifetime"]))
        cost_vres = float(
            sum(
                cap_vres[(i, v)].X
                * (
                    VRES_COSTS[VRES_NAMES[v]]["investPerCapacity"]
                    / _ccf(
                        VRES_COSTS[VRES_NAMES[v]]["interestRate"],
                        int(VRES_COSTS[VRES_NAMES[v]]["economicLifetime"]),
                    )
                    + VRES_COSTS[VRES_NAMES[v]]["opexPerCapacity"]
                )
                for (i, v) in cap_vres.keys()
            )
        )
        cost_li = float(
            sum(
                cap_li[i].X
                * (LIION_COSTS["investPerCapacity"] / ccf_li + LIION_COSTS["opexPerCapacity"])
                for i in range(n_loc)
            )
        )
        cost_dc = float(
            sum(
                cap_dc[idx].X * _read_pair_distance_km(i, j, "DC") * 0.5 * _pair_unit_rate(DC_COSTS)
                for idx, (i, j) in enumerate(loc_pairs)
            )
        )
        cost_ely = float(
            sum(
                cap_ely[i].X
                * (ELECTROLYZER_COSTS["investPerCapacity"] / ccf_e + ELECTROLYZER_COSTS["opexPerCapacity"])
                for i in range(n_loc)
            )
        )
        cost_ccgt = float(
            sum(
                cap_ccgt[i].X
                * (CCGT_COSTS["investPerCapacity"] / ccf_c + CCGT_COSTS["opexPerCapacity"])
                for i in range(n_loc)
            )
        )
        cost_h2 = 0.0
        if nh2 > 0 and cap_h2 is not None:
            ccf_h2 = _ccf(H2CAVERN_COSTS["interestRate"], int(H2CAVERN_COSTS["economicLifetime"]))
            cost_h2 = float(
                sum(
                    cap_h2[hi].X
                    * (H2CAVERN_COSTS["investPerCapacity"] / ccf_h2 + H2CAVERN_COSTS["opexPerCapacity"])
                    for hi in range(nh2)
                )
            )
        cost_h2pipe = float(
            sum(
                cap_h2pipe[idx].X
                * _read_pair_distance_km(i, j, "H2 pipeline")
                * 0.5
                * _pair_unit_rate(H2PIPELINE_COSTS)
                for idx, (i, j) in enumerate(loc_pairs)
            )
        )
        solution["cost_breakdown"] = {
            "VRES": cost_vres,
            "Storage (Li-ion)": cost_li,
            "Transmission": cost_dc + cost_h2pipe,
            "Hydrogen": cost_h2 + cost_ely + cost_ccgt,
        }
        solution["TAC"] = float(sum(solution["cost_breakdown"].values()))
        try:
            solution.update(
                extract_soc_storage_subsample_full_horizon(
                    soc,
                    soc_inter_h2,
                    n_loc=n_loc,
                    T=T,
                    nh2=nh2,
                    n_o=n_o,
                )
            )
        except Exception:
            solution["soc_storage_subsample_24h"] = None
            solution["soc_h2_inter_sum_gwh"] = None
    else:
        solution["objective_value"] = None
        solution["TAC"] = None
        solution["mga_objective_value"] = None

    try:
        solution["num_vars"] = m.getAttr("NumVars")
        solution["num_constrs"] = m.getAttr("NumConstrs")
        solution["runtime_s"] = float(m.Runtime)
    except Exception:
        pass

    return m, solution


def run_full_horizon_from_inputs(
    project_root: Optional[str] = None,
    year: int = 2018,
    input_folder: str = "_01InputData",
    locations: Optional[List[str]] = None,
    use_full_neighbours: bool = False,
    hydrogen_original_period_hours: int = 24,
    mga_enabled: bool = False,
    mga_optimal_tac: Optional[float] = None,
    mga_epsilon: Optional[float] = None,
    mga_objective: Optional[str] = None,
    mga_direction: Optional[str] = None,
    fixed_investments: Optional[Dict[str, Dict[Any, float]]] = None,
    fixed_investment_band_epsilon: Optional[float] = None,
    fixed_investment_band_epsilon_salt: Optional[float] = None,
    feasibility_only: bool = False,
    vres_capacity_max: Optional[np.ndarray] = None,
) -> Tuple[Any, Dict[str, Any]]:
    root = project_root or str(repo_root())
    locs = list(locations) if locations is not None else get_locations()

    hourly_data, _column_names = load_regional_tsa_data(
        root, year=year, input_folder=input_folder, locations=locs
    )

    distances_path = os.path.join(root, input_folder, "Distances", "Distances_NUTS2_DE.csv")
    distances_km = pd.read_csv(distances_path, index_col=0)
    distances_km = distances_km.reindex(index=locs, columns=locs)
    n = len(locs)
    missing = [(locs[i], locs[j]) for i in range(n) for j in range(n) if i != j and pd.isna(distances_km.iloc[i, j])]
    if missing:
        raise ValueError(f"Distance matrix missing entries (examples): {missing[:10]}")

    if vres_capacity_max is not None:
        vres_cap_max = np.asarray(vres_capacity_max, dtype=float)
    else:
        vres_cap_max = load_vres_capacity_max_caps(root, input_folder=input_folder, locations=locs)
    h2_max = load_h2_cavern_max_cap(root, input_folder=input_folder, locations=locs)

    if bool(use_full_neighbours):
        n_loc = len(locs)
        loc_pairs = [(i, j) for i in range(n_loc) for j in range(i + 1, n_loc)]
    else:
        loc_pairs = load_transmission_eligible_loc_pairs(
            root, locs, input_folder=input_folder
        )

    return build_and_solve_full_horizon_gurobi(
        hourly_data=hourly_data,
        distances_km=distances_km,
        vres_capacity_max=vres_cap_max,
        h2_cavern_max_cap=h2_max,
        locations=locs,
        loc_pairs=loc_pairs,
        use_full_neighbours=bool(use_full_neighbours),
        hydrogen_original_period_hours=int(hydrogen_original_period_hours),
        mga_enabled=bool(mga_enabled),
        mga_optimal_tac=mga_optimal_tac,
        mga_epsilon=mga_epsilon,
        mga_objective=mga_objective,
        mga_direction=mga_direction,
        fixed_investments=fixed_investments,
        fixed_investment_band_epsilon=fixed_investment_band_epsilon,
        fixed_investment_band_epsilon_salt=fixed_investment_band_epsilon_salt,
        feasibility_only=bool(feasibility_only),
    )


def main() -> None:
    import argparse
    import gc

    parser = argparse.ArgumentParser(description="Full hourly Gurobi LP (thesis formulation)")
    parser.add_argument("--year", type=int, default=2018)
    parser.add_argument("--input", default="_01InputData")
    parser.add_argument("--project_root", default=None)
    args = parser.parse_args()
    root = args.project_root or str(repo_root())
    m, sol = run_full_horizon_from_inputs(
        project_root=root,
        year=args.year,
        input_folder=args.input,
    )
    try:
        print("Status:", sol.get("status"), "TAC:", sol.get("TAC"))
    finally:
        disp = getattr(m, "dispose", None)
        if callable(disp):
            try:
                disp()
            except Exception:
                pass
        gc.collect()

"""Full-horizon hourly LP (no temporal aggregation). See thesis Chapter 3."""

from __future__ import annotations

from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from paths import configure_gurobi_license

configure_gurobi_license(_PROJECT_ROOT)

from collections.abc import Mapping

import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from solver.model_config import (
    USE_ARTIFICIAL_CAPACITY_BOUNDS,
    apply_gurobi_solver_params,
    ccgt_cap_ub_gw,
    dc_transmission_cap_ub_gw,
    electrolyzer_cap_ub_gw,
    flow_energy_box_gw,
    h2_pipe_transmission_cap_ub_gw,
    li_cap_ub_gwh_array,
    resolve_h2_cavern_capacity_bounds,
)
from solver.model_costs import (
    CCGT_COSTS,
    ELECTROLYZER_COSTS,
    build_tac_objective,
)
from solver.model_data import (
    GUROBI_AVAILABLE,
    VRES_NAMES,
    h2_cavern_max_from_capacities,
    hourly_df_to_solver_matrix,
    resolve_loc_pairs,
    resolve_locations,
    slice_distances,
    vres_capacity_max_array,
)
from solver.replay_helpers import _apply_fixed_investments

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:
    gp = None
    GRB = None

_DT_H = 1.0


def build_and_solve_full(
    hourly_data: np.ndarray,
    distances_km: pd.DataFrame,
    vres_capacity_max: np.ndarray,
    h2_cavern_max_cap: Optional[Union[pd.Series, Dict[str, float]]],
    locations: List[str],
    loc_pairs: List[Tuple[int, int]],
    hydrogen_original_period_hours: int = 24,
    mga_enabled: bool = False,
    mga_optimal_tac: Optional[float] = None,
    mga_epsilon: Optional[float] = None,
    mga_objective: Optional[str] = None,
    mga_direction: Optional[str] = None,
    fixed_investments: Optional[Dict[str, Dict[Any, float]]] = None,
    fixed_investment_band_epsilon: Optional[float] = None,
    feasibility_only: bool = False,
    verbose: bool = True,
    use_full_neighbours: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Full hourly LP."""
    if not GUROBI_AVAILABLE:
        return None, {"status": "ERROR", "message": "gurobipy not installed"}

    locs = list(locations)
    n_loc = len(locs)
    n_vres = len(VRES_NAMES)
    for i, j in loc_pairs:
        if not (0 <= i < j < n_loc):
            raise ValueError(f"Invalid loc_pair ({i}, {j}) for n_loc={n_loc}.")

    hourly_data = np.asarray(hourly_data, dtype=float)
    T = int(hourly_data.shape[0])
    if int(hydrogen_original_period_hours) <= 0:  # hydrogen modeled at N=24 hour level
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
            "vres_capacity_max must be finite and nonnegative (from read_in capacities via vres_capacity_max_array)."
        )

    def col_vres(loc_idx: int, tech_idx: int) -> int:
        return loc_idx * (n_vres + 1) + tech_idx

    def col_demand(loc_idx: int) -> int:
        return loc_idx * (n_vres + 1) + n_vres

    dc_transmission_cap_ub_gw_val = dc_transmission_cap_ub_gw()
    h2_pipe_transmission_cap_ub_gw_val = h2_pipe_transmission_cap_ub_gw()
    li_cap_ub_gwh = li_cap_ub_gwh_array(n_loc)
    h2_cap_ub_gwh, h2_store_locs = resolve_h2_cavern_capacity_bounds(locs, h2_cavern_max_cap)
    nh2 = len(h2_store_locs)
    i_to_hi: Dict[int, int] = {reg_i: jj for jj, reg_i in enumerate(h2_store_locs)}

    m = gp.Model("Full_horizon")
    apply_gurobi_solver_params(m, verbose=verbose) # same params as eg tsa

    t_build_start = time.perf_counter()

    # --- Variables (investment = cap_*, dispatch = op_*, flow_*, soc_*) ---
    cap_vres: Dict[Tuple[int, int], Any] = {}  # VRES installed capacity [GW]
    for i in range(n_loc):
        for v in range(n_vres):
            if float(vcm[i, v]) <= 1e-12:
                continue
            cap_vres[(i, v)] = m.addVar(
                lb=0.0,
                ub=float(vcm[i, v]),
                name=f"cap_vres_{i}_{v}",
            )

    cap_li = m.addVars(  # Li-ion storage capacity [GWh]
        n_loc,
        lb=0,
        ub=[float(li_cap_ub_gwh[i]) for i in range(n_loc)],
        name="cap_li",
    )
    soc = m.addVars(n_loc, T + 1, lb=0, name="soc")  # Li-ion SoC [GWh], hourly

    cap_dc = m.addVars(len(loc_pairs), lb=0, ub=float(dc_transmission_cap_ub_gw_val), name="cap_dc")  # DC link [GW]
    _flow_box = flow_energy_box_gw(dc_transmission_cap_ub_gw_val, _DT_H)
    if USE_ARTIFICIAL_CAPACITY_BOUNDS:
        flow_dc = m.addVars(
            len(loc_pairs),
            T,
            lb=-_flow_box,
            ub=_flow_box,
            name="flow_dc",  # DC energy flow [GW]
        )
    else:
        flow_dc = m.addVars(
            len(loc_pairs),
            T,
            lb=-GRB.INFINITY,
            ub=GRB.INFINITY,
            name="flow_dc",
        )

    cap_ely = m.addVars(n_loc, lb=0, ub=float(electrolyzer_cap_ub_gw()), name="cap_ely")  # electrolyzer [GW]
    op_ely = m.addVars(n_loc, T, lb=0, name="op_ely")  # ely power draw [GW]
    cap_ccgt = m.addVars(n_loc, lb=0, ub=float(ccgt_cap_ub_gw()), name="cap_ccgt")  # CCGT [GW]
    op_ccgt = m.addVars(n_loc, T, lb=0, name="op_ccgt")  # CCGT power out [GW]
    cap_h2pipe = m.addVars(len(loc_pairs), lb=0, ub=float(h2_pipe_transmission_cap_ub_gw_val), name="cap_h2pipe")  # H2 pipe [GW]
    _h2_flow_box = flow_energy_box_gw(h2_pipe_transmission_cap_ub_gw_val, _DT_H)
    if USE_ARTIFICIAL_CAPACITY_BOUNDS:
        flow_h2pipe_inter = m.addVars(
            len(loc_pairs),
            n_o,
            lb=-_h2_flow_box * float(max(period_h, 1)),
            ub=_h2_flow_box * float(max(period_h, 1)),
            name="flow_h2pipe_inter",  # H2 pipe flwo per day [GW]
        )
    else:
        flow_h2pipe_inter = m.addVars(
            len(loc_pairs),
            n_o,
            lb=-GRB.INFINITY,
            ub=GRB.INFINITY,
            name="flow_h2pipe_inter",  # H2 pipe energy per day [GW]
        )

    cap_h2 = None
    soc_inter_h2 = None
    # extra steps as some regions have 0 salt cavern capacities
    if nh2 > 0:
        cap_h2 = m.addVars(  # salt cavern capacity [GWh]
            nh2,
            lb=0,
            ub=[float(h2_cap_ub_gwh[h2_store_locs[hi]]) for hi in range(nh2)],
            name="cap_h2",
        )
        soc_inter_h2 = m.addVars(nh2, n_o + 1, lb=0, name="soc_inter_h2")  # daily H2 SoC [GWh]
        for hi in range(nh2):
            u = float(h2_cap_ub_gwh[h2_store_locs[hi]])
            for o in range(n_o + 1):
                soc_inter_h2[hi, o].ub = u

    pair_flow_incident: List[List[Tuple[int, float]]] = [[] for _ in range(n_loc)]
    for idx_pair, (a, b) in enumerate(loc_pairs): # in case connectivity graph non symmetric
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

    if fixed_investments:
        # Materialize variable indices before reading LB/UB in fix-up routine.
        m.update()
        _apply_fixed_investments( # this fixes decision vars eg by replay, so replaces some constraints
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
            dc_cap_ub_gw=float(dc_transmission_cap_ub_gw_val),
            ely_cap_ub_gw=float(electrolyzer_cap_ub_gw()),
            ccgt_cap_ub_gw=float(ccgt_cap_ub_gw()),
            h2_cap_ub_gwh=h2_cap_ub_gwh,
            h2pipe_cap_ub_gw=float(h2_pipe_transmission_cap_ub_gw_val),
            band_epsilon=fixed_investment_band_epsilon,
        )

    # --- Constraints ---
    # Li-ion: year-cyclic SoC; SoC bounded by capacity
    for i in range(n_loc):
        m.addConstr(soc[i, 0] == soc[i, T], name=f"soc_cyclic_{i}") # 0 based indexing unlike in thesis
        for tt in range(T + 1):
            m.addConstr(soc[i, tt] <= cap_li[i], name=f"soc_cap_{i}_t{tt}")

    eta_h2_from_el = float(ELECTROLYZER_COSTS["eta_h2_from_el"]) # conversion efficiencies
    eta_el_from_h2 = float(CCGT_COSTS["eta_el_from_h2"])

    # H2 cavern: daily balance, capacity envelope, year-cyclic
    if nh2 > 0 and soc_inter_h2 is not None and cap_h2 is not None:
        for hi in range(nh2):
            loc_i = h2_store_locs[hi]
            m.addConstr(soc_inter_h2[hi, 0] == soc_inter_h2[hi, n_o], name=f"soc_h2_cyclic_{loc_i}")
            for o in range(n_o):
                net_h2 = gp.LinExpr()
                for idx_e, coeff in pair_flow_incident[loc_i]:
                    net_h2 += coeff * flow_h2pipe_inter[idx_e, o] # import balance
                prod_sum = gp.LinExpr()
                cons_sum = gp.LinExpr()
                for t in range(period_start_t[o], period_end_t[o]): # conservative bounds for daily h2 soc to avoid nonlinearities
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

    # DC / H2 pipe: |flow| <= cap × duration 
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

    # H2 conversion: dispatch ≤ capacity
    for i in range(n_loc):
        for t in range(T):
            m.addConstr(op_ely[i, t] <= cap_ely[i], name=f"op_ely_{i}_t{t}")
            m.addConstr(op_ccgt[i, t] <= cap_ccgt[i], name=f"op_ccgt_{i}_t{t}")

    # Electricity balance: gen + liion balance + import balance − ely + ccgt ≥ demand
    for i in range(n_loc):
        for t in range(T):
            dem = float(hourly_data[t, col_demand(i)]) * _DT_H
            gen = gp.LinExpr(0.0)
            for v in range(n_vres):
                if (i, v) in cap_vres:
                    gen += cap_vres[(i, v)] * float(hourly_data[t, col_vres(i, v)]) * _DT_H
            dc_in = gp.LinExpr() # import if positive or export if negative so intrinsic balance
            for idx_e, coeff in pair_flow_incident[i]:
                dc_in += coeff * flow_dc[idx_e, t]
            lhs = (
                gen
                + (soc[i, t] - soc[i, t + 1])
                + dc_in
                - op_ely[i, t] * _DT_H
                + op_ccgt[i, t] * _DT_H
            )
            m.addConstr(lhs >= dem, name=f"balance_{i}_t{t}") # el balance

    # H2 balance (regions without cavern): prod − cons + pipe = 0 (then soc = 0 so mathematically the same but avoids fixed vars)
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

    tac_expr = build_tac_objective(
        cap_vres=cap_vres,
        cap_li=cap_li,
        cap_dc=cap_dc,
        vres_names=VRES_NAMES,
        n_loc=n_loc,
        loc_pairs=loc_pairs,
        read_distance_km=_read_pair_distance_km,
        cap_ely=cap_ely,
        cap_ccgt=cap_ccgt,
        cap_h2=cap_h2,
        cap_h2pipe=cap_h2pipe,
        nh2=nh2,
    )

    if bool(feasibility_only):
        m.setObjective(0.0, GRB.MINIMIZE)
    elif not bool(mga_enabled):
        m.setObjective(tac_expr, GRB.MINIMIZE)  # minimize annualized capacity cost (TAC)
    else: # extra modes MGA: fix some TAC and slack and optimize for other objectives 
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
        m.addConstr(tac_expr >= z_star, name="mga_tac_lb") # mathematically not required 
        m.addConstr(tac_expr <= (1.0 + eps) * z_star, name="mga_tac_ub")

        objective_map = { # mga objectives - total investments of some fixed type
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
        "K": 1, # legacy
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
    }
    if m.Status == GRB.OPTIMAL or m.Status == GRB.SUBOPTIMAL:
        solution["objective_value"] = float(m.ObjVal)
        solution["mga_objective_value"] = float(m.ObjVal) if bool(mga_enabled) else None
        solution["TAC"] = float(tac_expr.getValue())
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


def build_and_solve_full_from_read_in(
    hourly_df: pd.DataFrame,
    capacities: Mapping[str, float],
    regions: List[str],
    year: int,
    distances_km: pd.DataFrame,
    loc_pairs: Optional[List[Tuple[int, int]]] = None,
    *,
    eligibility: Optional[pd.DataFrame] = None,
    use_full_neighbours: bool = False,
    mga_enabled: bool = False,
    mga_optimal_tac: Optional[float] = None,
    mga_epsilon: Optional[float] = None,
    mga_objective: Optional[str] = None,
    mga_direction: Optional[str] = None,
    fixed_investments: Optional[Dict[str, Dict[Any, float]]] = None,
    fixed_investment_band_epsilon: Optional[float] = None,
    feasibility_only: bool = False,
    verbose: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Helper to call full hourly LP from ``read_in`` outputs.

    Set ``use_full_neighbours=True`` for a complete transmission graph (with
    ``use_all_regions=False`` subset tests). Otherwise links follow ``eligibility``.
    """
    locs = resolve_locations(regions)
    hourly_data, _ = hourly_df_to_solver_matrix(hourly_df, locs, year)
    if loc_pairs is None:
        loc_pairs = resolve_loc_pairs(
            locs, use_full_neighbours=use_full_neighbours, eligibility=eligibility
        )
    return build_and_solve_full(
        hourly_data=hourly_data,
        distances_km=slice_distances(distances_km, locs),
        vres_capacity_max=vres_capacity_max_array(capacities, locs),
        h2_cavern_max_cap=h2_cavern_max_from_capacities(capacities, locs),
        locations=locs,
        loc_pairs=loc_pairs,
        mga_enabled=bool(mga_enabled),
        mga_optimal_tac=mga_optimal_tac,
        mga_epsilon=mga_epsilon,
        mga_objective=mga_objective,
        mga_direction=mga_direction,
        fixed_investments=fixed_investments,
        fixed_investment_band_epsilon=fixed_investment_band_epsilon,
        feasibility_only=bool(feasibility_only),
        verbose=verbose,
        use_full_neighbours=use_full_neighbours,
    )

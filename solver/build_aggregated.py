"""Temporally aggregated Gurobi LP (Kotzur seasonal storage + daily H2)."""

from __future__ import annotations

from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from paths import configure_gurobi_license

configure_gurobi_license(_PROJECT_ROOT)

import time
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from clustering.aggregate import MappingPair, SyntheticalMeanTypicalDays

from solver.model_config import (
    CCGT_CAP_MAX_ARTIFICIAL_GW,
    ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW,
    GUROBI_SOLVER_PARAMS,
    H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH,
    LI_CAP_MAX_ARTIFICIAL_GWH,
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

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:
    GUROBI_AVAILABLE = False
    gp = None
    GRB = None


def _validate_tsa_profiles(
    typical_periods: List[np.ndarray],
    cluster_order: np.ndarray,
    hours_per_period: int,
) -> None:
    co = np.asarray(cluster_order, dtype=int)
    k = len(typical_periods)
    if k < 1:
        raise ValueError("typical_periods must be non-empty.")
    if co.ndim != 1:
        raise ValueError("cluster_order must be one-dimensional.")
    if np.any(co < 0) or np.any(co >= k):
        raise ValueError(
            f"cluster_order values must lie in [0, {k}); got min={co.min()}, max={co.max()}."
        )
    t_ref = int(np.asarray(typical_periods[0]).shape[0])
    n_cols = int(np.asarray(typical_periods[0]).shape[1])
    if t_ref != int(hours_per_period):
        raise ValueError(
            f"typical_periods timesteps {t_ref} != hours_per_period {hours_per_period}."
        )
    for i, block in enumerate(typical_periods):
        arr = np.asarray(block, dtype=float)
        if arr.shape != (t_ref, n_cols):
            raise ValueError(
                f"typical_periods[{i}] shape {arr.shape} != ({t_ref}, {n_cols})."
            )


def _cluster_order_from_mapping( # validation, reshaping
    mapping: Sequence[MappingPair],
    id_to_k: dict[int, int],
) -> np.ndarray:
    pairs = [(int(o), int(t)) for o, t in mapping]
    if not pairs:
        raise ValueError("mapping must be non-empty.")
    n_periods = max(o for o, _ in pairs) + 1
    if len(pairs) != n_periods or sorted(o for o, _ in pairs) != list(range(n_periods)):
        raise ValueError("mapping must assign each original period 0..N-1 exactly once.")
    cluster_order = np.empty(n_periods, dtype=int)
    for o, tid in pairs:
        if tid not in id_to_k:
            raise ValueError(f"mapping ({o}, {tid}) references unknown typical id {tid}.")
        cluster_order[o] = id_to_k[tid]
    return cluster_order


def tsa_profiles_from_medoids(
    hourly_matrix: np.ndarray,
    hours_per_period: int,
    mapping: Sequence[MappingPair],
    typical_period_ids: Sequence[int],
) -> Tuple[List[np.ndarray], np.ndarray, int]:
    """``mapping``: (original, calendar medoid day); ``typical_period_ids[k]``: medoid day for cluster k.
    Reshaped to cluster_order ie [typ(1),typ(2),...,typ(365)]
    LP then takes only the cut out profiles of typicals as input, not whole df.
    """
    hpp = int(hours_per_period)
    typical_ids = [int(x) for x in typical_period_ids]
    if len(set(typical_ids)) != len(typical_ids):
        raise ValueError("typical_period_ids must be unique.")
    id_to_k = {day: ki for ki, day in enumerate(typical_ids)}
    cluster_order = _cluster_order_from_mapping(mapping, id_to_k)
    profiles: List[np.ndarray] = []
    for day in typical_ids:
        start, end = day * hpp, (day + 1) * hpp
        if end > len(hourly_matrix):
            raise ValueError(f"typical period {day} out of range for hourly_matrix.")
        profiles.append(np.asarray(hourly_matrix[start:end], dtype=float)) # contains gen, demand data for typical days
    _validate_tsa_profiles(profiles, cluster_order, hpp)
    return profiles, cluster_order, hpp 


def tsa_profiles_from_means(
    synthetical_mean_typical_days: SyntheticalMeanTypicalDays,
    mapping: Sequence[MappingPair],
    hours_per_period: int,
    locations: Sequence[str],
    year: int,
) -> Tuple[List[np.ndarray], np.ndarray, int]:
    """``mapping``: (original, synthetic_typical_id); profiles from mean typical days.
    Mean version does not use "real" days from input data as typical, but means of partition sets
    of multiple days. Hence extra machinery.
    """
    hpp = int(hours_per_period)
    locs = list(locations)
    typical_ids = sorted(
        int(x) for x in synthetical_mean_typical_days.index.get_level_values("typical_id").unique()
    )
    id_to_k = {tid: ki for ki, tid in enumerate(typical_ids)}
    cluster_order = _cluster_order_from_mapping(mapping, id_to_k)
    profiles: List[np.ndarray] = []
    for tid in typical_ids:
        block = synthetical_mean_typical_days.loc[tid].reset_index(drop=True)
        mat, _ = hourly_df_to_solver_matrix(block, locs, year)
        profiles.append(mat)
    _validate_tsa_profiles(profiles, cluster_order, hpp)
    return profiles, cluster_order, hpp


def build_and_solve_aggregated(
    typical_periods: List[np.ndarray],
    hours_per_period: int,
    cluster_order: np.ndarray,
    distances_km: pd.DataFrame,
    loc_pairs: List[Tuple[int, int]],
    locations: List[str],
    hours_per_timestep: float = 1.0,
    h2_cavern_max_cap: Optional[Union[pd.Series, Dict[str, float]]] = None,
    vres_capacity_max: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Aggregated Kotzur formulation; ``cluster_order[o]`` is typical index 0..K-1.
    Shared for mean and medoid versions. But called by separate heleprs below
    """
    if not GUROBI_AVAILABLE:
        return None, {"status": "ERROR", "message": "gurobipy not installed"}

    locs = list(locations)
    n_loc = len(locs)
    for i, j in loc_pairs:
        if not (0 <= i < j < n_loc):
            raise ValueError(
                f"Invalid loc_pair ({i}, {j}) for n_loc={n_loc}; expected 0 <= i < j < n_loc."
            )
    if not loc_pairs:
        raise ValueError("loc_pairs is required (use resolve_loc_pairs from model_data).")
    n_vres = len(VRES_NAMES)
    K = len(typical_periods)
    T = int(hours_per_period)
    if typical_periods:
        T = int(np.asarray(typical_periods[0]).shape[0])
    for k in range(K):
        if int(np.asarray(typical_periods[k]).shape[0]) != T:
            raise ValueError("All typical_periods must have identical timestep counts.")
    dt_h = float(hours_per_timestep) # =1

    cluster_order = np.asarray(cluster_order, dtype=int)
    if cluster_order.ndim != 1 or len(cluster_order) < 1:
        raise ValueError("cluster_order must be a non-empty 1d array of typical indices.")
    N = len(cluster_order) # number of original days
    cluster_order = np.clip(cluster_order, 0, K - 1)

    def col_vres(loc_idx: int, tech_idx: int) -> int:
        return loc_idx * (n_vres + 1) + tech_idx

    def col_demand(loc_idx: int) -> int:
        return loc_idx * (n_vres + 1) + n_vres

    # --- Required VRES capacity max (GW): every (region, tech) must be finite and >= 0 ---
    if vres_capacity_max is None:
        raise ValueError(
            "vres_capacity_max is required: ndarray of shape (n_loc, n_vres) with finite, non-negative GW caps "
            "(from read_in capacities via vres_capacity_max_array)."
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

    for p in range(K):
        block = np.asarray(typical_periods[p], dtype=float)
        for t in range(T):
            for i in range(n_loc):
                d = float(block[t, col_demand(i)])
                if not np.isfinite(d):
                    raise ValueError(f"Non-finite electricity demand at typical period {p}, t={t}, region index {i}.")

    # artificial capacities just as full model
    dc_transmission_cap_ub_gw_val = dc_transmission_cap_ub_gw()
    h2_pipe_transmission_cap_ub_gw_val = h2_pipe_transmission_cap_ub_gw()
    li_cap_ub_gwh = li_cap_ub_gwh_array(n_loc) # dependency on region is legacy

    h2_cap_ub_gwh, h2_store_locs = resolve_h2_cavern_capacity_bounds(locs, h2_cavern_max_cap) 
    h2_has_storage = np.zeros(n_loc, dtype=bool)
    for i in h2_store_locs:
        h2_has_storage[i] = True
    nh2 = len(h2_store_locs)
    i_to_hi: Dict[int, int] = {reg_i: jj for jj, reg_i in enumerate(h2_store_locs)}

    t_build_start = time.perf_counter()
    m = gp.Model("TSA_aggregated")

    apply_gurobi_solver_params(m, verbose=verbose)
    if verbose:
        print(
            "Gurobi: solver params — "
            + ", ".join(f"{k}={v}" for k, v in sorted(GUROBI_SOLVER_PARAMS.items()))
        )

    # --- Variables (investment = cap_*, dispatch = op_*, flow_*, soc_*) ---
    cap_vres: Dict[Tuple[int, int], Any] = {}  # VRES installed capacity [GW]
    n_vres_omitted_zero = 0 # debug
    for i in range(n_loc):
        for v in range(n_vres):
            if float(vcm[i, v]) <= 1e-12:
                n_vres_omitted_zero += 1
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
    # index T is hours per period, so all op vars indexed only for hours within typ periods
    soc = m.addVars(n_loc, K, T + 1, name="soc") # these are soc intra variables (later replaced by soc intra min/max)
    for i in range(n_loc):
        ub_i = float(li_cap_ub_gwh[i])
        for p in range(K):
            for tt in range(T + 1):
                soc[i, p, tt].lb = -ub_i # can be negative!
                soc[i, p, tt].ub = ub_i
    soc_inter_li = m.addVars(n_loc, N + 1, lb=0, name="soc_inter_li") # N+1 var used for cyclic
    for i in range(n_loc):
        u = float(li_cap_ub_gwh[i])
        for s in range(N + 1):
            soc_inter_li[i, s].ub = u
    soc_intra_li_max = m.addVars(n_loc, K, lb=0.0, name="soc_intra_li_max") # non negative (as soc intra starts at 0 each period)
    soc_intra_li_min = m.addVars(n_loc, K, lb=-GRB.INFINITY, ub=0.0, name="soc_intra_li_min") # non positive 
    cap_dc = m.addVars(len(loc_pairs), lb=0, ub=float(dc_transmission_cap_ub_gw_val), name="cap_dc")  # DC link [GW]
    _flow_energy_box = flow_energy_box_gw(dc_transmission_cap_ub_gw_val, dt_h)
    if USE_ARTIFICIAL_CAPACITY_BOUNDS:
        flow_dc = m.addVars( # sign decides direction. 
            len(loc_pairs),
            K,
            T,
            lb=-_flow_energy_box, # unconstrained unless artificial bounds
            ub=_flow_energy_box,
            name="flow_dc",  # DC energy import [GWh] per typical timestep
        )
    else:
        flow_dc = m.addVars(
            len(loc_pairs),
            K,
            T,
            lb=-GRB.INFINITY,
            ub=GRB.INFINITY,
            name="flow_dc",  # DC energy import [GWh] per typical timestep
        )

    cap_ely = m.addVars(n_loc, lb=0, ub=float(electrolyzer_cap_ub_gw()), name="cap_ely")
    op_ely = m.addVars(n_loc, K, T, lb=0, name="op_ely")
    cap_ccgt = m.addVars(n_loc, lb=0, ub=float(ccgt_cap_ub_gw()), name="cap_ccgt")
    op_ccgt = m.addVars(n_loc, K, T, lb=0, name="op_ccgt")
    cap_h2: Optional[Any] = None
    soc_inter_h2: Optional[Any] = None
    if nh2 > 0: # regions with positive salt cavern caps
        cap_h2 = m.addVars(
            nh2,
            lb=0,
            ub=[float(h2_cap_ub_gwh[h2_store_locs[hi]]) for hi in range(nh2)],
            name="cap_h2",
        )
        soc_inter_h2 = m.addVars(nh2, N + 1, lb=0, name="soc_inter_h2")
        for hi in range(nh2):
            u = float(h2_cap_ub_gwh[h2_store_locs[hi]])
            for s in range(N + 1):
                soc_inter_h2[hi, s].ub = u
    cap_h2pipe = m.addVars(len(loc_pairs), lb=0, ub=float(h2_pipe_transmission_cap_ub_gw_val), name="cap_h2pipe") # cap non negative, op may be negative
    _h2_flow_energy_box = flow_energy_box_gw(
        h2_pipe_transmission_cap_ub_gw_val,
        float(max(hours_per_period, 1)),
    )
    if USE_ARTIFICIAL_CAPACITY_BOUNDS:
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

    loc_pair_to_idx = {p: i for i, p in enumerate(loc_pairs)}
    # For each node i, (pair_idx, coeff) such that net DC/H2 import from links = flow[pair_idx].
    # Same signs as the former full-graph loop: lower index a sees -flow, higher index b sees +flow (pair a<b).
    pair_flow_incident: List[List[Tuple[int, float]]] = [[] for _ in range(n_loc)]
    for idx_pair, (a, b) in enumerate(loc_pairs):
        pair_flow_incident[a].append((idx_pair, -1.0))
        pair_flow_incident[b].append((idx_pair, 1.0))

    def _add_pair_flow_energy_limits(flow_var: Any, cap_var: Any, name_prefix: str) -> None: # el only
        """Energy moved per segment: |flow| ≤ cap [GW] × dt_h [h] → GWh."""
        for idx, (i, j) in enumerate(loc_pairs):
            for p in range(K):
                for t in range(T):
                    m.addConstr(
                        flow_var[idx, p, t] <= cap_var[idx] * dt_h, # dt_h=1
                        name=f"{name_prefix}_ub_{i}_{j}_p{p}_t{t}",
                    )
                    m.addConstr(
                        flow_var[idx, p, t] >= -cap_var[idx] * dt_h,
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

    # --- VRES capacity max (required): enforced via cap_vres UB [GW] ---
    if verbose:
        print(
            f"VRES capacity variables: {len(cap_vres)} of {n_loc * n_vres} "
            f"(omitted when max cap=0: {n_vres_omitted_zero}); "
            f"UBs from input min={float(np.min(vcm)):.4f} GW, "
            f"max={float(np.max(vcm)):.4f} GW."
        )
        if USE_ARTIFICIAL_CAPACITY_BOUNDS:
            print(
                f"DC transmission cap UB: {dc_transmission_cap_ub_gw_val:.6f} GW "
                "(fixed artificial bound)."
            )
            print(
                f"H2 pipeline cap UB: {h2_pipe_transmission_cap_ub_gw_val:.6f} GW "
                "(fixed artificial bound)."
            )
        else:
            print("DC transmission cap UB: infinity (artificial bounds disabled).")
            print("H2 pipeline cap UB: infinity (artificial bounds disabled).")
        if USE_ARTIFICIAL_CAPACITY_BOUNDS:
            print(f"Li-ion cap UB: {LI_CAP_MAX_ARTIFICIAL_GWH} GWh per region (fixed artificial bound).")
        else:
            print("Li-ion cap UB: infinity (artificial bounds disabled).")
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
                f"H2 conversion caps: electrolyzer <= {ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW} GW, "
                f"CCGT <= {CCGT_CAP_MAX_ARTIFICIAL_GW} GW per region."
            )
        else:
            print("H2 conversion caps: infinity (artificial bounds disabled).")
        if nh2 == 0:
            print("H2 cavern: no storage variables (no salt data or all regions zero/missing).")

    # --- Constraints ---
    # Li-ion Kotzur: intra ref, inter links, total SoC envelope
    for i in range(n_loc):
        for p in range(K):
            m.addConstr(soc[i, p, 0] == 0, name=f"soc_ref_{i}_p{p}") # intra starts at 0
    for i in range(n_loc):
        for seg in range(N):
            k = int(cluster_order[seg])
            m.addConstr(
                soc_inter_li[i, seg + 1] == soc_inter_li[i, seg] + soc[i, k, T], # inter update
                name=f"connect_inter_li_{i}_seg{seg}",
            )
        m.addConstr(soc_inter_li[i, 0] == soc_inter_li[i, N], name=f"soc_inter_cyclic_li_{i}") # inter cyclic
    for i in range(n_loc):
        for p in range(K):
            for t in range(T + 1):
                m.addConstr(
                    soc[i, p, t] <= soc_intra_li_max[i, p], # soc intra min leq soc intra leq soc intra max 
                    name=f"soc_li_intra_max_{i}_p{p}_t{t}",
                )
                m.addConstr(
                    soc[i, p, t] >= soc_intra_li_min[i, p],
                    name=f"soc_li_intra_min_{i}_p{p}_t{t}",
                )
    for i in range(n_loc): # soc cap constraints applied on intra min/max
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

    # DC: |flow| <= cap × dt
    _add_pair_flow_energy_limits(flow_dc, cap_dc, "flow")

    # H2: op ≤ cap; cavern balance/envelope; pipe limits
    eta_h2_from_el = float(ELECTROLYZER_COSTS["eta_h2_from_el"]) # efficiencies
    eta_el_from_h2 = float(CCGT_COSTS["eta_el_from_h2"])
    for i in range(n_loc):
        for p in range(K):
            for t in range(T):
                m.addConstr(op_ely[i, p, t] <= cap_ely[i], name=f"op_ely_{i}_p{p}_t{t}") # op ely/ccgt leq cap 
                m.addConstr(op_ccgt[i, p, t] <= cap_ccgt[i], name=f"op_ccgt_{i}_p{p}_t{t}")
    if nh2 > 0 and cap_h2 is not None and soc_inter_h2 is not None:
        for hi in range(nh2):
            loc_i = h2_store_locs[hi]
            for seg in range(N):
                k = int(cluster_order[seg])
                h2_net_in = gp.LinExpr()
                for idx_e, coeff in pair_flow_incident[loc_i]:
                    h2_net_in += coeff * flow_h2pipe_inter[idx_e, seg]
                prod_sum = gp.LinExpr()
                cons_sum = gp.LinExpr()
                for t in range(T): 
                    prod_sum += eta_h2_from_el * op_ely[loc_i, k, t] * dt_h
                    cons_sum += (op_ccgt[loc_i, k, t] * dt_h) / eta_el_from_h2
                m.addConstr( # daily h2 recursion, same as full model
                    soc_inter_h2[hi, seg + 1]
                    == soc_inter_h2[hi, seg] - cons_sum + prod_sum + h2_net_in, 
                    name=f"connect_inter_h2_{loc_i}_seg{seg}",
                )
                m.addConstr(
                    soc_inter_h2[hi, seg] + prod_sum <= cap_h2[hi], # coarse h2 soc cap
                    name=f"soc_h2_total_ub_daily_{loc_i}_seg{seg}",
                )
                m.addConstr(
                    soc_inter_h2[hi, seg] - cons_sum >= 0, 
                    name=f"soc_h2_total_lb_daily_{loc_i}_seg{seg}",
                )
            m.addConstr(
                soc_inter_h2[hi, 0] == soc_inter_h2[hi, N], # cyclic constraint
                name=f"soc_inter_cyclic_h2_{loc_i}",
            )
        for idx, (i, j) in enumerate(loc_pairs):
            for seg in range(N):
                seg_hours = float(hours_per_period)
                m.addConstr(
                    flow_h2pipe_inter[idx, seg] <= cap_h2pipe[idx] * seg_hours,
                    name=f"flow_h2_inter_ub_{i}_{j}_seg{seg}",
                )
                m.addConstr(
                    flow_h2pipe_inter[idx, seg] >= -cap_h2pipe[idx] * seg_hours,
                    name=f"flow_h2_inter_lb_{i}_{j}_seg{seg}",
                )

    for i in range(n_loc):
        for p in range(K):
            for t in range(T):
                dem = float(typical_periods[p][t, col_demand(i)]) * dt_h # demand in hour t in typ period p
                gen = gp.LinExpr(0.0)
                for v in range(n_vres):
                    _vk = (i, v)
                    if _vk in cap_vres:
                        gen += cap_vres[_vk] * float(typical_periods[p][t, col_vres(i, v)]) * dt_h # gen in hour t in typ period p
                dc_in = gp.LinExpr()
                for idx_e, coeff in pair_flow_incident[i]:
                    dc_in += coeff * flow_dc[idx_e, p, t]
                expr = gen + dc_in + (soc[i, p, t] - soc[i, p, t + 1])
                expr -= op_ely[i, p, t] * dt_h
                expr += op_ccgt[i, p, t] * dt_h
                m.addConstr(expr >= dem, name=f"balance_{i}_p{p}_t{t}")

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
                prod_sum += eta_h2_from_el * op_ely[i, k, t] * dt_h
                cons_sum += (op_ccgt[i, k, t] * dt_h) / eta_el_from_h2
            m.addConstr( # regions with no salt cavs again with soc= 0 to omit vars
                -cons_sum + prod_sum + h2_net_in == 0,
                name=f"balance_h2_daily_nostor_{i}_seg{seg}",
            )

    # Objective: minimize TAC (capacity costs only)
    obj = build_tac_objective(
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
    # Redundant with nonnegative capacities and nonnegative cost coefficients, but encodes TAC >= 0 explicitly.
    m.addConstr(obj >= 0, name="tac_nonneg")
    m.setObjective(obj, GRB.MINIMIZE)
    model_build_time_s = float(time.perf_counter() - t_build_start)

    if verbose:
        print("Gurobi: optimizing (solver progress below)...")
    t_opt_start = time.perf_counter()
    m.update()
    m.optimize()

    if verbose:
        print(f"Gurobi: finished. Status={m.Status}  Obj={m.ObjVal if m.Status == GRB.OPTIMAL else 'N/A'}")
    # Status 13 = SUBOPTIMAL (e.g. time limit, node limit, or gap limit): report best bound and incumbent cost
    solution: Dict[str, Any] = {
        "status": int(m.Status) if m.Status is not None else None,
        "model_build_time_s": model_build_time_s,
        "optimize_wall_time_s": float(time.perf_counter() - t_opt_start),
        "K": K,
        "T": T,
        "N": N,
        "n_loc": n_loc,
        "n_transmission_pairs": len(loc_pairs),
        "hydrogen_storage_formulation": "seasonal_inter_daily_no_intra_soc",
    }
    if m.Status == GRB.OPTIMAL or m.Status == GRB.SUBOPTIMAL:
        solution["objective_value"] = float(m.ObjVal)
        solution["TAC"] = float(m.ObjVal)
        solution["capacities_vres"] = {
            (locs[i], VRES_NAMES[v]): (
                float(cap_vres[(i, v)].X) if (i, v) in cap_vres else 0.0
            )
            for i in range(n_loc)
            for v in range(n_vres)
        }
        solution["capacities_li"] = {locs[i]: float(cap_li[i].X) for i in range(n_loc)}
        solution["capacities_dc"] = {
            (locs[i], locs[j]): float(cap_dc[loc_pair_to_idx[(i, j)]].X)
            for (i, j) in loc_pairs
        }
        solution["capacities_ely"] = {locs[i]: float(cap_ely[i].X) for i in range(n_loc)}
        solution["capacities_ccgt"] = {locs[i]: float(cap_ccgt[i].X) for i in range(n_loc)}
        solution["capacities_h2"] = {locs[i]: 0.0 for i in range(n_loc)}
        if nh2 > 0 and cap_h2 is not None:
            for hi, reg_i in enumerate(h2_store_locs):
                solution["capacities_h2"][locs[reg_i]] = float(cap_h2[hi].X)
        solution["capacities_h2pipe"] = {
            (locs[i], locs[j]): float(cap_h2pipe[loc_pair_to_idx[(i, j)]].X)
            for (i, j) in loc_pairs
        }
        solution["soc_inter_li"] = np.array(
            [[soc_inter_li[i, seg].X for seg in range(N + 1)] for i in range(n_loc)]
        )
        if nh2 > 0 and soc_inter_h2 is not None:
            _mat = np.zeros((n_loc, N + 1), dtype=float)
            for hi, reg_i in enumerate(h2_store_locs):
                for seg in range(N + 1):
                    _mat[reg_i, seg] = float(soc_inter_h2[hi, seg].X)
            solution["soc_inter_h2"] = _mat
        else:
            solution["soc_inter_h2"] = None
    else:
        solution["objective_value"] = None
        solution["TAC"] = None
        solution["message"] = "Model not solved to optimality"
        if m.Status == GRB.INFEASIBLE and verbose:
            try:
                m.computeIIS()
                m.write("gurobi_infeasible.ilp")
                print(
                    "Infeasible: wrote gurobi_infeasible.ilp (IIS). "
                    "Inspect to see which constraints conflict."
                )
            except Exception as e:
                print(f"IIS computation failed: {e}")

    try:
        solution["runtime_s"] = float(m.Runtime)
    except Exception:
        solution["runtime_s"] = None

    return m, solution


def build_and_solve_aggregated_medoid(
    hourly_df: pd.DataFrame,
    regions: List[str],
    year: int,
    hours_per_period: int,
    mapping: Sequence[MappingPair],
    typical_period_ids: Sequence[int],
    capacities: Mapping[str, float],
    distances_km: pd.DataFrame,
    loc_pairs: Optional[List[Tuple[int, int]]] = None,
    *,
    eligibility: Optional[pd.DataFrame] = None,
    use_full_neighbours: bool = False,
    verbose: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Aggregated LP from medoid clustering input.

    ``mapping``: (original_period, calendar medoid day); ``typical_period_ids[k]``:
    calendar day index for cluster ``k`` (from ``cluster_to_mapping_by_tsam``).

    Set ``use_full_neighbours=True`` for a complete transmission graph (typical with
    ``use_all_regions=False`` subset tests). Otherwise links follow ``eligibility``.
    """
    locs = resolve_locations(regions)
    matrix, _ = hourly_df_to_solver_matrix(hourly_df, locs, year)
    profiles, cluster_order, hpp = tsa_profiles_from_medoids(
        matrix, hours_per_period, mapping, typical_period_ids
    )
    if loc_pairs is None:
        loc_pairs = resolve_loc_pairs(
            locs, use_full_neighbours=use_full_neighbours, eligibility=eligibility
        )
    return build_and_solve_aggregated(
        typical_periods=profiles,
        hours_per_period=hpp,
        cluster_order=cluster_order,
        distances_km=slice_distances(distances_km, locs),
        loc_pairs=loc_pairs,
        locations=locs,
        h2_cavern_max_cap=h2_cavern_max_from_capacities(capacities, locs),
        vres_capacity_max=vres_capacity_max_array(capacities, locs),
        verbose=verbose,
    )


def build_and_solve_aggregated_mean(
    synthetical_mean_typical_days: SyntheticalMeanTypicalDays,
    mapping: Sequence[MappingPair],
    hours_per_period: int,
    regions: List[str],
    year: int,
    capacities: Mapping[str, float],
    distances_km: pd.DataFrame,
    loc_pairs: Optional[List[Tuple[int, int]]] = None,
    *,
    eligibility: Optional[pd.DataFrame] = None,
    use_full_neighbours: bool = False,
    verbose: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Aggregated LP from k-means output.

    ``mapping``: (original_period, synthetic_typical_id); profiles from
    ``synthetical_mean_typical_days`` (same as ``kmeans_typical_days``).

    Set ``use_full_neighbours=True`` for a complete transmission graph when testing
    on a region subset; otherwise links follow ``eligibility``.
    """
    locs = resolve_locations(regions)
    profiles, cluster_order, hpp = tsa_profiles_from_means(
        synthetical_mean_typical_days, mapping, hours_per_period, locs, year
    )
    if loc_pairs is None:
        loc_pairs = resolve_loc_pairs(
            locs, use_full_neighbours=use_full_neighbours, eligibility=eligibility
        )
    return build_and_solve_aggregated(
        typical_periods=profiles,
        hours_per_period=hpp,
        cluster_order=cluster_order,
        distances_km=slice_distances(distances_km, locs),
        loc_pairs=loc_pairs,
        locations=locs,
        h2_cavern_max_cap=h2_cavern_max_from_capacities(capacities, locs),
        vres_capacity_max=vres_capacity_max_array(capacities, locs),
        verbose=verbose,
    )

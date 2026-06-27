"""
Loss of Load Probability (LOLP) helpers for original and aggregated time horizons.

LOLP definition (energy-based ratio):
  LOLP = (Σ_t max(d_t - s_t, 0)) / (Σ_t d_t)
where d_t is demand at time t, s_t is supply at time t.
With optional weights w_t (e.g. for irregular/aggregated representation):
  LOLP = (Σ_t w_t * max(d_t - s_t, 0)) / (Σ_t w_t * d_t)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np


def lolp(
    demand: Union[np.ndarray, List[float]],
    supply: Union[np.ndarray, List[float]],
    weights: Optional[Union[np.ndarray, List[float]]] = None,
) -> float:
    """
    Compute Loss of Load Probability from demand and supply time series.

    LOLP = (Σ_t max(d_t - s_t, 0)) / (Σ_t d_t)
    With weights: (Σ_t w_t * max(d_t - s_t, 0)) / (Σ_t w_t * d_t)

    Parameters
    ----------
    demand : array-like, shape (T,)
        Demand at each time step d_t.
    supply : array-like, shape (T,)
        Supply at each time step s_t (same length as demand).
    weights : array-like, shape (T,), optional
        Weight per time step (e.g. hours represented). If None, all ones.

    Returns
    -------
    float
        LOLP in [0, 1]. Returns 0.0 if total (weighted) demand is zero.
    """
    demand = np.asarray(demand, dtype=float)
    supply = np.asarray(supply, dtype=float)
    if demand.shape != supply.shape:
        raise ValueError("demand and supply must have the same length")
    if weights is None:
        weights = np.ones_like(demand)
    else:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != demand.shape:
            raise ValueError("weights must have the same length as demand and supply")
    numerator = np.sum(weights * np.maximum(demand - supply, 0.0))
    denominator = np.sum(weights * demand)
    if denominator <= 0:
        return 0.0
    return float(numerator / denominator)


def demand_supply_timeseries_original(
    hourly_data: np.ndarray,
    capacities_vres: Optional[Dict[Tuple[str, str], float]] = None,
    locations: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build demand and supply time series (and weights) from the original hourly horizon.

    Each timestep has weight 1. Column layout of hourly_data: n_loc × n_vres VRES
    columns, then n_loc demand columns (same as 38-region model).

    Parameters
    ----------
    hourly_data : np.ndarray
        Shape (T, n_cols); hourly time series.
    capacities_vres : dict, optional
        (location, vres_name) -> capacity (GW). If None, supply is zero.
    locations : list of str, optional
        Region IDs; if None, uses LOCATIONS_38 from config.

    Returns
    -------
    demand_ts : np.ndarray, shape (T,)
        Total demand per timestep (sum over locations), GWh per hour.
    supply_ts : np.ndarray, shape (T,)
        Total VRES supply per timestep (sum over locations), GWh per hour.
    weights : np.ndarray, shape (T,)
        Weight per timestep (ones).
    """
    try:
        from source_code.solver.gurobi_tsa_38regions import LOCATIONS_38, VRES_NAMES
    except ImportError:
        return np.array([]), np.array([]), np.array([])
    locs = list(locations) if locations is not None else list(LOCATIONS_38)
    n_loc = len(locs)
    n_vres = len(VRES_NAMES)
    T, n_cols = hourly_data.shape
    if n_cols < n_loc * n_vres + n_loc:
        return np.zeros(T), np.zeros(T), np.ones(T)
    cap = np.zeros((n_loc, n_vres))
    if capacities_vres:
        for (loc, vname), val in capacities_vres.items():
            if loc in locs and vname in VRES_NAMES and val is not None:
                i = locs.index(loc)
                v = VRES_NAMES.index(vname)
                cap[i, v] = float(val)
    demand_ts = np.zeros(T)
    supply_ts = np.zeros(T)
    for t in range(T):
        for i in range(n_loc):
            col_d = n_loc * n_vres + i
            if col_d < n_cols:
                demand_ts[t] += float(hourly_data[t, col_d])
            for v in range(n_vres):
                col_v = i * n_vres + v
                if col_v < n_cols:
                    supply_ts[t] += cap[i, v] * float(hourly_data[t, col_v])
    return demand_ts, supply_ts, np.ones(T)


def demand_supply_timeseries_aggregated(
    typical_periods: List[np.ndarray],
    timestep_weight_per_period: List[float],
    capacities_vres: Optional[Dict[Tuple[str, str], float]] = None,
    locations: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build demand and supply time series (and weights) from aggregated typical periods.

    For each typical period k, each of its L_k timesteps is assigned the same
    weight per timestep (e.g. for regular: period_occurrences[k]; for irregular:
    duration_hours[k] / L_k). So both demand and supply are scaled by the same
    weight; LOLP then uses these weights in the ratio.

    Column layout of each typical period array: n_loc × n_vres VRES, then n_loc demand.

    Parameters
    ----------
    typical_periods : list of np.ndarray
        One array per typical period k, shape (L_k, n_cols).
    timestep_weight_per_period : list of float
        Weight per timestep for period k. For regular: period_occurrences[k];
        for irregular: duration_hours[k] / L_k (so each (k,t) has weight L_i/L_k).
    capacities_vres : dict, optional
        (location, vres_name) -> capacity (GW). If None, supply is zero.
    locations : list of str, optional
        Region IDs; if None, uses LOCATIONS_38.

    Returns
    -------
    demand_ts : np.ndarray
        Demand per timestep (flattened over k and t).
    supply_ts : np.ndarray
        Supply per timestep (flattened).
    weights : np.ndarray
        Weight per timestep (same length).
    """
    try:
        from source_code.solver.gurobi_tsa_38regions import LOCATIONS_38, VRES_NAMES
    except ImportError:
        return np.array([]), np.array([]), np.array([])
    locs = list(locations) if locations is not None else list(LOCATIONS_38)
    n_loc = len(locs)
    n_vres = len(VRES_NAMES)
    K = len(typical_periods)
    weights_list = list(timestep_weight_per_period)
    if len(weights_list) < K:
        weights_list = weights_list + [0.0] * (K - len(weights_list))
    cap = np.zeros((n_loc, n_vres))
    if capacities_vres:
        for (loc, vname), val in capacities_vres.items():
            if loc in locs and vname in VRES_NAMES and val is not None:
                i = locs.index(loc)
                v = VRES_NAMES.index(vname)
                cap[i, v] = float(val)
    demand_list: List[float] = []
    supply_list: List[float] = []
    weight_list: List[float] = []
    for k in range(K):
        prof = np.asarray(typical_periods[k])
        if prof.ndim != 2:
            continue
        n_cols = prof.shape[1]
        if n_cols < n_loc * n_vres + n_loc:
            continue
        w = float(weights_list[k]) if k < len(weights_list) else 0.0
        for t in range(prof.shape[0]):
            d = 0.0
            s = 0.0
            for i in range(n_loc):
                col_d = n_loc * n_vres + i
                if col_d < n_cols:
                    d += float(prof[t, col_d])
                for v in range(n_vres):
                    col_v = i * n_vres + v
                    if col_v < n_cols:
                        s += cap[i, v] * float(prof[t, col_v])
            demand_list.append(d)
            supply_list.append(s)
            weight_list.append(w)
    demand_ts = np.array(demand_list)
    supply_ts = np.array(supply_list)
    weights = np.array(weight_list)
    return demand_ts, supply_ts, weights


def lolp_original(
    hourly_data: np.ndarray,
    capacities_vres: Optional[Dict[Tuple[str, str], float]] = None,
    locations: Optional[List[str]] = None,
) -> float:
    """
    Compute LOLP for the original (unaggregated) hourly time horizon.

    Convenience wrapper: builds demand/supply series then applies lolp().
    """
    demand_ts, supply_ts, weights = demand_supply_timeseries_original(
        hourly_data, capacities_vres=capacities_vres, locations=locations
    )
    if len(demand_ts) == 0:
        return 0.0
    return lolp(demand_ts, supply_ts, weights)


def lolp_aggregated(
    typical_periods: List[np.ndarray],
    timestep_weight_per_period: List[float],
    capacities_vres: Optional[Dict[Tuple[str, str], float]] = None,
    locations: Optional[List[str]] = None,
) -> float:
    """
    Compute LOLP for an aggregated time horizon (regular or irregular).

    Weights should be set so that for irregular mode, each (k,t) has weight
    duration_hours[k] / L_k (L_i/L_k); for regular, period_occurrences[k] per
    timestep in period k. Same formula applies: LOLP = Σ w*max(d-s,0) / Σ w*d.
    """
    demand_ts, supply_ts, weights = demand_supply_timeseries_aggregated(
        typical_periods,
        timestep_weight_per_period,
        capacities_vres=capacities_vres,
        locations=locations,
    )
    if len(demand_ts) == 0:
        return 0.0
    return lolp(demand_ts, supply_ts, weights)


def lolp_diff(
    hourly_data: np.ndarray,
    typical_periods: List[np.ndarray],
    timestep_weight_per_period: List[float],
    capacities_vres: Optional[Dict[Tuple[str, str], float]] = None,
    locations: Optional[List[str]] = None,
) -> Tuple[float, float, float]:
    """
    Compute LOLP for original and aggregated time horizons and their difference.

    Returns (lolp_original, lolp_aggregated, diff) where diff = (lolp_aggregated - lolp_original).
    diff is signed.
    """
    lolp_orig = lolp_original(
        hourly_data,
        capacities_vres=capacities_vres,
        locations=locations,
    )
    lolp_agg = lolp_aggregated(
        typical_periods,
        timestep_weight_per_period,
        capacities_vres=capacities_vres,
        locations=locations,
    )
    return (lolp_orig, lolp_agg, (lolp_agg - lolp_orig))

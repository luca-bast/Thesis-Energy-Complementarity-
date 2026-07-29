"""Metric evaluation: day-cache assembly, VRES scaling, and metric dispatch.

``build_day_cache`` stores regional CF and demand by calendar day. Callers select
days and/or series (and optional medoid ``map_src``), then ``score_vres`` applies
scaling and runs the metric:

- ``full_capacity``: each series × its MaxCap; Cantor keeps individuals, others sum for speedup
- ``horizon_balance``: shared weight w = demand / raw CF on the horizon; Cantor
  uses raw CF (common w cancels); others use w × sum(CF). w is calculated on the input 
  time horizon, so if metric of day d is evaluted, then w is calculated only wrt to day d.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from clustering.aggregate import unstack_df
from metrics.metric_defs import (
    _borba_brito_kappa_original,
    _cantor_tv_complementarity_one_minus_index,
    _darklull,
    _efficiency_metric,
    _extremevalue_longest_darklull,
    _extremevalue_perc_days_under_x,
    _kendall_one_minus_tau,
    _load_tracking_index_nr,
    _lolp,
    _lp_error,
    _max_storage,
    _pearson_one_minus_r,
    _spearman_one_minus_rho,
    _storage_under_axis,
)
from read_in import caps_by_vres_column, metric_input_hourly, vres_column_names


def _normalize_scaling_method(token: str) -> str:
    s = str(token).strip().lower()
    if s in ("horizon_demand", "horizon_demand_balance", "horizon_balance"):
        return "horizon_balance"
    if s == "full_capacity":
        return "full_capacity"
    raise ValueError(f"Unknown scaling_method {token!r}; expected 'full_capacity' or 'horizon_balance'.")


def _is_cantor(metric_name: str) -> bool:
    ''' Cantor metric only one to not use summed VRES time series,
     hence slightly different scaling machinery. '''
    return str(metric_name).strip().lower() == "cantor_tvci_one_minus_index"


def _filter_positive_cap_vres(
    metric_df: pd.DataFrame,
    capacities: Mapping[str, float],
) -> tuple[pd.DataFrame, tuple[str, ...], dict[str, float]]:
    """Drop region×tech VRES columns with MaxCap <= 0 before metrics."""
    names = vres_column_names(metric_df)
    caps_all = caps_by_vres_column(names, capacities)
    keep = [n for n in names if float(caps_all[n]) > 0.0]
    if not keep:
        raise ValueError("No VRES columns with positive MaxCap for metrics.")
    caps = {n: float(caps_all[n]) for n in keep}
    cols = list(keep) + ["demand"]
    return metric_df.loc[:, cols].copy(), tuple(keep), caps


def _dispatch_metric(
    vres_list: list[np.ndarray],
    demands: np.ndarray,
    metric_name: str,
    metric_param: float | None,
) -> float:
    """Run a complementarity metric on prepared (scaled) arrays."""
    name = str(metric_name).strip().lower()
    if name == "efficiency_metric":
        return float(_efficiency_metric(vres_list, demands))
    if name == "lp_error":
        p = 1.0 if metric_param is None else float(metric_param)
        if p == 0.0 or not np.isfinite(p):
            raise ValueError(f"lp_error: metric_param p must be non-zero and finite, got {metric_param!r}.")
        return float(_lp_error(vres_list, demands, p))
    if name == "pearson_one_minus_r":
        return float(_pearson_one_minus_r(vres_list, demands))
    if name == "spearman_one_minus_rho":
        return float(_spearman_one_minus_rho(vres_list, demands))
    if name == "kendall_one_minus_tau":
        return float(_kendall_one_minus_tau(vres_list, demands))
    if name == "cantor_tvci_one_minus_index":
        return float(_cantor_tv_complementarity_one_minus_index(vres_list, demands))
    if name == "borba_brito_kappa_original":
        return float(_borba_brito_kappa_original(vres_list, demands))
    if name == "load_tracking_index_nr":
        return float(_load_tracking_index_nr(vres_list, demands))
    if name == "lolp":
        return float(_lolp(vres_list, demands))
    if name == "storage_under_axis":
        return float(_storage_under_axis(vres_list, demands))
    if name == "max_storage":
        return float(_max_storage(vres_list, demands))
    if name == "extremevalue_longest_darklull":
        return float(_extremevalue_longest_darklull(vres_list, demands))
    if name == "extremevalue_perc_days_under_x":
        x = 0.5 if metric_param is None else float(metric_param)
        if x > 1.0:
            x /= 100.0
        x = max(0.0, min(1.0, x))
        return float(_extremevalue_perc_days_under_x(vres_list, demands, x))
    if name == "darklull":
        return float(_darklull(vres_list, demands))
    raise ValueError(f"Unknown metric {metric_name!r}.")


def score_vres(
    cf: np.ndarray,
    caps: np.ndarray,
    demand: np.ndarray,
    metric_name: str,
    metric_param: float | None,
    scaling_method: str,
) -> float:
    """
    Scale raw CF (``n_series × T``) and evaluate the named metric.

    ``caps`` length ``n_series``; ``demand`` length ``T``.
    """
    arr = np.asarray(cf, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"score_vres: cf must be 1d or 2d, got shape {arr.shape}.")
    n, t = arr.shape
    cap = np.asarray(caps, dtype=np.float64).ravel()
    if cap.shape[0] != n:
        raise ValueError(f"score_vres: caps length {cap.shape[0]} != n_series {n}.")
    dem = np.asarray(demand, dtype=np.float64).ravel()
    if dem.shape[0] != t:
        raise ValueError(f"score_vres: demand length {dem.shape[0]} != T {t}.")
    if n < 1:
        raise ValueError("score_vres: empty cf.")

    method = _normalize_scaling_method(scaling_method)
    cantor = _is_cantor(metric_name)

    if method == "full_capacity":
        scaled = arr * cap[:, None]
        if cantor: # only cantor requires all VRES, remaining metrics use one summed VRES time series
            vres_list = [scaled[i] for i in range(n)]
        else:
            vres_list = [scaled.sum(axis=0)]
    else:
        # horizon_balance: Cantor is invariant to shared w → use raw CF.
        if cantor:
            vres_list = [arr[i] for i in range(n)]
        else:
            g = arr.sum(axis=0)
            ts = float(g.sum())
            td = float(dem.sum())
            w = 1.0 if ts <= 0.0 else td / ts
            vres_list = [g * w]

    return _dispatch_metric(vres_list, dem, metric_name, metric_param)


def build_day_cache(
    hourly_df: pd.DataFrame,
    capacities: Mapping[str, float],
    *,
    hours_per_period: int = 24,
) -> dict[str, Any]:
    """
    Compact day blocks for metric evaluation.

    Keys: ``vres_names``, ``name_to_idx``, ``hours_per_period``, ``n_periods``,
    ``n_vres``, ``cf`` (n_vres, n_periods, hpp), ``cf_sum`` / ``gw_sum``
    (n_periods, hpp), ``caps`` (n_vres,), ``demand`` (n_periods, hpp).
    """
    metric_df = metric_input_hourly(hourly_df)
    metric_df, vres_names, caps_map = _filter_positive_cap_vres(metric_df, capacities)
    unstacked = unstack_df(metric_df, hours_per_period)
    n_periods = int(unstacked.index.get_level_values("period_id").nunique())
    hpp = int(hours_per_period)
    n_vres = len(vres_names)
    cf = np.zeros((n_vres, n_periods, hpp), dtype=np.float64)
    demand = np.zeros((n_periods, hpp), dtype=np.float64)
    for day in range(n_periods):
        block = unstacked.loc[day]
        for i, name in enumerate(vres_names):
            cf[i, day, :] = np.asarray(block[name].to_numpy(dtype=np.float64).ravel())
        demand[day, :] = np.asarray(block["demand"].to_numpy(dtype=np.float64).ravel())
    caps = np.asarray([caps_map[n] for n in vres_names], dtype=np.float64)
    # National day profiles for fast LS / metric eval (non-Cantor, all series).
    cf_sum = np.sum(cf, axis=0)  # (n_periods, hpp) raw CF
    gw_sum = np.sum(cf * caps[:, None, None], axis=0)  # (n_periods, hpp) CF * MaxCap
    return {
        "vres_names": vres_names,
        "name_to_idx": {n: i for i, n in enumerate(vres_names)},
        "hours_per_period": hpp,
        "n_periods": n_periods,
        "n_vres": n_vres,
        "cf": cf,
        "cf_sum": cf_sum,
        "gw_sum": gw_sum,
        "caps": caps,
        "demand": demand,
    }


def _resolve_vres_indices(cache: dict[str, Any], vres: Sequence[str] | None) -> np.ndarray:
    if vres is None:
        return np.arange(int(cache["n_vres"]), dtype=np.int64)
    name_to_idx = cache["name_to_idx"]
    idx: list[int] = []
    for name in vres:
        key = str(name)
        if key not in name_to_idx:
            raise KeyError(f"VRES series {key!r} not in day cache.")
        idx.append(int(name_to_idx[key]))
    if not idx:
        raise ValueError("vres filter is empty.")
    return np.asarray(idx, dtype=np.int64)


def _map_src_days(
    cache: dict[str, Any],
    days: Sequence[int],
    map_src: Sequence[int] | None,
) -> np.ndarray:
    """Calendar source-day indices for ``days`` (preserving order).
    This encodes aggregations.
    """
    n_periods = int(cache["n_periods"])
    day_arr = np.asarray([int(d) for d in days], dtype=np.intp)
    if day_arr.size == 0:
        raise ValueError("days must be non-empty.")
    if np.any(day_arr < 0) or np.any(day_arr >= n_periods):
        raise ValueError(f"day out of range [0, {n_periods}).")
    if map_src is None:
        return day_arr
    map_arr = np.asarray(map_src, dtype=np.intp)
    src = map_arr[day_arr]
    if np.any(src < 0) or np.any(src >= n_periods):
        raise ValueError(f"map_src value out of range [0, {n_periods}).")
    return src


def _gather_from_cache(
    cache: dict[str, Any],
    days: Sequence[int],
    vres_idx: np.ndarray,
    map_src: Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(cf, caps, demand)`` for the selected days / series / mapping."""
    src = _map_src_days(cache, days, map_src)
    block = cache["cf"][vres_idx][:, src, :]  # (n_sel, n_days, hpp)
    n_sel = int(vres_idx.shape[0])
    cf = np.ascontiguousarray(block.reshape(n_sel, -1))
    dem = np.ascontiguousarray(cache["demand"][src, :].reshape(-1))
    caps = np.asarray(cache["caps"][vres_idx], dtype=np.float64)
    return cf, caps, dem


def _gather_national_from_cache(
    cache: dict[str, Any],
    days: Sequence[int],
    map_src: Sequence[int] | None,
    *,
    use_gw: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """National 1-D supply + demand for ``days`` (CF sum or CF×cap sum)."""
    src = _map_src_days(cache, days, map_src)
    key = "gw_sum" if use_gw else "cf_sum"
    supply = np.ascontiguousarray(cache[key][src, :].reshape(-1))
    dem = np.ascontiguousarray(cache["demand"][src, :].reshape(-1))
    return supply, dem


def evaluate_metric_score(
    cache: dict[str, Any],
    days: Sequence[int] | None,
    metric_name: str,
    metric_param: float | None,
    *,
    scaling_method: str = "horizon_balance",
    vres: Sequence[str] | None = None,
    map_src: Sequence[int] | None = None,
) -> float:
    """
    Score selected days from a day cache (optional series filter and medoid map).

    - ``days=None``: all periods (calendar order).
    - ``vres=None``: all series in the cache.
    - ``map_src``: if set, position ``d`` uses calendar day ``map_src[d]``.

    Non-Cantor all-series scores use precomputed national day sums (fast LS path).
    """
    n_periods = int(cache["n_periods"])
    # Preserve caller day order (needed for weekly windows / storage metrics).
    day_list = list(range(n_periods)) if days is None else [int(d) for d in days]
    method = _normalize_scaling_method(scaling_method)

    # Fast path: one national series (LS / greedy metrics). Cantor and VRES
    # subsets still need per-series CF.
    if vres is None and not _is_cantor(metric_name) and "cf_sum" in cache:
        use_gw = method == "full_capacity"
        supply, dem = _gather_national_from_cache(
            cache, day_list, map_src, use_gw=use_gw
        )
        if use_gw:
            vres_list = [supply]
        else:
            ts = float(supply.sum())
            td = float(dem.sum())
            w = 1.0 if ts <= 0.0 else td / ts
            vres_list = [supply * w]
        return _dispatch_metric(vres_list, dem, metric_name, metric_param)

    vres_idx = _resolve_vres_indices(cache, vres)
    cf, caps, dem = _gather_from_cache(cache, day_list, vres_idx, map_src)
    return score_vres(cf, caps, dem, metric_name, metric_param, scaling_method)


def evaluate_partition_metric_score(
    cache: dict[str, Any],
    assign: Sequence[int],
    mean_cf: np.ndarray,
    mean_demand: np.ndarray,
    original_days: Sequence[int],
    metric_name: str,
    metric_param: float | None,
    *,
    scaling_method: str = "horizon_balance",
) -> float:
    """
    Score a horizon built from partition-mean cluster profiles.

    For each day in ``original_days`` (order preserved), uses
    ``mean_cf[:, assign[day]]`` and ``mean_demand[assign[day]]``.
    ``mean_cf`` is ``(n_vres, K, hpp)``.
    """
    days = [int(d) for d in original_days]
    if not days:
        raise ValueError("original_days must be non-empty.")
    n_periods = int(cache["n_periods"])
    for day in days:
        if day < 0 or day >= n_periods:
            raise ValueError(f"original day {day} out of range [0, {n_periods}).")
        k = int(assign[day])
        if k < 0 or k >= mean_demand.shape[0]:
            raise ValueError(f"assign[{day}]={k} out of range for cluster means.")

    clusters = [int(assign[d]) for d in days]
    method = _normalize_scaling_method(scaling_method)
    # National fast path (same math as score_vres for non-Cantor).
    if not _is_cantor(metric_name):
        caps = np.asarray(cache["caps"], dtype=np.float64).ravel()
        block = mean_cf[:, clusters, :]
        if method == "full_capacity":
            raw = np.sum(block * caps[:, None, None], axis=0).reshape(-1)
            dem = np.ascontiguousarray(mean_demand[clusters, :].reshape(-1))
            return _dispatch_metric([np.ascontiguousarray(raw)], dem, metric_name, metric_param)
        raw = np.sum(block, axis=0).reshape(-1)
        dem = np.ascontiguousarray(mean_demand[clusters, :].reshape(-1))
        ts = float(raw.sum())
        td = float(dem.sum())
        w = 1.0 if ts <= 0.0 else td / ts
        return _dispatch_metric([np.ascontiguousarray(raw * w)], dem, metric_name, metric_param)

    block = mean_cf[:, clusters, :]
    n_sel = int(block.shape[0])
    cf = np.ascontiguousarray(block.reshape(n_sel, -1))
    dem = np.ascontiguousarray(mean_demand[clusters, :].reshape(-1))
    caps = np.asarray(cache["caps"], dtype=np.float64)
    return score_vres(cf, caps, dem, metric_name, metric_param, scaling_method)

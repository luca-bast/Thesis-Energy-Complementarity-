"""
Clustering helpers for typical-period selection and assignment.

Pure in-repo logic used by regular period building and assignment scoring
(no external tsam/FINE packages).
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
import functools
import inspect
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, TypeVar, Union

import numpy as np
import pandas as pd

_HORIZON_BALANCE_STACK: List[float] = []


_CANONICAL_SCALING_METHODS = frozenset(
    {"full_capacity", "horizon_demand_balance", "normalized", "lp_optimized"}
)


def normalize_scaling_method(token: str) -> str:
    """Return the canonical ``scaling_method`` string (case-insensitive input, lowercase output)."""
    s = str(token).strip().lower()
    if s not in _CANONICAL_SCALING_METHODS:
        raise ValueError(
            f"Unknown scaling_method {token!r}; expected one of {sorted(_CANONICAL_SCALING_METHODS)}."
        )
    return s


def push_horizon_balance_weight(w: float) -> None:
    _HORIZON_BALANCE_STACK.append(float(w))


def pop_horizon_balance_weight() -> None:
    if _HORIZON_BALANCE_STACK:
        _HORIZON_BALANCE_STACK.pop()


def current_horizon_balance_weight() -> Optional[float]:
    return _HORIZON_BALANCE_STACK[-1] if _HORIZON_BALANCE_STACK else None


def compute_horizon_balance_weight(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    vres_names: List[str],
) -> float:
    """
    Scalar w so that w * (sum of all VRES over all periods) == (sum of all demand over all periods).
    Uses the same period keys as ``periods_data``; skips periods missing from ``demands_data``.
    """
    total_demand = 0.0
    total_supply = 0.0
    for pid in periods_data:
        if pid not in demands_data:
            continue
        total_demand += float(np.sum(np.asarray(demands_data[pid], dtype=np.float64)))
        pd = periods_data[pid]
        for name in vres_names:
            if name in pd:
                total_supply += float(np.sum(np.asarray(pd[name], dtype=np.float64)))
    if total_supply <= 0.0:
        return 1.0
    return total_demand / total_supply


@contextmanager
def horizon_balance_weight_context(
    scaling_method: str,
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    vres_names: List[str],
) -> Iterator[None]:
    """Push/pop horizon balance weight around blocks that call ``_scale_vres`` with horizon_demand_balance."""
    if scaling_method != "horizon_demand_balance":
        yield
        return
    w = compute_horizon_balance_weight(periods_data, demands_data, vres_names)
    push_horizon_balance_weight(w)
    try:
        yield
    finally:
        pop_horizon_balance_weight()


F = TypeVar("F", bound=Callable[..., Any])


def run_with_horizon_balance_if_needed(fn: F) -> F:
    """
    Wrap a function that accepts scaling_method, periods_data, demands_data, vres_names
    so horizon_demand_balance scaling sees a single horizon-wide weight (from those dicts).
    """

    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        sm = bound.arguments.get("scaling_method", "full_capacity")
        pd = bound.arguments["periods_data"]
        dd = bound.arguments["demands_data"]
        vn = list(bound.arguments["vres_names"])
        with horizon_balance_weight_context(str(sm), pd, dd, vn):
            return fn(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


def concat_demand_chunks(chunks: List[np.ndarray]) -> np.ndarray:
    """Concatenate per-period demands along time: (T,) -> 1D; (R, T) -> (R, sum T)."""
    if not chunks:
        return np.array([], dtype=np.float64)
    a0 = np.asarray(chunks[0], dtype=np.float64)
    arrs = [np.asarray(c, dtype=np.float64) for c in chunks]
    if a0.ndim == 1:
        return np.concatenate(arrs, axis=0)
    return np.concatenate(arrs, axis=1)


def concat_two_demands(demand_o: np.ndarray, demand_t: np.ndarray) -> np.ndarray:
    """Concatenate two periods' demands along time (1D or stacked regional 2D)."""
    a = np.asarray(demand_o, dtype=np.float64)
    b = np.asarray(demand_t, dtype=np.float64)
    if a.ndim == 1:
        return np.concatenate([a, b], axis=0)
    return np.concatenate([a, b], axis=1)


def _metric_uses_total_supply_fastpath(metric_function: Callable) -> bool:
    """
    True if metric_function consumes VRES via total supply only (type-A metric).

    For these metrics we can build one aggregated supply series directly and avoid
    assembling one long array per technology.
    """
    return bool(getattr(metric_function, "_type_a_total_supply", False))


def find_typical_periods(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    metric_function: Callable,
    no_typical_periods: int,
    initial_period: Optional[int] = None,
    vres_comparison: str = "same_technology",
    scaling_method: str = "full_capacity",
    regional_connection: str = "full_connectivity",
    vres_scales: Optional[Dict[int, Dict[str, float]]] = None,
    verbose: bool = False,
    extra_detailed_metric_comparison: bool = False,
) -> List[int]:
    """Find typical periods using complementarity-based selection."""
    if len(periods_data) == 0:
        raise ValueError("periods_data cannot be empty")

    if no_typical_periods > len(periods_data):
        warnings.warn(
            f"no_typical_periods ({no_typical_periods}) > number of periods "
            f"({len(periods_data)}). Using all periods."
        )
        return list(periods_data.keys())

    if initial_period is None:
        initial_period = list(periods_data.keys())[0]
    if initial_period not in periods_data:
        raise ValueError(f"initial_period {initial_period} not found in periods_data")

    typical_periods = [initial_period]
    available_periods = set(periods_data.keys()) - {initial_period}

    if verbose:
        print(f"Starting with initial period: {initial_period}")

    vres_names = list(periods_data[initial_period].keys())

    with horizon_balance_weight_context(scaling_method, periods_data, demands_data, vres_names):
        if extra_detailed_metric_comparison:
            metric_full_horizon = _calculate_period_metric(
                sorted(periods_data.keys()),
                periods_data,
                demands_data,
                metric_function,
                vres_names,
                vres_comparison,
                scaling_method,
                regional_connection,
                vres_scales,
            )
            if verbose:
                print(f"Metric of full original time horizon (x): {metric_full_horizon:.4f}")

        while len(typical_periods) < no_typical_periods and len(available_periods) > 0:
            best_period = None
            best_metric = float("inf")

            for period_p in available_periods:
                if extra_detailed_metric_comparison:
                    candidate_typical_set = typical_periods + [period_p]
                    mapping = map_periods_to_typical_periods(
                        periods_data=periods_data,
                        demands_data=demands_data,
                        typical_periods=candidate_typical_set,
                        metric_function=metric_function,
                        vres_comparison=vres_comparison,
                        scaling_method=scaling_method,
                        regional_connection=regional_connection,
                        vres_scales=vres_scales,
                        verbose=False,
                    )
                    for tid in candidate_typical_set:
                        mapping[tid] = tid
                    metric_represented = _metric_for_mapping(
                        periods_data=periods_data,
                        demands_data=demands_data,
                        mapping=mapping,
                        metric_function=metric_function,
                        vres_names=vres_names,
                        scaling_method=scaling_method,
                        regional_connection=regional_connection,
                        vres_scales=vres_scales,
                    )
                    metric_score = abs(metric_represented - metric_full_horizon)
                else:
                    metric_score = _calculate_period_metric(
                        typical_periods + [period_p],
                        periods_data,
                        demands_data,
                        metric_function,
                        vres_names,
                        vres_comparison,
                        scaling_method,
                        regional_connection,
                        vres_scales,
                    )

                if metric_score < best_metric:
                    best_metric = metric_score
                    best_period = period_p

            if best_period is not None:
                typical_periods.append(best_period)
                available_periods.remove(best_period)
                if verbose:
                    print(
                        f"Added period {best_period} (metric: {best_metric:.4f}). "
                        f"Total typical periods: {len(typical_periods)}"
                    )
            else:
                break

    return typical_periods


def map_periods_to_typical_periods(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    typical_periods: List[int],
    metric_function: Callable,
    vres_comparison: str = "same_technology",
    scaling_method: str = "full_capacity",
    regional_connection: str = "full_connectivity",
    vres_scales: Optional[Dict[int, Dict[str, float]]] = None,
    verbose: bool = False,
) -> Dict[int, int]:
    """Map each original period to the typical period minimizing |M(o) - M(k)|."""
    if len(typical_periods) == 0:
        raise ValueError("typical_periods cannot be empty")

    if not all(tp in periods_data for tp in typical_periods):
        missing = [tp for tp in typical_periods if tp not in periods_data]
        raise ValueError(f"Typical periods not found in periods_data: {missing}")

    mapping: Dict[int, int] = {}
    vres_names = list(periods_data[typical_periods[0]].keys())
    all_periods = set(periods_data.keys())

    with horizon_balance_weight_context(scaling_method, periods_data, demands_data, vres_names):
        period_metric_cache: Dict[int, float] = {}

        def _period_metric(period_id: int) -> float:
            if period_id not in period_metric_cache:
                period_metric_cache[period_id] = _calculate_period_metric(
                    [period_id],
                    periods_data,
                    demands_data,
                    metric_function,
                    vres_names,
                    vres_comparison,
                    scaling_method,
                    regional_connection,
                    vres_scales,
                )
            return period_metric_cache[period_id]

        for original_period in all_periods:
            best_typical = None
            # Metrics in this repo follow "lower = better", so pick the minimum.
            best_metric = float("inf")
            m_o = _period_metric(original_period)

            for typical_period in typical_periods:
                metric_score = abs(m_o - _period_metric(typical_period))
                if metric_score < best_metric:
                    best_metric = metric_score
                    best_typical = typical_period

            if best_typical is not None:
                mapping[original_period] = best_typical
                if verbose:
                    print(
                        f"Period {original_period} -> Typical period {best_typical} "
                        f"(metric: {best_metric:.4f})"
                    )
            else:
                mapping[original_period] = typical_periods[0]
                if verbose:
                    warnings.warn(
                        f"Could not find best typical period for {original_period}, "
                        f"assigning to {typical_periods[0]}"
                    )

    return mapping


def _calculate_period_metric(
    period_list: List[int],
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    metric_function: Callable,
    vres_names: List[str],
    vres_comparison: str,
    scaling_method: str,
    regional_connection: str,
    vres_scales: Optional[Dict[int, Dict[str, float]]],
) -> float:
    period_list_sorted = sorted(period_list)
    if not period_list_sorted:
        return metric_function([], np.array([], dtype=np.float64))

    use_type_a = _metric_uses_total_supply_fastpath(metric_function)

    total_T = 0
    demand_is_2d = False
    demand_rows = 0
    for period_id in period_list_sorted:
        d = np.asarray(demands_data[period_id], dtype=np.float64)
        if d.ndim == 2:
            demand_is_2d = True
            if demand_rows == 0:
                demand_rows = int(d.shape[0])
            elif demand_rows != int(d.shape[0]):
                raise ValueError(
                    f"_calculate_period_metric: inconsistent demand row count across periods "
                    f"({demand_rows} vs {int(d.shape[0])})."
                )
            total_T += int(d.shape[1])
        else:
            total_T += int(d.shape[0])

    if demand_is_2d:
        combined_demands_arr = np.zeros((demand_rows, total_T), dtype=np.float64)
    else:
        combined_demands_arr = np.zeros(total_T, dtype=np.float64)
    if use_type_a:
        total_supply = np.zeros(total_T, dtype=np.float64)
    else:
        combined_vres = {name: np.zeros(total_T, dtype=np.float64) for name in vres_names}

    pos = 0
    for period_id in period_list_sorted:
        period_vres = periods_data[period_id]
        period_demand = np.asarray(demands_data[period_id], dtype=np.float64)
        scaled_vres = _scale_vres(period_vres, period_demand, period_id, scaling_method, vres_scales)
        if period_demand.ndim == 2:
            L = int(period_demand.shape[1])
            combined_demands_arr[:, pos : pos + L] = period_demand
        else:
            L = int(period_demand.shape[0])
            combined_demands_arr[pos : pos + L] = period_demand
        if use_type_a:
            seg_total = np.zeros(L, dtype=np.float64)
            for vres_name in vres_names:
                seg_total += np.asarray(scaled_vres[vres_name], dtype=np.float64).ravel()
            total_supply[pos : pos + L] = seg_total
        else:
            for vres_name in vres_names:
                combined_vres[vres_name][pos : pos + L] = np.asarray(
                    scaled_vres[vres_name], dtype=np.float64
                ).ravel()
        pos += L

    if use_type_a:
        return metric_function([total_supply], combined_demands_arr)
    vres_list = [combined_vres[name] for name in vres_names]
    return metric_function(vres_list, combined_demands_arr)


def _calculate_pairwise_metric(
    period_o: int,
    period_t: int,
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    metric_function: Callable,
    vres_names: List[str],
    vres_comparison: str,
    scaling_method: str,
    regional_connection: str,
    vres_scales: Optional[Dict[int, Dict[str, float]]],
) -> float:
    """Greedy-representation distance: |M(o) - M(k)| on single-period metrics."""
    m_o = _calculate_period_metric(
        [period_o],
        periods_data,
        demands_data,
        metric_function,
        vres_names,
        vres_comparison,
        scaling_method,
        regional_connection,
        vres_scales,
    )
    m_k = _calculate_period_metric(
        [period_t],
        periods_data,
        demands_data,
        metric_function,
        vres_names,
        vres_comparison,
        scaling_method,
        regional_connection,
        vres_scales,
    )
    return abs(m_o - m_k)


def _metric_for_mapping(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    mapping: Dict[int, int],
    metric_function: Callable,
    vres_names: List[str],
    scaling_method: str,
    regional_connection: str,
    vres_scales: Optional[Dict[int, Dict[str, float]]],
) -> float:
    period_ids_sorted = sorted(periods_data.keys())
    if not period_ids_sorted:
        return metric_function([], np.array([], dtype=np.float64))

    use_type_a = _metric_uses_total_supply_fastpath(metric_function)

    total_T = 0
    demand_is_2d = False
    demand_rows = 0
    chosen_ids: List[int] = []
    for period_id in period_ids_sorted:
        typical_id = mapping.get(period_id, period_id)
        chosen_ids.append(typical_id)
        d = np.asarray(demands_data[typical_id], dtype=np.float64)
        if d.ndim == 2:
            demand_is_2d = True
            if demand_rows == 0:
                demand_rows = int(d.shape[0])
            elif demand_rows != int(d.shape[0]):
                raise ValueError(
                    f"_metric_for_mapping: inconsistent demand row count across periods "
                    f"({demand_rows} vs {int(d.shape[0])})."
                )
            total_T += int(d.shape[1])
        else:
            total_T += int(d.shape[0])

    if demand_is_2d:
        combined_demands_arr = np.zeros((demand_rows, total_T), dtype=np.float64)
    else:
        combined_demands_arr = np.zeros(total_T, dtype=np.float64)
    if use_type_a:
        total_supply = np.zeros(total_T, dtype=np.float64)
    else:
        combined_vres = {name: np.zeros(total_T, dtype=np.float64) for name in vres_names}

    pos = 0
    for typical_id in chosen_ids:
        period_vres = periods_data[typical_id]
        period_demand = np.asarray(demands_data[typical_id], dtype=np.float64)
        scaled_vres = _scale_vres(period_vres, period_demand, typical_id, scaling_method, vres_scales)
        if period_demand.ndim == 2:
            L = int(period_demand.shape[1])
            combined_demands_arr[:, pos : pos + L] = period_demand
        else:
            L = int(period_demand.shape[0])
            combined_demands_arr[pos : pos + L] = period_demand
        if use_type_a:
            seg_total = np.zeros(L, dtype=np.float64)
            for vres_name in vres_names:
                seg_total += np.asarray(scaled_vres[vres_name], dtype=np.float64).ravel()
            total_supply[pos : pos + L] = seg_total
        else:
            for vres_name in vres_names:
                combined_vres[vres_name][pos : pos + L] = np.asarray(
                    scaled_vres[vres_name], dtype=np.float64
                ).ravel()
        pos += L

    if use_type_a:
        return metric_function([total_supply], combined_demands_arr)
    vres_list = [combined_vres[name] for name in vres_names]
    return metric_function(vres_list, combined_demands_arr)


def _metric_for_window(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    period_ids_ordered: List[int],
    mapping: Dict[int, int],
    metric_function: Callable,
    vres_names: List[str],
    scaling_method: str,
    regional_connection: str,
    vres_scales: Optional[Dict[int, Dict[str, float]]],
) -> float:
    if not period_ids_ordered:
        return metric_function([], np.array([], dtype=np.float64))

    use_type_a = _metric_uses_total_supply_fastpath(metric_function)
    total_T = 0
    demand_is_2d = False
    demand_rows = 0
    chosen_ids: List[int] = []
    for period_id in period_ids_ordered:
        typical_id = mapping.get(period_id, period_id)
        chosen_ids.append(typical_id)
        d = np.asarray(demands_data[typical_id], dtype=np.float64)
        if d.ndim == 2:
            demand_is_2d = True
            if demand_rows == 0:
                demand_rows = int(d.shape[0])
            elif demand_rows != int(d.shape[0]):
                raise ValueError(
                    f"_metric_for_window: inconsistent demand row count across periods "
                    f"({demand_rows} vs {int(d.shape[0])})."
                )
            total_T += int(d.shape[1])
        else:
            total_T += int(d.shape[0])

    if demand_is_2d:
        combined_demands_arr = np.zeros((demand_rows, total_T), dtype=np.float64)
    else:
        combined_demands_arr = np.zeros(total_T, dtype=np.float64)
    if use_type_a:
        total_supply = np.zeros(total_T, dtype=np.float64)
    else:
        combined_vres = {name: np.zeros(total_T, dtype=np.float64) for name in vres_names}

    pos = 0
    for typical_id in chosen_ids:
        period_vres = periods_data[typical_id]
        period_demand = np.asarray(demands_data[typical_id], dtype=np.float64)
        L = int(period_demand.shape[1] if period_demand.ndim == 2 else period_demand.shape[0])
        scaled_vres = _scale_vres(period_vres, period_demand, typical_id, scaling_method, vres_scales)
        if period_demand.ndim == 2:
            combined_demands_arr[:, pos : pos + L] = period_demand
        else:
            combined_demands_arr[pos : pos + L] = period_demand
        if use_type_a:
            seg_total = np.zeros(L, dtype=np.float64)
            for vres_name in vres_names:
                seg_total += np.asarray(scaled_vres[vres_name], dtype=np.float64).ravel()
            total_supply[pos : pos + L] = seg_total
        else:
            for vres_name in vres_names:
                combined_vres[vres_name][pos : pos + L] = np.asarray(
                    scaled_vres[vres_name], dtype=np.float64
                ).ravel()
        pos += L

    if use_type_a:
        return metric_function([total_supply], combined_demands_arr)
    vres_list = [combined_vres[name] for name in vres_names]
    return metric_function(vres_list, combined_demands_arr)


def _scale_vres(
    vres_data: Dict[str, np.ndarray],
    demand_data: np.ndarray,
    period_id: int,
    scaling_method: str,
    vres_scales: Optional[Dict[int, Dict[str, float]]],
) -> Dict[str, np.ndarray]:
    if scaling_method == "full_capacity":
        return vres_data

    if scaling_method == "horizon_demand_balance":
        w = current_horizon_balance_weight()
        if w is None:
            raise RuntimeError(
                "scaling_method 'horizon_demand_balance' requires an active horizon balance context "
                "(horizon_balance_weight_context, find_typical_periods, map_periods_to_typical_periods, "
                "or run_with_horizon_balance_if_needed on local search entrypoints)."
            )
        return {name: np.asarray(arr, dtype=np.float64) * w for name, arr in vres_data.items()}

    if scaling_method == "normalized":
        scaled: Dict[str, np.ndarray] = {}
        total_demand = np.sum(demand_data)
        normalized_vres: Dict[str, np.ndarray] = {}
        total_production = 0.0
        for vres_name, vres_array in vres_data.items():
            max_capacity = np.max(vres_array) if len(vres_array) > 0 else 1.0
            if max_capacity > 0:
                normalized_vres[vres_name] = vres_array / max_capacity
                total_production += np.sum(normalized_vres[vres_name])
            else:
                normalized_vres[vres_name] = vres_array

        if total_production > 0 and total_demand > 0:
            scale_factor = total_demand / total_production
            for vres_name in vres_data.keys():
                scaled[vres_name] = normalized_vres[vres_name] * scale_factor
        else:
            scaled = normalized_vres
        return scaled

    if scaling_method == "lp_optimized":
        if vres_scales is None or period_id not in vres_scales:
            raise ValueError(
                f"vres_scales required for lp_optimized scaling, "
                f"but not provided for period {period_id}"
            )
        scales = vres_scales[period_id]
        scaled: Dict[str, np.ndarray] = {}
        for vres_name, vres_array in vres_data.items():
            if vres_name in scales:
                scaled[vres_name] = vres_array * scales[vres_name]
            else:
                scaled[vres_name] = vres_array
        return scaled

    raise ValueError(f"Unknown scaling_method: {scaling_method}")


def unstack_hourly_to_periods(
    hourly_df: Union[pd.DataFrame, np.ndarray],
    hours_per_period: int,
    extend_with_head: bool = True,
) -> pd.DataFrame:
    """Reshape hourly time series into period blocks (tsam-compatible head extension)."""
    if isinstance(hourly_df, np.ndarray):
        hourly_df = pd.DataFrame(hourly_df)
    else:
        hourly_df = hourly_df.copy()
    T_orig, C = hourly_df.shape[0], hourly_df.shape[1]
    if T_orig < hours_per_period:
        raise ValueError(
            f"hourly_df has {T_orig} rows; need at least {hours_per_period} for one period."
        )
    if extend_with_head and T_orig % hours_per_period != 0:
        attached = hours_per_period - (T_orig % hours_per_period)
        rep_data = hourly_df.iloc[:attached]
        hourly_df = pd.concat([hourly_df, rep_data], axis=0, ignore_index=True)
        T = len(hourly_df)
    else:
        T = (T_orig // hours_per_period) * hours_per_period
        hourly_df = hourly_df.iloc[:T]
    if T == 0:
        raise ValueError(
            f"hourly_df has {T_orig} rows; need at least {hours_per_period} for one period."
        )
    N = T // hours_per_period
    arr = hourly_df.values.reshape(N, hours_per_period, C)
    period_idx = np.repeat(np.arange(N), hours_per_period)
    step_idx = np.tile(np.arange(hours_per_period), N)
    index = pd.MultiIndex.from_arrays([period_idx, step_idx], names=["period_id", "step"])
    out = pd.DataFrame(arr.reshape(T, C), index=index, columns=hourly_df.columns)
    return out


def _build_scaled_segment_series_vectorized(
    scaled_vres: Dict[str, np.ndarray],
    prof_demand: np.ndarray,
    L_s: int,
    scale: float,
    vres_names: List[str],
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Build VRES and demand series of length L_s from a profile of length L_k (cyclic + scale).
    Used for regular TSA and legacy paths.
    """
    L_k = prof_demand.shape[0]
    if L_k <= 0:
        L_k = 1
    indices = np.arange(L_s, dtype=np.intp) % L_k
    out_vres = {
        vres_name: (scaled_vres[vres_name][indices] * scale).astype(np.float64)
        for vres_name in vres_names
        if vres_name in scaled_vres
    }
    out_demand = (prof_demand[indices] * scale).astype(np.float64)
    return out_vres, out_demand


def _build_dilated_segment_series_vectorized(
    scaled_vres: Dict[str, np.ndarray],
    prof_demand: np.ndarray,
    L_s: int,
    vres_names: List[str],
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Stretch a typical profile of length L_k to segment length L_s by repeating each hour
    r = L_s / L_k times (temporal dilation, no amplitude scaling).

    Example: L_k=24, L_s=48 -> hour 1 twice, hour 2 twice, ... (one slowed diurnal cycle).
    """
    prof_demand = np.asarray(prof_demand, dtype=np.float64).ravel()
    L_k = int(prof_demand.shape[0])
    if L_k <= 0:
        L_k = 1
    if L_s == L_k:
        indices = np.arange(L_s, dtype=np.intp)
    elif L_s > L_k:
        if L_s % L_k != 0:
            raise ValueError(
                f"Cannot dilate typical length {L_k} to segment length {L_s}: "
                f"L_s must be a multiple of L_k."
            )
        indices = np.repeat(np.arange(L_k, dtype=np.intp), L_s // L_k)
    else:
        indices = np.arange(L_s, dtype=np.intp)
    out_vres = {
        vres_name: np.asarray(scaled_vres[vres_name], dtype=np.float64).ravel()[indices].astype(
            np.float64
        )
        for vres_name in vres_names
        if vres_name in scaled_vres
    }
    out_demand = prof_demand[indices].astype(np.float64)
    return out_vres, out_demand


def build_irregular_scaled_cache(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    original_period_ids: List[int],
    typical_period_indices: List[int],
    segment_lengths: List[int],
    typical_period_lengths: List[int],
    vres_names: List[str],
    scaling_method: str,
    vres_scales: Optional[Dict[int, Dict[str, float]]],
) -> Tuple[Any, Any]:
    """Precompute dilated VRES and demand arrays for irregular TSA metric evaluation."""
    O = len(original_period_ids)
    K = len(typical_period_indices)
    scaled_cache: List[List[Optional[Tuple[Dict[str, np.ndarray], np.ndarray]]]] = [
        [None] * K for _ in range(O)
    ]
    cache_self: List[Optional[Tuple[Dict[str, np.ndarray], np.ndarray]]] = [None] * O

    for seg_idx in range(O):
        segment_id = original_period_ids[seg_idx]
        L_s = int(segment_lengths[seg_idx])
        if L_s <= 0:
            L_s = 1
        prof_vres = periods_data[segment_id]
        prof_demand = demands_data[segment_id]
        scaled_vres_self = _scale_vres(prof_vres, prof_demand, segment_id, scaling_method, vres_scales)
        seg_vres, seg_demand = _build_dilated_segment_series_vectorized(
            scaled_vres_self, prof_demand, L_s, vres_names
        )
        cache_self[seg_idx] = (seg_vres, seg_demand)

        for k in range(K):
            typical_id = typical_period_indices[k]
            prof_vres_k = periods_data[typical_id]
            prof_demand_k = demands_data[typical_id]
            scaled_vres_k = _scale_vres(prof_vres_k, prof_demand_k, typical_id, scaling_method, vres_scales)
            seg_vres_k, seg_demand_k = _build_dilated_segment_series_vectorized(
                scaled_vres_k, prof_demand_k, L_s, vres_names
            )
            scaled_cache[seg_idx][k] = (seg_vres_k, seg_demand_k)

    return scaled_cache, cache_self


def _metric_for_mapping_irregular(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    original_period_ids: List[int],
    typical_period_indices: List[int],
    segment_lengths: List[int],
    typical_period_lengths: List[int],
    mapping: Dict[int, int],
    metric_function: Callable,
    vres_names: List[str],
    scaling_method: str,
    regional_connection: str,
    vres_scales: Optional[Dict[int, Dict[str, float]]],
    scaled_cache: Optional[Any] = None,
    cache_self: Optional[Any] = None,
) -> float:
    """Whole-horizon complementarity metric for irregular TSA (segments assigned to variable-length typicals)."""
    typical_id_to_k = {tid: k for k, tid in enumerate(typical_period_indices)}
    use_type_a = _metric_uses_total_supply_fastpath(metric_function)
    total_T = sum(max(1, int(L)) for L in segment_lengths[: len(original_period_ids)])
    combined_demands_arr = np.zeros(total_T, dtype=np.float64)
    if use_type_a:
        total_supply = np.zeros(total_T, dtype=np.float64)
    else:
        combined_vres = {name: np.zeros(total_T, dtype=np.float64) for name in vres_names}
    pos = 0

    for seg_idx, segment_id in enumerate(original_period_ids):
        L_s = int(segment_lengths[seg_idx])
        if L_s <= 0:
            L_s = 1
        typical_id = mapping.get(segment_id, segment_id)
        k = typical_id_to_k.get(typical_id)

        if scaled_cache is not None and cache_self is not None:
            if k is None or typical_id == segment_id:
                seg_vres, seg_demand = cache_self[seg_idx]  # type: ignore[misc]
            else:
                seg_vres, seg_demand = scaled_cache[seg_idx][k]  # type: ignore[index]
            seg_d = np.asarray(seg_demand, dtype=np.float64).ravel()
            L = int(seg_d.shape[0])
            combined_demands_arr[pos : pos + L] = seg_d
            if use_type_a:
                seg_total = np.zeros(L, dtype=np.float64)
                for vres_name in vres_names:
                    if vres_name in seg_vres:
                        seg_total += np.asarray(seg_vres[vres_name], dtype=np.float64).ravel()
                total_supply[pos : pos + L] = seg_total
            else:
                for vres_name in vres_names:
                    if vres_name in seg_vres:
                        combined_vres[vres_name][pos : pos + L] = np.asarray(
                            seg_vres[vres_name], dtype=np.float64
                        ).ravel()
            pos += L
            continue

        if k is None:
            prof_vres = periods_data[segment_id]
            prof_demand = demands_data[segment_id]
            period_key = segment_id
        else:
            prof_vres = periods_data[typical_id]
            prof_demand = demands_data[typical_id]
            period_key = typical_id

        scaled_vres = _scale_vres(
            prof_vres,
            prof_demand,
            period_key,
            scaling_method,
            vres_scales,
        )
        seg_vres, seg_demand = _build_dilated_segment_series_vectorized(
            scaled_vres, prof_demand, L_s, vres_names
        )
        seg_d = np.asarray(seg_demand, dtype=np.float64).ravel()
        L = int(seg_d.shape[0])
        combined_demands_arr[pos : pos + L] = seg_d
        if use_type_a:
            seg_total = np.zeros(L, dtype=np.float64)
            for vres_name in vres_names:
                if vres_name in seg_vres:
                    seg_total += np.asarray(seg_vres[vres_name], dtype=np.float64).ravel()
            total_supply[pos : pos + L] = seg_total
        else:
            for vres_name in vres_names:
                if vres_name in seg_vres:
                    combined_vres[vres_name][pos : pos + L] = np.asarray(
                        seg_vres[vres_name], dtype=np.float64
                    ).ravel()
        pos += L

    if use_type_a:
        return metric_function([total_supply], combined_demands_arr)
    vres_list = [combined_vres[name] for name in vres_names]
    return metric_function(vres_list, combined_demands_arr)


def _metric_for_window_irregular(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    original_period_ids: List[int],
    typical_period_indices: List[int],
    segment_lengths: List[int],
    typical_period_lengths: List[int],
    period_ids_ordered: List[int],
    mapping: Dict[int, int],
    metric_function: Callable,
    vres_names: List[str],
    scaling_method: str,
    regional_connection: str,
    vres_scales: Optional[Dict[int, Dict[str, float]]],
    scaled_cache: Optional[Any] = None,
    cache_self: Optional[Any] = None,
) -> float:
    """Window-restricted complementarity metric for irregular TSA."""
    seg_id_to_idx = {pid: i for i, pid in enumerate(original_period_ids)}
    typical_id_to_k = {tid: k for k, tid in enumerate(typical_period_indices)}
    use_type_a = _metric_uses_total_supply_fastpath(metric_function)
    total_T = 0
    for segment_id in period_ids_ordered:
        seg_idx = seg_id_to_idx.get(segment_id, 0)
        L_s = int(segment_lengths[seg_idx]) if seg_idx < len(segment_lengths) else 24
        total_T += max(1, L_s)
    combined_demands_arr = np.zeros(total_T, dtype=np.float64)
    if use_type_a:
        total_supply = np.zeros(total_T, dtype=np.float64)
    else:
        combined_vres = {name: np.zeros(total_T, dtype=np.float64) for name in vres_names}
    pos = 0

    for segment_id in period_ids_ordered:
        seg_idx = seg_id_to_idx.get(segment_id, 0)
        L_s = int(segment_lengths[seg_idx]) if seg_idx < len(segment_lengths) else 24
        if L_s <= 0:
            L_s = 1
        typical_id = mapping.get(segment_id, segment_id)
        k = typical_id_to_k.get(typical_id)

        if scaled_cache is not None and cache_self is not None:
            if k is None or typical_id == segment_id:
                seg_vres, seg_demand = cache_self[seg_idx]  # type: ignore[misc]
            else:
                seg_vres, seg_demand = scaled_cache[seg_idx][k]  # type: ignore[index]
            seg_d = np.asarray(seg_demand, dtype=np.float64).ravel()
            L = int(seg_d.shape[0])
            combined_demands_arr[pos : pos + L] = seg_d
            if use_type_a:
                seg_total = np.zeros(L, dtype=np.float64)
                for vres_name in vres_names:
                    if vres_name in seg_vres:
                        seg_total += np.asarray(seg_vres[vres_name], dtype=np.float64).ravel()
                total_supply[pos : pos + L] = seg_total
            else:
                for vres_name in vres_names:
                    if vres_name in seg_vres:
                        combined_vres[vres_name][pos : pos + L] = np.asarray(
                            seg_vres[vres_name], dtype=np.float64
                        ).ravel()
            pos += L
            continue

        if k is None:
            prof_vres = periods_data[segment_id]
            prof_demand = demands_data[segment_id]
            period_key = segment_id
        else:
            prof_vres = periods_data[typical_id]
            prof_demand = demands_data[typical_id]
            period_key = typical_id

        scaled_vres = _scale_vres(
            prof_vres,
            prof_demand,
            period_key,
            scaling_method,
            vres_scales,
        )
        seg_vres, seg_demand = _build_dilated_segment_series_vectorized(
            scaled_vres, prof_demand, L_s, vres_names
        )
        seg_d = np.asarray(seg_demand, dtype=np.float64).ravel()
        L = int(seg_d.shape[0])
        combined_demands_arr[pos : pos + L] = seg_d
        if use_type_a:
            seg_total = np.zeros(L, dtype=np.float64)
            for vres_name in vres_names:
                if vres_name in seg_vres:
                    seg_total += np.asarray(seg_vres[vres_name], dtype=np.float64).ravel()
            total_supply[pos : pos + L] = seg_total
        else:
            for vres_name in vres_names:
                if vres_name in seg_vres:
                    combined_vres[vres_name][pos : pos + L] = np.asarray(
                        seg_vres[vres_name], dtype=np.float64
                    ).ravel()
        pos += L

    if use_type_a:
        return metric_function([total_supply], combined_demands_arr)
    vres_list = [combined_vres[name] for name in vres_names]
    return metric_function(vres_list, combined_demands_arr)


"""Local-search objective (medoid): weighted global / daily / weekly metric errors.

    objective = (w_g * e_g + w_d * pool(e_day) + w_w * pool(e_week)) / (w_g + w_d + w_w)

Errors are |M_orig - M_repr| with per-horizon scaling. Weekly windows use
``[c - alpha, c + alpha]`` (default alpha=3). ``pool`` is the mean, or the mean
of the m worst entries when ``use_worst_non_global = m``. Represented profiles
use ``map_src[o]`` = calendar typical for day ``o``.
"""
from __future__ import annotations
from collections.abc import Sequence
from typing import Any
import numpy as np
from algorithms.local_search.helpers.cyclic import DEFAULT_WEEKLY_ALPHA
from metrics.metrics_helper import evaluate_metric_score

def find_worst_local_errors(errs: np.ndarray, worst_m: int | None) -> float:
    """Pool per-day or per-week errors into one scalar local term.
    If ``worst_m`` is None, return the mean over all entries. Otherwise return
    the mean of the ``worst_m`` largest entries (used for ``daily_pool_term``
    and ``weekly_pool_term`` in ``combine_weighted_terms``).
    """
    arr = np.asarray(errs, dtype=np.float64)
    if worst_m is None:
        return float(arr.mean())
    m = int(worst_m)
    if m < 1:
        raise ValueError(
            f"use_worst_non_global must be a positive integer when set, got {worst_m!r}."
        )
    m = min(m, arr.size)
    if m == arr.size:
        return float(arr.mean())
    part = np.partition(arr, arr.size - m)[-m:] # return m worst non global error terms
    return float(part.mean()) # mean of m worst resp. mean of all

def combine_weighted_terms(
    global_err: float,
    daily_err: np.ndarray,
    weekly_err: np.ndarray,
    *,
    global_weight: float,
    daily_weight: float,
    weekly_weight: float,
    worst_m: int | None,
) -> float:
    """
    Combine global, daily-pooled, and weekly-pooled terms into the scalar objective.
    Weights are normalized by ``global_weight + daily_weight + weekly_weight``.
    """
    w_sum = float(global_weight) + float(daily_weight) + float(weekly_weight)
    if w_sum <= 0.0:
        raise ValueError("global_weight + daily_weight + weekly_weight must be > 0.")
    daily_pool = find_worst_local_errors(daily_err, worst_m)
    weekly_pool = find_worst_local_errors(weekly_err, worst_m)
    return (                                                        # obj()
        float(global_weight) * float(global_err)
        + float(daily_weight) * daily_pool
        + float(weekly_weight) * weekly_pool
    ) / w_sum # note that metrics are normalized over T internally and daily/weekly errs are returned as mean over the terms 

def precompute_orig_baselines(
    cache: dict[str, Any],
    n_periods: int,
    metric_name: str,
    metric_param: float | None,
    *,
    scaling_method: str,
    daily_weight: float,
    weekly_weight: float,
    weekly_alpha: int = DEFAULT_WEEKLY_ALPHA,
) -> dict[str, Any]:
    """Original metric scores computed once for local search.
    This doesnt change, so can be cached once in advance
    """
    all_days = list(range(int(n_periods)))
    M_orig = evaluate_metric_score( # global term
        cache,
        all_days,
        metric_name,
        metric_param,
        scaling_method=scaling_method,
    )
    use_daily = float(daily_weight) != 0.0
    use_weekly = float(weekly_weight) != 0.0
    M_orig_daily: np.ndarray | None = None
    M_orig_weekly: np.ndarray | None = None
    if use_daily:
        M_orig_daily = np.zeros(n_periods, dtype=np.float64)
        for o in range(n_periods):
            M_orig_daily[o] = evaluate_metric_score(
                cache,
                [o],
                metric_name,
                metric_param,
                scaling_method=scaling_method,
            )
    if use_weekly:
        from algorithms.local_search.helpers.cyclic import cyclic_day_window
        M_orig_weekly = np.zeros(n_periods, dtype=np.float64)
        for c in range(n_periods):
            days = cyclic_day_window(c, weekly_alpha, n_periods) # last day is predeseccor of first day for weeklys
            M_orig_weekly[c] = evaluate_metric_score(
                cache,
                days,
                metric_name,
                metric_param,
                scaling_method=scaling_method,
            )
    return {
        "cache": cache,
        "scaling_method": scaling_method,
        "metric_name": metric_name,
        "metric_param": metric_param,
        "M_orig": M_orig,
        "M_orig_daily": M_orig_daily,
        "M_orig_weekly": M_orig_weekly,
        "all_days": all_days,
        "use_daily": use_daily,
        "use_weekly": use_weekly,
    }

def global_err_repr_map(
    map_src: Sequence[int],
    orig_baseline: dict,
) -> float:
    """Global error term for represented mapping ``map_src``."""
    s_repr = evaluate_metric_score(
        orig_baseline["cache"],
        orig_baseline["all_days"],
        orig_baseline["metric_name"],
        orig_baseline["metric_param"],
        scaling_method=orig_baseline["scaling_method"],
        map_src=map_src,
    )
    return float(abs(float(orig_baseline["M_orig"]) - float(s_repr))) # |metric(original) - metric(trial)|

def daily_err_repr_map(
    center: int,
    map_src: Sequence[int],
    orig_baseline: dict,
) -> float:
    """Daily error term at calendar day ``center``."""
    M_orig_daily = orig_baseline["M_orig_daily"]
    if M_orig_daily is None:
        raise ValueError("daily_err_repr_map requires precomputed M_orig_daily.")
    s_repr = evaluate_metric_score(
        orig_baseline["cache"],
        [int(center)],
        orig_baseline["metric_name"],
        orig_baseline["metric_param"],
        scaling_method=orig_baseline["scaling_method"],
        map_src=map_src,
    )
    return float(abs(float(M_orig_daily[int(center)]) - float(s_repr)))

def weekly_err_repr_map(
    center: int,
    map_src: Sequence[int],
    orig_baseline: dict,
    *,
    n_periods: int,
    alpha: int = DEFAULT_WEEKLY_ALPHA,
) -> float:
    """Weekly error term for the cyclic window centered on ``center``."""
    from algorithms.local_search.helpers.cyclic import cyclic_day_window
    M_orig_weekly = orig_baseline["M_orig_weekly"]
    if M_orig_weekly is None:
        raise ValueError("weekly_err_repr_map requires precomputed M_orig_weekly.")
    days = cyclic_day_window(center, alpha, n_periods)
    s_repr = evaluate_metric_score(
        orig_baseline["cache"],
        days,
        orig_baseline["metric_name"],
        orig_baseline["metric_param"],
        scaling_method=orig_baseline["scaling_method"],
        map_src=map_src,
    )
    return float(abs(float(M_orig_weekly[int(center)]) - float(s_repr)))

def fill_repr_errors_map(
    map_src: Sequence[int],
    orig_baseline: dict,
    n_periods: int,
    *,
    weekly_alpha: int = DEFAULT_WEEKLY_ALPHA,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute global_error_term, daily_error_term[], and weekly_error_term[] for ``map_src``."""
    g = global_err_repr_map(map_src, orig_baseline)
    daily = np.zeros(n_periods, dtype=np.float64)
    weekly = np.zeros(n_periods, dtype=np.float64)
    if orig_baseline["use_daily"]:
        for o in range(n_periods):
            daily[o] = daily_err_repr_map(o, map_src, orig_baseline)
    if orig_baseline["use_weekly"]:
        for c in range(n_periods):
            weekly[c] = weekly_err_repr_map(
                c, map_src, orig_baseline, n_periods=n_periods, alpha=weekly_alpha
            )
    return g, daily, weekly

def eval_candidate_objective(
    map_src: Sequence[int],
    unit: frozenset[int],
    orig_baseline: dict,
    n_periods: int,
    daily_err: np.ndarray,
    weekly_err: np.ndarray,
    *,
    global_weight: float,
    daily_weight: float,
    weekly_weight: float,
    worst_m: int | None,
    weekly_alpha: int = DEFAULT_WEEKLY_ALPHA,
) -> tuple[float, float, list[tuple[int, float]], list[tuple[int, float]]]:
    """
    Objective for trial ``map_src``: full global; daily for days in ``unit``;
    weekly for centers touching ``unit``. Other local terms reused from caches.
    -> only calculate touched terms, for speedup
    """
    from algorithms.local_search.helpers.cyclic import weekly_centers_touching_days
    g = global_err_repr_map(map_src, orig_baseline)
    daily_updates: list[tuple[int, float]] = []
    weekly_updates: list[tuple[int, float]] = []
    daily_trial = daily_err
    weekly_trial = weekly_err
    if orig_baseline["use_daily"]:
        daily_trial = daily_err.copy()
        for o in unit:
            e = daily_err_repr_map(int(o), map_src, orig_baseline)
            daily_updates.append((int(o), e))
            daily_trial[int(o)] = e
    if orig_baseline["use_weekly"]:
        weekly_trial = weekly_err.copy()
        for c in weekly_centers_touching_days(unit, n_periods, alpha=weekly_alpha):
            e = weekly_err_repr_map(
                int(c), map_src, orig_baseline, n_periods=n_periods, alpha=weekly_alpha
            )
            weekly_updates.append((int(c), e))
            weekly_trial[int(c)] = e
    total = combine_weighted_terms(
        g,
        daily_trial,
        weekly_trial,
        global_weight=global_weight,
        daily_weight=daily_weight,
        weekly_weight=weekly_weight,
        worst_m=worst_m,
    )
    return total, g, daily_updates, weekly_updates

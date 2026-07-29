"""Partition-mean LS objective: same weighted errors as medoid, cluster means as repr."""

from __future__ import annotations

from typing import Any

import numpy as np

from algorithms.local_search.helpers.cyclic import DEFAULT_WEEKLY_ALPHA
from algorithms.local_search.helpers.objective import combine_weighted_terms
from metrics.metrics_helper import evaluate_partition_metric_score


def global_err_repr_partition(state: dict[str, Any], orig_baseline: dict) -> float:
    """Global error term for the current partition-mean representation."""
    s_repr = evaluate_partition_metric_score(
        state["cache"],
        state["assign"],
        state["mean_cf"],
        state["mean_demand"],
        orig_baseline["all_days"],
        orig_baseline["metric_name"],
        orig_baseline["metric_param"],
        scaling_method=orig_baseline["scaling_method"],
    )
    return float(abs(float(orig_baseline["M_orig"]) - float(s_repr)))


def daily_err_repr_partition(
    center: int,
    state: dict[str, Any],
    orig_baseline: dict,
) -> float:
    """Daily error term for a single calendar day under partition-mean repr."""
    M_orig_daily = orig_baseline["M_orig_daily"]
    if M_orig_daily is None:
        raise ValueError("daily_err_repr_partition requires precomputed M_orig_daily.")
    s_repr = evaluate_partition_metric_score(
        state["cache"],
        state["assign"],
        state["mean_cf"],
        state["mean_demand"],
        [int(center)],
        orig_baseline["metric_name"],
        orig_baseline["metric_param"],
        scaling_method=orig_baseline["scaling_method"],
    )
    return float(abs(float(M_orig_daily[int(center)]) - float(s_repr)))


def weekly_err_repr_partition(
    center: int,
    state: dict[str, Any],
    orig_baseline: dict,
    *,
    n_periods: int,
    alpha: int = DEFAULT_WEEKLY_ALPHA,
) -> float:
    """Weekly error term for a cyclic window centered on ``center``."""
    from algorithms.local_search.helpers.cyclic import cyclic_day_window

    M_orig_weekly = orig_baseline["M_orig_weekly"]
    if M_orig_weekly is None:
        raise ValueError("weekly_err_repr_partition requires precomputed M_orig_weekly.")
    days = cyclic_day_window(center, alpha, n_periods)
    s_repr = evaluate_partition_metric_score(
        state["cache"],
        state["assign"],
        state["mean_cf"],
        state["mean_demand"],
        days,
        orig_baseline["metric_name"],
        orig_baseline["metric_param"],
        scaling_method=orig_baseline["scaling_method"],
    )
    return float(abs(float(M_orig_weekly[int(center)]) - float(s_repr)))


def fill_repr_errors_partition(
    state: dict[str, Any],
    orig_baseline: dict,
    n_periods: int,
    *,
    weekly_alpha: int = DEFAULT_WEEKLY_ALPHA,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Build global_error_term, daily_error_term[], and weekly_error_term[]."""
    g = global_err_repr_partition(state, orig_baseline)
    daily = np.zeros(n_periods, dtype=np.float64)
    weekly = np.zeros(n_periods, dtype=np.float64)
    if orig_baseline["use_daily"]:
        for o in range(n_periods):
            daily[o] = daily_err_repr_partition(o, state, orig_baseline)
    if orig_baseline["use_weekly"]:
        for c in range(n_periods):
            weekly[c] = weekly_err_repr_partition(
                c, state, orig_baseline, n_periods=n_periods, alpha=weekly_alpha
            )
    return g, daily, weekly


def _days_in_clusters(assign: list[int], clusters: set[int]) -> list[int]:
    """Calendar days whose cluster id is in ``clusters``."""
    return [o for o, a in enumerate(assign) if int(a) in clusters]


def eval_candidate_objective_partition(
    state: dict[str, Any],
    day: int,
    k_old: int,
    k_new: int,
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
    Objective after a trial move (state already updated).

    Both cluster means change, so refresh global, daily errors for all days in
    ``{k_old, k_new}``, and weekly centers touching those days (this can be many weeklys)
    """
    from algorithms.local_search.helpers.cyclic import weekly_centers_touching_days

    g = global_err_repr_partition(state, orig_baseline)
    daily_updates: list[tuple[int, float]] = []
    weekly_updates: list[tuple[int, float]] = []
    daily_trial = daily_err
    weekly_trial = weekly_err

    touched = {int(k_old), int(k_new)}
    affected_days = _days_in_clusters(state["assign"], touched)

    if orig_baseline["use_daily"]:
        daily_trial = daily_err.copy()
        for o in affected_days:
            e = daily_err_repr_partition(int(o), state, orig_baseline)
            daily_updates.append((int(o), e))
            daily_trial[int(o)] = e

    if orig_baseline["use_weekly"]:
        weekly_trial = weekly_err.copy()
        for c in weekly_centers_touching_days(
            affected_days, n_periods, alpha=weekly_alpha
        ):
            e = weekly_err_repr_partition(
                int(c), state, orig_baseline, n_periods=n_periods, alpha=weekly_alpha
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

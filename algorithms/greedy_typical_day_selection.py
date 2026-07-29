"""Greedy metric-based typical period selection (Algorithm 2)."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import pandas as pd

from metrics.metrics_helper import build_day_cache, evaluate_metric_score


def greedy_typical_day_selection(
    hourly_df: pd.DataFrame,
    capacities: Mapping[str, float],
    metric_name: str,
    metric_param: float | None,
    n_typical: int,
    *,
    initial_period: int = 181,
    scaling_method: str = "horizon_balance",
    hours_per_period: int = 24,
    verbose: bool = False,
) -> list[int]:
    """
    Greedily pick ``n_typical`` calendar period IDs with lowest metric score.

    Start with ``initial_period`` (default 181 - July 1st 2018). While ``|K| < n_typical``, add the
    remaining day ``o`` that minimizes the metric on ``K ∪ {o}`` (days scored in
    real calendar order).
    """
    day_cache = build_day_cache(hourly_df, capacities, hours_per_period=hours_per_period)
    all_periods = list(range(int(day_cache["n_periods"])))
    if not all_periods:
        raise ValueError("hourly_df yields no periods after unstacking.")

    k = int(n_typical)
    if k > len(all_periods):
        warnings.warn(
            f"n_typical ({k}) > number of periods ({len(all_periods)}); returning all periods."
        )
        return all_periods
    if k < 1:
        raise ValueError(f"n_typical must be >= 1 (got {k}).")

    k0 = int(initial_period)
    if k0 not in all_periods:
        raise ValueError(f"initial_period {k0} not in [0, {len(all_periods)}).")

    typical: list[int] = [k0]
    available = set(all_periods) - {k0}
    if verbose:
        print(f"Greedy typical selection: start with period {k0}, target K={k}")

    while len(typical) < k and available:
        best_o: int | None = None
        best_score = float("inf")
        for o in available:
            days = sorted(typical + [o])   # Calendar order so path/storage metrics see chronological time.
            score = evaluate_metric_score(
                day_cache,
                days,
                metric_name,
                metric_param,
                scaling_method=scaling_method,
            )
            if score < best_score:
                best_o, best_score = o, score

        if best_o is None:
            break
        typical.append(best_o)
        available.remove(best_o)
        if verbose:
            print(f"  added period {best_o} (metric={best_score:.6g}), |K|={len(typical)}")

    return typical

"""Greedy metric-based representation: map each original day o to a typical day k,
which has the least abs distance |Metric(o)-Metric(k)|."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from clustering.aggregate import MappingPair
from metrics.metrics_helper import build_day_cache, evaluate_metric_score


def map_periods_to_typical_periods(
    hourly_df: pd.DataFrame,
    capacities: Mapping[str, float],
    typical_periods: Sequence[int],
    metric_name: str,
    metric_param: float | None,
    *,
    scaling_method: str = "horizon_balance",
    hours_per_period: int = 24,
    verbose: bool = False,
) -> list[MappingPair]:
    """
    For each original day ``o``, assign typical ``k`` in ``typical_periods`` that
    minimizes ``|M(o) - M(k)|`` (single-day metric scores).

    Each calendar typical day ``k`` is then forced to map to itself (``f(k)=k``).
    """
    typical = sorted({int(t) for t in typical_periods})
    if not typical:
        raise ValueError("typical_periods must be non-empty.")

    day_cache = build_day_cache(hourly_df, capacities, hours_per_period=hours_per_period)
    all_periods = list(range(int(day_cache["n_periods"])))
    if not all_periods:
        raise ValueError("hourly_df yields no periods after unstacking.")

    missing = [t for t in typical if t not in all_periods]
    if missing:
        raise ValueError(f"typical_periods not in hourly data: {missing[:5]}")

    score_cache: dict[int, float] = {}

    def period_metric(day: int) -> float:
        if day not in score_cache:
            score_cache[day] = evaluate_metric_score(
                day_cache,
                [day],
                metric_name,
                metric_param,
                scaling_method=scaling_method,
            )
        return score_cache[day]

    mapping: list[MappingPair] = []
    for o in all_periods:
        m_o = period_metric(o)
        best_k = typical[0] # initialize
        best_dist = float("inf")
        for k in typical:
            dist = abs(m_o - period_metric(k))
            if dist < best_dist:
                best_k, best_dist = k, dist
        mapping.append((o, best_k))
        if verbose:
            print(f"  period {o} -> typical {best_k} (metric_dist={best_dist:.6g})")

    typical_set = frozenset(typical)
    for i, (o, _) in enumerate(mapping):
        if o in typical_set:
            mapping[i] = (o, o)

    return mapping

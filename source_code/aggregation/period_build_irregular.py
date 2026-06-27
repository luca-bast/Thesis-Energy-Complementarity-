"""
Irregular (variable-length segment) period building: hierarchical segments → typical periods.

Local search / assignment stays in `local_search_assignment` (single entry, `irregular=True/False`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from source_code.aggregation.clustering_core import unstack_hourly_to_periods
from source_code.aggregation.helpers.period_build_common import (
    _require_metric_for_registry,
    period_demands_from_unstacked_block,
)


def _select_typical_calendar_days(
    hourly_series: Union[np.ndarray, pd.DataFrame],
    n_typical_periods: int,
    method: str,
    column_names: List[str],
    random_state: Optional[int] = 42,
    **kwargs: Any,
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Select K representative 24h calendar days on the full regular horizon **before**
    irregular hierarchical segmentation.

    Uses the same origin logic as regular TSA (`period_build_regular._get_typical_period_ids_from_origin`)
    for k_medoids / hierarchical / metric_score_based: tsam-compatible `unstack_hourly_to_periods`
    then cluster actual calendar days (flattened 24h feature vectors).

    Returns (typical_profiles, typical_day_indices) where each profile has shape (24, n_features).
    """
    from source_code.aggregation.period_build_regular import (
        _get_typical_period_ids_from_origin,
    )

    cn = list(column_names)
    if hasattr(hourly_series, "columns"):
        time_series = (
            hourly_series
            if isinstance(hourly_series, pd.DataFrame)
            else pd.DataFrame(np.asarray(hourly_series, dtype=np.float64), columns=cn)
        )
    else:
        time_series = pd.DataFrame(np.asarray(hourly_series, dtype=np.float64), columns=cn)

    hours_per_day = 24
    unstacked = unstack_hourly_to_periods(time_series, hours_per_day, extend_with_head=True)
    period_ids_sorted = sorted(int(x) for x in unstacked.index.get_level_values(0).unique())
    n_days = len(period_ids_sorted)
    if n_typical_periods >= n_days:
        profiles = [
            np.asarray(unstacked.loc[pid].values, dtype=np.float64) for pid in period_ids_sorted
        ]
        return profiles, period_ids_sorted

    demand_columns = [c for c in cn if "demand" in str(c).lower() or "load" in str(c).lower()]
    if not demand_columns:
        demand_columns = [cn[-1]]
    vres_columns = [c for c in cn if c not in demand_columns]
    if not vres_columns and len(cn) > 1:
        vres_columns = cn[:-1]

    periods_data: Dict[int, Dict[str, np.ndarray]] = {}
    demands_data: Dict[int, np.ndarray] = {}
    metric_series_extension = kwargs.get("metric_series_extension")
    for period_id in period_ids_sorted:
        block = unstacked.loc[period_id]
        periods_data[period_id] = {
            v: np.asarray(block[v].values, dtype=np.float64)
            for v in vres_columns
            if v in block.columns
        }
        demands_data[period_id] = period_demands_from_unstacked_block(
            block, list(demand_columns), metric_series_extension
        )

    method_l = str(method).strip().lower()
    if method_l in ("k_medoids", "hierarchical", "metric_score_based"):
        origin_kw = dict(
            kwargs,
            layout_vres_columns=list(vres_columns),
            layout_demand_columns=list(demand_columns),
        )
        if method_l == "metric_score_based":
            if origin_kw.get("metric_function") is None:
                raise ValueError("metric_score_based requires metric_function in kwargs.")
            if "initial_period" not in kwargs:
                raise ValueError("metric_score_based requires initial_period in kwargs.")
            origin_kw.setdefault("vres_comparison", kwargs.get("vres_comparison", "same_technology"))
            origin_kw.setdefault("scaling_method", kwargs.get("scaling_method", "full_capacity"))
            origin_kw.setdefault(
                "regional_connection", kwargs.get("regional_connection", "full_connectivity")
            )
            origin_kw.setdefault("verbose", bool(kwargs.get("verbose", False)))
            origin_kw.setdefault(
                "extra_detailed_metric_comparison",
                bool(kwargs.get("extra_detailed_metric_comparison", False)),
            )
        typical_day_ids, _ = _get_typical_period_ids_from_origin(
            method_l,
            unstacked,
            periods_data,
            demands_data,
            n_typical_periods,
            random_state,
            **origin_kw,
        )
    elif method_l == "k_means":
        candidates = np.array([unstacked.loc[pid].values.ravel() for pid in period_ids_sorted])
        _, center_indices, _ = tsam_aggregate_periods(
            candidates,
            n_clusters=n_typical_periods,
            n_iter=100,
            cluster_method="k_means",
            random_state=random_state,
        )
        typical_day_ids = [int(period_ids_sorted[i]) for i in center_indices]
    else:
        raise ValueError(
            f"Unsupported typical-day selection method {method!r}; "
            "use k_means, k_medoids, hierarchical, or metric_score_based."
        )

    typical_profiles = [
        np.asarray(unstacked.loc[pid].values, dtype=np.float64) for pid in typical_day_ids
    ]
    return typical_profiles, [int(d) for d in typical_day_ids]


def _build_segment_to_days_from_hourly_labels(h_labels: np.ndarray) -> Tuple[np.ndarray, List[List[int]]]:
    """
    For 24h atomic segments: map each calendar day to a segment id and list days per segment.

    Requires hourly_labels length divisible by 24 and constant label within each day.
    """
    h_labels = np.asarray(h_labels, dtype=int).ravel()
    hours_per_day = 24
    if h_labels.size % hours_per_day != 0:
        raise ValueError(
            f"Expected hourly_labels length divisible by {hours_per_day} (for 24h atoms), got {h_labels.size}"
        )
    n_days = h_labels.size // hours_per_day
    reshaped = h_labels.reshape(n_days, hours_per_day)
    if not np.all(reshaped == reshaped[:, [0]]):
        raise ValueError(
            "Invalid segment mapping: not all 24 hours of a day share the same segment label."
        )
    day_to_segment = h_labels[::hours_per_day]
    n_segments = int(np.max(h_labels)) + 1 if h_labels.size else 0
    segment_to_days: List[List[int]] = [[] for _ in range(n_segments)]
    for day_idx, seg in enumerate(day_to_segment.tolist()):
        segment_to_days[int(seg)].append(int(day_idx))
    return day_to_segment, segment_to_days


def run_irregular_tsa_pipeline(
    hourly_series: Union[np.ndarray, pd.DataFrame],
    n_segment_clusters: int = 100,
    n_typical_periods: int = 20,
    method: str = "k_means",
    segment_feature: str = "mean",
    aggregation: Optional[str] = None,
    circular: bool = True,
    feature_columns: Optional[List[str]] = None,
    linkage: str = "ward",
    min_segment_hours: int = 24,
    column_names: Optional[List[str]] = None,
    random_state: Optional[int] = 42,
    return_cluster_labels: bool = True,
    **kwargs: Any,
) -> Union[Any, Tuple[Any, List[int], np.ndarray]]:
    """
    Run the full irregular (variable-length period) TSA pipeline.

    Pipeline order:
    1. On the full regular hourly horizon, select K fixed 24h typical calendar days using the
       same origin as regular TSA (k_medoids / k_means / hierarchical / metric_score_based).
    2. Hierarchical clustering → variable-length segments O.
    3. Segment→typical mapping f is chosen in standalone (random init + local search only).

    When return_cluster_labels=True, returns (vlp, segment_lengths, hourly_labels)
    so that 38-region or Gurobi can build cluster_order after assignment.
    """
    cn = list(column_names or [])
    if hasattr(hourly_series, "columns") and not cn:
        cn = list(hourly_series.columns)
    if not cn:
        raise ValueError("run_irregular_tsa_pipeline requires column_names or a DataFrame with columns.")

    if method == "metric_score_based" and kwargs.get("metric_function") is None:
        from source_code.aggregation.helpers.metric_series_extension import resolve_wrapped_metric_function

        mn, mp = _require_metric_for_registry(
            kwargs, context="run_irregular_tsa_pipeline (metric_score_based)"
        )
        demand_cols = [c for c in cn if "demand" in str(c).lower() or "load" in str(c).lower()]
        if not demand_cols and cn:
            demand_cols = [cn[-1]]
        vres_cols = [c for c in cn if c not in demand_cols]
        if not vres_cols and len(cn) > 1:
            vres_cols = cn[:-1]
        kwargs["metric_function"] = resolve_wrapped_metric_function(
            mn,
            mp,
            kwargs.get("metric_series_extension"),
            vres_cols,
            demand_cols,
        )
    from source_code.aggregation.helpers.variable_length_periods import (
        VariableLengthTypicalPeriods,
        hierarchical_clustering_to_segments,
    )

    typical_profiles, typical_day_ids = _select_typical_calendar_days(
        hourly_series,
        n_typical_periods=n_typical_periods,
        method=method,
        column_names=cn,
        random_state=random_state,
        **kwargs,
    )
    K = len(typical_profiles)

    _, segment_lengths, _, hourly_labels = hierarchical_clustering_to_segments(
        hourly_series,
        n_clusters=n_segment_clusters,
        circular=circular,
        feature_columns=feature_columns,
        linkage=linkage,
        min_segment_hours=min_segment_hours,
    )

    vlp = VariableLengthTypicalPeriods(
        profiles=[np.asarray(p, dtype=np.float64) for p in typical_profiles],
        period_lengths=[24] * K,
        column_names=cn,
    )
    setattr(vlp, "typical_calendar_day_indices", list(typical_day_ids))

    if return_cluster_labels:
        day_to_segment, segment_to_days = _build_segment_to_days_from_hourly_labels(hourly_labels)
        setattr(vlp, "day_to_segment", day_to_segment)
        setattr(vlp, "segment_to_days", segment_to_days)
        setattr(vlp, "hours_per_day", 24)
        return (vlp, segment_lengths, hourly_labels)
    return vlp

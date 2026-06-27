"""
Shared pieces for regular/irregular period builders: result type, hourly DataFrame, helpers.

Imported by `period_build_regular`, `period_build_irregular`, and re-exported from
`standalone_tsa_pipeline` for backward compatibility.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd


def resolve_initial_period(
    initial_period: Optional[int],
    *,
    year: Optional[int] = None,
    context: str = "",
) -> int:
    """
    Resolve the starting period for metric_score_based typical-period selection.

    Uses explicit ``initial_period`` when given; otherwise 1 July (0-based day index) for ``year``.
    """
    if initial_period is not None:
        return int(initial_period)
    if year is not None:
        y = int(year)
        return (datetime.date(y, 7, 1) - datetime.date(y, 1, 1)).days
    ctx = f" ({context})" if context else ""
    raise ValueError(
        f"initial_period is required when year is not available{ctx}. "
        "Pass initial_period or year in run options / run_configs.csv."
    )


def _effective_assignment_n_restarts(kwargs: Mapping[str, Any]) -> int:
    """
    Number of random restarts for local_search when assignment_randomized_restarts=True.

    Prefer explicit assignment_n_restarts when passed programmatically; otherwise if
    randomized_restarts is True use assignment_n_random_restarts (>=1), falling back to 5.
    """
    explicit = kwargs.get("assignment_n_restarts")
    if explicit is not None:
        try:
            return max(1, int(explicit))
        except (TypeError, ValueError) as e:
            raise ValueError(f"Invalid assignment_n_restarts: {explicit!r}") from e
    randomized = kwargs.get("assignment_randomized_restarts")
    if randomized is None:
        raise ValueError("Missing required setting: assignment_randomized_restarts.")
    if randomized:
        n_raw = kwargs.get("assignment_n_random_restarts")
        if n_raw is None:
            raise ValueError("Missing required setting: assignment_n_random_restarts.")
        n = int(n_raw or 0)
        return max(1, n) if n > 0 else 5
    return 5


def _require_metric_for_registry(mapping: Mapping[str, Any], *, context: str) -> Tuple[str, Any]:
    """Require a non-empty metric name when resolving registry functions (no silent default metric)."""
    m = mapping.get("metric")
    if m is None or (isinstance(m, str) and not str(m).strip()):
        raise ValueError(
            f"Missing or empty 'metric' ({context}); set metric in run_configs.csv / kwargs."
        )
    return str(m).strip().lower(), mapping.get("metric_param")


def normalize_origin_typical_periods(origin: Optional[Any]) -> Optional[str]:
    """Normalize origin token used by regular/fixed-neighbour builders."""
    if origin is None:
        return None
    token = str(origin).strip().lower()
    if token == "metric":
        return "metric_score_based"
    return token


@dataclass
class RegularAggregatedResult:
    """
    Aggregated result for regular (fixed-length) typical periods.
    Same logical structure as regular TSA output: typical period profiles,
    weights, and cluster assignment.
    """

    typical_periods: Union[pd.DataFrame, List[np.ndarray]]
    period_occurrences: List[int]
    cluster_order: np.ndarray
    typical_period_ids: List[int]
    hours_per_period: int
    column_names: Optional[List[str]] = None
    partition_mean_only: bool = False
    representation: Optional[Dict[str, Any]] = None

    def duration_hours_per_typical_period(self) -> List[float]:
        """Hours per year represented by each typical period (occurrence_count * hours_per_period)."""
        return [
            self.period_occurrences[k] * self.hours_per_period
            for k in range(len(self.period_occurrences))
        ]


@dataclass
class AggregationResultBase:
    """
    Unified aggregation contract used by solver adapters.

    This is additive and does not replace existing RegularAggregatedResult return
    values, so legacy callers remain unchanged.
    """

    mode: Literal["regular", "regular_with_fixed_neighbours", "irregular"]
    hours_per_period: int
    typical_profiles: List[np.ndarray]
    weights: List[float]
    cluster_order: np.ndarray
    column_names: Optional[List[str]] = None
    typical_period_ids: Optional[List[int]] = None
    typical_period_nominal_hours: Optional[float] = None


@dataclass
class IrregularAggregatedResult(AggregationResultBase):
    """Unified result shape for irregular aggregation outputs."""

    segment_lengths: Optional[List[int]] = None
    typical_period_ids: Optional[List[int]] = None
    typical_calendar_day_indices: Optional[List[int]] = None
    typical_period_medoid_segment_index: Optional[List[int]] = None
    segment_to_days: Optional[List[List[int]]] = None
    day_to_segment: Optional[np.ndarray] = None


def to_unified_regular_result(
    result: RegularAggregatedResult,
    *,
    mode: Literal["regular", "regular_with_fixed_neighbours"] = "regular",
) -> AggregationResultBase:
    """
    Convert a `RegularAggregatedResult` into the unified aggregation contract.

    Inputs
    ------
    result:
        Legacy regular aggregation result produced by `period_build_regular`.
    mode:
        "regular" or "regular_with_fixed_neighbours" (used for downstream routing).

    Returns
    -------
    AggregationResultBase:
        Unified representation with `typical_profiles`, `weights` (occurrences), and `cluster_order`.
    """
    profiles = [np.asarray(p) for p in result.typical_periods]  # type: ignore[arg-type]
    weights = [float(w) for w in result.period_occurrences]
    return AggregationResultBase(
        mode=mode,
        hours_per_period=int(result.hours_per_period),
        typical_profiles=profiles,
        weights=weights,
        cluster_order=np.asarray(result.cluster_order, dtype=int),
        column_names=list(result.column_names) if result.column_names is not None else None,
        typical_period_ids=[int(x) for x in result.typical_period_ids],
        typical_period_nominal_hours=float(result.hours_per_period),
    )


def to_unified_irregular_result(
    *,
    vlp: Any,
    segment_typical_period: np.ndarray,
    segment_lengths: List[int],
    hours_per_period: int = 24,
) -> IrregularAggregatedResult:
    """
    Build unified irregular result from the existing irregular pipeline tuple.

    Inputs
    ------
    vlp:
        Variable-length typical period container (must expose `.profiles` and optionally
        `.duration_hours_per_period()`, `.column_names`, and medoid indices).
    segment_typical_period:
        Length-N mapping: segment index -> typical period label in 0..K-1.
    segment_lengths:
        Length-N segment durations (hours).
    hours_per_period:
        Typical period length used for scaling weights ($L_i/L_k$ style).

    Returns
    -------
    IrregularAggregatedResult:
        Unified representation used by solver adapters and post-processing.
    """
    profiles_raw = getattr(vlp, "profiles", [])
    profiles = [np.asarray(p.values if hasattr(p, "values") else p) for p in profiles_raw]
    # Kotz irregular: no extra duration weights in the solver; placeholder for adapter metadata only.
    weights = [1.0 for _ in profiles]
    return IrregularAggregatedResult(
        mode="irregular",
        hours_per_period=int(hours_per_period),
        typical_profiles=profiles,
        weights=weights,
        cluster_order=np.asarray(segment_typical_period, dtype=int),
        column_names=list(getattr(vlp, "column_names", []) or []),
        segment_lengths=[int(x) for x in segment_lengths],
        typical_period_ids=list(range(len(profiles))) if profiles else None,
        typical_calendar_day_indices=list(getattr(vlp, "typical_calendar_day_indices", []) or []),
        typical_period_nominal_hours=float(hours_per_period),
        typical_period_medoid_segment_index=None,
        segment_to_days=getattr(vlp, "segment_to_days", None),
        day_to_segment=getattr(vlp, "day_to_segment", None),
    )


def period_demands_from_unstacked_block(
    block: pd.DataFrame,
    demand_columns: List[str],
    metric_series_extension: Optional[str],
) -> np.ndarray:
    """
    Build per-period demand array: 1D (T,) for a single demand column; (R, T) when
    ``metric_series_extension`` is global_sum or regional_sum and multiple demand columns are given.
    """
    from source_code.aggregation.helpers.metric_series_extension import (
        normalize_metric_series_extension,
    )

    if not demand_columns:
        raise ValueError("period_demands_from_unstacked_block: demand_columns is empty")
    normalize_metric_series_extension(metric_series_extension)  # validate
    if len(demand_columns) <= 1:
        return np.asarray(block[demand_columns[0]].values, dtype=np.float64)
    rows = [np.asarray(block[str(c)].values, dtype=np.float64) for c in demand_columns]
    return np.stack(rows, axis=0)


def _hourly_df_from_vres_demands(
    vres: Mapping[str, Union[pd.DataFrame, pd.Series, np.ndarray]],
    demands: Union[pd.DataFrame, pd.Series, np.ndarray],
    vres_columns: Optional[List[str]] = None,
    demand_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Build a single hourly DataFrame (T, C) from a VRES dict and demands.

    Shape (T, len(vres_columns)+1); T = min length of inputs.
    """
    parts: List[np.ndarray] = []
    col_names: List[str] = []
    if vres_columns is None:
        vres_columns = list(vres.keys())
    for name in vres_columns:
        if name not in vres:
            continue
        arr = vres[name]
        if isinstance(arr, pd.DataFrame):
            arr = arr.sum(axis=1).values if arr.shape[1] > 1 else arr.iloc[:, 0].values
        elif isinstance(arr, pd.Series):
            arr = arr.values
        else:
            arr = np.asarray(arr).ravel()
        parts.append(arr)
        col_names.append(name)
    if isinstance(demands, pd.DataFrame):
        d = demands.sum(axis=1).values if demands.shape[1] > 1 else demands.iloc[:, 0].values
    elif isinstance(demands, pd.Series):
        d = demands.values
    else:
        d = np.asarray(demands).ravel()
    parts.append(d)
    demand_col = demand_columns[0] if demand_columns else "demand"
    col_names.append(demand_col)
    T = min(len(p) for p in parts)
    out = pd.DataFrame(
        np.column_stack([p[:T] for p in parts]),
        columns=col_names,
    )
    return out

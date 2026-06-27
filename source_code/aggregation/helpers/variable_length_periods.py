"""
Variable-length typical period data structures and clustering helpers.

Builds irregular-length typical periods from hierarchical segmentation and
k-means / k-medoids / metric-score-based clustering. Uses numpy/pandas/sklearn only.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Union, Tuple, Any, Callable
import warnings

# Avoid MKL/threading subprocess reader-thread UnicodeDecodeError on Windows (sklearn KMeans)
if "OMP_NUM_THREADS" not in os.environ:
    os.environ["OMP_NUM_THREADS"] = "1"

try:
    from sklearn.cluster import AgglomerativeClustering
    SKLEARN_AVAILABLE = True
except ImportError:
    AgglomerativeClustering = None  # type: ignore
    SKLEARN_AVAILABLE = False


# -----------------------------------------------------------------------------
# Data contract for variable-length typical periods (Option B)
# -----------------------------------------------------------------------------

@dataclass
class VariableLengthTypicalPeriods:
    """
    Representation of typical periods with irregular lengths for Option B.

    Attributes
    ----------
    profiles : list of array-like or DataFrame
        One entry per typical period. profiles[p] has shape (L_p, ...) where
        L_p = period_lengths[p]. Columns/features must match across periods
        (e.g. same commodities/locations).
    period_lengths : list of int
        L_p = number of time steps (hours) in typical period p.
    period_durations_hours : list of float, optional
        Total hours per year that typical period p represents. If None,
        derived from occurrence_count * period_lengths when occurrence_count
        is provided.
    occurrence_count : list of int, optional
        Number of times typical period p "occurs" in the year. If both
        occurrence_count and period_durations_hours are set, period_durations_hours
        takes precedence for duration-based scaling.
    column_names : list of str, optional
        Names for the time series dimensions (e.g. commodity/location) so that
        profiles can be interpreted when converted to DataFrame.
    """
    profiles: List[Union[np.ndarray, pd.DataFrame]]
    period_lengths: List[int]
    period_durations_hours: Optional[List[float]] = None
    occurrence_count: Optional[List[int]] = None
    column_names: Optional[List[str]] = None

    def __post_init__(self) -> None:
        n = len(self.profiles)
        if len(self.period_lengths) != n:
            raise ValueError(
                f"len(period_lengths)={len(self.period_lengths)} must equal "
                f"len(profiles)={n}"
            )
        for p in range(n):
            L_p = self.period_lengths[p]
            prof = self.profiles[p]
            if hasattr(prof, "shape"):
                rows = prof.shape[0]
            else:
                rows = len(prof)
            if rows != L_p:
                raise ValueError(
                    f"Period {p}: profile has {rows} rows but period_lengths[{p}]={L_p}"
                )
        if self.period_durations_hours is not None and len(self.period_durations_hours) != n:
            raise ValueError(
                f"len(period_durations_hours) must be {n} or None"
            )
        if self.occurrence_count is not None and len(self.occurrence_count) != n:
            raise ValueError(
                f"len(occurrence_count) must be {n} or None"
            )

    @property
    def number_of_typical_periods(self) -> int:
        return len(self.profiles)

    def total_time_steps(self) -> int:
        """Total number of time steps across all periods (sum of L_p)."""
        return sum(self.period_lengths)

    def duration_hours_per_period(self) -> List[float]:
        """
        Total hours per year represented by each typical period.
        Uses period_durations_hours if set; else occurrence_count * period_lengths;
        else period_lengths (one occurrence per period).
        """
        n = self.number_of_typical_periods
        if self.period_durations_hours is not None:
            return list(self.period_durations_hours)
        if self.occurrence_count is not None:
            return [
                self.occurrence_count[p] * self.period_lengths[p]
                for p in range(n)
            ]
        return [float(self.period_lengths[p]) for p in range(n)]

    def to_dict_of_arrays(self) -> Dict[int, np.ndarray]:
        """Return {period_id: array of shape (L_p, n_features)}."""
        out = {}
        for p in range(self.number_of_typical_periods):
            prof = self.profiles[p]
            if isinstance(prof, pd.DataFrame):
                out[p] = prof.values
            else:
                out[p] = np.asarray(prof)
        return out

    def to_list_of_dataframes(self) -> List[pd.DataFrame]:
        """Return list of DataFrames (one per period); column names from column_names if set."""
        out = []
        for p in range(self.number_of_typical_periods):
            prof = self.profiles[p]
            if isinstance(prof, pd.DataFrame):
                out.append(prof.copy())
            else:
                arr = np.asarray(prof)
                cols = self.column_names if self.column_names else [f"col_{j}" for j in range(arr.shape[1])]
                out.append(pd.DataFrame(arr, columns=cols[: arr.shape[1]]))
        return out


# -----------------------------------------------------------------------------
# Hierarchical clustering → contiguous segments (input for variable-length pipeline)
# -----------------------------------------------------------------------------

def hierarchical_clustering_to_segments(
    hourly_series: Union[np.ndarray, pd.DataFrame],
    n_clusters: int,
    circular: bool = True,
    feature_columns: Optional[List[str]] = None,
    linkage: str = "ward",
    min_segment_hours: int = 24,
) -> Tuple[List[np.ndarray], List[int], List[int], np.ndarray]:
    """
    Partition hourly time series into contiguous segments using AgglomerativeClustering
    with temporal connectivity.

    By default (min_segment_hours=24), segments are built from whole-day (24h) atoms:
    the series is split into days, day-level features (mean over 24h) are clustered with
    connectivity so only consecutive days merge. Each segment is then 1 or more full days
    (24h, 48h, 72h, ...). Set min_segment_hours=1 for the legacy hour-atom behaviour.

    Parameters
    ----------
    hourly_series : array of shape (T, n_features) or DataFrame with T rows
        Hourly time series (e.g. wind, PV, demand) used as features for clustering.
    n_clusters : int
        Number of clusters for AgglomerativeClustering.
    circular : bool, default True
        If True, first and last unit (day or hour) are considered adjacent (year wraps).
    feature_columns : list of str, optional
        If hourly_series is a DataFrame, which columns to use as features.
    linkage : str, default "ward"
        Linkage for AgglomerativeClustering.
    min_segment_hours : int, default 24
        Minimum segment length in hours. 24 = use full days as atoms (merge consecutive days).
        1 = legacy behaviour: merge at hourly level (segments can be any length).

    Returns
    -------
    segment_profiles : list of np.ndarray
        segment_profiles[i] has shape (L_i, n_features) where L_i = segment_lengths[i].
    segment_lengths : list of int
        Length (hours) of each contiguous segment.
    segment_cluster_ids : list of int
        segment_cluster_ids[i] = cluster label for segment i.
    hourly_labels : np.ndarray of int, shape (T,)
        For each hour, the segment index (0..n_segments-1) that contains it.
    """
    if not SKLEARN_AVAILABLE:
        raise ImportError("hierarchical_clustering_to_segments requires sklearn (AgglomerativeClustering)")

    if isinstance(hourly_series, pd.DataFrame):
        if feature_columns is not None:
            X = hourly_series[feature_columns].values
        else:
            X = hourly_series.values
    else:
        X = np.asarray(hourly_series)
    T = X.shape[0]
    n_features = X.shape[1] if X.ndim > 1 else 1
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    if min_segment_hours >= 24:
        # Day-based: atoms are full days (24h); only consecutive days can merge
        if T % 24 != 0:
            raise ValueError(
                f"hourly_series length T={T} must be divisible by 24 when min_segment_hours={min_segment_hours} (day-based)."
            )
        n_days = T // 24
        # Day features: (n_days, 24, F) -> mean over 24h -> (n_days, F)
        X_days = X.reshape(n_days, 24, n_features).mean(axis=1)
        n_clusters_eff = min(n_clusters, n_days)
        # Connectivity: only consecutive days can merge
        conn = np.zeros((n_days, n_days), dtype=np.float64)
        for i in range(n_days - 1):
            conn[i, i + 1] = 1
            conn[i + 1, i] = 1
        if circular and n_days > 1:
            conn[0, n_days - 1] = 1
            conn[n_days - 1, 0] = 1
        clustering = AgglomerativeClustering(
            n_clusters=n_clusters_eff,
            connectivity=conn,
            linkage=linkage,
        )
        day_labels = clustering.fit_predict(X_days)
        day_labels = np.asarray(day_labels, dtype=int)
        # Collapse consecutive days with same label into segments
        segment_profiles = []
        segment_lengths = []
        segment_cluster_ids = []
        seg_id = 0
        hourly_labels = np.empty(T, dtype=int)
        d = 0
        while d < n_days:
            lab = int(day_labels[d])
            run_start = d
            d += 1
            while d < n_days and int(day_labels[d]) == lab:
                d += 1
            run_len = d - run_start
            start_h = run_start * 24
            end_h = d * 24
            segment_profiles.append(X[start_h:end_h].copy())
            segment_lengths.append(run_len * 24)
            segment_cluster_ids.append(lab)
            hourly_labels[start_h:end_h] = seg_id
            seg_id += 1
        # Optional: merge first and last segment if circular and same cluster id
        if circular and len(segment_profiles) > 1 and segment_cluster_ids[0] == segment_cluster_ids[-1]:
            segment_profiles_merged = [np.vstack([segment_profiles[-1], segment_profiles[0]])]
            segment_lengths_merged = [segment_lengths[-1] + segment_lengths[0]]
            segment_cluster_ids_merged = [segment_cluster_ids[0]]
            for idx in range(1, len(segment_profiles) - 1):
                segment_profiles_merged.append(segment_profiles[idx])
                segment_lengths_merged.append(segment_lengths[idx])
                segment_cluster_ids_merged.append(segment_cluster_ids[idx])
            segment_profiles = segment_profiles_merged
            segment_lengths = segment_lengths_merged
            segment_cluster_ids = segment_cluster_ids_merged
            # Rebuild hourly_labels for merged segments (0..n_seg-1)
            hourly_labels = np.empty(T, dtype=int)
            h = 0
            for idx, L in enumerate(segment_lengths):
                hourly_labels[h : h + L] = idx
                h += L
        return segment_profiles, segment_lengths, segment_cluster_ids, hourly_labels

    # Legacy: hour-level connectivity (min_segment_hours < 24)
    if T < n_clusters:
        raise ValueError(f"hourly_series length {T} must be >= n_clusters {n_clusters}")
    conn = np.diag(np.ones(T - 1), 1) + np.diag(np.ones(T - 1), -1)
    if circular and T > 1:
        conn[0, -1] = 1
        conn[-1, 0] = 1
    clustering = AgglomerativeClustering(
        n_clusters=n_clusters,
        connectivity=conn,
        linkage=linkage,
    )
    hourly_labels = clustering.fit_predict(X)
    segment_profiles = []
    segment_lengths = []
    segment_cluster_ids = []
    i = 0
    while i < T:
        lab = int(hourly_labels[i])
        j = i + 1
        while j < T and int(hourly_labels[j]) == lab:
            j += 1
        segment_profiles.append(X[i:j].copy())
        segment_lengths.append(j - i)
        segment_cluster_ids.append(lab)
        i = j
    if circular and len(segment_profiles) > 1 and segment_cluster_ids[0] == segment_cluster_ids[-1]:
        segment_profiles_merged = [np.vstack([segment_profiles[-1], segment_profiles[0]])]
        segment_lengths_merged = [segment_lengths[-1] + segment_lengths[0]]
        segment_cluster_ids_merged = [segment_cluster_ids[0]]
        for idx in range(1, len(segment_profiles) - 1):
            segment_profiles_merged.append(segment_profiles[idx])
            segment_lengths_merged.append(segment_lengths[idx])
            segment_cluster_ids_merged.append(segment_cluster_ids[idx])
        segment_profiles = segment_profiles_merged
        segment_lengths = segment_lengths_merged
        segment_cluster_ids = segment_cluster_ids_merged
    return segment_profiles, segment_lengths, segment_cluster_ids, hourly_labels


def hierarchical_then_typical_periods(
    hourly_series: Union[np.ndarray, pd.DataFrame],
    n_clusters: int,
    aggregation: str = "mean",
    circular: bool = True,
    feature_columns: Optional[List[str]] = None,
    linkage: str = "ward",
    column_names: Optional[List[str]] = None,
) -> VariableLengthTypicalPeriods:
    """
    One-shot: hierarchical clustering into contiguous segments, then build
    variable-length typical periods by grouping segments by their hierarchical
    cluster id and aggregating (mean/median/medoid).

    So you get one typical period per hierarchical cluster. For a second step
    (e.g. k-means on segments to reduce to fewer typical periods), use
    hierarchical_clustering_to_segments then build_variable_length_periods_from_segments
    with your own cluster_labels.

    Parameters
    ----------
    hourly_series : array (T, n_features) or DataFrame
        Hourly time series for clustering.
    n_clusters : int
        Number of hierarchical clusters (= number of typical periods).
    aggregation : str, default "mean"
        How to aggregate segments in the same cluster: "mean", "median", "medoid".
    circular : bool, default True
        Whether year is circular (hour 0 adjacent to last hour).
    feature_columns : list of str, optional
        Columns to use if hourly_series is DataFrame.
    linkage : str, default "ward"
        Linkage for AgglomerativeClustering.
    column_names : list of str, optional
        Passed to VariableLengthTypicalPeriods.

    Returns
    -------
    VariableLengthTypicalPeriods
    """
    segment_profiles, segment_lengths, segment_cluster_ids, _ = hierarchical_clustering_to_segments(
        hourly_series,
        n_clusters=n_clusters,
        circular=circular,
        feature_columns=feature_columns,
        linkage=linkage,
        min_segment_hours=24,
    )
    return build_variable_length_periods_from_segments(
        segment_profiles,
        segment_lengths,
        np.array(segment_cluster_ids),
        aggregation=aggregation,
        column_names=column_names,
    )


# -----------------------------------------------------------------------------
# Clustering segments into K typical periods (k-means / k-medoids / custom)
# -----------------------------------------------------------------------------

def _segment_features(
    segment_profiles: List[np.ndarray],
    segment_lengths: List[int],
    feature_type: str,
    resampled_length: Optional[int] = None,
) -> np.ndarray:
    """
    Build a feature matrix (n_segments, n_features) for clustering segments.

    Parameters
    ----------
    segment_profiles : list of np.ndarray
        segment_profiles[i] shape (L_i, n_dims).
    segment_lengths : list of int
        Length of each segment (L_i).
    feature_type : str
        "mean": one vector per segment (mean over time). "resampled_flat": resample each to resampled_length, then flatten.
    resampled_length : int, optional
        Required for feature_type "resampled_flat"; target length per segment.

    Returns
    -------
    np.ndarray
        Shape (n_segments, n_features) for input to k-means etc.
    """
    n_segments = len(segment_profiles)
    if feature_type == "mean":
        # One vector per segment: mean over time, shape (n_segments, n_dims)
        feats = np.array([np.mean(segment_profiles[i], axis=0).ravel() for i in range(n_segments)])
        return feats
    if feature_type == "resampled_flat":
        # Resample each segment to common length, then flatten
        if resampled_length is None:
            L = int(round(np.mean(segment_lengths)))
            warnings.warn(
                "[Fallback] resampled_length not provided for segment_feature='resampled_flat'; "
                f"using mean of segment lengths (L={L}).",
                UserWarning,
                stacklevel=2,
            )
        else:
            L = resampled_length
        if L < 1:
            L = 1
        n_dims = segment_profiles[0].shape[1] if segment_profiles[0].ndim > 1 else 1
        if segment_profiles[0].ndim == 1:
            segment_profiles = [p.reshape(-1, 1) for p in segment_profiles]
        feats = []
        for i in range(n_segments):
            s = segment_profiles[i]
            L_i = s.shape[0]
            if L_i == L:
                feats.append(s.ravel())
            else:
                x_old = np.linspace(0, 1, L_i)
                x_new = np.linspace(0, 1, L)
                r = np.column_stack([
                    np.interp(x_new, x_old, s[:, j]) for j in range(s.shape[1])
                ])
                feats.append(r.ravel())
        return np.array(feats)
    raise ValueError(f"segment_feature must be 'mean' or 'resampled_flat', got {feature_type!r}")


def _cluster_segments_metric_score_based(
    segment_profiles: List[np.ndarray],
    segment_lengths: List[int],
    n_typical_periods: int,
    column_names: List[str],
    aggregation: str,
    metric_function: Optional[Callable[..., float]] = None,
    demand_column: Optional[Union[str, int]] = None,
    vres_columns: Optional[List[str]] = None,
    demand_columns: Optional[List[str]] = None,
    initial_period: Optional[int] = None,
    vres_comparison: str = "same_technology",
    scaling_method: str = "full_capacity",
    regional_connection: str = "full_connectivity",
) -> Tuple[VariableLengthTypicalPeriods, np.ndarray]:
    """
    Cluster segments into K typical periods using metric_score_based selection.

    Uses find_typical_periods and map_periods_to_typical_periods from clustering_core,
    then builds VariableLengthTypicalPeriods from segment profiles and cluster labels. Sets typical_period_medoid_segment_index on the result.

    Parameters
    ----------
    segment_profiles, segment_lengths : list
        Contiguous segment profiles and their lengths (hours).
    n_typical_periods : int
        Number of typical periods K.
    column_names : list of str
        Names for each column in segment profiles (VRES + demand).
    aggregation : str
        "mean", "median", or "medoid" for building typical period from segments in same cluster.
    metric_function, demand_column, vres_columns, demand_columns, initial_period : optional
        Passed to find_typical_periods / map_periods_to_typical_periods.
    vres_comparison, scaling_method, regional_connection : str
        Passed to find_typical_periods / map_periods_to_typical_periods.

    Returns
    -------
    vlp : VariableLengthTypicalPeriods
        Variable-length typical periods; typical_period_medoid_segment_index set to chosen segment indices.
    cluster_labels : np.ndarray
        Length n_segments; cluster_labels[i] in 0..K-1.
    """
    try:
        from source_code.aggregation.clustering_core import (
            find_typical_periods,
            map_periods_to_typical_periods,
        )
    except ImportError as e:
        raise ImportError(
            "method='metric_score_based' requires source_code.aggregation.clustering_core "
            "(find_typical_periods, map_periods_to_typical_periods)."
        ) from e

    n_segments = len(segment_profiles)
    n_features = segment_profiles[0].shape[1] if segment_profiles[0].ndim > 1 else 1
    if vres_columns is None and demand_columns is None:
        if column_names is None or len(column_names) != n_features:
            raise ValueError(
                "For metric_score_based, pass column_names (length = n_features) or "
                "vres_columns and demand_columns."
            )
        if demand_column is not None:
            if isinstance(demand_column, int):
                demand_columns = [column_names[demand_column]]
                vres_columns = [c for j, c in enumerate(column_names) if j != demand_column]
            else:
                demand_columns = [demand_column]
                vres_columns = [c for c in column_names if c != demand_column]
        else:
            demand_columns = [column_names[-1]]
            vres_columns = column_names[:-1]
    if not vres_columns or not demand_columns:
        raise ValueError("vres_columns and demand_columns must be non-empty.")
    if column_names is None:
        raise ValueError("metric_score_based requires column_names (order of columns in segment profiles).")

    periods_data: Dict[int, Dict[str, np.ndarray]] = {}
    demands_data: Dict[int, np.ndarray] = {}
    for i in range(n_segments):
        p = segment_profiles[i]
        if p.ndim == 1:
            p = p.reshape(-1, 1)
        vres_dict = {}
        for vname in vres_columns:
            j = column_names.index(vname)
            vres_dict[vname] = p[:, j].ravel()
        periods_data[i] = vres_dict
        dcol = demand_columns[0]
        j = column_names.index(dcol)
        demands_data[i] = p[:, j].ravel()

    if metric_function is None:
        raise ValueError(
            "metric_function is required for metric_score_based segment clustering."
        )

    typical_period_indices = find_typical_periods(
        periods_data=periods_data,
        demands_data=demands_data,
        metric_function=metric_function,
        no_typical_periods=min(n_typical_periods, n_segments),
        initial_period=initial_period if initial_period is not None else 0,
        vres_comparison=vres_comparison,
        scaling_method=scaling_method,
        regional_connection=regional_connection,
    )
    mapping = map_periods_to_typical_periods(
        periods_data=periods_data,
        demands_data=demands_data,
        typical_periods=typical_period_indices,
        metric_function=metric_function,
        vres_comparison=vres_comparison,
        scaling_method=scaling_method,
        regional_connection=regional_connection,
    )
    for tid in typical_period_indices:
        mapping[tid] = tid
    cluster_labels = np.array(
        [typical_period_indices.index(mapping[i]) for i in range(n_segments)],
        dtype=int,
    )

    seg_list = list(segment_profiles)
    vlp = build_variable_length_periods_from_segments(
        seg_list,
        segment_lengths,
        cluster_labels,
        aggregation=aggregation,
        column_names=column_names,
    )
    # Metric-score-based: chosen typical periods are segment indices (one per k)
    setattr(vlp, "typical_period_medoid_segment_index", list(typical_period_indices))
    return vlp, cluster_labels


def cluster_segments_to_typical_periods(
    segment_profiles: List[Union[np.ndarray, pd.DataFrame]],
    segment_lengths: List[int],
    n_typical_periods: int,
    method: str = "k_means",
    segment_feature: str = "mean",
    aggregation: Optional[str] = None,
    resampled_length: Optional[int] = None,
    random_state: Optional[int] = None,
    column_names: Optional[List[str]] = None,
    return_cluster_labels: bool = False,
    **kwargs: Any,
) -> Union[VariableLengthTypicalPeriods, Tuple[VariableLengthTypicalPeriods, np.ndarray]]:
    """
    Cluster segments (e.g. from hierarchical_clustering_to_segments) into
    K typical periods using k-means, k-medoids, or metric_score_based on segment-level features.

    Use this for Option B: hierarchical defines ~300 "days" (segments), then
    this step reduces them to K typical periods for the solver.

    Parameters
    ----------
    segment_profiles : list of array/DataFrame
        segment_profiles[i] has shape (segment_lengths[i], n_features).
    segment_lengths : list of int
        Length (hours) of each segment.
    n_typical_periods : int
        Number of typical periods (K).
    method : str, default "k_means"
        - "k_means": KMeans on segment features; use with aggregation "mean" or "median".
        - "k_medoids": KMeans for assignment, then aggregation="medoid" so each
          typical period is the medoid of its segment cluster.
        - "metric_score_based": complementarity metric via find_typical_periods
          (clustering_core). Requires column_names and optionally metric_function, demand_column,
          vres_columns, demand_columns, initial_period, vres_comparison, scaling_method,
          regional_connection (see _cluster_segments_metric_score_based).
    segment_feature : str, default "mean"
        How to represent each segment for clustering:
        - "mean": mean over time per dimension → (n_segments, n_features).
        - "resampled_flat": resample each segment to common length, then flatten
          (captures shape; use resampled_length to set length).
    aggregation : str, optional
        How to build typical period from segments in same cluster:
        "mean", "median", or "medoid". Default: "medoid" if method=="k_medoids", else "mean".
    resampled_length : int, optional
        Used only if segment_feature="resampled_flat". Default: mean(segment_lengths).
    random_state : int, optional
        For KMeans reproducibility.
    column_names : list of str, optional
        Passed to VariableLengthTypicalPeriods.
    return_cluster_labels : bool, default False
        If True, return (vlp, cluster_labels) where cluster_labels[i] is the
        typical period index (0..K-1) for segment i (for building cluster_order).

    Returns
    -------
    VariableLengthTypicalPeriods, or (VariableLengthTypicalPeriods, cluster_labels) if return_cluster_labels.

    Examples
    --------
    >>> # Hierarchical → ~300 segments, then k-means → 30 typical periods
    >>> seg_profiles, seg_lengths, _, _ = hierarchical_clustering_to_segments(
    ...     hourly_df, n_clusters=300, circular=True
    ... )
    >>> vlp = cluster_segments_to_typical_periods(
    ...     seg_profiles, seg_lengths, n_typical_periods=30,
    ...     method="k_means", segment_feature="mean", aggregation="mean"
    ... )
    >>> # Or k-medoids (medoid aggregation per cluster)
    >>> vlp = cluster_segments_to_typical_periods(
    ...     seg_profiles, seg_lengths, n_typical_periods=30,
    ...     method="k_medoids", aggregation="medoid"
    ... )

    Custom clustering
    ----------------
    To use custom clustering: compute segment-level features or resample segments to a
    common length, run your clustering to get cluster_labels (one label per segment,
    0..K-1), then call build_variable_length_periods_from_segments(segment_profiles,
    segment_lengths, cluster_labels, aggregation="mean"|"median"|"medoid").
    """
    if not SKLEARN_AVAILABLE:
        raise ImportError("cluster_segments_to_typical_periods requires sklearn (KMeans)")
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    profiles = [np.asarray(p) if not isinstance(p, pd.DataFrame) else p.values for p in segment_profiles]
    n_segments = len(profiles)
    if len(segment_lengths) != n_segments:
        raise ValueError("segment_profiles and segment_lengths must have same length")
    if n_typical_periods > n_segments:
        raise ValueError(
            f"n_typical_periods ({n_typical_periods}) cannot exceed number of segments ({n_segments})"
        )

    agg = aggregation
    if agg is None:
        agg = "medoid" if method == "k_medoids" else "mean"

    if method == "metric_score_based":
        if not column_names:
            raise ValueError("method='metric_score_based' requires column_names (list of feature names).")
        vlp, cluster_labels = _cluster_segments_metric_score_based(
            segment_profiles=profiles,
            segment_lengths=segment_lengths,
            n_typical_periods=n_typical_periods,
            column_names=column_names,
            aggregation=agg,
            metric_function=kwargs.get("metric_function"),
            demand_column=kwargs.get("demand_column"),
            vres_columns=kwargs.get("vres_columns"),
            demand_columns=kwargs.get("demand_columns"),
            initial_period=kwargs.get("initial_period"),
            vres_comparison=kwargs.get("vres_comparison", "same_technology"),
            scaling_method=kwargs.get("scaling_method", "full_capacity"),
            regional_connection=kwargs.get("regional_connection", "full_connectivity"),
        )
        if return_cluster_labels:
            return vlp, cluster_labels
        return vlp

    feats = _segment_features(profiles, segment_lengths, segment_feature, resampled_length)
    scaler = StandardScaler()
    feats_scaled = scaler.fit_transform(feats)

    kmeans = KMeans(n_clusters=n_typical_periods, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(feats_scaled)

    # Ensure exactly n_typical_periods distinct clusters (KMeans can yield fewer if some clusters are empty)
    unique_labels = np.unique(cluster_labels)
    if len(unique_labels) < n_typical_periods:
        n_missing = n_typical_periods - len(unique_labels)
        new_labels = np.asarray(cluster_labels, dtype=int).copy()
        unique_set = set(unique_labels.tolist())
        for missing_idx in range(n_missing):
            # Among segments still in original clusters, pick the one farthest from its cluster center
            candidates = [i for i in range(n_segments) if new_labels[i] in unique_set]
            if not candidates:
                break
            dists = [
                np.linalg.norm(feats_scaled[i] - kmeans.cluster_centers_[new_labels[i]])
                for i in candidates
            ]
            i_farthest = candidates[int(np.argmax(dists))]
            new_id = len(unique_labels) + missing_idx
            new_labels[i_farthest] = new_id
            unique_set.add(new_id)
        cluster_labels = new_labels

    vlp = build_variable_length_periods_from_segments(
        segment_profiles,
        segment_lengths,
        cluster_labels,
        aggregation=agg,
        column_names=column_names,
    )
    if return_cluster_labels:
        return vlp, cluster_labels
    return vlp


# -----------------------------------------------------------------------------
# Building from clustering output (hierarchical → k-means style)
# -----------------------------------------------------------------------------

def build_variable_length_periods_from_segments(
    segment_profiles: List[Union[np.ndarray, pd.DataFrame]],
    segment_lengths: List[int],
    cluster_labels: np.ndarray,
    aggregation: str = "mean",
    period_durations_hours: Optional[List[float]] = None,
    column_names: Optional[List[str]] = None,
) -> VariableLengthTypicalPeriods:
    """
    Build VariableLengthTypicalPeriods from pre-defined segments and cluster labels.

    Use this when you have:
    1. Hierarchical (or other) clustering → contiguous segments of irregular length.
    2. K-means (or k-medoids) on segment features → cluster_labels[i] = cluster for segment i.

    Parameters
    ----------
    segment_profiles : list of array/DataFrame
        segment_profiles[i] has shape (segment_lengths[i], n_features).
    segment_lengths : list of int
        Length (hours) of each segment.
    cluster_labels : array-like of int
        cluster_labels[i] = typical period index (0..K-1) for segment i.
    aggregation : str, default "mean"
        How to aggregate segments in the same cluster into one typical period:
        - "mean": mean over segments (after aligning length; see below).
        - "median": median (same alignment).
        - "medoid": use the segment closest to cluster centroid (by euclidean distance
          on flattened profile); length = that segment's length (no alignment).
    period_durations_hours : list of float, optional
        If set, duration_hours for each typical period (e.g. sum of segment_lengths
        in that cluster). If None, computed as sum of segment_lengths per cluster.
    column_names : list of str, optional
        Passed to VariableLengthTypicalPeriods.column_names.

    Returns
    -------
    VariableLengthTypicalPeriods

    Note
    ----
    For "mean" and "median", segments in a cluster have different lengths; we
    normalize each segment to a common length (e.g. mean of segment lengths in that
    cluster) by interpolation, then aggregate. So the resulting typical period
    length is that common length (integer). For "medoid", the typical period
    length is the length of the chosen medoid segment (no interpolation).
    """
    segment_profiles = [np.asarray(p) if not isinstance(p, pd.DataFrame) else p.values for p in segment_profiles]
    cluster_labels = np.asarray(cluster_labels, dtype=int)
    n_segments = len(segment_profiles)
    if len(segment_lengths) != n_segments or len(cluster_labels) != n_segments:
        raise ValueError(
            "segment_profiles, segment_lengths, and cluster_labels must have same length"
        )

    clusters = np.unique(cluster_labels)
    K = len(clusters)
    typical_profiles = []
    typical_lengths = []
    medoid_global_indices: List[int] = []
    durations = [] if period_durations_hours is None else list(period_durations_hours)

    for k in range(K):
        c = clusters[k]
        mask = cluster_labels == c
        segs = [segment_profiles[i] for i in range(n_segments) if mask[i]]
        lens = [segment_lengths[i] for i in range(n_segments) if mask[i]]
        if period_durations_hours is None:
            durations.append(sum(lens))

        if aggregation == "medoid":
            # Medoid: segments have variable length so we cannot stack ravel() (inhomogeneous shape).
            # Use mean-over-time per segment (shape n_features), then pick segment closest to cluster mean.
            seg_indices_in_k = np.where(mask)[0]
            # Ensure 2D (L, n_features) so mean(axis=0) gives consistent shape across segments
            segs_2d = [np.asarray(s).reshape(-1, 1) if np.asarray(s).ndim == 1 else np.asarray(s) for s in segs]
            seg_means = [np.mean(s, axis=0) for s in segs_2d]
            mean_flat = np.mean(seg_means, axis=0)
            best_idx = int(np.argmin([np.linalg.norm(np.asarray(f) - mean_flat) for f in seg_means]))
            typical_profiles.append(segs_2d[best_idx].copy())
            typical_lengths.append(lens[best_idx])
            medoid_global_indices.append(int(seg_indices_in_k[best_idx]))
        else:
            # Mean or median: interpolate to common length then aggregate
            L_common = int(round(np.mean(lens)))
            if L_common < 1:
                L_common = 1
            n_features = segs[0].shape[1] if segs[0].ndim > 1 else 1
            if segs[0].ndim == 1:
                segs = [s.reshape(-1, 1) for s in segs]
            resampled = []
            for s, L in zip(segs, lens):
                if L == L_common:
                    resampled.append(s)
                else:
                    # Linear interpolation along time axis
                    x_old = np.linspace(0, 1, L)
                    x_new = np.linspace(0, 1, L_common)
                    r = np.zeros((L_common, s.shape[1]))
                    for j in range(s.shape[1]):
                        r[:, j] = np.interp(x_new, x_old, s[:, j])
                    resampled.append(r)
            stack = np.stack(resampled, axis=0)
            if aggregation == "median":
                typical_profiles.append(np.median(stack, axis=0))
            else:
                typical_profiles.append(np.mean(stack, axis=0))
            typical_lengths.append(L_common)

    vlp = VariableLengthTypicalPeriods(
        profiles=typical_profiles,
        period_lengths=typical_lengths,
        period_durations_hours=durations if period_durations_hours is None else period_durations_hours,
        column_names=column_names,
    )
    if aggregation == "medoid" and medoid_global_indices:
        setattr(vlp, "typical_period_medoid_segment_index", medoid_global_indices)
    return vlp


def build_variable_length_periods_from_hourly_labels(
    hourly_series: Union[np.ndarray, pd.DataFrame],
    period_labels: np.ndarray,
    aggregation: str = "mean",
    column_names: Optional[List[str]] = None,
) -> VariableLengthTypicalPeriods:
    """
    Build VariableLengthTypicalPeriods when each hour has a period label.

    Use when you have already assigned each hour to a typical period (e.g. from
    k-means on hourly data with connectivity so that contiguous hours can form
    one period). period_labels[t] = typical period id for hour t.

    Parameters
    ----------
    hourly_series : array (T, n_features) or DataFrame
        Full-year hourly time series.
    period_labels : array-like of int, length T
        period_labels[t] = typical period index for hour t.
    aggregation : str, default "mean"
        How to get the profile for each typical period: "mean" or "median"
        over the hours in that period. Length L_p = number of hours in that period
        (so each period keeps its "natural" length from the labeling).
    column_names : list of str, optional

    Returns
    -------
    VariableLengthTypicalPeriods
    """
    if isinstance(hourly_series, pd.DataFrame):
        arr = hourly_series.values
        if column_names is None:
            column_names = list(hourly_series.columns)
    else:
        arr = np.asarray(hourly_series)
    T, n_features = arr.shape[0], arr.shape[1] if arr.ndim > 1 else 1
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    period_labels = np.asarray(period_labels, dtype=int)
    if len(period_labels) != T:
        raise ValueError("period_labels length must match hourly_series length")

    # Group consecutive hours with same label into segments
    segments_by_period: Dict[int, List[np.ndarray]] = {}
    prev_label = None
    current_seg = []
    for t in range(T):
        lab = int(period_labels[t])
        if lab != prev_label and current_seg:
            if prev_label not in segments_by_period:
                segments_by_period[prev_label] = []
            segments_by_period[prev_label].append(np.array(current_seg))
            current_seg = []
        current_seg.append(arr[t])
        prev_label = lab
    if current_seg:
        if prev_label not in segments_by_period:
            segments_by_period[prev_label] = []
        segments_by_period[prev_label].append(np.array(current_seg))

    # For each typical period id, concatenate all its segments and take one profile
    # Here we take the first contiguous block as the "profile" length and aggregate
    # all blocks of that period by resampling to that length then mean/median.
    # Alternatively we could use the longest block or mean length.
    period_ids = sorted(segments_by_period.keys())
    profiles = []
    period_lengths = []
    period_durations_hours = []

    for pid in period_ids:
        blocks = segments_by_period[pid]
        lens = [b.shape[0] for b in blocks]
        L_common = int(round(np.mean(lens)))
        if L_common < 1:
            L_common = 1
        total_hours = sum(lens)
        period_durations_hours.append(float(total_hours))

        if len(blocks) == 1:
            prof = blocks[0]
            if prof.shape[0] != L_common:
                x_old = np.linspace(0, 1, prof.shape[0])
                x_new = np.linspace(0, 1, L_common)
                prof = np.column_stack([
                    np.interp(x_new, x_old, prof[:, j]) for j in range(prof.shape[1])
                ])
            profiles.append(prof)
        else:
            resampled = []
            for b in blocks:
                L = b.shape[0]
                if L == L_common:
                    resampled.append(b)
                else:
                    x_old = np.linspace(0, 1, L)
                    x_new = np.linspace(0, 1, L_common)
                    r = np.column_stack([
                        np.interp(x_new, x_old, b[:, j]) for j in range(b.shape[1])
                    ])
                    resampled.append(r)
            stack = np.stack(resampled, axis=0)
            if aggregation == "median":
                profiles.append(np.median(stack, axis=0))
            else:
                profiles.append(np.mean(stack, axis=0))
        period_lengths.append(L_common)

    return VariableLengthTypicalPeriods(
        profiles=profiles,
        period_lengths=period_lengths,
        period_durations_hours=period_durations_hours,
        column_names=column_names,
    )

"""
Cluster original periods into typical days (k-means, k-medoids, Ward).


Cluster on the regional ``read_in`` hourly table (do not nationalize first).

k-means returns synthetic mean typical days + labels.
k-medoids starts from kmeans and selects medoids as nearest day from cluster mean wrt 
squared euclidean distance. Mathematically equivalent, see reference in thesis.
hierarchical return typical day indices and mapping f.

Algos either used for both typical selectio and representation, or just one part.

Follows ideas and some code from TSAM
"""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans

from clustering.aggregate import MappingPair, SyntheticalMeanTypicalDays, unstack_df

ClusterMethod = Literal["k_means", "k_medoids", "hierarchical"]

_KMEANS_KW = dict(max_iter=1000, n_init=10, random_state=42)


def period_features(hourly_df: pd.DataFrame, hours_per_period: int) -> np.ndarray:
    """
    Flatten each period to one row: all series x all within-period timesteps, as kmeans kmedodis etc.
    require one multidimensional data point per period.

    Row index equals calendar period id (0, 1, 2, ...).
    """
    unstacked = unstack_df(hourly_df, hours_per_period)
    period_ids = unstacked.index.get_level_values("period_id").unique()
    return np.vstack([unstacked.loc[int(pid)].to_numpy(dtype=np.float64).ravel() for pid in period_ids])


def _medoid_index(X: np.ndarray, labels: np.ndarray, cluster: int) -> int:
    """Calendar row index of medoid for ``cluster`` (closest member to cluster mean).
    Mathematically equivalent to k-medoids, see reference thesis (when both using squared euclidean).	
    """
    idx = np.flatnonzero(labels == cluster)
    sub = X[idx]
    center = sub.mean(axis=0)
    d2 = ((sub - center) ** 2).sum(axis=1) # squared eucliedean
    return int(idx[int(np.argmin(d2))])


def _typical_ids(X: np.ndarray, labels: np.ndarray, n_clusters: int) -> np.ndarray:
    return np.array([_medoid_index(X, labels, k) for k in range(n_clusters)], dtype=int)


def _kmeans_labels(X: np.ndarray, k: int) -> np.ndarray:
    return KMeans(n_clusters=k, **_KMEANS_KW).fit_predict(X).astype(int) # kmeans from sklearn.cluster


def _synthetical_mean_typical_days(unstacked: pd.DataFrame, labels: np.ndarray) -> SyntheticalMeanTypicalDays:
    """One mean profile per cluster label; index (typical_id, step).
    Unlike medoids, cluster centroids cannot be adresses by a day index, but by a cluster,
    which can be turned into synthetical df containing data for all K x hour_of_day.

    SyntheticalMeanTypicalDays is pd df, just with alias to differentiate to "normal"
    medoids df    
    """
    period_ids = unstacked.index.get_level_values("period_id").unique()
    k = int(labels.max()) + 1
    blocks: list[pd.DataFrame] = []
    for cluster in range(k):
        pids = period_ids[labels == cluster]
        if len(pids) == 0:
            raise ValueError(f"cluster {cluster} has no members.")
        mean_block = unstacked.loc[pids].groupby(level="step").mean()
        mean_block.index = pd.Index(np.arange(len(mean_block)), name="step")
        blocks.append(mean_block)
    return pd.concat(blocks, keys=np.arange(k), names=["typical_id", "step"])


def kmeans_typical_days(
    hourly_df: pd.DataFrame,
    n_clusters: int,
    *,
    hours_per_period: int = 24,
) -> tuple[np.ndarray, SyntheticalMeanTypicalDays]:
    """
    K-means partition + synthetic mean typical days.
    Separate function than k medoids because output is synthetical typ days, not subset of day indices as before.

    Returns
    -------
    labels
        ``labels[o]`` is cluster index 0..K-1 for calendar period ``o``.
    synthetical_mean_typical_days
        K mean profiles, MultiIndex ``(typical_id, step)``, same columns as input.
    """
    unstacked = unstack_df(hourly_df, hours_per_period)
    X = period_features(hourly_df, hours_per_period)
    n_periods = X.shape[0]
    k = min(int(n_clusters), n_periods)
    if k < 1:
        raise ValueError("n_clusters must be >= 1.")

    labels = _kmeans_labels(X, k)
    return labels, _synthetical_mean_typical_days(unstacked, labels)


def synthetical_from_labels(
    hourly_df: pd.DataFrame,
    labels: Sequence[int],
    *,
    hours_per_period: int = 24,
) -> SyntheticalMeanTypicalDays:
    """Synthetic mean typical days for a fixed label vector (e.g. LS partition)."""
    unstacked = unstack_df(hourly_df, hours_per_period)
    return _synthetical_mean_typical_days(unstacked, np.asarray(labels, dtype=int))


def cluster_to_mapping_by_tsam(
    hourly_df: pd.DataFrame,
    n_clusters: int,
    method: ClusterMethod,
    *,
    hours_per_period: int = 24,
) -> tuple[list[MappingPair], np.ndarray]:
    """
    Cluster with k-medoids or Ward; return mapping and typical original-day indices.

    Parameters
    ----------
    hourly_df
        All series used for clustering (VRES + demand), total_timesteps x num_series.
    n_clusters
        Number of typical periods K.
    method
        ``k_medoids`` (KMeans partition + medoid per cluster, sum of squared
        Euclidean distances) or ``hierarchical`` (Ward + medoid per cluster).
        For k-means use ``kmeans_typical_days`` instead.
    hours_per_period
        Usually 24.

    Returns
    -------
    mapping
        ``(original_period, typical_period)`` for each calendar day.
    typical_period_ids
        Length K; ``typical_period_ids[k]`` is the original calendar day index
        chosen as medoid for cluster ``k``.
    """
    X = period_features(hourly_df, hours_per_period)
    n_periods = X.shape[0]
    k = min(int(n_clusters), n_periods)
    if k < 1:
        raise ValueError("n_clusters must be >= 1.")

    if method == "k_means":
        raise ValueError("k_means uses synthetic means; call kmeans_typical_days instead.")
    if method == "k_medoids":
        labels = _kmeans_labels(X, k)
        typical_ids = _typical_ids(X, labels, k)
    elif method == "hierarchical":
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        typical_ids = _typical_ids(X, labels, k)
    else:
        raise ValueError(f"method must be k_means, k_medoids, or hierarchical; got {method!r}.")

    mapping = [(o, int(typical_ids[labels[o]])) for o in range(n_periods)]
    return mapping, typical_ids


def cluster_and_aggregate(
    hourly_df: pd.DataFrame,
    n_clusters: int,
    method: ClusterMethod,
    *,
    hours_per_period: int = 24,
) -> tuple[list[MappingPair], np.ndarray, pd.DataFrame]:
    """
    Cluster (medoid methods) for the aggregated LP.

    Returns ``mapping`` and ``typical_period_ids`` for ``build_and_solve_aggregated_medoid``.
    The third return value is a stitched hourly table via ``aggregate_df``, which is slow and thus
    not in use for complex algorithms.
    """
    from clustering.aggregate import aggregate_df

    if method == "k_means":
        raise ValueError("use kmeans_typical_days + aggregate_df_mean for k-means.")

    mapping, typical_period_ids = cluster_to_mapping_by_tsam( #mapping f from kmedodis or hierarchical
        hourly_df,
        n_clusters,
        method,
        hours_per_period=hours_per_period,
    )
    aggregated = aggregate_df(hourly_df, hours_per_period, mapping)
    return mapping, typical_period_ids, aggregated

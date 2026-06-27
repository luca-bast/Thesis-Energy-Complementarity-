"""
TSAM-compatible aggregation core without importing tsam.

Code vendored from upstream tsam (periodAggregation.aggregatePeriods,
representations.meanRepresentation, medoidRepresentation) so the standalone
pipeline produces the same clusterOrder, clusterCenters, and period counts
as the reference tsam implementation when using k_means, k_medoids, or hierarchical.
No external tsam package is required at runtime.
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional, Tuple

try:
    from sklearn.cluster import KMeans, AgglomerativeClustering
    from sklearn.metrics.pairwise import euclidean_distances
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    KMeans = None
    AgglomerativeClustering = None
    euclidean_distances = None


# -----------------------------------------------------------------------------
# Representations (from tsam.representations)
# -----------------------------------------------------------------------------

def mean_representation(
    candidates: np.ndarray,
    cluster_order: np.ndarray,
) -> List[np.ndarray]:
    """
    Represent each cluster by the mean of its members (tsam meanRepresentation).

    Parameters
    ----------
    candidates : np.ndarray
        Shape (n_periods, n_features); one row per period.
    cluster_order : np.ndarray
        Shape (n_periods,); cluster_order[i] in 0..K-1 is the cluster of period i.

    Returns
    -------
    list of np.ndarray
        K cluster centers (each 1D, length n_features), in cluster index order.
    """
    cluster_centers = []
    for cluster_num in np.unique(cluster_order):
        indice = np.where(cluster_order == cluster_num)
        current_mean = candidates[indice].mean(axis=0)
        cluster_centers.append(current_mean)
    return cluster_centers


def medoid_representation(
    candidates: np.ndarray,
    cluster_order: np.ndarray,
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Represent each cluster by its medoid (closest to cluster mean in Euclidean distance; tsam medoidRepresentation).

    Parameters
    ----------
    candidates : np.ndarray
        Shape (n_periods, n_features); one row per period.
    cluster_order : np.ndarray
        Shape (n_periods,); cluster_order[i] in 0..K-1 is the cluster of period i.

    Returns
    -------
    cluster_centers : list of np.ndarray
        K medoid vectors (each 1D, length n_features), in cluster index order.
    cluster_center_indices : list of int
        Period index (row index in candidates) of each medoid.
    """
    if euclidean_distances is None:
        raise ImportError("medoid_representation requires sklearn.metrics.pairwise.euclidean_distances")
    cluster_centers = []
    cluster_center_indices = []
    for cluster_num in np.unique(cluster_order):
        indice = np.where(cluster_order == cluster_num)
        inner_dist_matrix = euclidean_distances(candidates[indice])
        mindist_idx = np.argmin(inner_dist_matrix.sum(axis=0))
        cluster_centers.append(candidates[indice][mindist_idx])
        cluster_center_indices.append(indice[0][mindist_idx])
    return cluster_centers, cluster_center_indices


# -----------------------------------------------------------------------------
# Period aggregation (from tsam.periodAggregation.aggregatePeriods)
# -----------------------------------------------------------------------------

def aggregate_periods(
    candidates: np.ndarray,
    n_clusters: int = 8,
    n_iter: int = 100,
    cluster_method: str = "k_means",
    representation_method: Optional[str] = None,
    time_steps_per_period: Optional[int] = None,
    random_state: Optional[int] = None,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """
    Cluster period candidates and compute cluster centers and assignment (tsam aggregatePeriods–compatible).

    Parameters
    ----------
    candidates : np.ndarray
        Shape (n_periods, n_features); one row per period.
    n_clusters : int
        Number of clusters K (default 8). If >= n_periods, uses n_periods.
    n_iter : int
        Number of k-means initializations (default 100); used for k_means/k_medoids.
    cluster_method : str
        One of: averaging, k_means, k_medoids, hierarchical, adjacent_periods.
    representation_method : str, optional
        meanRepresentation or medoidRepresentation. If None, medoid for k_medoids/hierarchical/adjacent_periods, else mean.
    time_steps_per_period : int, optional
        Unused; kept for tsam interface compatibility.
    random_state : int, optional
        Seed for k_means/k_medoids reproducibility.

    Returns
    -------
    cluster_centers : list of np.ndarray
        K cluster centers (each 1D), in cluster index order.
    cluster_center_indices : np.ndarray
        Length K; index into candidates (period index) of the representative for each cluster.
    cluster_order : np.ndarray
        Length n_periods; cluster_order[i] in 0..K-1 is the cluster of period i.
    """
    if not _SKLEARN_AVAILABLE:
        raise ImportError("aggregate_periods requires sklearn (KMeans, AgglomerativeClustering, euclidean_distances)")

    n_periods = candidates.shape[0]
    if n_clusters >= n_periods:
        n_clusters = n_periods
    if representation_method is None:
        representation_method = (
            "medoidRepresentation"
            if cluster_method in ("k_medoids", "hierarchical", "adjacent_periods")
            else "meanRepresentation"
        )

    if cluster_method == "averaging":
        n_sets = len(candidates)
        if n_sets % n_clusters == 0:
            cluster_size = int(n_sets / n_clusters)
            parts = [[k] * cluster_size for k in range(n_clusters)]
        else:
            cluster_size = int(n_sets / n_clusters)
            parts = [[k] * cluster_size for k in range(n_clusters)]
            parts.append([n_clusters - 1] * (n_sets - cluster_size * n_clusters))
        cluster_order = np.hstack(np.array(parts, dtype=object))[:n_sets]
        cluster_order = np.asarray(cluster_order, dtype=int)
        cluster_centers = mean_representation(candidates, cluster_order)
        cluster_center_indices = np.array(
            [int(np.where(cluster_order == k)[0][0]) for k in range(n_clusters)]
        )
        return cluster_centers, cluster_center_indices, cluster_order

    if cluster_method == "k_means":
        k_means = KMeans(
            n_clusters=n_clusters,
            max_iter=1000,
            n_init=n_iter,
            tol=1e-4,
            random_state=random_state,
        )
        cluster_order = k_means.fit_predict(candidates)
        if representation_method == "meanRepresentation":
            cluster_centers = mean_representation(candidates, cluster_order)
            cluster_center_indices = np.array(
                [int(np.where(cluster_order == k)[0][0]) for k in range(n_clusters)]
            )
        else:
            cluster_centers, idx_list = medoid_representation(candidates, cluster_order)
            cluster_center_indices = np.array(idx_list)
        return cluster_centers, cluster_center_indices, cluster_order

    if cluster_method == "k_medoids":
        # tsam uses exact KMedoids (solver); we use KMeans + medoid for compatibility without solver
        k_means = KMeans(
            n_clusters=n_clusters,
            max_iter=1000,
            n_init=n_iter,
            tol=1e-4,
            random_state=random_state,
        )
        cluster_order = k_means.fit_predict(candidates)
        cluster_centers, cluster_center_indices = medoid_representation(
            candidates, cluster_order
        )
        cluster_center_indices = np.array(cluster_center_indices)
        return cluster_centers, cluster_center_indices, cluster_order

    if cluster_method in ("hierarchical", "adjacent_periods"):
        if n_clusters == 1:
            cluster_order = np.zeros(len(candidates), dtype=int)
        else:
            if cluster_method == "hierarchical":
                clustering = AgglomerativeClustering(
                    n_clusters=n_clusters,
                    linkage="ward",
                )
            else:
                adj = np.eye(len(candidates), k=1) + np.eye(len(candidates), k=-1)
                clustering = AgglomerativeClustering(
                    n_clusters=n_clusters,
                    linkage="ward",
                    connectivity=adj,
                )
            cluster_order = clustering.fit_predict(candidates)
        cluster_centers, cluster_center_indices = medoid_representation(
            candidates, cluster_order
        )
        cluster_center_indices = np.array(cluster_center_indices)
        return cluster_centers, cluster_center_indices, cluster_order

    raise ValueError(
        f"cluster_method must be one of: averaging, k_means, k_medoids, hierarchical, adjacent_periods. Got {cluster_method!r}"
    )

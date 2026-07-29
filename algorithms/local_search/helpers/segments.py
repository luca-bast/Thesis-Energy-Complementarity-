"""Day segments for regular vs fixed-neighbour local search.

When fixed neighbor LS, use hierarchical algorithm to cluster consecutive days into segments.
All days in a segment (excep typicals, f(k)=k) must take the same typical period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import AgglomerativeClustering

from clustering.tsam import period_features


def _cyclic_chain_connectivity(n_periods: int) -> csr_matrix:
    """Allow Ward merges only between consecutive calendar days (cyclic)."""
    n = int(n_periods)
    rows: list[int] = []
    cols: list[int] = []
    for i in range(n):
        for j in ((i - 1) % n, (i + 1) % n):
            rows.extend([i, j])
            cols.extend([j, i])
    data = np.ones(len(rows), dtype=bool)
    return csr_matrix((data, (rows, cols)), shape=(n, n))


def build_day_segments(
    hourly_df: pd.DataFrame,
    n_periods: int,
    *,
    n_fixed_segments: int | None,
    hours_per_period: int,
) -> list[frozenset[int]]:
    """
    Partition original days ``O``.

    Regular (``n_fixed_segments is None``): singletons ``{o}``.
    Fixed neighbour: cyclic adjacent Ward into ``n_fixed_segments`` consecutive units.
    """
    n = int(n_periods)
    if n < 1:
        raise ValueError("n_periods must be >= 1.")
    if n_fixed_segments is None:
        return [frozenset({o}) for o in range(n)]

    k = min(int(n_fixed_segments), n)
    if k < 1:
        raise ValueError("n_fixed_segments must be >= 1.")
    if k == n:
        return [frozenset({o}) for o in range(n)]

    x = period_features(hourly_df, hours_per_period)
    if x.shape[0] != n:
        raise ValueError(f"period_features rows {x.shape[0]} != n_periods {n}.")
    labels = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward",
        connectivity=_cyclic_chain_connectivity(n),
    ).fit_predict(x)

    segments: list[frozenset[int]] = []
    for label in range(k):
        days = frozenset(int(x) for x in np.flatnonzero(labels == label))
        if days:
            segments.append(days)
    if len(segments) != k:
        raise RuntimeError(f"Expected {k} Ward segments, got {len(segments)}.")
    return segments


def build_swap_units(
    segments: list[frozenset[int]],
    typical_period_ids: list[int],
) -> list[frozenset[int]]:
    """Swap units = segment days with calendar typicals removed (they stay ``f(k)=k``)."""
    typical = {int(k) for k in typical_period_ids}
    units: list[frozenset[int]] = []
    for seg in segments:
        unit = frozenset(o for o in seg if int(o) not in typical)
        if unit:
            units.append(unit)
    return units

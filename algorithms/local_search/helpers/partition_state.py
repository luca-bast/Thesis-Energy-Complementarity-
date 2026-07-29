"""Partition-mean assignment state with incremental cluster means."""

from __future__ import annotations

from typing import Any

import numpy as np


def build_partition_state(
    cache: dict[str, Any],
    assign: list[int],
    k: int,
) -> dict[str, Any]:
    """
    Build cluster sums and means from ``assign`` and cached calendar-day blocks.
    These are essentially "typical days", except they are not part of input data days.
    Returns keys: cache, K, assign, count, sum_cf, sum_demand, mean_cf, mean_demand.
    ``sum_cf`` / ``mean_cf`` have shape ``(n_vres, K, hpp)``.
    """
    n_periods = int(cache["n_periods"])
    K = int(k)
    if len(assign) != n_periods:
        raise ValueError(f"assign length {len(assign)} != n_periods {n_periods}.")
    if K < 1:
        raise ValueError("K must be >= 1.")

    hpp = int(cache["hours_per_period"])
    n_vres = int(cache["n_vres"])
    count = np.zeros(K, dtype=np.int64)
    sum_cf = np.zeros((n_vres, K, hpp), dtype=np.float64)
    sum_demand = np.zeros((K, hpp), dtype=np.float64)
    cf = cache["cf"]
    demand = cache["demand"]

    for o in range(n_periods):
        ki = int(assign[o])
        if ki < 0 or ki >= K:
            raise ValueError(f"assign[{o}]={ki} out of range [0, {K}).")
        count[ki] += 1
        sum_cf[:, ki, :] += cf[:, o, :]
        sum_demand[ki, :] += demand[o, :]

    mean_cf, mean_demand = _means_from_sums(sum_cf, sum_demand, count)
    return {
        "cache": cache,
        "K": K,
        "assign": list(assign),
        "count": count,
        "sum_cf": sum_cf,
        "sum_demand": sum_demand,
        "mean_cf": mean_cf,
        "mean_demand": mean_demand,
    }


def _means_from_sums(
    sum_cf: np.ndarray,
    sum_demand: np.ndarray,
    count: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    K, hpp = sum_demand.shape
    n_vres = int(sum_cf.shape[0])
    mean_cf = np.zeros((n_vres, K, hpp), dtype=np.float64)
    mean_demand = np.zeros((K, hpp), dtype=np.float64)
    for ki in range(K):
        nk = max(int(count[ki]), 1)
        mean_cf[:, ki, :] = sum_cf[:, ki, :] / nk
        mean_demand[ki, :] = sum_demand[ki, :] / nk
    return mean_cf, mean_demand


def _recompute_cluster_means(state: dict[str, Any], k: int) -> None:
    ki = int(k)
    nk = max(int(state["count"][ki]), 1)
    state["mean_cf"][:, ki, :] = state["sum_cf"][:, ki, :] / nk
    state["mean_demand"][ki, :] = state["sum_demand"][ki, :] / nk


def apply_day_move(
    state: dict[str, Any],
    day: int,
    k_new: int,
) -> tuple[int, int, np.ndarray, np.ndarray, tuple[int, int], np.ndarray, np.ndarray]:
    """
    In-place trial move ``day`` to cluster ``k_new``; return revert data.

    Caller must call ``revert_day_move`` after evaluation.
    New synthetical days must be calculated whenever partition is touched eg by 1 swap
    """
    o = int(day)
    k_new = int(k_new)
    k_old = int(state["assign"][o])
    if k_new == k_old:
        return (
            k_old,
            k_new,
            np.zeros(0),
            np.zeros(0),
            (0, 0),
            np.zeros(0),
            np.zeros(0),
        )

    cache = state["cache"]
    saved_sum_cf = np.stack(
        [state["sum_cf"][:, k_old, :].copy(), state["sum_cf"][:, k_new, :].copy()],
        axis=0,
    )
    saved_sum_demand = np.stack(
        [state["sum_demand"][k_old].copy(), state["sum_demand"][k_new].copy()]
    )
    saved_count = int(state["count"][k_old]), int(state["count"][k_new])
    saved_mean_cf = np.stack(
        [state["mean_cf"][:, k_old, :].copy(), state["mean_cf"][:, k_new, :].copy()],
        axis=0,
    )
    saved_mean_demand = np.stack(
        [state["mean_demand"][k_old].copy(), state["mean_demand"][k_new].copy()]
    )

    state["sum_cf"][:, k_old, :] -= cache["cf"][:, o, :]
    state["sum_cf"][:, k_new, :] += cache["cf"][:, o, :]
    state["sum_demand"][k_old, :] -= cache["demand"][o, :]
    state["sum_demand"][k_new, :] += cache["demand"][o, :]
    state["count"][k_old] -= 1
    state["count"][k_new] += 1
    _recompute_cluster_means(state, k_old)
    _recompute_cluster_means(state, k_new)
    state["assign"][o] = k_new

    return (
        k_old,
        k_new,
        saved_sum_cf,
        saved_sum_demand,
        saved_count,
        saved_mean_cf,
        saved_mean_demand,
    )


def revert_day_move(
    state: dict[str, Any],
    day: int,
    k_old: int,
    k_new: int,
    saved_sum_cf: np.ndarray,
    saved_sum_demand: np.ndarray,
    saved_count: tuple[int, int],
    saved_mean_cf: np.ndarray,
    saved_mean_demand: np.ndarray,
) -> None:
    """Restore ``state`` after ``apply_day_move``."""
    if k_old == k_new:
        return
    o = int(day)
    state["sum_cf"][:, k_old, :] = saved_sum_cf[0]
    state["sum_cf"][:, k_new, :] = saved_sum_cf[1]
    state["sum_demand"][k_old, :] = saved_sum_demand[0]
    state["sum_demand"][k_new, :] = saved_sum_demand[1]
    state["count"][k_old] = saved_count[0]
    state["count"][k_new] = saved_count[1]
    state["mean_cf"][:, k_old, :] = saved_mean_cf[0]
    state["mean_cf"][:, k_new, :] = saved_mean_cf[1]
    state["mean_demand"][k_old, :] = saved_mean_demand[0]
    state["mean_demand"][k_new, :] = saved_mean_demand[1]
    state["assign"][o] = k_old


def random_assign(n_periods: int, k: int) -> list[int]:
    """Random partition: one seeded day per cluster (so no empty clusters), then uniform assignment of the rest."""
    if k > n_periods:
        raise ValueError(f"K={k} cannot exceed n_periods={n_periods}.")
    K = int(k)
    n = int(n_periods)
    order = list(range(n))
    np.random.shuffle(order)
    assign = [0] * n
    for ki in range(K):
        assign[order[ki]] = ki
    for o in order[K:]:
        assign[o] = int(np.random.randint(0, K))
    return assign

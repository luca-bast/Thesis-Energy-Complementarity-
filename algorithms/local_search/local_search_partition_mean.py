"""Partition-mean local search: cluster means as representation.

Difference to medoid LS: typicals are now not given in advance, but instead 
computed as mean over partition clusters. 
Heuristic initial is thus k-means, and random initial is a random parition, with exactly K clusters.

Otherwise exact same algoithm.

Does not support fixed neighbors.

Can be much more costly than medoid version, as 
1 typicals must be re computed after each swap as mean depend on partition
2 daily and weekly obj terms must be computed for many more days and weeks because of 1. Medoid swaps
only touch the swapped days and neighboring weekly scores, wheras mean swaps tocuh all days o 
which are in a cluster with any touched day.
"""
from __future__ import annotations
import time
from collections.abc import Mapping, Sequence
from typing import Any
import numpy as np
from algorithms.local_search.helpers.mapping import day_mapping_to_pairs
from algorithms.local_search.helpers.objective import (
    combine_weighted_terms,
    precompute_orig_baselines,
)
from algorithms.local_search.helpers.objective_partition import (
    eval_candidate_objective_partition,
    fill_repr_errors_partition,
)
from algorithms.local_search.helpers.partition_state import (
    apply_day_move,
    build_partition_state,
    random_assign,
    revert_day_move,
)
from clustering.aggregate import MappingPair
from clustering.tsam import kmeans_typical_days, synthetical_from_labels
from metrics.metrics_helper import build_day_cache

def _num_periods(hourly_df, hours_per_period: int) -> int:
    return len(hourly_df) // int(hours_per_period)

def _eval_day_candidate(
    state,
    day: int,
    k_new: int,
    *,
    orig_baseline: dict[str, Any],
    n_periods: int,
    daily_err: np.ndarray,
    weekly_err: np.ndarray,
    global_weight: float,
    daily_weight: float,
    weekly_weight: float,
    worst_m: int | None,
) -> tuple[float, float, list[tuple[int, float]], list[tuple[int, float]]]:
    """Trial: move day to ``k_new``, score objective, revert."""
    saved = apply_day_move(state, day, k_new)
    k_old = int(saved[0])
    try:
        return eval_candidate_objective_partition(
            state,
            day,
            k_old,
            int(k_new),
            orig_baseline,
            n_periods,
            daily_err,
            weekly_err,
            global_weight=global_weight,
            daily_weight=daily_weight,
            weekly_weight=weekly_weight,
            worst_m=worst_m,
        )
    finally:
        revert_day_move(state, day, *saved)

def _local_search_passes(
    state,
    orig_baseline: dict[str, Any],
    *,
    n_periods: int,
    global_weight: float,
    daily_weight: float,
    weekly_weight: float,
    worst_m: int | None,
    verbose: bool,
    initial_errors: tuple[float, np.ndarray, np.ndarray] | None = None,
) -> tuple[Any, float, int, int]:
    """Shuffled passes until a full pass accepts no move.

    For each day in random order: try all other clusters and accept the best
    improving move for that day (best improvement per day).
    """
    if initial_errors is not None:
        g, daily, weekly = initial_errors
    else:
        g, daily, weekly = fill_repr_errors_partition(state, orig_baseline, n_periods)
    current = combine_weighted_terms(
        g,
        daily,
        weekly,
        global_weight=global_weight,
        daily_weight=daily_weight,
        weekly_weight=weekly_weight,
        worst_m=worst_m,
    )
    total_moves = 0
    passes_done = 0
    while True:
        improved_in_pass = 0
        day_order = list(range(n_periods))
        np.random.shuffle(day_order)
        for day in day_order:
            k_cur = int(state["assign"][day])
            if state["count"][k_cur] == 1 and state["K"] > 1:
                continue
            best_obj = current
            best_k = k_cur
            best_g = g
            best_daily_updates: list[tuple[int, float]] = []
            best_weekly_updates: list[tuple[int, float]] = []
            for k_prime in range(state["K"]):
                if k_prime == k_cur:
                    continue
                trial_obj, trial_g, d_up, w_up = _eval_day_candidate(
                    state,
                    day,
                    k_prime,
                    orig_baseline=orig_baseline,
                    n_periods=n_periods,
                    daily_err=daily,
                    weekly_err=weekly,
                    global_weight=global_weight,
                    daily_weight=daily_weight,
                    weekly_weight=weekly_weight,
                    worst_m=worst_m,
                )
                if trial_obj < best_obj - 1e-12:
                    best_obj = trial_obj
                    best_k = k_prime
                    best_g = trial_g
                    best_daily_updates = d_up
                    best_weekly_updates = w_up
            if best_k != k_cur:
                apply_day_move(state, day, best_k)
                g = best_g
                for o, e in best_daily_updates:
                    daily[int(o)] = e
                for c, e in best_weekly_updates:
                    weekly[int(c)] = e
                current = best_obj
                improved_in_pass += 1
                total_moves += 1
        passes_done += 1
        if verbose:
            print(
                f"  pass {passes_done}: objective={current:.6g}, "
                f"moves_in_pass={improved_in_pass}, total_moves={total_moves}"
            )
        if improved_in_pass == 0:
            break
    return state, current, total_moves, passes_done

def local_search_partition_mean_assignment(
    hourly_df,
    capacities: Mapping[str, float],
    k: int,
    metric_name: str,
    metric_param: float | None,
    *,
    scaling_method: str,
    hours_per_period: int,
    global_weight: float,
    daily_weight: float,
    weekly_weight: float,
    use_worst_non_global: int | None,
    n_random_restarts: int,
    n_heuristic_restarts: int,
    verbose: bool = True,
) -> tuple[list[MappingPair], Any, dict[str, Any]]:
    """
    Partition-mean local search: days assigned to K clusters; representation is
    each cluster's mean profile. Returns ``(o → cluster id)`` pairs, synthetic
    mean typicals for the solver, and search meta.
    """
    K = int(k)
    if K < 1:
        raise ValueError("k must be >= 1.")
    hpp = int(hours_per_period)
    n_periods = _num_periods(hourly_df, hpp)
    if verbose:
        print("local_search partition-mean: building day cache...")
    day_cache = build_day_cache(hourly_df, capacities, hours_per_period=hpp)
    if day_cache["n_periods"] != n_periods:
        raise ValueError(
            f"day cache has n_periods={day_cache['n_periods']}, "
            f"expected {n_periods} from hourly_df."
        )
    if verbose:
        print("local_search partition-mean: precomputing original metric baselines...")
    orig_baseline = precompute_orig_baselines(
        day_cache,
        n_periods,
        metric_name,
        metric_param,
        scaling_method=scaling_method,
        daily_weight=daily_weight,
        weekly_weight=weekly_weight,
    )
    restarts: list[tuple[str, list[int]]] = []
    for _ in range(int(n_random_restarts)):
        restarts.append(("random", random_assign(n_periods, K)))
    for _ in range(int(n_heuristic_restarts)):
        labels, _ = kmeans_typical_days(hourly_df, K, hours_per_period=hpp) # k-means to get initial typicals
        restarts.append(("kmeans", [int(x) for x in labels]))
    if not restarts:
        restarts.append(("default", random_assign(n_periods, K)))
    if verbose:
        print(
            f"local_search partition-mean: metric={metric_name!r}, K={K}, "
            f"n_periods={n_periods}, n_restarts={len(restarts)}, passes=until local optimum"
        )
    t0 = time.perf_counter()
    best_state = None
    best_obj = float("inf")
    best_meta: dict[str, Any] = {}
    total_moves = 0
    total_passes = 0
    restart_outcomes: list[dict[str, Any]] = []
    for r_idx, (init_kind, start_assign) in enumerate(restarts):
        state = build_partition_state(day_cache, list(start_assign), K)
        g0, d0, w0 = fill_repr_errors_partition(state, orig_baseline, n_periods)
        start_obj = combine_weighted_terms(
            g0,
            d0,
            w0,
            global_weight=global_weight,
            daily_weight=daily_weight,
            weekly_weight=weekly_weight,
            worst_m=use_worst_non_global,
        )
        if verbose:
            print(
                f"restart {r_idx + 1}/{len(restarts)} ({init_kind}): "
                f"initial objective={start_obj:.6g}"
            )
        state, final_obj, n_moves, n_pass_done = _local_search_passes(
            state,
            orig_baseline,
            n_periods=n_periods,
            global_weight=global_weight,
            daily_weight=daily_weight,
            weekly_weight=weekly_weight,
            worst_m=use_worst_non_global,
            verbose=verbose,
            initial_errors=(g0, d0, w0),
        )
        total_moves += n_moves
        total_passes += n_pass_done
        restart_outcomes.append(
            {
                "restart_index": r_idx,
                "restart_kind": init_kind,
                "initial_objective": float(start_obj),
                "final_objective": float(final_obj),
                "n_swaps_accepted": int(n_moves),
                "n_passes_done": int(n_pass_done),
            }
        )
        if verbose:
            print(
                f"restart {r_idx + 1}/{len(restarts)} ({init_kind}) done: "
                f"objective={final_obj:.6g}, moves={n_moves}, passes={n_pass_done}"
            )
        if final_obj < best_obj - 1e-12:
            best_obj = final_obj
            best_state = state
            best_meta = {
                "best_restart_index": r_idx,
                "best_restart_kind": init_kind,
            }
    if best_state is None:
        raise RuntimeError("partition-mean local search produced no assignment.")
    runtime_s = float(time.perf_counter() - t0)
    best_restart = restart_outcomes[best_meta["best_restart_index"]]
    assign = best_state["assign"]
    mapping = day_mapping_to_pairs(assign)
    synthetic = synthetical_from_labels(hourly_df, assign, hours_per_period=hpp)
    meta: dict[str, Any] = {
        "initial_objective": best_restart["initial_objective"],
        "final_objective": float(best_obj),
        "restart_outcomes": restart_outcomes,
        "n_swaps_accepted": int(total_moves),
        "n_passes_done": int(total_passes),
        "n_restarts": len(restarts),
        "runtime_s": runtime_s,
        "global_weight": float(global_weight),
        "daily_weight": float(daily_weight),
        "weekly_weight": float(weekly_weight),
        "use_worst_non_global": use_worst_non_global,
        "assign": list(assign),
        "mean_cf": best_state["mean_cf"],
        "mean_demand": best_state["mean_demand"],
        **best_meta,
    }
    return mapping, synthetic, meta # returns mapping f and corresponding synthetic typicals for the solver (typical is mean over all days in cluster)

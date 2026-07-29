"""Medoid local search: start with random or heuristic representatnion mapping
and then do 1 swap evaluations: inspect days in random order and per day o, test whether there exist a better typical
k prime with better (lower) metric score than current typical k.
For each o, the best k prime is chosen. 

Options: 
metric evaluation full_capavity vs horizon_demand
nubmer of restarts
initial representation random or from k medoids
weights beta to scale global, daily, weekly objective terms
use m worst: calculate non-global objective terms as mean over worst m days/weeks, not mean over all 
daily/weekly scores (as when use m worst is none)
medoid (this file): uses actual typical days. Mean (local_search_partition_mean.py) uses typical days as 
mean over clusters, kust like k-means.
Fixed neighbors: when not none, do a hierarchical algorithm to cluster original days into segments. All days in a segment 
must be then represented by the same typical. Typicals are excempt from this rule as f(k)=k is enforced

For speedup reasons, metric scores are cached in advance and objective changes after swaps is only computed for 
changed objective terms. Otherwise objective is very costly when using daily and weekly terms, even though most metrics run in ~0.01s


"""
from __future__ import annotations
import time
from collections.abc import Mapping, Sequence
from typing import Any
import numpy as np
from algorithms.local_search.helpers.mapping import (
    apply_typical_self_map,
    apply_unit_swap,
    day_mapping_to_pairs,
    heuristic_day_mapping,
    random_day_mapping,
    revert_unit_swap,
    unit_current_typical,
)
from algorithms.local_search.helpers.objective import (
    combine_weighted_terms,
    eval_candidate_objective,
    fill_repr_errors_map,
    precompute_orig_baselines,
)
from algorithms.local_search.helpers.segments import build_day_segments, build_swap_units
from clustering.aggregate import MappingPair
from metrics.metrics_helper import build_day_cache

def _num_periods(hourly_df, hours_per_period: int) -> int:
    return len(hourly_df) // int(hours_per_period)

def _eval_unit_candidate(
    map_src: list[int],
    unit: frozenset[int],
    k_prime: int,
    *,
    typical_period_ids: list[int],
    orig_baseline: dict[str, Any],
    n_periods: int,
    daily_err: np.ndarray,
    weekly_err: np.ndarray,
    global_weight: float,
    daily_weight: float,
    weekly_weight: float,
    worst_m: int | None,
) -> tuple[float, float, list[tuple[int, float]], list[tuple[int, float]]]:
    """Trial: apply unit swap, score objective, revert.
    Helper for evaluating 1-swaps
    """
    saved = apply_unit_swap(map_src, unit, k_prime, typical_period_ids)
    try:
        return eval_candidate_objective(
            map_src,
            unit,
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
        revert_unit_swap(map_src, saved)

def _local_search_passes(
    map_src: list[int],
    swap_units: list[frozenset[int]],
    typical_period_ids: list[int],
    orig_baseline: dict[str, Any],
    *,
    n_periods: int,
    global_weight: float,
    daily_weight: float,
    weekly_weight: float,
    worst_m: int | None,
    verbose: bool,
    initial_errors: tuple[float, np.ndarray, np.ndarray] | None = None,
) -> tuple[list[int], float, int, int, float, np.ndarray, np.ndarray]:
    """Shuffled passes until a full pass accepts no move (local optimum is found).
    One pass is a check for every original day in the year, whether it can 
    be improved to a better typical day.
    For each swap unit in random order: try all alternative typicals and accept
    the best improving remapping for that unit (best improvement per unit).
    """
    if initial_errors is not None:
        g, daily, weekly = initial_errors
    else:
        g, daily, weekly = fill_repr_errors_map(map_src, orig_baseline, n_periods)
    current = combine_weighted_terms( #starting objective, consisting of cached global, daily, weekly error terms
        g,
        daily,
        weekly,
        global_weight=global_weight,
        daily_weight=daily_weight,
        weekly_weight=weekly_weight,
        worst_m=worst_m,
    )
    total_swaps = 0
    passes_done = 0
    while True:
        improved_in_pass = 0
        unit_order = list(swap_units)
        np.random.shuffle(unit_order) # days inspected in random order
        for unit in unit_order:
            if not unit:
                continue
            k_cur = unit_current_typical(map_src, unit)
            best_obj = current
            best_k = k_cur
            best_g = g
            best_daily_updates: list[tuple[int, float]] = []
            best_weekly_updates: list[tuple[int, float]] = []
            for k_prime in typical_period_ids:
                k_prime = int(k_prime)
                if k_prime == k_cur:
                    continue
                trial_obj, trial_g, d_up, w_up = _eval_unit_candidate( # evaluate obj of trial
                    map_src,
                    unit,
                    k_prime,
                    typical_period_ids=typical_period_ids,
                    orig_baseline=orig_baseline,
                    n_periods=n_periods,
                    daily_err=daily,
                    weekly_err=weekly,
                    global_weight=global_weight,
                    daily_weight=daily_weight,
                    weekly_weight=weekly_weight,
                    worst_m=worst_m,
                )
                if trial_obj < best_obj - 1e-12: # if trial better than current, then set trial to new current
                    best_obj = trial_obj
                    best_k = k_prime
                    best_g = trial_g
                    best_daily_updates = d_up
                    best_weekly_updates = w_up
            if best_k != k_cur:
                apply_unit_swap(map_src, unit, best_k, typical_period_ids)
                g = best_g
                for o, e in best_daily_updates: # update daily error terms for days in unit
                    daily[int(o)] = e
                for c, e in best_weekly_updates: # update weekly error terms for centers touching unit (weekly scores of adjacent days)
                    weekly[int(c)] = e
                current = best_obj
                improved_in_pass += 1
                total_swaps += 1
        passes_done += 1
        if verbose:
            print(
                f"  pass {passes_done}: objective={current:.6g}, "
                f"swaps_in_pass={improved_in_pass}, total_swaps={total_swaps}"
            )
        if improved_in_pass == 0:
            break
    return map_src, current, total_swaps, passes_done, g, daily, weekly

def local_search_medoid_assignment(
    hourly_df,
    capacities: Mapping[str, float],
    typical_period_ids: Sequence[int],
    metric_name: str,
    metric_param: float | None,
    *,
    scaling_method: str,
    hours_per_period: int,
    global_weight: float,
    daily_weight: float,
    weekly_weight: float,
    use_worst_non_global: int | None,
    use_fixed_neighbor: int | None,
    n_random_restarts: int,
    n_heuristic_restarts: int,
    verbose: bool = True,
) -> tuple[list[MappingPair], dict[str, Any]]:
    """
    Medoid local search with given typical days.

    Restarts from random or heuristc (k medoid) maps; each move remaps one swap unit
    and scores the weighted global/daily/weekly objective.
    """
    typical_ids = sorted({int(k) for k in typical_period_ids})
    if not typical_ids:
        raise ValueError("typical_period_ids must be non-empty.")
    hpp = int(hours_per_period)
    n_periods = _num_periods(hourly_df, hpp)
    if verbose:
        print("local_search: building day cache...")
    day_cache = build_day_cache(hourly_df, capacities, hours_per_period=hpp)
    if day_cache["n_periods"] != n_periods:
        raise ValueError(
            f"day cache has n_periods={day_cache['n_periods']}, "
            f"expected {n_periods} from hourly_df."
        )
    if verbose:
        print("local_search: precomputing original metric baselines...")
    orig_baseline = precompute_orig_baselines( # cache original metric objective terms -> obj is later |metric(original)- metric(aggregation)| ..
        day_cache,
        n_periods,
        metric_name,
        metric_param,
        scaling_method=scaling_method,
        daily_weight=daily_weight,
        weekly_weight=weekly_weight,
    )
    segments = build_day_segments( # if fixed neighbors, otherwise trivial pre-clustering {o} for all o
        hourly_df,
        n_periods,
        n_fixed_segments=use_fixed_neighbor,
        hours_per_period=hpp,
    )
    swap_units = build_swap_units(segments, typical_ids) # peel typicals from segments as f(k)=k
    restarts: list[tuple[str, list[int]]] = []
    for _ in range(int(n_random_restarts)):
        restarts.append(
            ("random", random_day_mapping(n_periods, swap_units, typical_ids)) # random restart, only enforce f(k)=k (thereby every typical used at least once)
        )
    if int(n_heuristic_restarts) > 0:
        fixed_units = swap_units if use_fixed_neighbor is not None else None
        for _ in range(int(n_heuristic_restarts)):
            restarts.append(
                (
                    "heuristic",
                    heuristic_day_mapping( # maps each o to nearest typical k by squared euclidean distance. if typical select method is k medoids, then this is equal to k medoids
                        hourly_df,
                        n_periods,
                        typical_ids,
                        hours_per_period=hpp,
                        swap_units=fixed_units,
                    ),
                )
            )
    if not restarts:
        day0 = [int(typical_ids[0])] * n_periods
        apply_typical_self_map(day0, typical_ids)
        restarts.append(("default", day0))
    if verbose:
        print(
            f"local_search medoid: metric={metric_name!r}, K={len(typical_ids)}, "
            f"n_periods={n_periods}, n_swap_units={len(swap_units)}, "
            f"n_restarts={len(restarts)}, passes=until local optimum"
        )
    t0 = time.perf_counter()
    best_mapping: list[int] | None = None
    best_obj = float("inf")
    best_meta: dict[str, Any] = {}
    total_swaps = 0
    total_passes = 0
    restart_outcomes: list[dict[str, Any]] = []
    for r_idx, (init_kind, start_map) in enumerate(restarts):
        day_map = list(start_map)
        g0, d0, w0 = fill_repr_errors_map(day_map, orig_baseline, n_periods) # cache error terms from initial obj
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
        day_map, final_obj, n_swaps, n_pass_done, _, _, _ = _local_search_passes( # ls until local optimum
            day_map,
            swap_units,
            typical_ids,
            orig_baseline,
            n_periods=n_periods,
            global_weight=global_weight,
            daily_weight=daily_weight,
            weekly_weight=weekly_weight,
            worst_m=use_worst_non_global,
            verbose=verbose,
            initial_errors=(g0, d0, w0),
        )
        total_swaps += n_swaps
        total_passes += n_pass_done
        restart_outcomes.append(
            {
                "restart_index": r_idx,
                "restart_kind": init_kind,
                "initial_objective": float(start_obj),
                "final_objective": float(final_obj),
                "n_swaps_accepted": int(n_swaps),
                "n_passes_done": int(n_pass_done),
            }
        )
        if verbose:
            print(
                f"restart {r_idx + 1}/{len(restarts)} ({init_kind}) done: "
                f"objective={final_obj:.6g}, swaps={n_swaps}, passes={n_pass_done}"
            )
        if final_obj < best_obj - 1e-12: # best score over all restarts?
            best_obj = final_obj
            best_mapping = day_map
            best_meta = {
                "best_restart_index": r_idx,
                "best_restart_kind": init_kind,
            }
    if best_mapping is None:
        raise RuntimeError("local search produced no assignment.")
    runtime_s = float(time.perf_counter() - t0)
    best_restart = restart_outcomes[best_meta["best_restart_index"]]
    meta: dict[str, Any] = {
        "initial_objective": best_restart["initial_objective"],
        "final_objective": float(best_obj),
        "restart_outcomes": restart_outcomes,
        "n_swaps_accepted": int(total_swaps),
        "n_passes_done": int(total_passes),
        "n_restarts": len(restarts),
        "n_swap_units": len(swap_units),
        "runtime_s": runtime_s,
        "global_weight": float(global_weight),
        "daily_weight": float(daily_weight),
        "weekly_weight": float(weekly_weight),
        "use_worst_non_global": use_worst_non_global,
        **best_meta,
    }
    return day_mapping_to_pairs(best_mapping), meta # return best mapping f and meta data for accounting etc

"""
Local search for the assignment problem: minimize |metric(original) - metric(aggregation)|.

Uses 1-swap neighborhood, then optional 2-swap phase. 1-swap: for each original day, try
reassigning it to each other typical day; apply the best improving swap. Repeats over days
in order for n_passes. 2-swap (Option A): for each pair (o1, o2), try all (k1, k2) in K×K;
take the best improving move over all pairs and apply it; repeat until no improvement or
n_passes_2swap. Same objective |M_orig - M_agg|.

Initial solution: "random" (each day/segment → random typical) or "from_k_m" (use provided
initial_assignment: k-medoids assignment for medoid runs, k-means partition for partition_mean
runs). Random restarts always use "random"; heuristic restarts use "from_k_m" with the same
initial_assignment. The legacy "all_first" mode is removed.

When given_typical_periods=True, each chosen typical day (period id in typical_period_indices)
always represents itself: after the initial assignment, those days are pinned to their cluster,
and local search never moves them.

Metric: configurable via metric_name (and optional metric_param) so it matches the metric
used to find typical days (e.g. max_storage, efficiency_metric, lp_error, darklull, etc.).
Uses _metric_for_mapping for evaluation.

Local term (beta): for each day/segment d, window = d ± local_window_half. Compare
M_orig_local[d] = metric(original window) vs M_agg_local = metric(aggregated window).
All metrics are normalized by horizon length, so window lengths can differ (e.g. irregular).
Local objective = (1/O) * sum_d |M_orig_local[d] - M_agg_local|. Optional: weight by
window duration (hours) so the local term is duration-weighted rather than per-segment.
"""

from __future__ import annotations

import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from source_code.aggregation.clustering_core import run_with_horizon_balance_if_needed
from source_code.aggregation.helpers.helpers_runtime import SeedStream


def _mean_topk_worst_per_day_scores(per_day_err: np.ndarray, k_worst: int) -> float:
    """Mean of the K largest per-day scores. Ties: smaller day index is treated as worse (selected first)."""
    e = np.asarray(per_day_err, dtype=np.float64).reshape(-1)
    O = int(e.shape[0])
    if O == 0:
        return 0.0
    k = int(k_worst)
    if k < 1:
        raise ValueError("use_worst_local_superlocal_scores must be a positive integer when not None")
    k_eff = min(k, O)
    day_ix = np.arange(O, dtype=np.int64)
    perm = np.lexsort((day_ix, -e))
    pick = perm[:k_eff]
    return float(np.sum(e[pick])) / float(k_eff)


def _aggregate_per_day_errors_for_objective(
    per_day_err: np.ndarray,
    use_worst_local_superlocal_scores: Optional[int],
) -> float:
    """Arithmetic mean over all days, or mean of the K worst days when ``use_worst_*`` is set."""
    e = np.asarray(per_day_err, dtype=np.float64).reshape(-1)
    O = int(e.shape[0])
    if O == 0:
        return 0.0
    if use_worst_local_superlocal_scores is None:
        return float(np.mean(e))
    return _mean_topk_worst_per_day_scores(e, int(use_worst_local_superlocal_scores))


def _irregular_segment_window_indices(
    center: int,
    O: int,
    segment_lengths: List[int],
    half_window_days: int,
    *,
    circular: bool = True,
) -> List[int]:
    """
    Segment indices around ``center`` covering at least ``half_window_days``×24 hours
    backward and forward, using whole segments only (ceiling in hours, no splitting).

    Returned indices are in chronological order along the horizon (with year wrap when circular).
    """
    if O <= 0:
        return []
    center = int(center) % O
    target_hours = max(1, int(half_window_days)) * 24
    lens = [max(1, int(segment_lengths[i])) for i in range(O)]

    left: List[int] = []
    hours_back = 0
    i = (center - 1) % O
    steps = 0
    while hours_back < target_hours and steps < O:
        if i == center:
            break
        if not circular and i > center:
            break
        left.append(i)
        hours_back += lens[i]
        i = (i - 1) % O
        steps += 1

    right: List[int] = []
    hours_fwd = 0
    i = (center + 1) % O
    steps = 0
    while hours_fwd < target_hours and steps < O:
        if i == center:
            break
        if not circular and i < center:
            break
        right.append(i)
        hours_fwd += lens[i]
        i = (i + 1) % O
        steps += 1

    win_set = set(list(reversed(left)) + [center] + right)
    if not win_set:
        return [center]
    start = (center - len(left)) % O
    ordered: List[int] = []
    i = start
    for _ in range(O):
        if i in win_set and i not in ordered:
            ordered.append(i)
        i = (i + 1) % O
        if len(ordered) == len(win_set):
            break
    return ordered if ordered else [center]


_OBJECTIVE_PARTIAL_KEYS = (
    "objective_partial_global_err",
    "objective_partial_local_mean_err",
    "objective_partial_superlocal_mean_err",
    "objective_partial_global_weighted",
    "objective_partial_local_weighted",
    "objective_partial_superlocal_weighted",
    "objective_weights_normalized",
)


def _objective_partial_bundle(
    *,
    local_alpha: float,
    local_beta: float,
    local_gamma: float,
    global_err: float,
    local_mean_err: Optional[float],
    super_mean_err: Optional[float],
) -> Dict[str, Any]:
    """Unweighted and weighted partials for the local-search objective (weights already normalized)."""
    return {
        "objective_partial_global_err": float(global_err),
        "objective_partial_local_mean_err": None if local_mean_err is None else float(local_mean_err),
        "objective_partial_superlocal_mean_err": None if super_mean_err is None else float(super_mean_err),
        "objective_partial_global_weighted": float(local_alpha) * float(global_err),
        "objective_partial_local_weighted": 0.0
        if local_mean_err is None
        else float(local_beta) * float(local_mean_err),
        "objective_partial_superlocal_weighted": 0.0
        if super_mean_err is None
        else float(local_gamma) * float(super_mean_err),
        "objective_weights_normalized": {
            "local_alpha": float(local_alpha),
            "local_beta": float(local_beta),
            "local_gamma": float(local_gamma),
        },
    }


def _run_restart_strategy(
    *,
    run_once: Callable[[str, Optional[int]], Tuple[Dict[int, int], float, Dict[str, Any]]],
    initial_solution: str,
    random_seed: Optional[int],
    randomized_restarts: bool,
    n_restarts: int,
    n_random_restarts: int,
    n_heuristic_restarts: int,
    has_heuristic_initial: bool,
    verbose: bool,
    verbose_prefix: str,
) -> Tuple[Dict[int, int], float, Dict[str, Any]]:
    if randomized_restarts:
        n_random = max(1, n_restarts)
        best_mapping, best_obj, best_info = {}, float("inf"), None
        restart_outcomes: List[Dict[str, Any]] = []
        seed_stream = SeedStream(random_seed)
        for restart in range(n_random):
            seed = seed_stream.next_seed()
            m, o, i = run_once("random", seed)
            restart_outcomes.append(
                _restart_outcome_entry(
                    restart_type="random",
                    restart_index=restart + 1,
                    objective_value=o,
                    info=i if isinstance(i, dict) else None,
                )
            )
            if o < best_obj:
                best_mapping, best_obj, best_info = m, o, dict(i if isinstance(i, dict) else {})
        if best_info is None:
            best_info = {"error": "no restarts evaluated"}
        elif isinstance(best_info, dict):
            best_info["n_restarts"] = n_random
            best_info["n_random_restarts"] = n_random
            best_info["n_heuristic_restarts"] = 0
            best_info["restart_outcomes"] = restart_outcomes
        return best_mapping, best_obj, best_info

    n_rand = int(n_random_restarts)
    n_heur = int(n_heuristic_restarts)
    if n_rand > 0 or (n_heur > 0 and has_heuristic_initial):
        best_mapping, best_obj, best_info = {}, float("inf"), None
        total_restarts = 0
        restart_outcomes = []
        seed_stream = SeedStream(random_seed)
        for restart in range(n_rand):
            seed = seed_stream.next_seed()
            m, o, i = run_once("random", seed)
            total_restarts += 1
            restart_outcomes.append(
                _restart_outcome_entry(
                    restart_type="random",
                    restart_index=restart + 1,
                    objective_value=o,
                    info=i if isinstance(i, dict) else None,
                )
            )
            if o < best_obj:
                best_mapping, best_obj, best_info = m, o, dict(i if isinstance(i, dict) else {})
            if verbose:
                print(f"  {verbose_prefix} LS restart {restart + 1}/{n_rand} (random)")
        if n_heur > 0 and has_heuristic_initial:
            for restart in range(n_heur):
                seed = seed_stream.next_seed()
                m, o, i = run_once("from_k_m", seed)
                total_restarts += 1
                restart_outcomes.append(
                    _restart_outcome_entry(
                        restart_type="heuristic",
                        restart_index=restart + 1,
                        objective_value=o,
                        info=i if isinstance(i, dict) else None,
                    )
                )
                if o < best_obj:
                    best_mapping, best_obj, best_info = m, o, dict(i if isinstance(i, dict) else {})
                if verbose:
                    print(f"  {verbose_prefix} LS restart {restart + 1}/{n_heur} (heuristic)")
        if best_info is None:
            best_info = {"error": "no restarts evaluated"}
        if isinstance(best_info, dict):
            best_info["n_restarts"] = total_restarts
            best_info["n_random_restarts"] = n_rand
            best_info["n_heuristic_restarts"] = n_heur
            best_info["restart_outcomes"] = restart_outcomes
        return best_mapping, best_obj, best_info

    return run_once(initial_solution, random_seed)


def _restart_outcome_entry(
    *,
    restart_type: str,
    restart_index: int,
    objective_value: float,
    info: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    info_dict = info if isinstance(info, dict) else {}
    base: Dict[str, Any] = {
        "restart_type": restart_type,
        "restart_index": restart_index,
        "initial_objective": info_dict.get("initial_objective"),
        "final_objective": info_dict.get("final_objective", objective_value),
        # Per-restart wall-clock runtime for this specific local-search attempt.
        "algorithm_time_s": info_dict.get("algorithm_time_s"),
        "n_evals": info_dict.get("n_evals"),
        "n_metric_evals": info_dict.get("n_metric_evals"),
        "n_accepted_moves": info_dict.get("n_swaps"),
        # Local optimum trace: how long (in passes) and what happened per pass.
        "n_passes_done": info_dict.get("n_passes_done"),
        "n_passes_2swap_done": info_dict.get("n_passes_2swap_done"),
        "n_passes_3day_done": info_dict.get("n_passes_3day_done"),
        "n_passes_total_done": info_dict.get("n_passes_total_done"),
        "accepted_swaps_per_pass": info_dict.get("accepted_swaps_per_pass"),
        "random_init_attempts": info_dict.get("random_init_attempts"),
    }
    for k in _OBJECTIVE_PARTIAL_KEYS:
        if k in info_dict:
            base[k] = info_dict[k]
    return base


def _enforce_typicals_represent_themselves(
    assign: np.ndarray,
    original_period_ids: List[int],
    typical_period_indices: Optional[List[int]],
) -> np.ndarray:
    """
    Enforce: if a period is chosen as a typical period, it must represent itself.

    Returns a boolean mask (length O) marking those typical periods as frozen (must not move).
    """
    O = len(original_period_ids)
    frozen = np.zeros(O, dtype=bool)
    if not typical_period_indices:
        return frozen
    pid_to_o = {pid: i for i, pid in enumerate(original_period_ids)}
    for k, tp_id in enumerate(typical_period_indices):
        o = pid_to_o.get(tp_id)
        if o is None:
            # Typical ids should normally be a subset of original_period_ids.
            continue
        assign[o] = int(k)
        frozen[o] = True
    return frozen


def _assign_to_mapping(
    assign: np.ndarray,
    original_period_ids: List[int],
    typical_period_indices: List[int],
) -> Dict[int, int]:
    """Convert assign[o] = typical_index (0..K-1) to mapping[period_id] = typical_period_id."""
    return {
        original_period_ids[o]: typical_period_indices[int(assign[o])]
        for o in range(len(assign))
    }


def _mean_profiles_from_assign(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    original_period_ids: List[int],
    assign: np.ndarray,
    K: int,
    vres_names: List[str],
) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, np.ndarray]]:
    """
    Build effective periods_data and demands_data where each period gets its cluster mean.
    Used when given_typical_periods=False: typical = mean over partition.
    Returns (periods_data_effective, demands_data_effective) keyed by original period_id.
    """
    O = len(original_period_ids)
    sum_vres: Dict[int, Dict[str, Optional[np.ndarray]]] = {
        k: {n: None for n in vres_names} for k in range(K)
    }
    sum_demand: Dict[int, Optional[np.ndarray]] = {k: None for k in range(K)}
    count: Dict[int, int] = {k: 0 for k in range(K)}
    for o in range(O):
        k = int(assign[o])
        pid = original_period_ids[o]
        count[k] += 1
        for vres_name in vres_names:
            arr = periods_data[pid][vres_name].astype(np.float64)
            if sum_vres[k][vres_name] is None:
                sum_vres[k][vres_name] = arr.copy()
            else:
                sum_vres[k][vres_name] = sum_vres[k][vres_name] + arr
        darr = demands_data[pid].astype(np.float64)
        if sum_demand[k] is None:
            sum_demand[k] = darr.copy()
        else:
            sum_demand[k] = sum_demand[k] + darr
    mean_vres: Dict[int, Dict[str, np.ndarray]] = {}
    mean_demand: Dict[int, np.ndarray] = {}
    for k in range(K):
        # If a cluster is empty (count[k] == 0), fall back to zero profiles so code never
        # divides None / nk. In normal operation the search logic prevents empty clusters.
        if count[k] == 0:
            pid0 = original_period_ids[0]
            mean_vres[k] = {
                n: np.zeros_like(periods_data[pid0][n].astype(np.float64)) for n in vres_names
            }
            mean_demand[k] = np.zeros_like(demands_data[pid0].astype(np.float64))
            continue
        nk = max(count[k], 1)
        mean_vres[k] = {n: sum_vres[k][n] / nk for n in vres_names}
        mean_demand[k] = sum_demand[k] / nk if sum_demand[k] is not None else np.zeros(1)
    periods_data_eff: Dict[int, Dict[str, np.ndarray]] = {}
    demands_data_eff: Dict[int, np.ndarray] = {}
    for o in range(O):
        pid = original_period_ids[o]
        k = int(assign[o])
        periods_data_eff[pid] = {n: mean_vres[k][n].copy() for n in vres_names}
        demands_data_eff[pid] = mean_demand[k].copy()
    return periods_data_eff, demands_data_eff


def _representative_period_ids_from_assign(
    assign: np.ndarray,
    original_period_ids: List[int],
    K: int,
) -> List[int]:
    """One representative period_id per cluster (first in order). Used when given_typical_periods=False."""
    out: List[int] = []
    for k in range(K):
        for o in range(len(assign)):
            if assign[o] == k:
                out.append(original_period_ids[o])
                break
        else:
            out.append(original_period_ids[0])  # fallback if cluster empty (should not happen)
    return out


def _build_partition_mean_state_regular(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    original_period_ids: List[int],
    assign: np.ndarray,
    K: int,
    vres_names: List[str],
) -> Dict[str, Any]:
    """
    Build incremental state for regular partition-mean local search: running sums/counts
    per cluster, current means, effective period data, and cluster_to_o (list of period
    indices per cluster). Caller can use this to evaluate candidates by updating only
    two clusters' means in eff and calling the metric.
    """
    O = len(original_period_ids)
    sum_vres: Dict[int, Dict[str, Optional[np.ndarray]]] = {
        k: {n: None for n in vres_names} for k in range(K)
    }
    sum_demand: Dict[int, Optional[np.ndarray]] = {k: None for k in range(K)}
    count: Dict[int, int] = {k: 0 for k in range(K)}
    cluster_to_o: List[List[int]] = [[] for _ in range(K)]
    for o in range(O):
        k = int(assign[o])
        pid = original_period_ids[o]
        count[k] += 1
        cluster_to_o[k].append(o)
        for vres_name in vres_names:
            arr = periods_data[pid][vres_name].astype(np.float64)
            if sum_vres[k][vres_name] is None:
                sum_vres[k][vres_name] = arr.copy()
            else:
                sum_vres[k][vres_name] = sum_vres[k][vres_name] + arr
        darr = demands_data[pid].astype(np.float64)
        if sum_demand[k] is None:
            sum_demand[k] = darr.copy()
        else:
            sum_demand[k] = sum_demand[k] + darr
    mean_vres: Dict[int, Dict[str, np.ndarray]] = {}
    mean_demand: Dict[int, np.ndarray] = {}
    for k in range(K):
        nk = max(count[k], 1)
        mean_vres[k] = {n: sum_vres[k][n] / nk for n in vres_names}
        mean_demand[k] = sum_demand[k] / nk if sum_demand[k] is not None else np.zeros(1)
    periods_data_eff: Dict[int, Dict[str, np.ndarray]] = {}
    demands_data_eff: Dict[int, np.ndarray] = {}
    for o in range(O):
        pid = original_period_ids[o]
        k = int(assign[o])
        periods_data_eff[pid] = {n: mean_vres[k][n].copy() for n in vres_names}
        demands_data_eff[pid] = mean_demand[k].copy()
    return {
        "sum_vres": sum_vres,
        "sum_demand": sum_demand,
        "count": count,
        "mean_vres": mean_vres,
        "mean_demand": mean_demand,
        "periods_data_eff": periods_data_eff,
        "demands_data_eff": demands_data_eff,
        "cluster_to_o": cluster_to_o,
    }


def _apply_trial_regular_partition_mean(
    state: Dict[str, Any],
    o: int,
    k_new: int,
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    original_period_ids: List[int],
    vres_names: List[str],
) -> int:
    """
    Temporarily set state["periods_data_eff"] and state["demands_data_eff"] to the
    trial means for moving period o to cluster k_new. Does not change sum/count/assign.
    Returns k_old (cluster o currently belongs to). Caller must call
    _restore_eff_regular_partition_mean(state, k_old, k_new, ...) when done.
    """
    K = len(state["count"])
    cluster_to_o = state["cluster_to_o"]
    k_old = next(k for k in range(K) if o in cluster_to_o[k])
    if k_new == k_old:
        return k_old
    sum_vres = state["sum_vres"]
    sum_demand = state["sum_demand"]
    count = state["count"]
    pid_o = original_period_ids[o]
    data_vres_o = {n: periods_data[pid_o][n].astype(np.float64) for n in vres_names}
    data_demand_o = demands_data[pid_o].astype(np.float64)
    count_old = count[k_old] - 1
    count_new = count[k_new] + 1
    sum_vres_old = {n: sum_vres[k_old][n] - data_vres_o[n] for n in vres_names}
    sum_demand_old = sum_demand[k_old] - data_demand_o
    sum_vres_new = {n: sum_vres[k_new][n] + data_vres_o[n] for n in vres_names}
    sum_demand_new = sum_demand[k_new] + data_demand_o
    nk_old = max(count_old, 1)
    nk_new = max(count_new, 1)
    mean_vres_old = {n: sum_vres_old[n] / nk_old for n in vres_names}
    mean_demand_old = sum_demand_old / nk_old
    mean_vres_new = {n: sum_vres_new[n] / nk_new for n in vres_names}
    mean_demand_new = sum_demand_new / nk_new
    periods_data_eff = state["periods_data_eff"]
    demands_data_eff = state["demands_data_eff"]
    for o_prime in cluster_to_o[k_old]:
        pid = original_period_ids[o_prime]
        if o_prime == o:
            for n in vres_names:
                periods_data_eff[pid][n][:] = mean_vres_new[n]
            demands_data_eff[pid][:] = mean_demand_new
        else:
            for n in vres_names:
                periods_data_eff[pid][n][:] = mean_vres_old[n]
            demands_data_eff[pid][:] = mean_demand_old
    for o_prime in cluster_to_o[k_new]:
        pid = original_period_ids[o_prime]
        for n in vres_names:
            periods_data_eff[pid][n][:] = mean_vres_new[n]
        demands_data_eff[pid][:] = mean_demand_new
    return k_old


def _restore_eff_regular_partition_mean(
    state: Dict[str, Any],
    k_old: int,
    k_new: int,
    original_period_ids: List[int],
    vres_names: List[str],
) -> None:
    """Restore state["periods_data_eff"] and state["demands_data_eff"] from current means."""
    if k_new == k_old:
        return
    cluster_to_o = state["cluster_to_o"]
    mean_vres = state["mean_vres"]
    mean_demand = state["mean_demand"]
    periods_data_eff = state["periods_data_eff"]
    demands_data_eff = state["demands_data_eff"]
    for o_prime in cluster_to_o[k_old]:
        pid = original_period_ids[o_prime]
        for n in vres_names:
            periods_data_eff[pid][n][:] = mean_vres[k_old][n]
        demands_data_eff[pid][:] = mean_demand[k_old]
    for o_prime in cluster_to_o[k_new]:
        pid = original_period_ids[o_prime]
        for n in vres_names:
            periods_data_eff[pid][n][:] = mean_vres[k_new][n]
        demands_data_eff[pid][:] = mean_demand[k_new]


def _eval_candidate_regular_partition_mean(
    state: Dict[str, Any],
    o: int,
    k_new: int,
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    original_period_ids: List[int],
    vres_names: List[str],
    metric_function: Any,
    scaling_method: str,
    vres_scales: Optional[Dict[int, Dict[str, float]]],
    M_orig: float,
) -> float:
    """
    Evaluate 1-swap candidate (period o -> cluster k_new) using incremental state.
    Temporarily updates only the two clusters' entries in state["periods_data_eff"] and
    state["demands_data_eff"], calls _metric_for_mapping, then restores. Returns
    |M_orig - M_agg| (global part of objective).
    """
    from source_code.aggregation.clustering_core import _metric_for_mapping

    k_old = _apply_trial_regular_partition_mean(
        state, o, k_new, periods_data, demands_data, original_period_ids, vres_names
    )
    if k_new == k_old:
        return float("inf")
    mapping_identity = {p: p for p in original_period_ids}
    M_agg = _metric_for_mapping(
        state["periods_data_eff"],
        state["demands_data_eff"],
        mapping_identity,
        metric_function,
        vres_names,
        scaling_method,
        "full_connectivity",
        vres_scales,
    )
    _restore_eff_regular_partition_mean(state, k_old, k_new, original_period_ids, vres_names)
    return abs(M_orig - M_agg)


def _apply_move_regular_partition_mean(
    state: Dict[str, Any],
    assign: np.ndarray,
    o: int,
    k_old: int,
    k_new: int,
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    original_period_ids: List[int],
    K: int,
    vres_names: List[str],
) -> None:
    """Update incremental state after accepting move (period o from k_old -> k_new). Caller must set assign[o]=k_new."""
    pid_o = original_period_ids[o]
    data_vres_o = {n: periods_data[pid_o][n].astype(np.float64) for n in vres_names}
    data_demand_o = demands_data[pid_o].astype(np.float64)
    state["sum_vres"][k_old] = {n: state["sum_vres"][k_old][n] - data_vres_o[n] for n in vres_names}
    state["sum_demand"][k_old] = state["sum_demand"][k_old] - data_demand_o
    state["count"][k_old] -= 1
    state["sum_vres"][k_new] = {n: state["sum_vres"][k_new][n] + data_vres_o[n] for n in vres_names}
    state["sum_demand"][k_new] = state["sum_demand"][k_new] + data_demand_o
    state["count"][k_new] += 1
    state["cluster_to_o"][k_old].remove(o)
    state["cluster_to_o"][k_new].append(o)
    nk_old = max(state["count"][k_old], 1)
    nk_new = max(state["count"][k_new], 1)
    state["mean_vres"][k_old] = {n: state["sum_vres"][k_old][n] / nk_old for n in vres_names}
    state["mean_demand"][k_old] = state["sum_demand"][k_old] / nk_old
    state["mean_vres"][k_new] = {n: state["sum_vres"][k_new][n] / nk_new for n in vres_names}
    state["mean_demand"][k_new] = state["sum_demand"][k_new] / nk_new
    periods_data_eff = state["periods_data_eff"]
    demands_data_eff = state["demands_data_eff"]
    for o_prime in state["cluster_to_o"][k_old]:
        pid = original_period_ids[o_prime]
        for n in vres_names:
            periods_data_eff[pid][n][:] = state["mean_vres"][k_old][n]
        demands_data_eff[pid][:] = state["mean_demand"][k_old]
    for o_prime in state["cluster_to_o"][k_new]:
        pid = original_period_ids[o_prime]
        for n in vres_names:
            periods_data_eff[pid][n][:] = state["mean_vres"][k_new][n]
        demands_data_eff[pid][:] = state["mean_demand"][k_new]




def run_local_search_assignment(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    original_period_ids: List[int],
    vres_names: List[str],
    typical_period_indices: Optional[List[int]] = None,
    scaling_method: str = "full_capacity",
    vres_scales: Optional[Dict[int, Dict[str, float]]] = None,
    metric_name: Optional[str] = None,
    metric_param: Optional[float] = None,
    initial_solution: str = "random",
    n_passes: int = 20,
    n_passes_2swap: int = 1,
    n_passes_3day: int = 3,
    use_local_metric: bool = True,
    local_window_half: int = 7,
    local_alpha: float = 1.0,
    local_beta: float = 1.0,
    local_gamma: float = 1.0,
    use_worst_local_superlocal_scores: Optional[int] = None,
    random_seed: Optional[int] = None,
    verbose: bool = False,
    randomized_restarts: bool = False,
    n_restarts: int = 5,
    n_random_restarts: int = 0,
    n_heuristic_restarts: int = 0,
    randomize_day_order: bool = True,
    irregular: bool = False,
    segment_lengths: Optional[List[int]] = None,
    typical_period_lengths: Optional[List[int]] = None,
    given_typical_periods: bool = True,
    no_typical_periods: Optional[int] = None,
    initial_assignment: Optional[np.ndarray] = None,
    estimation_deviation_perc: Optional[float] = None,
    vres_max_capacity_by_name: Optional[Dict[str, float]] = None,
    metric_series_extension: Optional[str] = None,
    demand_columns_for_metric: Optional[List[str]] = None,
) -> Tuple[Dict[int, int], float, Dict[str, Any]]:
    """
    Local-search assignment minimizing |M_orig - M_agg|.

    Supports regular and irregular horizons, fixed-typical and partition-mean variants, and
    optional local/super-local objective terms. The solver starts from `random` or `from_k_m`
    (k-means/k-medoids seed via `initial_assignment`), then applies 1-swap with optional
    2-swap/3-day phases.

    Restart behavior:
    - preferred: `n_random_restarts` and `n_heuristic_restarts`
    - legacy compatibility: `randomized_restarts` / `n_restarts`

    Returns `(mapping, objective, info)` where `mapping` maps original period IDs to selected
    typical IDs (or cluster labels for partition-mean), and `info` contains evaluation/swap
    counts, objective diagnostics, timing, and restart outcomes.
    """
    from source_code.aggregation.clustering_core import (
        _metric_for_mapping,
        _metric_for_window,
        _metric_for_mapping_irregular,
        _metric_for_window_irregular,
        _scale_vres,
        build_irregular_scaled_cache,
        horizon_balance_weight_context,
    )
    from source_code.aggregation.helpers.metric_series_extension import (
        resolve_wrapped_metric_function_for_local_search,
    )
    t_algo0 = time.perf_counter()

    metric_name_use = (metric_name or "max_storage").strip().lower()
    metric_function = resolve_wrapped_metric_function_for_local_search(
        metric_name_use,
        metric_param,
        metric_series_extension,
        vres_names,
        demand_columns_for_metric,
    )
    O = len(original_period_ids)
    if given_typical_periods:
        if typical_period_indices is None or len(typical_period_indices) == 0:
            return {}, float("inf"), {"error": "given_typical_periods=True requires non-empty typical_period_indices"}
        K = len(typical_period_indices)
    else:
        if no_typical_periods is None or no_typical_periods < 1:
            return {}, float("inf"), {"error": "given_typical_periods=False requires no_typical_periods >= 1"}
        if irregular:
            return {}, float("inf"), {
                "error": (
                    "irregular mode requires given_typical_periods=True with pre-selected calendar typical days; "
                    "partition-mean irregular was removed."
                )
            }
        K = int(no_typical_periods)
        # typical_period_indices remains None; we use partition-mean evaluation and build representatives at the end
    if O == 0 or K == 0:
        return {}, float("inf"), {"error": "empty periods or typicals"}

    # Normalize objective weights once so alpha/beta/gamma behave as weighted-average
    # coefficients rather than absolute scaling multipliers.
    weight_sum = float(local_alpha) + float(local_beta) + float(local_gamma)
    if weight_sum > 0.0:
        local_alpha = float(local_alpha) / weight_sum
        local_beta = float(local_beta) / weight_sum
        local_gamma = float(local_gamma) / weight_sum
    else:
        local_alpha = 1.0 / 3.0
        local_beta = 1.0 / 3.0
        local_gamma = 1.0 / 3.0

    worst_k_opt: Optional[int] = None
    if use_worst_local_superlocal_scores is not None:
        worst_k_opt = int(use_worst_local_superlocal_scores)
        if worst_k_opt < 1:
            return (
                {},
                float("inf"),
                {"error": "use_worst_local_superlocal_scores must be a positive integer when not None"},
            )

    # Global supply/demand deviation constraint (regular or irregular medoid-based assignment).
    use_dev_constraint = (
        estimation_deviation_perc is not None
        and estimation_deviation_perc >= 0
        and given_typical_periods
    )
    dev_threshold_base = float(min(1.0, estimation_deviation_perc)) if use_dev_constraint else 0.0
    dev_threshold_eff = dev_threshold_base

    # Precompute original totals and per-typical totals when constraint is active (regular path).
    if use_dev_constraint and not irregular:
        # Total original demand over full horizon (all regions).
        D_orig = 0.0
        for pid in original_period_ids:
            D_orig += float(np.sum(demands_data[pid]))
        # Identify active VRES: positive max capacity AND non-zero time series.
        active_vres: List[str] = []
        S_orig = 0.0
        for vname in vres_names:
            cap_ok = True
            if vres_max_capacity_by_name is not None and vname in vres_max_capacity_by_name:
                try:
                    cap_ok = float(vres_max_capacity_by_name[vname]) > 0
                except (TypeError, ValueError):
                    cap_ok = False
            total_v = 0.0
            for pid in original_period_ids:
                arr = periods_data[pid].get(vname)
                if arr is None:
                    continue
                total_v += float(np.sum(arr))
            if cap_ok and abs(total_v) > 0:
                active_vres.append(vname)
                S_orig += total_v
        # Per-typical totals (demand + supply) based on typical_period_indices.
        typical_totals_demand = np.zeros(K, dtype=np.float64)
        typical_totals_supply = np.zeros(K, dtype=np.float64)
        for k, tp_id in enumerate(typical_period_indices):
            typical_totals_demand[k] = float(np.sum(demands_data[tp_id]))
            s_tot = 0.0
            for vname in active_vres:
                arr = periods_data[tp_id].get(vname)
                if arr is not None:
                    s_tot += float(np.sum(arr))
            typical_totals_supply[k] = s_tot

        def _assignment_deviation(counts: np.ndarray) -> Tuple[float, float]:
            """Return (dev_D, dev_S) for given counts per typical index."""
            D_agg = float(np.dot(counts, typical_totals_demand))
            S_agg = float(np.dot(counts, typical_totals_supply))
            dev_D = 0.0 if D_orig <= 0 else abs(D_agg - D_orig) / D_orig
            dev_S = 0.0 if S_orig <= 0 else abs(S_agg - S_orig) / S_orig
            return dev_D, dev_S

    scaled_cache = None
    cache_self = None
    if irregular:
        if segment_lengths is None or typical_period_lengths is None:
            raise ValueError("irregular=True requires segment_lengths and typical_period_lengths")
        if len(segment_lengths) != O or len(typical_period_lengths) != K:
            raise ValueError(
                f"segment_lengths length must be O={O}, typical_period_lengths length must be K={K}"
            )
        n_passes_2swap = 0
        n_passes_3day = 0
        # Same horizon balance weight as regular mode: single w from full periods_data/demands_data.
        with horizon_balance_weight_context(scaling_method, periods_data, demands_data, list(vres_names)):
            scaled_cache, cache_self = build_irregular_scaled_cache(
                periods_data,
                demands_data,
                original_period_ids,
                typical_period_indices,
                segment_lengths,
                typical_period_lengths,
                vres_names,
                scaling_method,
                vres_scales,
            )

        # Irregular deviation constraint: use dilated (unscaled) series totals from cache.
        if use_dev_constraint:
            # Active VRES: positive capacity AND non-zero time series (over segments).
            active_vres_ir: List[str] = []
            S_orig_ir = 0.0
            for vname in vres_names:
                cap_ok = True
                if vres_max_capacity_by_name is not None and vname in vres_max_capacity_by_name:
                    try:
                        cap_ok = float(vres_max_capacity_by_name[vname]) > 0
                    except (TypeError, ValueError):
                        cap_ok = False
                total_v = 0.0
                for seg_idx in range(O):
                    sv, _ = cache_self[seg_idx]
                    if vname in sv:
                        total_v += float(np.sum(sv[vname]))
                if cap_ok and abs(total_v) > 0:
                    active_vres_ir.append(vname)
                    S_orig_ir += total_v
            D_orig_ir = 0.0
            for seg_idx in range(O):
                _, sd = cache_self[seg_idx]
                D_orig_ir += float(np.sum(sd))
            # Per (segment, typical): total demand and supply of represented series (L_s/L_k scaled).
            dev_cache_demand_ir = np.zeros((O, K), dtype=np.float64)
            dev_cache_supply_ir = np.zeros((O, K), dtype=np.float64)
            for seg_idx in range(O):
                for k in range(K):
                    sv, sd = scaled_cache[seg_idx][k]
                    dev_cache_demand_ir[seg_idx, k] = float(np.sum(sd))
                    s_tot = 0.0
                    for vname in active_vres_ir:
                        if vname in sv:
                            s_tot += float(np.sum(sv[vname]))
                    dev_cache_supply_ir[seg_idx, k] = s_tot

            def _assignment_deviation_irregular(assign_arr: np.ndarray) -> Tuple[float, float]:
                D_agg = 0.0
                S_agg = 0.0
                for s in range(O):
                    k = int(assign_arr[s])
                    D_agg += dev_cache_demand_ir[s, k]
                    S_agg += dev_cache_supply_ir[s, k]
                dev_D = 0.0 if D_orig_ir <= 0 else abs(D_agg - D_orig_ir) / D_orig_ir
                dev_S = 0.0 if S_orig_ir <= 0 else abs(S_agg - S_orig_ir) / S_orig_ir
                return dev_D, dev_S

    # M_orig: metric on full original horizon (identity mapping)
    mapping_identity = {p: p for p in original_period_ids}
    if irregular:
        M_orig = _metric_for_mapping_irregular(
            periods_data,
            demands_data,
            original_period_ids,
            typical_period_indices,
            segment_lengths,
            typical_period_lengths,
            mapping_identity,
            metric_function,
            vres_names,
            scaling_method,
            "full_connectivity",
            vres_scales,
            scaled_cache=scaled_cache,
            cache_self=cache_self,
        )
    else:
        M_orig = _metric_for_mapping(
            periods_data,
            demands_data,
            mapping_identity,
            metric_function,
            vres_names,
            scaling_method,
            "full_connectivity",
            vres_scales,
        )

    # Optional: precompute original metric per local window (for local fidelity term)
    M_orig_local_per_day: Optional[List[float]] = None
    window_indices_all: Optional[List[List[int]]] = None
    if use_local_metric and local_window_half > 0 and (local_beta != 0 or irregular):
        if irregular:
            window_indices_all = [
                _irregular_segment_window_indices(
                    d, O, list(segment_lengths), int(local_window_half), circular=True
                )
                for d in range(O)
            ]
        else:
            window_len = 2 * local_window_half + 1
            window_indices_all = [
                [(d - local_window_half + i + O) % O for i in range(window_len)]
                for d in range(O)
            ]
    if use_local_metric and local_window_half > 0 and local_beta != 0 and not irregular:
        M_orig_local_per_day = []
        for d in range(O):
            window_indices = window_indices_all[d]  # type: ignore[index]
            period_ids_window = [original_period_ids[i] for i in window_indices]
            identity_map = {pid: pid for pid in period_ids_window}
            m_local = _metric_for_window(
                periods_data,
                demands_data,
                period_ids_window,
                identity_map,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
            )
            M_orig_local_per_day.append(m_local)
    elif use_local_metric and local_window_half > 0 and local_beta != 0 and irregular:
        M_orig_local_per_day = []
        for d in range(O):
            window_indices = window_indices_all[d]  # type: ignore[index]
            period_ids_window = [original_period_ids[i] for i in window_indices]
            identity_map = {pid: pid for pid in period_ids_window}
            m_local = _metric_for_window_irregular(
                periods_data,
                demands_data,
                original_period_ids,
                typical_period_indices,
                segment_lengths,
                typical_period_lengths,
                period_ids_window,
                identity_map,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
                scaled_cache=scaled_cache,
                cache_self=cache_self,
            )
            M_orig_local_per_day.append(m_local)

    # Super-local: metric on single day only (day ±0) for each d
    M_orig_superlocal_per_day: Optional[List[float]] = None
    if local_gamma != 0 and not irregular:
        M_orig_superlocal_per_day = []
        for d in range(O):
            pid_d = original_period_ids[d]
            single_period_ids = [pid_d]
            identity_single = {pid_d: pid_d}
            m_super = _metric_for_window(
                periods_data,
                demands_data,
                single_period_ids,
                identity_single,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
            )
            M_orig_superlocal_per_day.append(m_super)
    elif local_gamma != 0 and irregular:
        M_orig_superlocal_per_day = []
        for d in range(O):
            pid_d = original_period_ids[d]
            single_period_ids = [pid_d]
            identity_single = {pid_d: pid_d}
            m_super = _metric_for_window_irregular(
                periods_data,
                demands_data,
                original_period_ids,
                typical_period_indices,
                segment_lengths,
                typical_period_lengths,
                single_period_ids,
                identity_single,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
                scaled_cache=scaled_cache,
                cache_self=cache_self,
            )
            M_orig_superlocal_per_day.append(m_super)

    # Unified restart handling:
    # - explicit n_random/n_heuristic restarts (preferred)
    # - legacy randomized_restarts -> random restarts
    # - legacy from_k_m + n_restarts>1 -> heuristic restarts
    effective_n_random = int(n_random_restarts)
    effective_n_heuristic = int(n_heuristic_restarts)
    if effective_n_random <= 0 and effective_n_heuristic <= 0:
        if randomized_restarts:
            effective_n_random = max(1, int(n_restarts))
        elif initial_solution == "from_k_m" and n_restarts > 1 and initial_assignment is not None:
            effective_n_heuristic = int(n_restarts)

    # Heuristic restarts require initial_assignment; otherwise skip this branch so the
    # single-run path below runs (avoids zero iterations and best_info=None).
    if effective_n_random > 0 or (
        effective_n_heuristic > 0 and initial_assignment is not None
    ):
        best_mapping, best_obj, best_info = {}, float("inf"), None
        total_restarts = 0
        restart_outcomes: List[Dict[str, Any]] = []
        seed_stream = SeedStream(random_seed)
        for restart in range(effective_n_random):
            seed = seed_stream.next_seed()
            m, o, i = run_local_search_assignment(
                periods_data,
                demands_data,
                original_period_ids,
                vres_names,
                typical_period_indices,
                scaling_method=scaling_method,
                vres_scales=vres_scales,
                metric_name=metric_name,
                metric_param=metric_param,
                initial_solution="random",
                n_passes=n_passes,
                n_passes_2swap=n_passes_2swap,
                n_passes_3day=n_passes_3day,
                use_local_metric=use_local_metric,
                local_window_half=local_window_half,
                local_alpha=local_alpha,
                local_beta=local_beta,
                local_gamma=local_gamma,
                use_worst_local_superlocal_scores=use_worst_local_superlocal_scores,
                random_seed=seed,
                verbose=verbose,
                randomized_restarts=False,
                n_restarts=1,
                n_random_restarts=0,
                n_heuristic_restarts=0,
                randomize_day_order=randomize_day_order,
                irregular=irregular,
                segment_lengths=segment_lengths,
                typical_period_lengths=typical_period_lengths,
                given_typical_periods=given_typical_periods,
                no_typical_periods=no_typical_periods,
                estimation_deviation_perc=estimation_deviation_perc,
                vres_max_capacity_by_name=vres_max_capacity_by_name,
                metric_series_extension=metric_series_extension,
                demand_columns_for_metric=demand_columns_for_metric,
            )
            total_restarts += 1
            restart_outcomes.append(
                _restart_outcome_entry(
                    restart_type="random",
                    restart_index=restart + 1,
                    objective_value=o,
                    info=i if isinstance(i, dict) else None,
                )
            )
            if o < best_obj:
                best_mapping, best_obj, best_info = m, o, dict(i if isinstance(i, dict) else {})
            if verbose:
                print(f"  LS restart {restart + 1}/{effective_n_random} (random)")
        if effective_n_heuristic > 0 and initial_assignment is not None:
            for restart in range(effective_n_heuristic):
                seed = seed_stream.next_seed()
                m, o, i = run_local_search_assignment(
                    periods_data,
                    demands_data,
                    original_period_ids,
                    vres_names,
                    typical_period_indices,
                    scaling_method=scaling_method,
                    vres_scales=vres_scales,
                    metric_name=metric_name,
                    metric_param=metric_param,
                    initial_solution="from_k_m",
                    initial_assignment=initial_assignment,
                    n_passes=n_passes,
                    n_passes_2swap=n_passes_2swap,
                    n_passes_3day=n_passes_3day,
                    use_local_metric=use_local_metric,
                    local_window_half=local_window_half,
                local_alpha=local_alpha,
                local_beta=local_beta,
                local_gamma=local_gamma,
                use_worst_local_superlocal_scores=use_worst_local_superlocal_scores,
                random_seed=seed,
                verbose=verbose,
                randomized_restarts=False,
                n_restarts=1,
                n_random_restarts=0,
                n_heuristic_restarts=0,
                randomize_day_order=randomize_day_order,
                irregular=irregular,
                segment_lengths=segment_lengths,
                typical_period_lengths=typical_period_lengths,
                given_typical_periods=given_typical_periods,
                no_typical_periods=no_typical_periods,
                estimation_deviation_perc=estimation_deviation_perc,
                vres_max_capacity_by_name=vres_max_capacity_by_name,
                metric_series_extension=metric_series_extension,
                demand_columns_for_metric=demand_columns_for_metric,
                )
                total_restarts += 1
                restart_outcomes.append(
                    _restart_outcome_entry(
                        restart_type="heuristic",
                        restart_index=restart + 1,
                        objective_value=o,
                        info=i if isinstance(i, dict) else None,
                    )
                )
                if o < best_obj:
                    best_mapping, best_obj, best_info = m, o, dict(i if isinstance(i, dict) else {})
                if verbose:
                    print(f"  LS restart {restart + 1}/{effective_n_heuristic} (heuristic)")
        restart_meta = {
            "n_restarts": total_restarts,
            "n_random_restarts": effective_n_random,
            "n_heuristic_restarts": effective_n_heuristic,
            "restart_outcomes": restart_outcomes,
        }
        if best_info is not None:
            best_info.update(restart_meta)
        else:
            best_info = restart_meta
        return best_mapping, best_obj, best_info

    # assign[o] = typical index in 0..K-1
    typical_ids_frozen: frozenset = frozenset()
    if given_typical_periods:
        typical_ids_frozen = frozenset(int(x) for x in typical_period_indices)

    # Local RNG (avoid reseeding global RNG; ensures draws advance within a run)
    rng = random.Random(random_seed) if random_seed is not None else random

    assign = np.zeros(O, dtype=int)
    random_init_attempts: int = 0
    random_init_feasible: Optional[bool] = None
    frozen_mask = np.zeros(O, dtype=bool)
    if initial_solution == "all_first":
        raise ValueError(
            "initial_solution='all_first' is no longer supported; use 'random' or 'from_k_m'."
        )
    elif initial_solution == "random":
        # Option 2: each day → random typical. When the deviation constraint is
        # active (regular, medoid-based), immediately discard random initial
        # solutions whose global supply/demand deviation exceeds the base
        # threshold, and resample up to a safety cap.
        max_attempts = 10000 if (use_dev_constraint and given_typical_periods) else max(10 * K, 100)
        attempts = 0
        while True:
            for o in range(O):
                assign[o] = rng.randint(0, K - 1)
            # Ensure no empty cluster before evaluating deviation.
            sizes_tmp = np.bincount(assign, minlength=K)
            for k in range(K):
                if sizes_tmp[k] == 0:
                    from_k = int(np.argmax(sizes_tmp))
                    idx = int(np.where(assign == from_k)[0][0])
                    assign[idx] = k
                    sizes_tmp[from_k] -= 1
                    sizes_tmp[k] += 1
            # Enforce: typical periods represent themselves (and freeze them).
            if given_typical_periods:
                frozen_mask = _enforce_typicals_represent_themselves(
                    assign, original_period_ids, typical_period_indices
                )
            if use_dev_constraint and given_typical_periods:
                if irregular:
                    dev_D0, dev_S0 = _assignment_deviation_irregular(assign)
                else:
                    counts_init = np.bincount(assign, minlength=K)
                    dev_D0, dev_S0 = _assignment_deviation(counts_init)
                if dev_D0 <= dev_threshold_base and dev_S0 <= dev_threshold_base:
                    random_init_attempts = attempts + 1
                    random_init_feasible = True
                    break
                attempts += 1
                if attempts >= max_attempts:
                    # Give up on finding a strictly feasible random init; accept
                    # the current one and let the search move back toward the
                    # allowed region if possible.
                    random_init_attempts = attempts
                    random_init_feasible = False
                    break
            else:
                random_init_attempts = 1
                random_init_feasible = True
                break
    elif initial_solution == "from_k_m":
        if initial_assignment is None or len(initial_assignment) != O:
            raise ValueError(
                "initial_solution='from_k_m' requires initial_assignment of length O (number of periods)"
            )
        a = np.asarray(initial_assignment, dtype=int).ravel()[:O]
        assign[:] = np.clip(a, 0, K - 1)
    else:
        raise ValueError(
            f"initial_solution must be 'random' or 'from_k_m', got {initial_solution!r}"
        )

    # Enforce: typical periods represent themselves (and freeze them).
    if given_typical_periods:
        frozen_mask = _enforce_typicals_represent_themselves(
            assign, original_period_ids, typical_period_indices
        )

    # Ensure no cluster is empty in the initial assignment.
    sizes_init = np.bincount(assign, minlength=K)
    for k in range(K):
        if sizes_init[k] == 0:
            from_k = int(np.argmax(sizes_init))
            idx = int(np.where(assign == from_k)[0][0])
            assign[idx] = k
            sizes_init[from_k] -= 1
            sizes_init[k] += 1

    # Re-enforce after any "fix empty cluster" adjustments.
    if given_typical_periods:
        frozen_mask = _enforce_typicals_represent_themselves(
            assign, original_period_ids, typical_period_indices
        )

    # Ensure no cluster is empty in the initial assignment (for partition-mean runs).
    # This mirrors the irregular case and prevents downstream empty-cluster issues.
    if not given_typical_periods:
        sizes = np.bincount(assign, minlength=K)
        for k in range(K):
            if sizes[k] == 0:
                from_k = int(np.argmax(sizes))
                idx = int(np.where(assign == from_k)[0][0])
                assign[idx] = k
                sizes[from_k] -= 1
                sizes[k] += 1

    # Effective deviation threshold: relax when starting from_k_m and initial exceeds base.
    if use_dev_constraint and given_typical_periods:
        if irregular:
            dev_D0, dev_S0 = _assignment_deviation_irregular(assign)
        else:
            counts_init = np.bincount(assign, minlength=K)
            dev_D0, dev_S0 = _assignment_deviation(counts_init)
        dev0 = max(dev_D0, dev_S0)
        if dev0 > dev_threshold_base and initial_solution == "from_k_m":
            dev_threshold_eff = dev0

    # Current aggregated demand/supply for irregular deviation (incremental updates in 1-swap).
    current_D_agg_ir: float = 0.0
    current_S_agg_ir: float = 0.0
    if use_dev_constraint and irregular:
        for s in range(O):
            k = int(assign[s])
            current_D_agg_ir += dev_cache_demand_ir[s, k]
            current_S_agg_ir += dev_cache_supply_ir[s, k]

    # Regular deviation totals (counts • per-typical totals), maintained incrementally in 1-swap.
    current_D_agg_reg: float = 0.0
    current_S_agg_reg: float = 0.0
    if use_dev_constraint and given_typical_periods and (not irregular):
        counts_init = np.bincount(assign, minlength=K)
        current_D_agg_reg = float(np.dot(counts_init, typical_totals_demand))
        current_S_agg_reg = float(np.dot(counts_init, typical_totals_supply))

    # window_len reused in local/superlocal terms and incremental state
    window_len = 2 * local_window_half + 1 if (use_local_metric and local_window_half > 0) else 0

    # -------------------------------------------------------------------------
    # Speedups (metric-agnostic, preserves functionality):
    # - Regular + given_typical_periods: avoid Python loops and np.concatenate in
    #   _metric_for_mapping/_metric_for_window by building represented series via
    #   vectorized indexing from the assignment array.
    # -------------------------------------------------------------------------
    fast_regular_fixed = bool(given_typical_periods and (not irregular) and typical_period_indices)
    if fast_regular_fixed and typical_period_indices is not None:
        _sd = np.asarray(demands_data[int(typical_period_indices[0])])
        if _sd.ndim > 1:
            fast_regular_fixed = False
    scaled_typ_vres = None
    typ_demand = None
    order_o = None
    if fast_regular_fixed:
        T_k = int(len(demands_data[int(typical_period_indices[0])]))
        scaled_typ_vres = {n: np.zeros((K, T_k), dtype=np.float64) for n in vres_names}
        typ_demand = np.zeros((K, T_k), dtype=np.float64)
        for kk, tp_id in enumerate(typical_period_indices):
            tp_id_i = int(tp_id)
            prof_vres = periods_data[tp_id_i]
            prof_dem = demands_data[tp_id_i]
            scaled = _scale_vres(prof_vres, prof_dem, tp_id_i, scaling_method, vres_scales)
            for n in vres_names:
                scaled_typ_vres[n][kk, :] = np.asarray(scaled[n], dtype=np.float64)
            typ_demand[kk, :] = np.asarray(prof_dem, dtype=np.float64)

        # Match the exact ordering used by _metric_for_mapping (sorted keys).
        period_ids_sorted = sorted(periods_data.keys())
        pid_to_o = {int(pid): idx for idx, pid in enumerate(original_period_ids)}
        order_o = np.array([pid_to_o[int(pid)] for pid in period_ids_sorted], dtype=int)

        def _metric_from_assign(assign_arr: np.ndarray) -> float:
            a_sorted = assign_arr[order_o]  # type: ignore[index]
            vlist = [scaled_typ_vres[n][a_sorted, :].reshape(-1) for n in vres_names]  # type: ignore[index]
            d = typ_demand[a_sorted, :].reshape(-1)  # type: ignore[index]
            return float(metric_function(vlist, d))

        def _metric_from_assign_window(assign_arr: np.ndarray, window_o_indices: List[int]) -> float:
            a_w = assign_arr[np.asarray(window_o_indices, dtype=int)]
            vlist = [scaled_typ_vres[n][a_w, :].reshape(-1) for n in vres_names]  # type: ignore[index]
            d = typ_demand[a_w, :].reshape(-1)  # type: ignore[index]
            return float(metric_function(vlist, d))

    def objective(
        mapping: Optional[Dict[int, int]] = None,
        assign_for_mean: Optional[np.ndarray] = None,
    ) -> float:
        if not given_typical_periods:
            # Partition-mean: typical = mean over cluster; use effective data + identity mapping
            a = assign_for_mean if assign_for_mean is not None else assign
            periods_data_eff, demands_data_eff = _mean_profiles_from_assign(
                periods_data, demands_data, original_period_ids, a, K, vres_names
            )
            M_agg = _metric_for_mapping(
                periods_data_eff,
                demands_data_eff,
                mapping_identity,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
            )
        elif irregular:
            M_agg = _metric_for_mapping_irregular(
                periods_data,
                demands_data,
                original_period_ids,
                typical_period_indices,
                segment_lengths,
                typical_period_lengths,
                mapping,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
                scaled_cache=scaled_cache,
                cache_self=cache_self,
            )
        else:
            if fast_regular_fixed:
                M_agg = _metric_from_assign(assign)  # type: ignore[misc]
            else:
                M_agg = _metric_for_mapping(
                    periods_data,
                    demands_data,
                    mapping,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
        global_err = abs(M_orig - M_agg)
        obj = local_alpha * global_err
        if M_orig_local_per_day is not None:
            loc_err = np.empty(O, dtype=np.float64)
            for d in range(O):
                window_indices = window_indices_all[d]  # type: ignore[index]
                period_ids_window = [original_period_ids[i] for i in window_indices]
                if not given_typical_periods:
                    M_agg_local = _metric_for_window(
                        periods_data_eff,
                        demands_data_eff,
                        period_ids_window,
                        mapping_identity,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                    )
                elif irregular:
                    M_agg_local = _metric_for_window_irregular(
                        periods_data,
                        demands_data,
                        original_period_ids,
                        typical_period_indices,
                        segment_lengths,
                        typical_period_lengths,
                        period_ids_window,
                        mapping,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                        scaled_cache=scaled_cache,
                        cache_self=cache_self,
                    )
                else:
                    if fast_regular_fixed:
                        M_agg_local = _metric_from_assign_window(assign, window_indices)  # type: ignore[misc]
                    else:
                        M_agg_local = _metric_for_window(
                            periods_data,
                            demands_data,
                            period_ids_window,
                            mapping,
                            metric_function,
                            vres_names,
                            scaling_method,
                            "full_connectivity",
                            vres_scales,
                        )
                loc_err[d] = abs(M_orig_local_per_day[d] - M_agg_local)
            obj += local_beta * _aggregate_per_day_errors_for_objective(loc_err, worst_k_opt)
        if M_orig_superlocal_per_day is not None:
            sup_err = np.empty(O, dtype=np.float64)
            for d in range(O):
                pid_d = original_period_ids[d]
                if not given_typical_periods:
                    M_agg_super = _metric_for_window(
                        periods_data_eff,
                        demands_data_eff,
                        [pid_d],
                        mapping_identity,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                    )
                elif irregular:
                    M_agg_super = _metric_for_window_irregular(
                        periods_data,
                        demands_data,
                        original_period_ids,
                        typical_period_indices,
                        segment_lengths,
                        typical_period_lengths,
                        [pid_d],
                        mapping,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                        scaled_cache=scaled_cache,
                        cache_self=cache_self,
                    )
                else:
                    if fast_regular_fixed:
                        M_agg_super = _metric_from_assign_window(assign, [d])  # type: ignore[misc]
                    else:
                        M_agg_super = _metric_for_window(
                            periods_data,
                            demands_data,
                            [pid_d],
                            mapping,
                            metric_function,
                            vres_names,
                            scaling_method,
                            "full_connectivity",
                            vres_scales,
                        )
                sup_err[d] = abs(M_orig_superlocal_per_day[d] - M_agg_super)
            obj += local_gamma * _aggregate_per_day_errors_for_objective(sup_err, worst_k_opt)
        return obj

    def objective_1swap(o: int, k: int) -> Tuple[float, List[Tuple[int, float]], Optional[Tuple[int, float]]]:
        """Evaluate 1-swap candidate (day o -> typical k) incrementally: global + only windows containing o + superlocal for o."""
        old_o = assign[o]
        assign[o] = k
        applied_trial_1swap = False
        k_old_1swap = -1
        try:
            if not given_typical_periods:
                if partition_mean_state is not None:
                    applied_trial_1swap = True
                    k_old_1swap = _apply_trial_regular_partition_mean(
                        partition_mean_state,
                        o,
                        k,
                        periods_data,
                        demands_data,
                        original_period_ids,
                        vres_names,
                    )
                    periods_data_eff = partition_mean_state["periods_data_eff"]
                    demands_data_eff = partition_mean_state["demands_data_eff"]
                else:
                    periods_data_eff, demands_data_eff = _mean_profiles_from_assign(
                        periods_data, demands_data, original_period_ids, assign, K, vres_names
                    )
                M_agg = _metric_for_mapping(
                    periods_data_eff,
                    demands_data_eff,
                    mapping_identity,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
            elif irregular:
                mapping_cand = _assign_to_mapping(
                    assign, original_period_ids, typical_period_indices
                )
                M_agg = _metric_for_mapping_irregular(
                    periods_data,
                    demands_data,
                    original_period_ids,
                    typical_period_indices,
                    segment_lengths,
                    typical_period_lengths,
                    mapping_cand,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                    scaled_cache=scaled_cache,
                    cache_self=cache_self,
                )
            else:
                if fast_regular_fixed:
                    mapping_cand = None
                    M_agg = _metric_from_assign(assign)  # type: ignore[misc]
                else:
                    mapping_cand = _assign_to_mapping(
                        assign, original_period_ids, typical_period_indices
                    )
                    M_agg = _metric_for_mapping(
                        periods_data,
                        demands_data,
                        mapping_cand,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                    )
            global_err = abs(M_orig - M_agg)
            obj = local_alpha * global_err
            new_local_errs = []
            if M_orig_local_per_day is not None:
                window_ds = [(o - local_window_half + i + O) % O for i in range(window_len)]
                for d in window_ds:
                    window_indices = window_indices_all[d]  # type: ignore[index]
                    period_ids_window = [original_period_ids[i] for i in window_indices]
                    if not given_typical_periods:
                        M_agg_local = _metric_for_window(
                            periods_data_eff,
                            demands_data_eff,
                            period_ids_window,
                            mapping_identity,
                            metric_function,
                            vres_names,
                            scaling_method,
                            "full_connectivity",
                            vres_scales,
                        )
                    elif irregular:
                        M_agg_local = _metric_for_window_irregular(
                            periods_data,
                            demands_data,
                            original_period_ids,
                            typical_period_indices,
                            segment_lengths,
                            typical_period_lengths,
                            period_ids_window,
                            mapping_cand,
                            metric_function,
                            vres_names,
                            scaling_method,
                            "full_connectivity",
                            vres_scales,
                            scaled_cache=scaled_cache,
                            cache_self=cache_self,
                        )
                    else:
                        if fast_regular_fixed:
                            M_agg_local = _metric_from_assign_window(assign, window_indices)  # type: ignore[misc]
                        else:
                            M_agg_local = _metric_for_window(
                                periods_data,
                                demands_data,
                                period_ids_window,
                                mapping_cand,
                                metric_function,
                                vres_names,
                                scaling_method,
                                "full_connectivity",
                                vres_scales,
                            )
                    new_local_errs.append((d, abs(M_orig_local_per_day[d] - M_agg_local)))
                tmp_loc = current_local_err.copy()
                for d, ed in new_local_errs:
                    tmp_loc[d] = ed
                obj += local_beta * _aggregate_per_day_errors_for_objective(tmp_loc, worst_k_opt)
            superlocal_update: Optional[Tuple[int, float]] = None
            if M_orig_superlocal_per_day is not None:
                if not given_typical_periods:
                    M_agg_super_o = _metric_for_window(
                        periods_data_eff,
                        demands_data_eff,
                        [original_period_ids[o]],
                        mapping_identity,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                    )
                elif irregular:
                    M_agg_super_o = _metric_for_window_irregular(
                        periods_data,
                        demands_data,
                        original_period_ids,
                        typical_period_indices,
                        segment_lengths,
                        typical_period_lengths,
                        [original_period_ids[o]],
                        mapping_cand,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                        scaled_cache=scaled_cache,
                        cache_self=cache_self,
                    )
                else:
                    if fast_regular_fixed:
                        M_agg_super_o = _metric_from_assign_window(assign, [o])  # type: ignore[misc]
                    else:
                        if mapping_cand is None:
                            mapping_cand = _assign_to_mapping(
                                assign, original_period_ids, typical_period_indices
                            )
                        M_agg_super_o = _metric_for_window(
                            periods_data,
                            demands_data,
                            [original_period_ids[o]],
                            mapping_cand,
                            metric_function,
                            vres_names,
                            scaling_method,
                            "full_connectivity",
                            vres_scales,
                        )
                new_super_o = abs(M_orig_superlocal_per_day[o] - M_agg_super_o)
                tmp_sup = current_superlocal_err.copy()
                tmp_sup[o] = new_super_o
                obj += local_gamma * _aggregate_per_day_errors_for_objective(tmp_sup, worst_k_opt)
                superlocal_update = (o, new_super_o)
            if applied_trial_1swap:
                _restore_eff_regular_partition_mean(
                    partition_mean_state, k_old_1swap, k, original_period_ids, vres_names
                )
            return obj, new_local_errs, superlocal_update
        finally:
            assign[o] = old_o

    def objective_2swap(o1: int, o2: int, k1: int, k2: int) -> Tuple[float, List[Tuple[int, float]], List[Tuple[int, float]]]:
        """Evaluate 2-swap candidate (o1->k1, o2->k2) incrementally: global + only windows containing o1 or o2 + superlocal for o1, o2."""
        old1, old2 = assign[o1], assign[o2]
        assign[o1], assign[o2] = k1, k2
        try:
            if not given_typical_periods:
                periods_data_eff, demands_data_eff = _mean_profiles_from_assign(
                    periods_data, demands_data, original_period_ids, assign, K, vres_names
                )
                M_agg = _metric_for_mapping(
                    periods_data_eff,
                    demands_data_eff,
                    mapping_identity,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
            else:
                mapping_cand = _assign_to_mapping(
                    assign, original_period_ids, typical_period_indices
                )
                M_agg = _metric_for_mapping(
                    periods_data,
                    demands_data,
                    mapping_cand,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
            global_err = abs(M_orig - M_agg)
            obj = local_alpha * global_err
            window_ds_set = set()
            if M_orig_local_per_day is not None:
                for o in (o1, o2):
                    for i in range(window_len):
                        window_ds_set.add((o - local_window_half + i + O) % O)
            window_ds = sorted(window_ds_set)
            new_local_errs = []
            if M_orig_local_per_day is not None:
                for d in window_ds:
                    window_indices = window_indices_all[d]  # type: ignore[index]
                    period_ids_window = [original_period_ids[i] for i in window_indices]
                    if not given_typical_periods:
                        M_agg_local = _metric_for_window(
                            periods_data_eff,
                            demands_data_eff,
                            period_ids_window,
                            mapping_identity,
                            metric_function,
                            vres_names,
                            scaling_method,
                            "full_connectivity",
                            vres_scales,
                        )
                    else:
                        M_agg_local = _metric_for_window(
                            periods_data,
                            demands_data,
                            period_ids_window,
                            mapping_cand,
                            metric_function,
                            vres_names,
                            scaling_method,
                            "full_connectivity",
                            vres_scales,
                        )
                    new_local_errs.append((d, abs(M_orig_local_per_day[d] - M_agg_local)))
                tmp_loc = current_local_err.copy()
                for d, ed in new_local_errs:
                    tmp_loc[d] = ed
                obj += local_beta * _aggregate_per_day_errors_for_objective(tmp_loc, worst_k_opt)
            new_superlocal_errs = []
            if M_orig_superlocal_per_day is not None:
                for do in (o1, o2):
                    if not given_typical_periods:
                        M_agg_super = _metric_for_window(
                            periods_data_eff,
                            demands_data_eff,
                            [original_period_ids[do]],
                            mapping_identity,
                            metric_function,
                            vres_names,
                            scaling_method,
                            "full_connectivity",
                            vres_scales,
                        )
                    else:
                        M_agg_super = _metric_for_window(
                            periods_data,
                            demands_data,
                            [original_period_ids[do]],
                            mapping_cand,
                            metric_function,
                            vres_names,
                            scaling_method,
                            "full_connectivity",
                            vres_scales,
                        )
                    new_super_o = abs(M_orig_superlocal_per_day[do] - M_agg_super)
                    new_superlocal_errs.append((do, new_super_o))
                tmp_sup = current_superlocal_err.copy()
                for do, new_super_o in new_superlocal_errs:
                    tmp_sup[do] = new_super_o
                obj += local_gamma * _aggregate_per_day_errors_for_objective(tmp_sup, worst_k_opt)
            return obj, new_local_errs, new_superlocal_errs
        finally:
            assign[o1], assign[o2] = old1, old2

    if given_typical_periods:
        mapping = _assign_to_mapping(assign, original_period_ids, typical_period_indices)
    else:
        typical_period_ids_repr = _representative_period_ids_from_assign(
            assign, original_period_ids, K
        )
        mapping = _assign_to_mapping(assign, original_period_ids, typical_period_ids_repr)
    use_incremental = (M_orig_local_per_day is not None or M_orig_superlocal_per_day is not None)
    if use_incremental:
        if not given_typical_periods:
            periods_data_eff, demands_data_eff = _mean_profiles_from_assign(
                periods_data, demands_data, original_period_ids, assign, K, vres_names
            )
            mapping_identity = {p: p for p in original_period_ids}
            M_agg_init = _metric_for_mapping(
                periods_data_eff,
                demands_data_eff,
                mapping_identity,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
            )
            global_err_init = abs(M_orig - M_agg_init)
            current_obj = local_alpha * global_err_init
            current_local_err = np.zeros(O, dtype=np.float64)
            current_sum_local = 0.0
            if M_orig_local_per_day is not None:
                for d in range(O):
                    window_indices = window_indices_all[d]  # type: ignore[index]
                    period_ids_window = [original_period_ids[i] for i in window_indices]
                    M_agg_local = _metric_for_window(
                        periods_data_eff,
                        demands_data_eff,
                        period_ids_window,
                        mapping_identity,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                    )
                    current_local_err[d] = abs(M_orig_local_per_day[d] - M_agg_local)
                current_sum_local = float(np.sum(current_local_err))
                current_obj += local_beta * _aggregate_per_day_errors_for_objective(
                    current_local_err, worst_k_opt
                )
            current_superlocal_err = np.zeros(O, dtype=np.float64)
            current_sum_superlocal = 0.0
            if M_orig_superlocal_per_day is not None:
                for d in range(O):
                    M_agg_super = _metric_for_window(
                        periods_data_eff,
                        demands_data_eff,
                        [original_period_ids[d]],
                        mapping_identity,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                    )
                    current_superlocal_err[d] = abs(M_orig_superlocal_per_day[d] - M_agg_super)
                current_sum_superlocal = float(np.sum(current_superlocal_err))
                current_obj += local_gamma * _aggregate_per_day_errors_for_objective(
                    current_superlocal_err, worst_k_opt
                )
            n_evals = 1 + (O if M_orig_local_per_day else 0) + (O if M_orig_superlocal_per_day else 0)
        elif irregular:
            M_agg_init = _metric_for_mapping_irregular(
                periods_data,
                demands_data,
                original_period_ids,
                typical_period_indices,
                segment_lengths,
                typical_period_lengths,
                mapping,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
                scaled_cache=scaled_cache,
                cache_self=cache_self,
            )
            global_err_init = abs(M_orig - M_agg_init)
            current_obj = local_alpha * global_err_init
            current_local_err = np.zeros(O, dtype=np.float64)
            current_sum_local = 0.0
            if M_orig_local_per_day is not None:
                for d in range(O):
                    window_indices = window_indices_all[d]  # type: ignore[index]
                    period_ids_window = [original_period_ids[i] for i in window_indices]
                    M_agg_local = _metric_for_window_irregular(
                        periods_data,
                        demands_data,
                        original_period_ids,
                        typical_period_indices,
                        segment_lengths,
                        typical_period_lengths,
                        period_ids_window,
                        mapping,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                        scaled_cache=scaled_cache,
                        cache_self=cache_self,
                    )
                    current_local_err[d] = abs(M_orig_local_per_day[d] - M_agg_local)
                current_sum_local = float(np.sum(current_local_err))
                current_obj += local_beta * _aggregate_per_day_errors_for_objective(
                    current_local_err, worst_k_opt
                )
            current_superlocal_err = np.zeros(O, dtype=np.float64)
            current_sum_superlocal = 0.0
            if M_orig_superlocal_per_day is not None:
                for d in range(O):
                    M_agg_super = _metric_for_window_irregular(
                        periods_data,
                        demands_data,
                        original_period_ids,
                        typical_period_indices,
                        segment_lengths,
                        typical_period_lengths,
                        [original_period_ids[d]],
                        mapping,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                        scaled_cache=scaled_cache,
                        cache_self=cache_self,
                    )
                    current_superlocal_err[d] = abs(M_orig_superlocal_per_day[d] - M_agg_super)
                current_sum_superlocal = float(np.sum(current_superlocal_err))
                current_obj += local_gamma * _aggregate_per_day_errors_for_objective(
                    current_superlocal_err, worst_k_opt
                )
            n_evals = 1 + (O if M_orig_local_per_day else 0) + (O if M_orig_superlocal_per_day else 0)
        else:
            # Regular, medoid-based path when given_typical_periods=True and not irregular.
            # Initialize objective from metric; deviation constraint is handled separately.
            M_agg_init = _metric_for_mapping(
                periods_data,
                demands_data,
                mapping,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
            )
            global_err_init = abs(M_orig - M_agg_init)
            current_obj = local_alpha * global_err_init
            current_local_err = np.zeros(O, dtype=np.float64)
            current_sum_local = 0.0
            if M_orig_local_per_day is not None:
                for d in range(O):
                    window_indices = window_indices_all[d]  # type: ignore[index]
                    period_ids_window = [original_period_ids[i] for i in window_indices]
                    M_agg_local = _metric_for_window(
                        periods_data,
                        demands_data,
                        period_ids_window,
                        mapping,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                    )
                    current_local_err[d] = abs(M_orig_local_per_day[d] - M_agg_local)
                current_sum_local = float(np.sum(current_local_err))
                current_obj += local_beta * _aggregate_per_day_errors_for_objective(
                    current_local_err, worst_k_opt
                )
            current_superlocal_err = np.zeros(O, dtype=np.float64)
            current_sum_superlocal = 0.0
            if M_orig_superlocal_per_day is not None:
                for d in range(O):
                    M_agg_super = _metric_for_window(
                        periods_data,
                        demands_data,
                        [original_period_ids[d]],
                        mapping,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                    )
                    current_superlocal_err[d] = abs(M_orig_superlocal_per_day[d] - M_agg_super)
                current_sum_superlocal = float(np.sum(current_superlocal_err))
                current_obj += local_gamma * _aggregate_per_day_errors_for_objective(
                    current_superlocal_err, worst_k_opt
                )
            n_evals = 1 + (O if M_orig_local_per_day else 0) + (O if M_orig_superlocal_per_day else 0)
    else:
        current_local_err = np.zeros(O, dtype=np.float64)
        current_sum_local = 0.0
        current_superlocal_err = np.zeros(O, dtype=np.float64)
        current_sum_superlocal = 0.0
        current_obj = objective(mapping) if given_typical_periods else objective(assign_for_mean=assign)
        n_evals = 1

    partition_mean_state: Optional[Dict[str, Any]] = None
    if not given_typical_periods and not irregular:
        partition_mean_state = _build_partition_mean_state_regular(
            periods_data, demands_data, original_period_ids, assign, K, vres_names
        )

    def sync_state_from_assign() -> None:
        """Recompute current_obj and current_* from current assign (e.g. after 3-day move)."""
        nonlocal current_obj, current_local_err, current_sum_local
        nonlocal current_superlocal_err, current_sum_superlocal
        nonlocal partition_mean_state
        if not given_typical_periods:
            periods_data_eff, demands_data_eff = _mean_profiles_from_assign(
                periods_data, demands_data, original_period_ids, assign, K, vres_names
            )
            M_agg_s = _metric_for_mapping(
                periods_data_eff,
                demands_data_eff,
                mapping_identity,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
            )
            current_obj = local_alpha * abs(M_orig - M_agg_s)
            current_local_err = np.zeros(O, dtype=np.float64)
            current_sum_local = 0.0
            if M_orig_local_per_day is not None:
                for d in range(O):
                    window_indices = window_indices_all[d]  # type: ignore[index]
                    period_ids_window = [original_period_ids[i] for i in window_indices]
                    M_agg_local = _metric_for_window(
                        periods_data_eff,
                        demands_data_eff,
                        period_ids_window,
                        mapping_identity,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                    )
                    current_local_err[d] = abs(M_orig_local_per_day[d] - M_agg_local)
                current_sum_local = float(np.sum(current_local_err))
                current_obj += local_beta * _aggregate_per_day_errors_for_objective(
                    current_local_err, worst_k_opt
                )
            current_superlocal_err = np.zeros(O, dtype=np.float64)
            current_sum_superlocal = 0.0
            if M_orig_superlocal_per_day is not None:
                for d in range(O):
                    M_agg_super = _metric_for_window(
                        periods_data_eff,
                        demands_data_eff,
                        [original_period_ids[d]],
                        mapping_identity,
                        metric_function,
                        vres_names,
                        scaling_method,
                        "full_connectivity",
                        vres_scales,
                    )
                    current_superlocal_err[d] = abs(M_orig_superlocal_per_day[d] - M_agg_super)
                current_sum_superlocal = float(np.sum(current_superlocal_err))
                current_obj += local_gamma * _aggregate_per_day_errors_for_objective(
                    current_superlocal_err, worst_k_opt
                )
            partition_mean_state = _build_partition_mean_state_regular(
                periods_data, demands_data, original_period_ids, assign, K, vres_names
            )
            return
        mapping_sync = _assign_to_mapping(assign, original_period_ids, typical_period_indices)
        if use_incremental:
            if irregular:
                M_agg_s = _metric_for_mapping_irregular(
                    periods_data, demands_data, original_period_ids, typical_period_indices,
                    segment_lengths, typical_period_lengths, mapping_sync, metric_function,
                    vres_names, scaling_method, "full_connectivity", vres_scales,
                    scaled_cache=scaled_cache, cache_self=cache_self,
                )
            else:
                M_agg_s = _metric_for_mapping(
                    periods_data, demands_data, mapping_sync, metric_function,
                    vres_names, scaling_method, "full_connectivity", vres_scales,
                )
            current_obj = local_alpha * abs(M_orig - M_agg_s)
            current_local_err = np.zeros(O, dtype=np.float64)
            current_sum_local = 0.0
            if M_orig_local_per_day is not None:
                for d in range(O):
                    window_indices = window_indices_all[d]  # type: ignore[index]
                    period_ids_window = [original_period_ids[i] for i in window_indices]
                    if irregular:
                        M_agg_local = _metric_for_window_irregular(
                            periods_data, demands_data, original_period_ids, typical_period_indices,
                            segment_lengths, typical_period_lengths, period_ids_window, mapping_sync,
                            metric_function, vres_names, scaling_method, "full_connectivity", vres_scales,
                            scaled_cache=scaled_cache, cache_self=cache_self,
                        )
                    else:
                        M_agg_local = _metric_for_window(
                            periods_data, demands_data, period_ids_window, mapping_sync,
                            metric_function, vres_names, scaling_method, "full_connectivity", vres_scales,
                        )
                    current_local_err[d] = abs(M_orig_local_per_day[d] - M_agg_local)
                current_sum_local = float(np.sum(current_local_err))
                current_obj += local_beta * _aggregate_per_day_errors_for_objective(
                    current_local_err, worst_k_opt
                )
            current_superlocal_err = np.zeros(O, dtype=np.float64)
            current_sum_superlocal = 0.0
            if M_orig_superlocal_per_day is not None:
                for d in range(O):
                    if irregular:
                        M_agg_super = _metric_for_window_irregular(
                            periods_data, demands_data, original_period_ids, typical_period_indices,
                            segment_lengths, typical_period_lengths, [original_period_ids[d]], mapping_sync,
                            metric_function, vres_names, scaling_method, "full_connectivity", vres_scales,
                            scaled_cache=scaled_cache, cache_self=cache_self,
                        )
                    else:
                        M_agg_super = _metric_for_window(
                            periods_data, demands_data, [original_period_ids[d]], mapping_sync,
                            metric_function, vres_names, scaling_method, "full_connectivity", vres_scales,
                        )
                    current_superlocal_err[d] = abs(M_orig_superlocal_per_day[d] - M_agg_super)
                current_sum_superlocal = float(np.sum(current_superlocal_err))
                current_obj += local_gamma * _aggregate_per_day_errors_for_objective(
                    current_superlocal_err, worst_k_opt
                )
        else:
            current_obj = objective(mapping_sync) if given_typical_periods else objective(assign_for_mean=assign)

    n_swaps = 0
    n_swaps_2 = 0
    n_swaps_3day = 0
    initial_obj = current_obj

    if verbose:
        print(f"Initial solution: {initial_solution}, objective = {current_obj:.6f}")

    n_passes_actual = 0
    # Track how many swaps were accepted per 1-swap pass (including post-2swap/post-3day 1-swap phases).
    accepted_swaps_per_pass: List[int] = []
    for pass_idx in range(n_passes):
        improved_in_pass = 0
        day_order = list(range(O))
        if randomize_day_order:
            rng.shuffle(day_order)
        cluster_sizes = np.bincount(assign, minlength=K) if not given_typical_periods else None
        for o in day_order:
            if given_typical_periods and frozen_mask[o]:
                continue
            k_current = assign[o]
            best_obj = current_obj
            best_k = k_current
            best_new_local_errs: List[Tuple[int, float]] = []
            best_superlocal_update: Optional[Tuple[int, float]] = None

            for k in range(K):
                if k == k_current:
                    continue
                if not given_typical_periods and cluster_sizes is not None and cluster_sizes[k_current] <= 1:
                    continue
                if M_orig_local_per_day is not None or M_orig_superlocal_per_day is not None:
                    # For medoid-based runs with deviation constraint, reject candidates
                    # that would break the global supply/demand bounds before evaluating.
                    if use_dev_constraint and given_typical_periods:
                        if irregular:
                            D_agg_cand = current_D_agg_ir - dev_cache_demand_ir[o, k_current] + dev_cache_demand_ir[o, k]
                            S_agg_cand = current_S_agg_ir - dev_cache_supply_ir[o, k_current] + dev_cache_supply_ir[o, k]
                            dev_D = 0.0 if D_orig_ir <= 0 else abs(D_agg_cand - D_orig_ir) / D_orig_ir
                            dev_S = 0.0 if S_orig_ir <= 0 else abs(S_agg_cand - S_orig_ir) / S_orig_ir
                            if dev_D > dev_threshold_eff or dev_S > dev_threshold_eff:
                                continue
                        else:
                            # Regular: maintain totals incrementally (avoid np.bincount per candidate)
                            D_agg_cand = current_D_agg_reg - typical_totals_demand[k_current] + typical_totals_demand[k]
                            S_agg_cand = current_S_agg_reg - typical_totals_supply[k_current] + typical_totals_supply[k]
                            dev_D = 0.0 if D_orig <= 0 else abs(D_agg_cand - D_orig) / D_orig
                            dev_S = 0.0 if S_orig <= 0 else abs(S_agg_cand - S_orig) / S_orig
                            if dev_D > dev_threshold_eff or dev_S > dev_threshold_eff:
                                continue
                    obj, new_local_errs, superlocal_update = objective_1swap(o, k)
                    n_evals += 1
                    if obj < best_obj:
                        best_obj = obj
                        best_k = k
                        best_new_local_errs = new_local_errs
                        best_superlocal_update = superlocal_update
                else:
                    if partition_mean_state is not None:
                        obj = local_alpha * _eval_candidate_regular_partition_mean(
                            partition_mean_state,
                            o,
                            k,
                            periods_data,
                            demands_data,
                            original_period_ids,
                            vres_names,
                            metric_function,
                            scaling_method,
                            vres_scales,
                            M_orig,
                        )
                    else:
                        # Medoid-based global-only objective (no local/superlocal terms).
                        # Apply deviation constraint first if active.
                        if use_dev_constraint and given_typical_periods:
                            if irregular:
                                D_agg_cand = current_D_agg_ir - dev_cache_demand_ir[o, k_current] + dev_cache_demand_ir[o, k]
                                S_agg_cand = current_S_agg_ir - dev_cache_supply_ir[o, k_current] + dev_cache_supply_ir[o, k]
                                dev_D = 0.0 if D_orig_ir <= 0 else abs(D_agg_cand - D_orig_ir) / D_orig_ir
                                dev_S = 0.0 if S_orig_ir <= 0 else abs(S_agg_cand - S_orig_ir) / S_orig_ir
                                if dev_D > dev_threshold_eff or dev_S > dev_threshold_eff:
                                    continue
                            else:
                                D_agg_cand = current_D_agg_reg - typical_totals_demand[k_current] + typical_totals_demand[k]
                                S_agg_cand = current_S_agg_reg - typical_totals_supply[k_current] + typical_totals_supply[k]
                                dev_D = 0.0 if D_orig <= 0 else abs(D_agg_cand - D_orig) / D_orig
                                dev_S = 0.0 if S_orig <= 0 else abs(S_agg_cand - S_orig) / S_orig
                                if dev_D > dev_threshold_eff or dev_S > dev_threshold_eff:
                                    continue
                        assign[o] = k
                        if given_typical_periods:
                            mapping = _assign_to_mapping(
                                assign, original_period_ids, typical_period_indices
                            )
                            obj = objective(mapping)
                        else:
                            obj = objective(assign_for_mean=assign)
                    n_evals += 1
                    if obj < best_obj:
                        best_obj = obj
                        best_k = k

            if best_k != k_current:
                assign[o] = best_k
                if use_dev_constraint and irregular:
                    current_D_agg_ir = current_D_agg_ir - dev_cache_demand_ir[o, k_current] + dev_cache_demand_ir[o, best_k]
                    current_S_agg_ir = current_S_agg_ir - dev_cache_supply_ir[o, k_current] + dev_cache_supply_ir[o, best_k]
                if use_dev_constraint and given_typical_periods and (not irregular):
                    current_D_agg_reg = current_D_agg_reg - typical_totals_demand[k_current] + typical_totals_demand[best_k]
                    current_S_agg_reg = current_S_agg_reg - typical_totals_supply[k_current] + typical_totals_supply[best_k]
                if partition_mean_state is not None:
                    _apply_move_regular_partition_mean(
                        partition_mean_state,
                        assign,
                        o,
                        k_current,
                        best_k,
                        periods_data,
                        demands_data,
                        original_period_ids,
                        K,
                        vres_names,
                    )
                if not given_typical_periods and cluster_sizes is not None:
                    cluster_sizes[k_current] -= 1
                    cluster_sizes[best_k] += 1
                current_obj = best_obj
                if M_orig_local_per_day is not None and best_new_local_errs:
                    for (d, ed) in best_new_local_errs:
                        current_sum_local -= current_local_err[d]
                        current_local_err[d] = ed
                        current_sum_local += ed
                if M_orig_superlocal_per_day is not None and best_superlocal_update is not None:
                    do, ed = best_superlocal_update
                    current_sum_superlocal -= current_superlocal_err[do]
                    current_superlocal_err[do] = ed
                    current_sum_superlocal += ed
                n_swaps += 1
                improved_in_pass += 1
            else:
                assign[o] = k_current

        n_passes_actual = pass_idx + 1
        if verbose:
            print(
                f"  Pass {pass_idx + 1}/{n_passes}: objective = {current_obj:.6f}, "
                f"swaps in pass = {improved_in_pass}, total evals = {n_evals}"
            )
        accepted_swaps_per_pass.append(improved_in_pass)
        if improved_in_pass == 0:
            break

    # 2-swap phase: only pairs (o1, o2) within ±7 days (cyclic). First improvement on pair, best improvement on (k1,k2).
    TWO_SWAP_DAY_RADIUS = 7
    n_passes_2swap_done = 0
    if n_passes_2swap > 0:
        for pass_2 in range(n_passes_2swap):
            cluster_sizes_2 = np.bincount(assign, minlength=K) if not given_typical_periods else None
            best_move = None  # (o1, o2, k1, k2)
            best_obj_after = current_obj
            best_new_local_errs: List[Tuple[int, float]] = []
            best_new_superlocal_errs: List[Tuple[int, float]] = []
            pair_found = False
            for o1 in range(O):
                if pair_found:
                    break
                if given_typical_periods and frozen_mask[o1]:
                    continue
                for d in range(1, TWO_SWAP_DAY_RADIUS + 1):
                    o2 = (o1 + d) % O
                    if given_typical_periods and frozen_mask[o2]:
                        continue
                    pair_best_obj = current_obj
                    pair_best_k1 = None
                    pair_best_k2 = None
                    pair_best_local: List[Tuple[int, float]] = []
                    pair_best_superlocal: List[Tuple[int, float]] = []
                    for k1 in range(K):
                        for k2 in range(K):
                            if k1 == assign[o1] and k2 == assign[o2]:
                                continue
                            if not given_typical_periods and cluster_sizes_2 is not None:
                                if (k1 != assign[o1] and cluster_sizes_2[assign[o1]] <= 1) or (
                                    k2 != assign[o2] and cluster_sizes_2[assign[o2]] <= 1
                                ):
                                    continue
                            if use_incremental:
                                obj, new_local_errs, new_superlocal_errs = objective_2swap(o1, o2, k1, k2)
                            else:
                                old_1, old_2 = assign[o1], assign[o2]
                                assign[o1], assign[o2] = k1, k2
                                try:
                                    if given_typical_periods:
                                        mapping_new = _assign_to_mapping(
                                            assign,
                                            original_period_ids,
                                            typical_period_indices,
                                        )
                                        obj = objective(mapping_new)
                                    else:
                                        obj = objective(assign_for_mean=assign)
                                finally:
                                    assign[o1], assign[o2] = old_1, old_2
                            n_evals += 1
                            if obj < pair_best_obj:
                                pair_best_obj = obj
                                pair_best_k1, pair_best_k2 = k1, k2
                                if use_incremental:
                                    pair_best_local = new_local_errs
                                    pair_best_superlocal = new_superlocal_errs
                    # First improvement: if this pair has any improving move, take the best for this pair and stop
                    if pair_best_k1 is not None:
                        best_move = (o1, o2, pair_best_k1, pair_best_k2)
                        best_obj_after = pair_best_obj
                        best_new_local_errs = pair_best_local
                        best_new_superlocal_errs = pair_best_superlocal
                        pair_found = True
                        break
            if best_move is None:
                break
            o1, o2, k1, k2 = best_move
            if not given_typical_periods and cluster_sizes_2 is not None:
                cluster_sizes_2[assign[o1]] -= 1
                cluster_sizes_2[k1] += 1
                cluster_sizes_2[assign[o2]] -= 1
                cluster_sizes_2[k2] += 1
            assign[o1], assign[o2] = k1, k2
            current_obj = best_obj_after
            if best_new_local_errs:
                for (d, ed) in best_new_local_errs:
                    current_sum_local -= current_local_err[d]
                    current_local_err[d] = ed
                    current_sum_local += ed
            if best_new_superlocal_errs:
                for (do, ed) in best_new_superlocal_errs:
                    current_sum_superlocal -= current_superlocal_err[do]
                    current_superlocal_err[do] = ed
                    current_sum_superlocal += ed
            n_swaps_2 += 1
            n_passes_2swap_done += 1
            if verbose:
                print(
                    f"  2-swap pass {n_passes_2swap_done}: objective = {current_obj:.6f}, "
                    f"total 2-swaps = {n_swaps_2}, total evals = {n_evals}"
                )

    # 1-swap again after 2-swap (only if any 2-swap move was applied)
    if n_passes_2swap_done > 0:
        for pass_idx in range(n_passes):
            improved_in_pass = 0
            day_order = list(range(O))
            if randomize_day_order:
                rng.shuffle(day_order)
            cluster_sizes = np.bincount(assign, minlength=K) if not given_typical_periods else None
            for o in day_order:
                if given_typical_periods and frozen_mask[o]:
                    continue
                k_current = assign[o]
                best_obj = current_obj
                best_k = k_current
                best_new_local_errs = []
                best_superlocal_update = None
                for k in range(K):
                    if k == k_current:
                        continue
                    if not given_typical_periods and cluster_sizes is not None and cluster_sizes[k_current] <= 1:
                        continue
                    if M_orig_local_per_day is not None or M_orig_superlocal_per_day is not None:
                        obj, new_local_errs, superlocal_update = objective_1swap(o, k)
                        n_evals += 1
                        if obj < best_obj:
                            best_obj = obj
                            best_k = k
                            best_new_local_errs = new_local_errs
                            best_superlocal_update = superlocal_update
                    else:
                        assign[o] = k
                        if given_typical_periods:
                            mapping = _assign_to_mapping(
                                assign, original_period_ids, typical_period_indices
                            )
                            obj = objective(mapping)
                        else:
                            obj = objective(assign_for_mean=assign)
                        n_evals += 1
                        if obj < best_obj:
                            best_obj = obj
                            best_k = k
                if best_k != k_current:
                    assign[o] = best_k
                    if not given_typical_periods and cluster_sizes is not None:
                        cluster_sizes[k_current] -= 1
                        cluster_sizes[best_k] += 1
                    current_obj = best_obj
                    if M_orig_local_per_day is not None and best_new_local_errs:
                        for (d, ed) in best_new_local_errs:
                            current_sum_local -= current_local_err[d]
                            current_local_err[d] = ed
                            current_sum_local += ed
                    if M_orig_superlocal_per_day is not None and best_superlocal_update is not None:
                        do, ed = best_superlocal_update
                        current_sum_superlocal -= current_superlocal_err[do]
                        current_superlocal_err[do] = ed
                        current_sum_superlocal += ed
                    n_swaps += 1
                    improved_in_pass += 1
                else:
                    assign[o] = k_current
            n_passes_actual += 1
            if verbose:
                print(
                    f"  1-swap (post-2swap) pass {pass_idx + 1}: objective = {current_obj:.6f}, "
                    f"swaps in pass = {improved_in_pass}"
                )
            accepted_swaps_per_pass.append(improved_in_pass)
            if improved_in_pass == 0:
                break

    # 3-day neighborhood: assign same typical k to three consecutive days (cyclic). First improvement on triple, best k.
    n_passes_3day_done = 0
    if n_passes_3day > 0:
        for pass_3 in range(n_passes_3day):
            cluster_sizes_3 = np.bincount(assign, minlength=K) if not given_typical_periods else None
            triple_found = False
            for o in range(O):
                if triple_found:
                    break
                o1, o2, o3 = o, (o + 1) % O, (o + 2) % O
                if given_typical_periods and (frozen_mask[o1] or frozen_mask[o2] or frozen_mask[o3]):
                    continue
                triple_best_obj = current_obj
                triple_best_k: Optional[int] = None
                for k in range(K):
                    if assign[o1] == k and assign[o2] == k and assign[o3] == k:
                        continue
                    if not given_typical_periods and cluster_sizes_3 is not None:
                        would_empty = False
                        for c in (assign[o1], assign[o2], assign[o3]):
                            n_leave = (1 if assign[o1] == c else 0) + (1 if assign[o2] == c else 0) + (1 if assign[o3] == c else 0)
                            if cluster_sizes_3[c] - n_leave < 1:
                                would_empty = True
                                break
                        if would_empty:
                            continue
                    old_1, old_2, old_3 = assign[o1], assign[o2], assign[o3]
                    assign[o1] = assign[o2] = assign[o3] = k
                    try:
                        if given_typical_periods:
                            mapping_cand = _assign_to_mapping(
                                assign, original_period_ids, typical_period_indices
                            )
                            obj = objective(mapping_cand)
                        else:
                            obj = objective(assign_for_mean=assign)
                    finally:
                        assign[o1], assign[o2], assign[o3] = old_1, old_2, old_3
                    n_evals += 1
                    if obj < triple_best_obj:
                        triple_best_obj = obj
                        triple_best_k = k
                if triple_best_k is not None:
                    if not given_typical_periods and cluster_sizes_3 is not None:
                        cluster_sizes_3[assign[o1]] -= 1
                        cluster_sizes_3[assign[o2]] -= 1
                        cluster_sizes_3[assign[o3]] -= 1
                        cluster_sizes_3[triple_best_k] += 3
                    assign[o1] = assign[o2] = assign[o3] = triple_best_k
                    sync_state_from_assign()
                    n_swaps_3day += 1
                    n_passes_3day_done += 1
                    triple_found = True
                    if verbose:
                        print(
                            f"  3-day pass {n_passes_3day_done}: triple ({o1},{o2},{o3}) -> k={triple_best_k}, "
                            f"objective = {current_obj:.6f}, total 3-day swaps = {n_swaps_3day}"
                        )
                    break
            if not triple_found:
                break

    # 1-swap again after 3-day (only if any 3-day move was applied)
    if n_passes_3day_done > 0:
        for pass_idx in range(n_passes):
            improved_in_pass = 0
            day_order = list(range(O))
            if randomize_day_order:
                rng.shuffle(day_order)
            cluster_sizes = np.bincount(assign, minlength=K) if not given_typical_periods else None
            for o in day_order:
                if given_typical_periods and frozen_mask[o]:
                    continue
                k_current = assign[o]
                best_obj = current_obj
                best_k = k_current
                best_new_local_errs = []
                best_superlocal_update = None
                for k in range(K):
                    if k == k_current:
                        continue
                    if not given_typical_periods and cluster_sizes is not None and cluster_sizes[k_current] <= 1:
                        continue
                    if M_orig_local_per_day is not None or M_orig_superlocal_per_day is not None:
                        obj, new_local_errs, superlocal_update = objective_1swap(o, k)
                        n_evals += 1
                        if obj < best_obj:
                            best_obj = obj
                            best_k = k
                            best_new_local_errs = new_local_errs
                            best_superlocal_update = superlocal_update
                    else:
                        assign[o] = k
                        if given_typical_periods:
                            mapping = _assign_to_mapping(
                                assign, original_period_ids, typical_period_indices
                            )
                            obj = objective(mapping)
                        else:
                            obj = objective(assign_for_mean=assign)
                        n_evals += 1
                        if obj < best_obj:
                            best_obj = obj
                            best_k = k
                if best_k != k_current:
                    assign[o] = best_k
                    if not given_typical_periods and cluster_sizes is not None:
                        cluster_sizes[k_current] -= 1
                        cluster_sizes[best_k] += 1
                    current_obj = best_obj
                    if M_orig_local_per_day is not None and best_new_local_errs:
                        for (d, ed) in best_new_local_errs:
                            current_sum_local -= current_local_err[d]
                            current_local_err[d] = ed
                            current_sum_local += ed
                    if M_orig_superlocal_per_day is not None and best_superlocal_update is not None:
                        do, ed = best_superlocal_update
                        current_sum_superlocal -= current_superlocal_err[do]
                        current_superlocal_err[do] = ed
                        current_sum_superlocal += ed
                    n_swaps += 1
                    improved_in_pass += 1
                else:
                    assign[o] = k_current
            n_passes_actual += 1
            if verbose:
                print(
                    f"  1-swap (post-3day) pass {pass_idx + 1}: objective = {current_obj:.6f}, "
                    f"swaps in pass = {improved_in_pass}"
                )
            accepted_swaps_per_pass.append(improved_in_pass)
            if improved_in_pass == 0:
                break

    if given_typical_periods:
        mapping = _assign_to_mapping(assign, original_period_ids, typical_period_indices)
        typical_period_ids_final = None
    else:
        typical_period_ids_final = _representative_period_ids_from_assign(
            assign, original_period_ids, K
        )
        mapping = _assign_to_mapping(assign, original_period_ids, typical_period_ids_final)
    if not given_typical_periods:
        periods_data_eff_f, demands_data_eff_f = _mean_profiles_from_assign(
            periods_data, demands_data, original_period_ids, assign, K, vres_names
        )
        mapping_identity_f = {p: p for p in original_period_ids}
        M_agg_final = _metric_for_mapping(
            periods_data_eff_f,
            demands_data_eff_f,
            mapping_identity_f,
            metric_function,
            vres_names,
            scaling_method,
            "full_connectivity",
            vres_scales,
        )
    elif irregular:
        M_agg_final = _metric_for_mapping_irregular(
            periods_data,
            demands_data,
            original_period_ids,
            typical_period_indices,
            segment_lengths,
            typical_period_lengths,
            mapping,
            metric_function,
            vres_names,
            scaling_method,
            "full_connectivity",
            vres_scales,
            scaled_cache=scaled_cache,
            cache_self=cache_self,
        )
    else:
        M_agg_final = _metric_for_mapping(
            periods_data,
            demands_data,
            mapping,
            metric_function,
            vres_names,
            scaling_method,
            "full_connectivity",
            vres_scales,
        )
    final_global_obj = abs(M_orig - M_agg_final)
    final_local_err: Optional[float] = None
    final_superlocal_err: Optional[float] = None
    if M_orig_local_per_day is not None:
        final_loc_arr = np.empty(O, dtype=np.float64)
        for d in range(O):
            window_indices = window_indices_all[d]  # type: ignore[index]
            period_ids_window = [original_period_ids[i] for i in window_indices]
            if not given_typical_periods:
                M_agg_local = _metric_for_window(
                    periods_data_eff_f,
                    demands_data_eff_f,
                    period_ids_window,
                    mapping_identity_f,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
            elif irregular:
                M_agg_local = _metric_for_window_irregular(
                    periods_data,
                    demands_data,
                    original_period_ids,
                    typical_period_indices,
                    segment_lengths,
                    typical_period_lengths,
                    period_ids_window,
                    mapping,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                    scaled_cache=scaled_cache,
                    cache_self=cache_self,
                )
            else:
                M_agg_local = _metric_for_window(
                    periods_data,
                    demands_data,
                    period_ids_window,
                    mapping,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
            final_loc_arr[d] = abs(M_orig_local_per_day[d] - M_agg_local)
        final_local_err = _aggregate_per_day_errors_for_objective(final_loc_arr, worst_k_opt)
    if M_orig_superlocal_per_day is not None:
        final_sup_arr = np.empty(O, dtype=np.float64)
        for d in range(O):
            if not given_typical_periods:
                M_agg_super = _metric_for_window(
                    periods_data_eff_f,
                    demands_data_eff_f,
                    [original_period_ids[d]],
                    mapping_identity_f,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
            elif irregular:
                M_agg_super = _metric_for_window_irregular(
                    periods_data,
                    demands_data,
                    original_period_ids,
                    typical_period_indices,
                    segment_lengths,
                    typical_period_lengths,
                    [original_period_ids[d]],
                    mapping,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                    scaled_cache=scaled_cache,
                    cache_self=cache_self,
                )
            else:
                M_agg_super = _metric_for_window(
                    periods_data,
                    demands_data,
                    [original_period_ids[d]],
                    mapping,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
            final_sup_arr[d] = abs(M_orig_superlocal_per_day[d] - M_agg_super)
        final_superlocal_err = _aggregate_per_day_errors_for_objective(final_sup_arr, worst_k_opt)
    info: Dict[str, Any] = {
        "n_evals": n_evals,
        "n_metric_evals": n_evals,
        "n_swaps": n_swaps,
        "n_swaps_2": n_swaps_2,
        "n_swaps_3day": n_swaps_3day,
        "n_passes_done": n_passes_actual,
        "n_passes_3day_done": n_passes_3day_done,
        "n_passes_total_done": n_passes_actual + n_passes_2swap_done + n_passes_3day_done,
        "accepted_swaps_per_pass": accepted_swaps_per_pass,
        "n_passes_2swap_done": n_passes_2swap_done,
        "initial_objective": initial_obj,
        "final_objective": current_obj,
        "algorithm_time_s": float(time.perf_counter() - t_algo0),
        "final_global_objective": final_global_obj,
        "final_local_error": final_local_err,
        "final_superlocal_error": final_superlocal_err,
        "use_worst_local_superlocal_scores": worst_k_opt,
        "M_orig": M_orig,
        "M_agg": M_agg_final,
        "metric_name": metric_name_use,
    }
    info.update(
        _objective_partial_bundle(
            local_alpha=local_alpha,
            local_beta=local_beta,
            local_gamma=local_gamma,
            global_err=final_global_obj,
            local_mean_err=float(final_local_err) if final_local_err is not None else None,
            super_mean_err=float(final_superlocal_err) if final_superlocal_err is not None else None,
        )
    )
    if initial_solution == "random":
        info["random_init_attempts"] = int(random_init_attempts)
        info["random_init_feasible"] = bool(random_init_feasible) if random_init_feasible is not None else None
        info["random_init_max_attempts"] = int(max_attempts)
    _ro_single: Dict[str, Any] = {
        "restart_type": "single",
        "restart_index": 1,
        "initial_objective": initial_obj,
        "final_objective": current_obj,
        "n_evals": n_evals,
        "n_metric_evals": n_evals,
        "n_accepted_moves": n_swaps,
        "n_passes_done": n_passes_actual,
        "n_passes_2swap_done": n_passes_2swap_done,
        "n_passes_3day_done": n_passes_3day_done,
        "n_passes_total_done": n_passes_actual + n_passes_2swap_done + n_passes_3day_done,
        "accepted_swaps_per_pass": accepted_swaps_per_pass,
        "random_init_attempts": int(random_init_attempts) if initial_solution == "random" else None,
    }
    for k in _OBJECTIVE_PARTIAL_KEYS:
        if k in info:
            _ro_single[k] = info[k]
    info["restart_outcomes"] = [_ro_single]
    if not given_typical_periods and typical_period_ids_final is not None:
        info["typical_period_ids"] = typical_period_ids_final
    if not given_typical_periods:
        info["cluster_order"] = np.asarray(assign, dtype=int)
    return mapping, current_obj, info


@run_with_horizon_balance_if_needed
def run_local_search_assignment_fixed_neighbours(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    original_period_ids: List[int],
    vres_names: List[str],
    typical_period_indices: List[int],
    neighbour_clusters: List[List[int]],
    scaling_method: str = "full_capacity",
    vres_scales: Optional[Dict[int, Dict[str, float]]] = None,
    metric_name: Optional[str] = None,
    metric_param: Optional[float] = None,
    initial_solution: str = "random",
    initial_assignment: Optional[np.ndarray] = None,
    n_passes: int = 20,
    use_local_metric: bool = True,
    local_window_half: int = 7,
    local_alpha: float = 1.0,
    local_beta: float = 1.0,
    local_gamma: float = 1.0,
    use_worst_local_superlocal_scores: Optional[int] = None,
    random_seed: Optional[int] = None,
    verbose: bool = False,
    randomized_restarts: bool = False,
    n_restarts: int = 5,
    n_random_restarts: int = 0,
    n_heuristic_restarts: int = 0,
    randomize_cluster_order: bool = True,
    estimation_deviation_perc: Optional[float] = None,
    vres_max_capacity_by_name: Optional[Dict[str, float]] = None,
    metric_series_extension: Optional[str] = None,
    demand_columns_for_metric: Optional[List[str]] = None,
) -> Tuple[Dict[int, int], float, Dict[str, Any]]:
    """
    Local search for the fixed-neighbours regular mode.

    Constraint:
      - The neighbour_clusters argument defines groups of original days.
      - All days in the same neighbour cluster must always map to the same typical period.

    Objective:
      - Minimize local_alpha*|M_orig - M_agg| + local_beta*mean_d(|M_orig_local[d] - M_agg_local[d]|)
        + local_gamma*mean_d(|M_orig_super[d] - M_agg_super[d]|), depending on local_beta/local_gamma.

    Notes:
      - 2-swap and 3-day phases are intentionally not implemented (disabled for this mode).
      - typical_period_indices are fixed; there is no partition-mean / mean-typical update here.
    """

    from source_code.aggregation.clustering_core import (
        _metric_for_mapping,
        _metric_for_window,
        _scale_vres,
    )
    from source_code.aggregation.helpers.metric_series_extension import (
        resolve_wrapped_metric_function_for_local_search,
    )
    t_algo0 = time.perf_counter()

    metric_name_use = (metric_name or "max_storage").strip().lower()
    metric_function = resolve_wrapped_metric_function_for_local_search(
        metric_name_use,
        metric_param,
        metric_series_extension,
        vres_names,
        demand_columns_for_metric,
    )

    O = len(original_period_ids)
    if O == 0:
        return {}, float("inf"), {"error": "empty original_period_ids"}
    if not typical_period_indices:
        return {}, float("inf"), {"error": "typical_period_indices is empty"}

    typical_period_indices = [int(x) for x in typical_period_indices]
    K = len(typical_period_indices)

    # Normalize objective weights once so alpha/beta/gamma act as weighted-average coefficients.
    weight_sum = float(local_alpha) + float(local_beta) + float(local_gamma)
    if weight_sum > 0.0:
        local_alpha = float(local_alpha) / weight_sum
        local_beta = float(local_beta) / weight_sum
        local_gamma = float(local_gamma) / weight_sum
    else:
        local_alpha = 1.0 / 3.0
        local_beta = 1.0 / 3.0
        local_gamma = 1.0 / 3.0

    worst_k_opt: Optional[int] = None
    if use_worst_local_superlocal_scores is not None:
        worst_k_opt = int(use_worst_local_superlocal_scores)
        if worst_k_opt < 1:
            return (
                {},
                float("inf"),
                {"error": "use_worst_local_superlocal_scores must be a positive integer when not None"},
            )

    # Validate neighbour_clusters: interpret each entry as "day indices" into original_period_ids.
    if not neighbour_clusters:
        return {}, float("inf"), {"error": "neighbour_clusters is empty"}
    day_to_cluster = np.full(O, -1, dtype=int)
    cluster_to_o: List[List[int]] = []
    for members in neighbour_clusters:
        member_list = [int(o) for o in members]
        if not member_list:
            continue
        c_new = len(cluster_to_o)
        cluster_to_o.append(member_list)
        for o in member_list:
            if o < 0 or o >= O:
                return {}, float("inf"), {"error": f"neighbour_clusters member index out of range: {o} (O={O})"}
            if day_to_cluster[o] != -1:
                return {}, float("inf"), {"error": "neighbour_clusters overlap detected"}
            day_to_cluster[o] = c_new

    # S after filtering empties; ensure all days are covered.
    S = len(cluster_to_o)
    if np.any(day_to_cluster == -1):
        return {}, float("inf"), {"error": "neighbour_clusters do not cover all days"}

    # Precompute cluster sizes and allowed typical candidate indices.
    cluster_sizes = np.asarray([len(m) for m in cluster_to_o], dtype=int)

    typical_pid_to_k = {int(pid): k for k, pid in enumerate(typical_period_indices)}

    frozen_cluster = np.zeros(S, dtype=bool)
    frozen_cluster_k = np.zeros(S, dtype=int)
    allowed_k: List[List[int]] = [[] for _ in range(S)]
    for c in range(S):
        members = cluster_to_o[c]
        present_ks = sorted({typical_pid_to_k.get(original_period_ids[o], None) for o in members} - {None})  # type: ignore[arg-type]
        if len(present_ks) == 1:
            frozen_cluster[c] = True
            frozen_cluster_k[c] = int(present_ks[0])
            allowed_k[c] = [int(present_ks[0])]
        elif len(present_ks) > 1:
            # Exception: if a neighbour cluster contains multiple typical days, the segment representative
            # can be chosen among those typicals (others in that cluster may stop representing themselves).
            allowed_k[c] = [int(k) for k in present_ks]
        else:
            allowed_k[c] = list(range(K))

    # Ensure all typicals exist in periods_data/original_period_ids.
    # (If not, the metric objective is undefined anyway.)
    for tp_id in typical_period_indices:
        if int(tp_id) not in periods_data:
            return {}, float("inf"), {"error": f"typical_period_id {tp_id} not present in periods_data"}

    period_ids_sorted = sorted(periods_data.keys())
    pid_to_o = {int(pid): idx for idx, pid in enumerate(original_period_ids)}
    order_o = np.array([pid_to_o[int(pid)] for pid in period_ids_sorted], dtype=int)

    sample_dem = np.asarray(demands_data[typical_period_indices[0]])
    use_fast_metric = sample_dem.ndim == 1

    if use_fast_metric:
        T_k = int(sample_dem.shape[-1])
        scaled_typ_vres = {n: np.zeros((K, T_k), dtype=np.float64) for n in vres_names}
        typ_demand = np.zeros((K, T_k), dtype=np.float64)
        for kk, tp_id in enumerate(typical_period_indices):
            prof_vres = periods_data[tp_id]
            prof_dem = np.asarray(demands_data[tp_id], dtype=np.float64).ravel()
            scaled = _scale_vres(prof_vres, demands_data[tp_id], tp_id, scaling_method, vres_scales)
            typ_demand[kk, :] = prof_dem
            for n in vres_names:
                scaled_arr = np.asarray(scaled[n], dtype=np.float64).ravel()
                scaled_typ_vres[n][kk, :] = scaled_arr

        def _metric_from_assign(assign_day: np.ndarray) -> float:
            a_sorted = assign_day[order_o]
            vlist = [scaled_typ_vres[n][a_sorted, :].reshape(-1) for n in vres_names]
            d = typ_demand[a_sorted, :].reshape(-1)
            return float(metric_function(vlist, d))

        def _metric_from_assign_window(assign_day: np.ndarray, window_o_indices: List[int]) -> float:
            a_w = assign_day[np.asarray(window_o_indices, dtype=int)]
            vlist = [scaled_typ_vres[n][a_w, :].reshape(-1) for n in vres_names]
            d = typ_demand[a_w, :].reshape(-1)
            return float(metric_function(vlist, d))
    else:

        def _mapping_from_assign_day(assign_day: np.ndarray) -> Dict[int, int]:
            m: Dict[int, int] = {
                int(original_period_ids[o]): int(typical_period_indices[int(assign_day[o])])
                for o in range(O)
            }
            for tp in typical_period_indices:
                m[int(tp)] = int(tp)
            return m

        def _metric_from_assign(assign_day: np.ndarray) -> float:
            m = _mapping_from_assign_day(assign_day)
            return float(
                _metric_for_mapping(
                    periods_data,
                    demands_data,
                    m,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
            )

        def _metric_from_assign_window(assign_day: np.ndarray, window_o_indices: List[int]) -> float:
            m = _mapping_from_assign_day(assign_day)
            period_ids_window = [int(original_period_ids[i]) for i in window_o_indices]
            return float(
                _metric_for_window(
                    periods_data,
                    demands_data,
                    period_ids_window,
                    m,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
            )

    # Baseline metrics on the original horizon (identity mapping).
    mapping_identity = {int(pid): int(pid) for pid in original_period_ids}
    M_orig = _metric_for_mapping(
        periods_data,
        demands_data,
        mapping_identity,
        metric_function,
        vres_names,
        scaling_method,
        "full_connectivity",
        vres_scales,
    )

    # Local metric terms.
    window_len = 2 * local_window_half + 1 if (use_local_metric and local_beta != 0 and local_window_half > 0) else 0
    window_indices_all: Optional[List[List[int]]] = None
    M_orig_local_per_day: Optional[List[float]] = None
    if window_len > 0:
        window_indices_all = [
            [(d - local_window_half + i + O) % O for i in range(window_len)]
            for d in range(O)
        ]
        M_orig_local_per_day = []
        for d in range(O):
            window_o = window_indices_all[d]
            period_ids_window = [int(original_period_ids[i]) for i in window_o]
            identity_map = {pid: pid for pid in period_ids_window}
            m_local = _metric_for_window(
                periods_data,
                demands_data,
                period_ids_window,
                identity_map,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
            )
            M_orig_local_per_day.append(float(m_local))

    M_orig_superlocal_per_day: Optional[List[float]] = None
    if use_local_metric and local_gamma != 0:
        M_orig_superlocal_per_day = []
        for d in range(O):
            pid_d = int(original_period_ids[d])
            single_period_ids = [pid_d]
            identity_single = {pid_d: pid_d}
            m_super = _metric_for_window(
                periods_data,
                demands_data,
                single_period_ids,
                identity_single,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
            )
            M_orig_superlocal_per_day.append(float(m_super))

    # Neighbour-cluster affected sets for incremental updates.
    affected_windows_for_cluster: List[List[int]] = []
    if window_len > 0 and M_orig_local_per_day is not None:
        for c in range(S):
            affected: set[int] = set()
            for o in cluster_to_o[c]:
                for dd in range(o - local_window_half, o + local_window_half + 1):
                    affected.add(int(dd % O))
            affected_windows_for_cluster.append(sorted(affected))
    else:
        affected_windows_for_cluster = [[] for _ in range(S)]

    # Deviation constraint (estimation_deviation_perc) adapted to cluster moves.
    use_dev_constraint = (
        estimation_deviation_perc is not None
        and estimation_deviation_perc >= 0
    )
    dev_threshold_base = float(min(1.0, estimation_deviation_perc)) if use_dev_constraint else 0.0

    D_orig = 0.0
    S_orig = 0.0
    typical_totals_demand = np.zeros(K, dtype=np.float64)
    typical_totals_supply = np.zeros(K, dtype=np.float64)
    active_vres: List[str] = []
    if use_dev_constraint:
        # Total original demand/supply.
        D_orig = sum(float(np.sum(demands_data[int(pid)])) for pid in original_period_ids)
        # Identify active VRES: positive max-cap AND non-zero time series.
        for vname in vres_names:
            cap_ok = True
            if vres_max_capacity_by_name is not None and vname in vres_max_capacity_by_name:
                try:
                    cap_ok = float(vres_max_capacity_by_name[vname]) > 0
                except (TypeError, ValueError):
                    cap_ok = False
            if not cap_ok:
                continue
            total_v = 0.0
            for pid in original_period_ids:
                arr = periods_data[int(pid)].get(vname)
                if arr is None:
                    continue
                total_v += float(np.sum(arr))
            if abs(total_v) > 0:
                active_vres.append(vname)
                # For supply, sum over all timesteps and days for those active vres.
                for pid in original_period_ids:
                    arr = periods_data[int(pid)].get(vname)
                    if arr is not None:
                        S_orig += float(np.sum(arr))

        for k, tp_id in enumerate(typical_period_indices):
            typical_totals_demand[k] = float(np.sum(demands_data[tp_id]))
            s_tot = 0.0
            for vname in active_vres:
                arr = periods_data[tp_id].get(vname)
                if arr is not None:
                    s_tot += float(np.sum(arr))
            typical_totals_supply[k] = s_tot

    def _assignment_deviation_for_totals(D_agg: float, S_agg: float) -> Tuple[float, float]:
        dev_D = 0.0 if D_orig <= 0 else abs(D_agg - D_orig) / D_orig
        dev_S = 0.0 if S_orig <= 0 else abs(S_agg - S_orig) / S_orig
        return dev_D, dev_S

    def _compute_counts_from_cluster_assign(cluster_assign: np.ndarray) -> np.ndarray:
        counts = np.zeros(K, dtype=int)
        for c in range(S):
            counts[int(cluster_assign[c])] += int(cluster_sizes[c])
        return counts

    def _build_assign_day_from_cluster_assign(cluster_assign: np.ndarray) -> np.ndarray:
        assign_day = np.zeros(O, dtype=int)
        for o in range(O):
            assign_day[o] = int(cluster_assign[int(day_to_cluster[o])])
        return assign_day

    def _compute_current_errors(assign_day: np.ndarray) -> Tuple[float, float, np.ndarray, float, np.ndarray, float]:
        """Return (M_agg, global_err, local_err_arr, sum_local_err, super_err_arr, sum_super_err)."""
        M_agg = _metric_from_assign(assign_day)
        global_err = abs(M_orig - M_agg)

        if window_len > 0 and M_orig_local_per_day is not None:
            assert window_indices_all is not None
            local_err = np.zeros(O, dtype=np.float64)
            for d in range(O):
                M_agg_local = _metric_from_assign_window(assign_day, window_indices_all[d])
                local_err[d] = abs(M_orig_local_per_day[d] - M_agg_local)
            sum_local = float(np.sum(local_err))
        else:
            local_err = np.zeros(O, dtype=np.float64)
            sum_local = 0.0

        if M_orig_superlocal_per_day is not None:
            super_err = np.zeros(O, dtype=np.float64)
            for d in range(O):
                M_agg_super = _metric_from_assign_window(assign_day, [d])
                super_err[d] = abs(M_orig_superlocal_per_day[d] - M_agg_super)
            sum_super = float(np.sum(super_err))
        else:
            super_err = np.zeros(O, dtype=np.float64)
            sum_super = 0.0

        return M_agg, float(global_err), local_err, sum_local, super_err, sum_super

    def _objective_from_current(
        global_err: float,
        local_err: np.ndarray,
        super_err: np.ndarray,
    ) -> float:
        obj = local_alpha * global_err
        if window_len > 0 and M_orig_local_per_day is not None and local_beta != 0:
            obj += local_beta * _aggregate_per_day_errors_for_objective(local_err, worst_k_opt)
        if M_orig_superlocal_per_day is not None and local_gamma != 0:
            obj += local_gamma * _aggregate_per_day_errors_for_objective(super_err, worst_k_opt)
        return float(obj)

    def _eval_move_candidate(
        c: int,
        k_new: int,
        cluster_assign: np.ndarray,
        assign_day: np.ndarray,
        current_obj: float,
        current_local_err: np.ndarray,
        current_sum_local: float,
        current_super_err: np.ndarray,
        current_sum_super: float,
        current_D_agg_reg: float,
        current_S_agg_reg: float,
    ) -> float:
        k_old = int(cluster_assign[c])
        if k_new == k_old:
            return current_obj

        # Deviation constraint: only reject candidates that violate bounds.
        if use_dev_constraint:
            delta = int(cluster_sizes[c])
            D_cand = current_D_agg_reg + delta * (typical_totals_demand[k_new] - typical_totals_demand[k_old])
            S_cand = current_S_agg_reg + delta * (typical_totals_supply[k_new] - typical_totals_supply[k_old])
            dev_D, dev_S = _assignment_deviation_for_totals(D_cand, S_cand)
            if dev_D > dev_threshold_base or dev_S > dev_threshold_base:
                return float("inf")

        members = cluster_to_o[c]

        # Temp apply candidate.
        for o in members:
            assign_day[o] = k_new

        M_agg_cand = _metric_from_assign(assign_day)
        global_err_cand = abs(M_orig - M_agg_cand)

        local_err_cand = current_local_err
        if window_len > 0 and M_orig_local_per_day is not None and local_beta != 0:
            local_err_cand = current_local_err.copy()
            affected = affected_windows_for_cluster[c]
            assert window_indices_all is not None
            for d in affected:
                M_agg_local = _metric_from_assign_window(assign_day, window_indices_all[d])
                local_err_cand[d] = abs(M_orig_local_per_day[d] - M_agg_local)

        super_err_cand = current_super_err
        if M_orig_superlocal_per_day is not None and local_gamma != 0:
            super_err_cand = current_super_err.copy()
            super_days = members
            for d in super_days:
                M_agg_super = _metric_from_assign_window(assign_day, [d])
                super_err_cand[d] = abs(M_orig_superlocal_per_day[d] - M_agg_super)

        obj_cand = _objective_from_current(global_err_cand, local_err_cand, super_err_cand)

        # Restore.
        for o in members:
            assign_day[o] = k_old

        return obj_cand

    def _apply_move_and_update_state(
        c: int,
        k_new: int,
        cluster_assign: np.ndarray,
        assign_day: np.ndarray,
        current_local_err: np.ndarray,
        current_sum_local: float,
        current_super_err: np.ndarray,
        current_sum_super: float,
        current_D_agg_reg: float,
        current_S_agg_reg: float,
    ) -> Tuple[float, float, float, np.ndarray, float, np.ndarray, float]:
        k_old = int(cluster_assign[c])
        if k_new == k_old:
            M_agg, global_err, local_err, sum_local, super_err, sum_super = _compute_current_errors(assign_day)
            current_obj = _objective_from_current(global_err, local_err, super_err)
            return current_obj, current_sum_local, current_sum_super, current_local_err, current_sum_local, current_super_err, current_sum_super

        members = cluster_to_o[c]
        # Apply.
        cluster_assign[c] = k_new
        for o in members:
            assign_day[o] = k_new

        if use_dev_constraint:
            delta = int(cluster_sizes[c])
            current_D_agg_reg = current_D_agg_reg + delta * (typical_totals_demand[k_new] - typical_totals_demand[k_old])
            current_S_agg_reg = current_S_agg_reg + delta * (typical_totals_supply[k_new] - typical_totals_supply[k_old])

        # Update global/local/super errors incrementally.
        M_agg_cand = _metric_from_assign(assign_day)
        global_err_cand = abs(M_orig - M_agg_cand)

        sum_local_cand = current_sum_local
        if window_len > 0 and M_orig_local_per_day is not None and local_beta != 0:
            affected = affected_windows_for_cluster[c]
            if affected:
                sum_old = float(np.sum(current_local_err[affected]))
            else:
                sum_old = 0.0
            sum_new = 0.0
            assert window_indices_all is not None
            for d in affected:
                M_agg_local = _metric_from_assign_window(assign_day, window_indices_all[d])
                new_err = abs(M_orig_local_per_day[d] - M_agg_local)
                sum_new += new_err
                current_local_err[d] = new_err
            sum_local_cand = current_sum_local - sum_old + sum_new
        else:
            sum_local_cand = 0.0

        sum_super_cand = current_sum_super
        if M_orig_superlocal_per_day is not None and local_gamma != 0:
            super_days = members
            sum_old = float(np.sum(current_super_err[super_days])) if super_days else 0.0
            sum_new = 0.0
            for d in super_days:
                M_agg_super = _metric_from_assign_window(assign_day, [d])
                new_err = abs(M_orig_superlocal_per_day[d] - M_agg_super)
                sum_new += new_err
                current_super_err[d] = new_err
            sum_super_cand = current_sum_super - sum_old + sum_new
        else:
            sum_super_cand = 0.0

        current_obj = _objective_from_current(global_err_cand, current_local_err, current_super_err)
        sum_local_cand = float(np.sum(current_local_err))
        sum_super_cand = float(np.sum(current_super_err))
        return (
            current_obj,
            current_D_agg_reg,
            current_S_agg_reg,
            current_local_err,
            sum_local_cand,
            current_super_err,
            sum_super_cand,
        )

    def _run_once(
        initial_solution_local: str,
        seed: Optional[int],
    ) -> Tuple[Dict[int, int], float, Dict[str, Any]]:
        rng = random.Random(seed) if seed is not None else random

        # Cluster assignment init.
        cluster_assign = np.zeros(S, dtype=int)
        if initial_solution_local == "all_first":
            raise ValueError(
                "initial_solution='all_first' is no longer supported; use 'random' or 'from_k_m'."
            )
        elif initial_solution_local == "random":
            for c in range(S):
                if frozen_cluster[c]:
                    cluster_assign[c] = frozen_cluster_k[c]
                else:
                    cluster_assign[c] = int(rng.choice(allowed_k[c]))
            # Optional: resample if deviation constraint is active.
            if use_dev_constraint:
                counts = _compute_counts_from_cluster_assign(cluster_assign)
                D_agg = float(np.dot(counts, typical_totals_demand))
                S_agg = float(np.dot(counts, typical_totals_supply))
                dev_D, dev_S = _assignment_deviation_for_totals(D_agg, S_agg)
                if dev_D > dev_threshold_base or dev_S > dev_threshold_base:
                    # Try a few times; if still infeasible, proceed anyway (matches the spirit
                    # of local_search_assignment's "try then accept" behaviour).
                    max_attempts = max(10 * K, 100)
                    attempts = 0
                    while attempts < max_attempts:
                        for c in range(S):
                            if frozen_cluster[c]:
                                cluster_assign[c] = frozen_cluster_k[c]
                            else:
                                cluster_assign[c] = int(rng.choice(allowed_k[c]))
                        counts = _compute_counts_from_cluster_assign(cluster_assign)
                        D_agg = float(np.dot(counts, typical_totals_demand))
                        S_agg = float(np.dot(counts, typical_totals_supply))
                        dev_D, dev_S = _assignment_deviation_for_totals(D_agg, S_agg)
                        if dev_D <= dev_threshold_base and dev_S <= dev_threshold_base:
                            break
                        attempts += 1
        elif initial_solution_local == "from_k_m":
            if initial_assignment is None:
                raise ValueError("initial_solution='from_k_m' requires initial_assignment")
            a = np.asarray(initial_assignment, dtype=int).ravel()[:O]
            a = np.clip(a, 0, K - 1)
            # Initial cluster rep: collapse day reps.
            for c in range(S):
                if frozen_cluster[c]:
                    cluster_assign[c] = frozen_cluster_k[c]
                    continue
                members = cluster_to_o[c]
                distinct = sorted({int(a[o]) for o in members})
                # Only keep candidates that are allowed by the typical-day presence exception.
                distinct = [k for k in distinct if k in set(allowed_k[c])]
                if not distinct:
                    cluster_assign[c] = int(allowed_k[c][0])
                else:
                    cluster_assign[c] = int(distinct[0])
        else:
            raise ValueError(
                f"initial_solution must be 'random' or 'from_k_m'; got {initial_solution_local!r}"
            )

        assign_day = _build_assign_day_from_cluster_assign(cluster_assign)

        # Current objective state + error arrays.
        M_agg, global_err, local_err, sum_local, super_err, sum_super = _compute_current_errors(assign_day)
        current_obj = _objective_from_current(global_err, local_err, super_err)

        # Deviation bookkeeping.
        counts = _compute_counts_from_cluster_assign(cluster_assign)
        current_D_agg_reg = float(np.dot(counts, typical_totals_demand)) if use_dev_constraint else 0.0
        current_S_agg_reg = float(np.dot(counts, typical_totals_supply)) if use_dev_constraint else 0.0

        n_evals = 1
        n_swaps = 0

        # Heuristic pre-step: synchronize inconsistent neighbour clusters before normal local search.
        if initial_solution_local == "from_k_m" and initial_assignment is not None:
            # For each cluster, consider the distinct typical reps used by the heuristic within that cluster.
            a = np.asarray(initial_assignment, dtype=int).ravel()[:O]
            a = np.clip(a, 0, K - 1)
            for c in range(S):
                if frozen_cluster[c]:
                    continue
                members = cluster_to_o[c]
                distinct = sorted({int(a[o]) for o in members})
                distinct = [k for k in distinct if k in set(allowed_k[c])]
                if len(distinct) <= 1:
                    continue
                k_old = int(cluster_assign[c])
                best_k = k_old
                best_obj = current_obj
                for k_new in distinct:
                    if k_new == k_old:
                        continue
                    obj_cand = _eval_move_candidate(
                        c,
                        k_new,
                        cluster_assign,
                        assign_day,
                        current_obj,
                        local_err,
                        sum_local,
                        super_err,
                        sum_super,
                        current_D_agg_reg,
                        current_S_agg_reg,
                    )
                    n_evals += 1
                    if obj_cand < best_obj:
                        best_obj = obj_cand
                        best_k = k_new
                if best_k != k_old:
                    (
                        current_obj,
                        current_D_agg_reg,
                        current_S_agg_reg,
                        local_err,
                        sum_local,
                        super_err,
                        sum_super,
                    ) = _apply_move_and_update_state(
                        c,
                        best_k,
                        cluster_assign,
                        assign_day,
                        local_err,
                        sum_local,
                        super_err,
                        sum_super,
                        current_D_agg_reg,
                        current_S_agg_reg,
                    )
                    n_swaps += 1

        initial_obj_pre_search = float(current_obj)

        # Main local search (cluster-level 1-swap only).
        cluster_order = list(range(S))
        accepted_swaps_per_pass: List[int] = []
        for pass_idx in range(n_passes):
            if randomize_cluster_order:
                rng.shuffle(cluster_order)

            improved_in_pass = 0
            for c in cluster_order:
                if frozen_cluster[c]:
                    continue
                k_current = int(cluster_assign[c])
                best_k = k_current
                best_obj = current_obj

                for k_new in allowed_k[c]:
                    if k_new == k_current:
                        continue
                    obj_cand = _eval_move_candidate(
                        c,
                        int(k_new),
                        cluster_assign,
                        assign_day,
                        current_obj,
                        local_err,
                        sum_local,
                        super_err,
                        sum_super,
                        current_D_agg_reg,
                        current_S_agg_reg,
                    )
                    n_evals += 1
                    if obj_cand < best_obj:
                        best_obj = obj_cand
                        best_k = int(k_new)

                if best_k != k_current:
                    (
                        current_obj,
                        current_D_agg_reg,
                        current_S_agg_reg,
                        local_err,
                        sum_local,
                        super_err,
                        sum_super,
                    ) = _apply_move_and_update_state(
                        c,
                        best_k,
                        cluster_assign,
                        assign_day,
                        local_err,
                        sum_local,
                        super_err,
                        sum_super,
                        current_D_agg_reg,
                        current_S_agg_reg,
                    )
                    n_swaps += 1
                    improved_in_pass += 1

            if verbose:
                print(
                    f"  Fixed-neighbours pass {pass_idx + 1}/{n_passes}: objective={current_obj:.6f}, swaps={improved_in_pass}"
                )
            accepted_swaps_per_pass.append(improved_in_pass)
            if improved_in_pass == 0:
                break

        # Build final mapping.
        mapping: Dict[int, int] = {}
        for o in range(O):
            pid = int(original_period_ids[o])
            k = int(assign_day[o])
            mapping[pid] = int(typical_period_indices[k])

        M_agg_final, g_err_f, local_err_f, sum_l_f, super_err_f, sum_s_f = _compute_current_errors(assign_day)
        final_local_mean = (
            float(_aggregate_per_day_errors_for_objective(local_err_f, worst_k_opt))
            if window_len > 0 and M_orig_local_per_day is not None and local_beta != 0
            else None
        )
        final_super_mean = (
            float(_aggregate_per_day_errors_for_objective(super_err_f, worst_k_opt))
            if M_orig_superlocal_per_day is not None and local_gamma != 0
            else None
        )

        info: Dict[str, Any] = {
            "n_evals": n_evals,
            "n_metric_evals": n_evals,
            "n_swaps": n_swaps,
            "n_passes_done": pass_idx + 1 if 'pass_idx' in locals() else n_passes,
            "n_passes_2swap_done": 0,
            "n_passes_3day_done": 0,
            "n_passes_total_done": pass_idx + 1 if 'pass_idx' in locals() else n_passes,
            "accepted_swaps_per_pass": accepted_swaps_per_pass,
            "initial_objective": initial_obj_pre_search,
            "final_objective": float(current_obj),
            "algorithm_time_s": float(time.perf_counter() - t_algo0),
            "M_orig": float(M_orig),
            "M_agg": float(M_agg_final),
            "metric_name": metric_name_use,
            "n_neighbour_clusters": S,
            "final_global_objective": float(g_err_f),
            "final_local_error": final_local_mean,
            "final_superlocal_error": final_super_mean,
            "use_worst_local_superlocal_scores": worst_k_opt,
        }
        info.update(
            _objective_partial_bundle(
                local_alpha=local_alpha,
                local_beta=local_beta,
                local_gamma=local_gamma,
                global_err=float(g_err_f),
                local_mean_err=final_local_mean,
                super_mean_err=final_super_mean,
            )
        )

        return mapping, float(current_obj), info

    return _run_restart_strategy(
        run_once=_run_once,
        initial_solution=initial_solution,
        random_seed=random_seed,
        randomized_restarts=randomized_restarts,
        n_restarts=n_restarts,
        n_random_restarts=n_random_restarts,
        n_heuristic_restarts=n_heuristic_restarts,
        has_heuristic_initial=initial_assignment is not None,
        verbose=verbose,
        verbose_prefix="Fixed-neighbours",
    )


@run_with_horizon_balance_if_needed
def run_local_search_assignment_fixed_neighbours_partition_mean(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    original_period_ids: List[int],
    vres_names: List[str],
    neighbour_clusters: List[List[int]],
    no_typical_periods: int,
    scaling_method: str = "full_capacity",
    vres_scales: Optional[Dict[int, Dict[str, float]]] = None,
    metric_name: Optional[str] = None,
    metric_param: Optional[float] = None,
    initial_solution: str = "random",
    initial_assignment: Optional[np.ndarray] = None,
    n_passes: int = 20,
    use_local_metric: bool = True,
    local_window_half: int = 7,
    local_alpha: float = 1.0,
    local_beta: float = 1.0,
    local_gamma: float = 1.0,
    use_worst_local_superlocal_scores: Optional[int] = None,
    random_seed: Optional[int] = None,
    verbose: bool = False,
    randomized_restarts: bool = False,
    n_restarts: int = 5,
    n_random_restarts: int = 0,
    n_heuristic_restarts: int = 0,
    randomize_cluster_order: bool = True,
    metric_series_extension: Optional[str] = None,
    demand_columns_for_metric: Optional[List[str]] = None,
) -> Tuple[Dict[int, int], float, Dict[str, Any]]:
    """
    Fixed-neighbours constraint + partition-mean local search.

    Neighbour clusters define groups of original days. All days in the same neighbour
    cluster must always share the same typical-cluster assignment, and typical periods
    are the mean profiles of all days assigned to each cluster (partition mean).
    """
    from source_code.aggregation.clustering_core import _metric_for_mapping, _metric_for_window
    from source_code.aggregation.helpers.metric_series_extension import (
        resolve_wrapped_metric_function_for_local_search,
    )

    metric_name_use = (metric_name or "efficiency_metric").strip().lower()
    metric_function = resolve_wrapped_metric_function_for_local_search(
        metric_name_use,
        metric_param,
        metric_series_extension,
        vres_names,
        demand_columns_for_metric,
    )

    O = len(original_period_ids)
    if O == 0:
        return {}, float("inf"), {"error": "empty original_period_ids"}
    if no_typical_periods is None or int(no_typical_periods) <= 0:
        return {}, float("inf"), {"error": "no_typical_periods must be > 0"}
    K = int(no_typical_periods)

    # Normalize objective weights once so alpha/beta/gamma act as weighted-average coefficients.
    weight_sum = float(local_alpha) + float(local_beta) + float(local_gamma)
    if weight_sum > 0.0:
        local_alpha = float(local_alpha) / weight_sum
        local_beta = float(local_beta) / weight_sum
        local_gamma = float(local_gamma) / weight_sum
    else:
        local_alpha = 1.0 / 3.0
        local_beta = 1.0 / 3.0
        local_gamma = 1.0 / 3.0

    worst_k_opt: Optional[int] = None
    if use_worst_local_superlocal_scores is not None:
        worst_k_opt = int(use_worst_local_superlocal_scores)
        if worst_k_opt < 1:
            return (
                {},
                float("inf"),
                {"error": "use_worst_local_superlocal_scores must be a positive integer when not None"},
            )

    if not neighbour_clusters:
        return {}, float("inf"), {"error": "neighbour_clusters is empty"}

    # Validate neighbour_clusters and convert to cluster_to_o (indices into original_period_ids).
    day_to_cluster = np.full(O, -1, dtype=int)
    cluster_to_o: List[List[int]] = []
    for members in neighbour_clusters:
        member_list = [int(o) for o in members]
        if not member_list:
            continue
        c_new = len(cluster_to_o)
        cluster_to_o.append(member_list)
        for o in member_list:
            if o < 0 or o >= O:
                return {}, float("inf"), {"error": f"neighbour_clusters member index out of range: {o} (O={O})"}
            if day_to_cluster[o] != -1:
                return {}, float("inf"), {"error": "neighbour_clusters overlap detected"}
            day_to_cluster[o] = c_new

    S = len(cluster_to_o)
    if np.any(day_to_cluster == -1):
        return {}, float("inf"), {"error": "neighbour_clusters do not cover all days"}

    # With the group constraint, each typical cluster must receive at least one neighbour cluster
    # to keep partition-mean state well-defined (no empty clusters), mirroring regular partition-mean.
    if K > S:
        return {}, float("inf"), {
            "error": f"no_typical_periods (K={K}) cannot exceed neighbour clusters (S={S}) under fixed-neighbours partition-mean constraint"
        }

    # Precompute member sums for fast aggregate mean recomputation.
    # Each cluster c stores: member_sum_vres[c][n], member_sum_demand[c], and members_set[c].
    members_set: List[set[int]] = []
    member_sum_vres: List[Dict[str, np.ndarray]] = []
    member_sum_demand: List[np.ndarray] = []
    member_delta: List[int] = []
    for c in range(S):
        members = cluster_to_o[c]
        members_set.append(set(members))
        member_delta.append(len(members))
        # Accumulate in float64 for stable mean computations.
        sum_v = {n: None for n in vres_names}
        sum_d = None
        for o in members:
            pid = int(original_period_ids[o])
            for n in vres_names:
                arr = np.asarray(periods_data[pid][n], dtype=np.float64)
                if sum_v[n] is None:
                    sum_v[n] = arr.copy()
                else:
                    sum_v[n] = sum_v[n] + arr
            d_arr = np.asarray(demands_data[pid], dtype=np.float64)
            if sum_d is None:
                sum_d = d_arr.copy()
            else:
                sum_d = sum_d + d_arr
        # Defensive: should never be None because cluster_to_o[c] is non-empty.
        member_sum_vres.append({n: sum_v[n] if sum_v[n] is not None else np.zeros_like(next(iter(periods_data[int(original_period_ids[members[0]])].values()))) for n in vres_names})
        member_sum_demand.append(sum_d if sum_d is not None else np.zeros(1, dtype=np.float64))

    mapping_identity = {int(pid): int(pid) for pid in original_period_ids}

    # Baseline metric on the original horizon (assignment-independent).
    M_orig = _metric_for_mapping(
        periods_data,
        demands_data,
        mapping_identity,
        metric_function,
        vres_names,
        scaling_method,
        "full_connectivity",
        vres_scales,
    )

    # Local window indices for local error terms.
    window_len = 2 * local_window_half + 1 if (use_local_metric and local_beta != 0.0 and local_window_half > 0) else 0
    window_indices_all: Optional[List[List[int]]] = None
    M_orig_local_per_day: Optional[List[float]] = None
    if window_len > 0:
        window_indices_all = [
            [(d - local_window_half + i + O) % O for i in range(window_len)]
            for d in range(O)
        ]
        M_orig_local_per_day = []
        for d in range(O):
            window_o = window_indices_all[d]
            period_ids_window = [int(original_period_ids[i]) for i in window_o]
            m_local = _metric_for_window(
                periods_data,
                demands_data,
                period_ids_window,
                mapping_identity,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
            )
            M_orig_local_per_day.append(float(m_local))

    M_orig_superlocal_per_day: Optional[List[float]] = None
    if use_local_metric and local_gamma != 0.0:
        M_orig_superlocal_per_day = []
        for d in range(O):
            pid_d = int(original_period_ids[d])
            m_super = _metric_for_window(
                periods_data,
                demands_data,
                [pid_d],
                mapping_identity,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
            )
            M_orig_superlocal_per_day.append(float(m_super))

    # Affected windows for incremental-ish local error updates: windows that contain any moved day.
    affected_windows_for_cluster: List[List[int]] = []
    if window_len > 0 and M_orig_local_per_day is not None:
        for c in range(S):
            affected: set[int] = set()
            for o in cluster_to_o[c]:
                for dd in range(o - local_window_half, o + local_window_half + 1):
                    affected.add(int(dd % O))
            affected_windows_for_cluster.append(sorted(affected))
    else:
        affected_windows_for_cluster = [[] for _ in range(S)]

    def _apply_trial_move_to_state(
        state: Dict[str, Any],
        c: int,
        k_old: int,
        k_new: int,
        member_sum_v: Dict[str, np.ndarray],
        member_sum_d: np.ndarray,
        delta: int,
    ) -> None:
        """Temporarily modify state['periods_data_eff']/['demands_data_eff'] for evaluating a candidate."""
        if k_new == k_old:
            return

        count_old_new = int(state["count"][k_old]) - delta
        count_new_new = int(state["count"][k_new]) + delta
        nk_old_new = max(count_old_new, 1)
        nk_new_new = max(count_new_new, 1)

        # Compute updated mean profiles for the two affected typical clusters.
        mean_v_old_new: Dict[str, np.ndarray] = {}
        mean_v_new_new: Dict[str, np.ndarray] = {}
        for n in vres_names:
            sum_old_new = state["sum_vres"][k_old][n] - member_sum_v[n]
            sum_new_new = state["sum_vres"][k_new][n] + member_sum_v[n]
            mean_v_old_new[n] = sum_old_new / nk_old_new
            mean_v_new_new[n] = sum_new_new / nk_new_new

        sum_d_old_new = state["sum_demand"][k_old] - member_sum_d
        sum_d_new_new = state["sum_demand"][k_new] + member_sum_d
        mean_d_old_new = sum_d_old_new / nk_old_new
        mean_d_new_new = sum_d_new_new / nk_new_new

        member_set = members_set[c]

        # Update effective profiles for days in the affected clusters.
        for o_prime in state["cluster_to_o"][k_old]:
            pid = int(original_period_ids[o_prime])
            if o_prime in member_set:
                for n in vres_names:
                    state["periods_data_eff"][pid][n][:] = mean_v_new_new[n]
                state["demands_data_eff"][pid][:] = mean_d_new_new
            else:
                for n in vres_names:
                    state["periods_data_eff"][pid][n][:] = mean_v_old_new[n]
                state["demands_data_eff"][pid][:] = mean_d_old_new

        for o_prime in state["cluster_to_o"][k_new]:
            pid = int(original_period_ids[o_prime])
            for n in vres_names:
                state["periods_data_eff"][pid][n][:] = mean_v_new_new[n]
            state["demands_data_eff"][pid][:] = mean_d_new_new

    def _compute_candidate_objective(
        state: Dict[str, Any],
        c: int,
        k_new: int,
        cluster_assign: np.ndarray,
        assign_day: np.ndarray,
        current_obj: float,
        current_local_err: np.ndarray,
        current_sum_local: float,
        current_super_err: np.ndarray,
        current_sum_super: float,
    ) -> float:
        k_old = int(cluster_assign[c])
        if k_new == k_old:
            return current_obj

        delta = member_delta[c]
        # Avoid empty typical clusters (same spirit as regular partition-mean).
        if int(state["count"][k_old]) - delta <= 0:
            return float("inf")

        # Trial update effective profiles.
        _apply_trial_move_to_state(
            state=state,
            c=c,
            k_old=k_old,
            k_new=k_new,
            member_sum_v=member_sum_vres[c],
            member_sum_d=member_sum_demand[c],
            delta=delta,
        )

        M_agg = _metric_for_mapping(
            state["periods_data_eff"],
            state["demands_data_eff"],
            mapping_identity,
            metric_function,
            vres_names,
            scaling_method,
            "full_connectivity",
            vres_scales,
        )
        global_err = abs(M_orig - float(M_agg))

        local_err_cand = current_local_err
        if window_len > 0 and M_orig_local_per_day is not None and local_beta != 0.0:
            local_err_cand = current_local_err.copy()
            affected = affected_windows_for_cluster[c]
            assert window_indices_all is not None
            for d in affected:
                window_o = window_indices_all[d]
                period_ids_window = [int(original_period_ids[i]) for i in window_o]
                M_agg_local = _metric_for_window(
                    state["periods_data_eff"],
                    state["demands_data_eff"],
                    period_ids_window,
                    mapping_identity,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
                local_err_cand[d] = abs(M_orig_local_per_day[d] - float(M_agg_local))

        super_err_cand = current_super_err
        if M_orig_superlocal_per_day is not None and local_gamma != 0.0:
            super_err_cand = current_super_err.copy()
            super_days = cluster_to_o[c]
            for d in super_days:
                pid_d = int(original_period_ids[d])
                M_agg_super = _metric_for_window(
                    state["periods_data_eff"],
                    state["demands_data_eff"],
                    [pid_d],
                    mapping_identity,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
                super_err_cand[d] = abs(M_orig_superlocal_per_day[d] - float(M_agg_super))

        obj_cand = local_alpha * global_err
        if window_len > 0 and M_orig_local_per_day is not None and local_beta != 0.0:
            obj_cand += local_beta * _aggregate_per_day_errors_for_objective(local_err_cand, worst_k_opt)
        if M_orig_superlocal_per_day is not None and local_gamma != 0.0:
            obj_cand += local_gamma * _aggregate_per_day_errors_for_objective(super_err_cand, worst_k_opt)

        # Restore effective profiles to current state means.
        _restore_eff_regular_partition_mean(state, k_old, k_new, original_period_ids, vres_names)
        return float(obj_cand)

    def _apply_move_group_and_update_state(
        state: Dict[str, Any],
        c: int,
        k_new: int,
        cluster_assign: np.ndarray,
        assign_day: np.ndarray,
        current_local_err: np.ndarray,
        current_sum_local: float,
        current_super_err: np.ndarray,
        current_sum_super: float,
    ) -> Tuple[float, float, float, np.ndarray, float, np.ndarray, float]:
        """Apply a group move permanently and update errors incrementally for affected indices."""
        k_old = int(cluster_assign[c])
        if k_new == k_old:
            M_agg_tmp = _metric_for_mapping(
                state["periods_data_eff"],
                state["demands_data_eff"],
                mapping_identity,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
            )
            global_err = abs(M_orig - float(M_agg_tmp))
            obj = local_alpha * global_err
            if window_len > 0 and M_orig_local_per_day is not None and local_beta != 0.0:
                obj += local_beta * _aggregate_per_day_errors_for_objective(current_local_err, worst_k_opt)
            if M_orig_superlocal_per_day is not None and local_gamma != 0.0:
                obj += local_gamma * _aggregate_per_day_errors_for_objective(current_super_err, worst_k_opt)
            return obj, current_sum_local, current_sum_super, current_local_err, current_sum_local, current_super_err, current_sum_super

        delta = member_delta[c]

        # Apply effective-profile trial update.
        _apply_trial_move_to_state(
            state=state,
            c=c,
            k_old=k_old,
            k_new=k_new,
            member_sum_v=member_sum_vres[c],
            member_sum_d=member_sum_demand[c],
            delta=delta,
        )

        # Update assignment arrays (day-level).
        cluster_assign[c] = k_new
        for o in cluster_to_o[c]:
            assign_day[o] = k_new

        # Update partition-mean state sums/counts/means + cluster_to_o membership.
        state["count"][k_old] = int(state["count"][k_old]) - delta
        state["count"][k_new] = int(state["count"][k_new]) + delta

        for n in vres_names:
            state["sum_vres"][k_old][n] = state["sum_vres"][k_old][n] - member_sum_vres[c][n]
            state["sum_vres"][k_new][n] = state["sum_vres"][k_new][n] + member_sum_vres[c][n]

        state["sum_demand"][k_old] = state["sum_demand"][k_old] - member_sum_demand[c]
        state["sum_demand"][k_new] = state["sum_demand"][k_new] + member_sum_demand[c]

        nk_old_new = max(int(state["count"][k_old]), 1)
        nk_new_new = max(int(state["count"][k_new]), 1)
        for n in vres_names:
            state["mean_vres"][k_old][n] = state["sum_vres"][k_old][n] / nk_old_new
            state["mean_vres"][k_new][n] = state["sum_vres"][k_new][n] / nk_new_new
        state["mean_demand"][k_old] = state["sum_demand"][k_old] / nk_old_new
        state["mean_demand"][k_new] = state["sum_demand"][k_new] / nk_new_new

        # Update cluster_to_o membership for restoration consistency in later candidates.
        member_set = members_set[c]
        state["cluster_to_o"][k_old] = [o for o in state["cluster_to_o"][k_old] if o not in member_set]
        state["cluster_to_o"][k_new] = state["cluster_to_o"][k_new] + list(member_set)

        # Ensure effective profiles match the updated means exactly for the affected clusters.
        for o_prime in state["cluster_to_o"][k_old]:
            pid = int(original_period_ids[o_prime])
            for n in vres_names:
                state["periods_data_eff"][pid][n][:] = state["mean_vres"][k_old][n]
            state["demands_data_eff"][pid][:] = state["mean_demand"][k_old]
        for o_prime in state["cluster_to_o"][k_new]:
            pid = int(original_period_ids[o_prime])
            for n in vres_names:
                state["periods_data_eff"][pid][n][:] = state["mean_vres"][k_new][n]
            state["demands_data_eff"][pid][:] = state["mean_demand"][k_new]

        # Update global/local/super errors.
        M_agg = _metric_for_mapping(
            state["periods_data_eff"],
            state["demands_data_eff"],
            mapping_identity,
            metric_function,
            vres_names,
            scaling_method,
            "full_connectivity",
            vres_scales,
        )
        global_err = abs(M_orig - float(M_agg))

        if window_len > 0 and M_orig_local_per_day is not None and local_beta != 0.0:
            affected = affected_windows_for_cluster[c]
            sum_old = float(np.sum(current_local_err[affected])) if affected else 0.0
            sum_new = 0.0
            assert window_indices_all is not None
            for d in affected:
                window_o = window_indices_all[d]
                period_ids_window = [int(original_period_ids[i]) for i in window_o]
                M_agg_local = _metric_for_window(
                    state["periods_data_eff"],
                    state["demands_data_eff"],
                    period_ids_window,
                    mapping_identity,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
                new_err = abs(M_orig_local_per_day[d] - float(M_agg_local))
                sum_new += new_err
                current_local_err[d] = new_err
            sum_local_cand = current_sum_local - sum_old + sum_new
        else:
            sum_local_cand = 0.0

        if M_orig_superlocal_per_day is not None and local_gamma != 0.0:
            super_days = cluster_to_o[c]
            sum_old = float(np.sum(current_super_err[super_days])) if super_days else 0.0
            sum_new = 0.0
            for d in super_days:
                pid_d = int(original_period_ids[d])
                M_agg_super = _metric_for_window(
                    state["periods_data_eff"],
                    state["demands_data_eff"],
                    [pid_d],
                    mapping_identity,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
                new_err = abs(M_orig_superlocal_per_day[d] - float(M_agg_super))
                sum_new += new_err
                current_super_err[d] = new_err
            sum_super_cand = current_sum_super - sum_old + sum_new
        else:
            sum_super_cand = 0.0

        obj_cand = local_alpha * global_err
        if window_len > 0 and M_orig_local_per_day is not None and local_beta != 0.0:
            obj_cand += local_beta * _aggregate_per_day_errors_for_objective(current_local_err, worst_k_opt)
        if M_orig_superlocal_per_day is not None and local_gamma != 0.0:
            obj_cand += local_gamma * _aggregate_per_day_errors_for_objective(current_super_err, worst_k_opt)

        sum_local_cand = float(np.sum(current_local_err))
        sum_super_cand = float(np.sum(current_super_err))
        return (
            obj_cand,
            sum_local_cand,
            sum_super_cand,
            current_local_err,
            sum_local_cand,
            current_super_err,
            sum_super_cand,
        )

    def _ensure_non_empty_typicals(cluster_assign: np.ndarray) -> None:
        """Adjust cluster_assign (group-level) so all K typical clusters get at least one neighbour cluster."""
        # Compute day-count per typical cluster from group-level assignment.
        counts = np.zeros(K, dtype=int)
        for c in range(S):
            counts[int(cluster_assign[c])] += member_delta[c]
        # Move whole neighbour clusters from largest clusters into empty clusters.
        empty = [k for k in range(K) if counts[k] == 0]
        max_iter = max(10 * K, 100)
        it = 0
        while empty:
            if it >= max_iter:
                break
            k_empty = empty[0]
            k_donor = int(np.argmax(counts))
            # Donor might also be empty (shouldn't happen because there are non-empty clusters if empty exists).
            if counts[k_donor] == 0:
                break
            # Pick a neighbour cluster to move.
            donor_c = None
            for c in range(S):
                if int(cluster_assign[c]) == k_donor:
                    donor_c = c
                    break
            if donor_c is None:
                break
            # Apply move.
            cluster_assign[donor_c] = k_empty
            counts[k_donor] -= member_delta[donor_c]
            counts[k_empty] += member_delta[donor_c]
            empty = [k for k in range(K) if counts[k] == 0]
            it += 1

    def _run_once(initial_solution_local: str, seed: Optional[int]) -> Tuple[Dict[int, int], float, Dict[str, Any]]:
        rng = random.Random(seed) if seed is not None else random

        # Neighbour-cluster assignment init (group-level).
        cluster_assign = np.zeros(S, dtype=int)
        if initial_solution_local == "all_first":
            raise ValueError(
                "initial_solution='all_first' is no longer supported; use 'random' or 'from_k_m'."
            )
        elif initial_solution_local == "random":
            for c in range(S):
                cluster_assign[c] = int(rng.randint(0, K - 1))
        elif initial_solution_local == "from_k_m":
            if initial_assignment is None:
                raise ValueError("initial_solution='from_k_m' requires initial_assignment")
            a = np.asarray(initial_assignment, dtype=int).ravel()[:O]
            a = np.clip(a, 0, K - 1)
            for c in range(S):
                members = cluster_to_o[c]
                distinct = sorted({int(a[o]) for o in members})
                cluster_assign[c] = int(distinct[0]) if distinct else 0
        else:
            raise ValueError(
                f"initial_solution must be 'random' or 'from_k_m'; got {initial_solution_local!r}"
            )

        _ensure_non_empty_typicals(cluster_assign)

        # Derive day-level assignment.
        assign_day = np.zeros(O, dtype=int)
        for o in range(O):
            assign_day[o] = int(cluster_assign[int(day_to_cluster[o])])

        # Build state (partition mean) from day-level assignment.
        state = _build_partition_mean_state_regular(periods_data, demands_data, original_period_ids, assign_day, K, vres_names)

        # Current objective state + error arrays.
        M_agg_init = _metric_for_mapping(
            state["periods_data_eff"],
            state["demands_data_eff"],
            mapping_identity,
            metric_function,
            vres_names,
            scaling_method,
            "full_connectivity",
            vres_scales,
        )
        global_err = abs(M_orig - float(M_agg_init))
        current_obj = local_alpha * global_err

        current_local_err = np.zeros(O, dtype=np.float64)
        current_sum_local = 0.0
        if window_len > 0 and M_orig_local_per_day is not None and local_beta != 0.0:
            assert window_indices_all is not None
            for d in range(O):
                window_o = window_indices_all[d]
                period_ids_window = [int(original_period_ids[i]) for i in window_o]
                M_agg_local = _metric_for_window(
                    state["periods_data_eff"],
                    state["demands_data_eff"],
                    period_ids_window,
                    mapping_identity,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
                err_d = abs(M_orig_local_per_day[d] - float(M_agg_local))
                current_local_err[d] = err_d
                current_sum_local += err_d
            current_obj += local_beta * _aggregate_per_day_errors_for_objective(
                current_local_err, worst_k_opt
            )

        current_super_err = np.zeros(O, dtype=np.float64)
        current_sum_super = 0.0
        if M_orig_superlocal_per_day is not None and local_gamma != 0.0:
            for d in range(O):
                pid_d = int(original_period_ids[d])
                M_agg_super = _metric_for_window(
                    state["periods_data_eff"],
                    state["demands_data_eff"],
                    [pid_d],
                    mapping_identity,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
                err_d = abs(M_orig_superlocal_per_day[d] - float(M_agg_super))
                current_super_err[d] = err_d
                current_sum_super += err_d
            current_obj += local_gamma * _aggregate_per_day_errors_for_objective(
                current_super_err, worst_k_opt
            )

        # Main 1-swap cluster loop.
        n_swaps = 0
        n_passes_done = 0
        cluster_order = list(range(S))
        accepted_swaps_per_pass: List[int] = []
        initial_obj = float(current_obj)
        for pass_idx in range(n_passes):
            n_passes_done = pass_idx + 1
            improved_in_pass = 0
            if randomize_cluster_order:
                rng.shuffle(cluster_order)
            for c in cluster_order:
                k_current = int(cluster_assign[c])
                delta = member_delta[c]
                if state["count"][k_current] - delta <= 0:
                    continue  # would empty typical cluster under our partition-mean state rules

                best_obj = current_obj
                best_k = k_current

                for k_new in range(K):
                    if k_new == k_current:
                        continue
                    obj_cand = _compute_candidate_objective(
                        state=state,
                        c=c,
                        k_new=k_new,
                        cluster_assign=cluster_assign,
                        assign_day=assign_day,
                        current_obj=current_obj,
                        current_local_err=current_local_err,
                        current_sum_local=current_sum_local,
                        current_super_err=current_super_err,
                        current_sum_super=current_sum_super,
                    )
                    if obj_cand < best_obj:
                        best_obj = obj_cand
                        best_k = k_new

                if best_k != k_current:
                    # Apply move and update state + errors.
                    (
                        current_obj,
                        sum_local_cand,
                        sum_super_cand,
                        current_local_err,
                        current_sum_local,
                        current_super_err,
                        current_sum_super,
                    ) = _apply_move_group_and_update_state(
                        state=state,
                        c=c,
                        k_new=best_k,
                        cluster_assign=cluster_assign,
                        assign_day=assign_day,
                        current_local_err=current_local_err,
                        current_sum_local=current_sum_local,
                        current_super_err=current_super_err,
                        current_sum_super=current_sum_super,
                    )
                    n_swaps += 1
                    improved_in_pass += 1

            if verbose:
                print(
                    f"  Fixed-neighbours partition-mean pass {pass_idx + 1}/{n_passes}: objective={current_obj:.6f}, swaps={improved_in_pass}"
                )
            accepted_swaps_per_pass.append(improved_in_pass)
            if improved_in_pass == 0:
                break

        # Build final mapping (cluster index as typical id surrogate).
        mapping: Dict[int, int] = {}
        for o in range(O):
            pid = int(original_period_ids[o])
            mapping[pid] = int(assign_day[o])

        M_agg_final = float(
            _metric_for_mapping(
                state["periods_data_eff"],
                state["demands_data_eff"],
                mapping_identity,
                metric_function,
                vres_names,
                scaling_method,
                "full_connectivity",
                vres_scales,
            )
        )
        g_err_f = abs(float(M_orig) - M_agg_final)
        final_local_mean: Optional[float] = None
        final_super_mean: Optional[float] = None
        if window_len > 0 and M_orig_local_per_day is not None and local_beta != 0.0:
            assert window_indices_all is not None
            loc_arr = np.empty(O, dtype=np.float64)
            for d in range(O):
                window_o = window_indices_all[d]
                period_ids_window = [int(original_period_ids[i]) for i in window_o]
                M_agg_local = _metric_for_window(
                    state["periods_data_eff"],
                    state["demands_data_eff"],
                    period_ids_window,
                    mapping_identity,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
                loc_arr[d] = abs(M_orig_local_per_day[d] - float(M_agg_local))
            final_local_mean = float(_aggregate_per_day_errors_for_objective(loc_arr, worst_k_opt))
        if M_orig_superlocal_per_day is not None and local_gamma != 0.0:
            sup_arr = np.empty(O, dtype=np.float64)
            for d in range(O):
                pid_d = int(original_period_ids[d])
                M_agg_super = _metric_for_window(
                    state["periods_data_eff"],
                    state["demands_data_eff"],
                    [pid_d],
                    mapping_identity,
                    metric_function,
                    vres_names,
                    scaling_method,
                    "full_connectivity",
                    vres_scales,
                )
                sup_arr[d] = abs(M_orig_superlocal_per_day[d] - float(M_agg_super))
            final_super_mean = float(_aggregate_per_day_errors_for_objective(sup_arr, worst_k_opt))

        info: Dict[str, Any] = {
            "n_evals": None,
            "n_metric_evals": None,
            "n_swaps": int(n_swaps),
            "n_swaps_2": 0,
            "n_swaps_3day": 0,
            "n_passes_done": int(n_passes_done),
            "n_passes_2swap_done": 0,
            "n_passes_3day_done": 0,
            "n_passes_total_done": int(n_passes_done),
            "accepted_swaps_per_pass": accepted_swaps_per_pass,
            "initial_objective": initial_obj,
            "final_objective": float(current_obj),
            "algorithm_time_s": float(time.perf_counter() - t_algo0),
            "M_orig": float(M_orig),
            "M_agg": M_agg_final,
            "metric_name": metric_name_use,
            "initial_solution": initial_solution_local,
            "cluster_order": np.asarray(assign_day, dtype=int),
            "final_global_objective": float(g_err_f),
            "final_local_error": final_local_mean,
            "final_superlocal_error": final_super_mean,
            "use_worst_local_superlocal_scores": worst_k_opt,
        }
        info.update(
            _objective_partial_bundle(
                local_alpha=local_alpha,
                local_beta=local_beta,
                local_gamma=local_gamma,
                global_err=float(g_err_f),
                local_mean_err=final_local_mean,
                super_mean_err=final_super_mean,
            )
        )
        return mapping, float(current_obj), info

    return _run_restart_strategy(
        run_once=_run_once,
        initial_solution=initial_solution,
        random_seed=random_seed,
        randomized_restarts=randomized_restarts,
        n_restarts=n_restarts,
        n_random_restarts=n_random_restarts,
        n_heuristic_restarts=n_heuristic_restarts,
        has_heuristic_initial=initial_assignment is not None,
        verbose=verbose,
        verbose_prefix="Fixed-neighbours partition-mean",
    )

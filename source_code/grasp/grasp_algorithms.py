"""
GRASP forward (greedy) and reverse pre-selection algorithms.

Uses ``grasp_metrics.GraspMetricScorer`` (TSA registry + series extension) and
``grasp_vres_pool`` for data / eligible pool rules.
"""

from __future__ import annotations

import datetime
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import random

from source_code.grasp.grasp_metrics import GraspMetricScorer, build_grasp_metric_scorer, resolve_metric_spec
from source_code.grasp.grasp_vres_pool import (
    DEFAULT_INITIAL_ONSHORE_COUNT,
    DEFAULT_INITIAL_PV_COUNT,
    build_vres_profiles_and_eligible,
    clamp_grasp_target_size,
    is_onshore_wind_vres_key,
    is_pv_vres_key,
    resolve_grasp_run_inputs,
    select_default_initial_vres_keys,
)


def _grasp_progress(
    message: str,
    *,
    verbose: bool,
    log_file: Optional[str] = None,
) -> None:
    """Short milestone line to stdout (and optional log file)."""
    if not verbose:
        return
    print(message, flush=True)
    if log_file:
        log_to_file(log_file, message)


def log_to_file(filename: str, text: str) -> None:
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        script_dir = os.getcwd()
    full_path = os.path.join(script_dir, filename)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(full_path, "a", buffering=1, encoding="utf-8") as f:
        f.write(f"[{timestamp}] {text}\n")
        f.flush()


def _prepare_metric_scorer(
    metric_name: str,
    metric_param: Optional[float],
    metric_series_extension: Optional[str],
    bundle: Dict[str, Any],
    metric_scorer: Optional[GraspMetricScorer],
) -> GraspMetricScorer:
    if metric_scorer is not None:
        return metric_scorer
    return build_grasp_metric_scorer(
        metric_name,
        metric_param,
        metric_series_extension=metric_series_extension,
        regions=bundle["regions"],
        total_demands=bundle["total_demands"],
        demands=bundle["demands"],
    )


def grasp_forward(
    VRES=None,
    total_demands=None,
    regions=None,
    VRES_types=None,
    capacities=None,
    costs=None,
    demands=None,
    metric_name: str = "darklull",
    metric_param=None,
    metric_series_extension: Optional[str] = None,
    metric_scorer: Optional[GraspMetricScorer] = None,
    initial_pv_count: int = DEFAULT_INITIAL_PV_COUNT,
    initial_onshore_count: int = DEFAULT_INITIAL_ONSHORE_COUNT,
    grasp_restarts: int = 10,
    iterations: int = 50,
    best_options_nr: int = 5,
    phase_3: bool = True,
    log_file: str = "GRASP_greedy_log.txt",
    verbose_logging: bool = True,
    target_size: int = 64,
    *,
    ctx: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[str], List[np.ndarray], float]:
    """
    Forward GRASP: seed top PV + onshore, metric construction, swap local search.

    Returns ``(selected_keys, profile_arrays, metric_score)``.
    """
    bundle = resolve_grasp_run_inputs(
        VRES,
        total_demands,
        regions,
        VRES_types,
        capacities,
        demands,
        ctx=ctx,
    )
    metric_name, metric_param, ext = resolve_metric_spec(
        metric_name, metric_param, metric_series_extension=metric_series_extension
    )
    scorer = _prepare_metric_scorer(
        metric_name, metric_param, ext, bundle, metric_scorer
    )
    use_total = scorer.use_total_supply_fastpath
    mkey = scorer.metric_key

    VRES = bundle["VRES"]
    capacities = bundle["capacities"]
    demands = bundle["demands"]
    regions = bundle["regions"]
    VRES_types = bundle["VRES_types"]
    total_demands = bundle["total_demands"]
    make_lists = bundle["make_lists"]
    get_capacity_key = bundle["get_capacity_key"]

    _, _, probe_keys, _ = make_lists(VRES, demands, VRES_types, regions)
    _, _, eligible_probe = build_vres_profiles_and_eligible(
        VRES, capacities, probe_keys, get_capacity_key
    )
    if len(eligible_probe) < 1:
        raise ValueError(
            "GRASP forward: eligible VRES pool is empty. "
            "Check _01InputData MaxCap CSVs and grasp_vres_pool.load_grasp_context()."
        )
    target_size = clamp_grasp_target_size(
        target_size,
        len(eligible_probe),
        log_callback=lambda msg: log_to_file(log_file, msg),
    )

    pool_size = len(eligible_probe)
    _grasp_progress(
        f"[GRASP forward] metric={mkey} | pool={pool_size} eligible | "
        f"target_size={target_size} | restarts={grasp_restarts}",
        verbose=verbose_logging,
        log_file=log_file,
    )

    best_solution = None
    best_score = None
    best_restart = None

    for restart_idx in range(grasp_restarts):
        rnum = restart_idx + 1
        _grasp_progress(
            f"  Restart {rnum}/{grasp_restarts} starting...",
            verbose=verbose_logging,
            log_file=log_file,
        )

        _, _, VRES_keys, _ = make_lists(VRES, demands, VRES_types, regions)
        vres_profiles, capacity_cache, VRES_keys = build_vres_profiles_and_eligible(
            VRES, capacities, VRES_keys, get_capacity_key
        )
        selected_keys = select_default_initial_vres_keys(
            vres_profiles,
            VRES_keys,
            pv_count=initial_pv_count,
            onshore_count=initial_onshore_count,
        )

        current_keys: List[str] = []
        current_profiles: List[np.ndarray] = []
        unused_keys = set(VRES_keys)

        for selected_key in selected_keys:
            if selected_key in unused_keys:
                current_keys.append(selected_key)
                current_profiles.append(vres_profiles[selected_key])
                unused_keys.remove(selected_key)

        n_init_pv = sum(1 for k in current_keys if is_pv_vres_key(k))
        n_init_wind = sum(1 for k in current_keys if is_onshore_wind_vres_key(k))
        _grasp_progress(
            f"  Restart {rnum}/{grasp_restarts}: initial set = "
            f"{n_init_pv} PV + {n_init_wind} onshore ({len(current_keys)} assets)",
            verbose=verbose_logging,
            log_file=log_file,
        )

        total_demands_array = np.asarray(total_demands)
        current_total = (
            np.sum(current_profiles, axis=0)
            if current_profiles
            else np.zeros_like(total_demands_array)
        )

        last_score = 0.0
        inner_iteration = 1

        while len(current_keys) < target_size and unused_keys:
            candidate_scores = []
            for key in unused_keys:
                candidate_profile = vres_profiles[key]
                if use_total:
                    test_profiles = [current_total + candidate_profile]
                else:
                    test_profiles = current_profiles + [candidate_profile]
                test_keys = current_keys + [key]
                metric = scorer.score(
                    test_profiles,
                    selected_keys=test_keys if not use_total else None,
                )
                candidate_scores.append((key, metric, capacity_cache[key]))

            if not candidate_scores:
                break

            if len(candidate_scores) > 100:
                scores_array = np.array([x[1] for x in candidate_scores])
                sorted_indices = np.argsort(scores_array)
                candidate_scores = [candidate_scores[i] for i in sorted_indices]
            else:
                candidate_scores.sort(key=lambda x: x[1])

            top_candidates = candidate_scores[: min(best_options_nr, len(candidate_scores))]
            selected_key, selected_metric, _ = random.choice(top_candidates)

            current_keys.append(selected_key)
            current_profiles.append(vres_profiles[selected_key])
            unused_keys.remove(selected_key)
            if use_total:
                current_total = current_total + vres_profiles[selected_key]
            last_score = selected_metric

            inner_iteration += 1

        _grasp_progress(
            f"  Restart {rnum}/{grasp_restarts}: construction complete - "
            f"{len(current_keys)} assets, metric={last_score:.6f}",
            verbose=verbose_logging,
            log_file=log_file,
        )

        if phase_3:
            if use_total:
                current_metric = scorer.score([current_total])
            else:
                current_metric = scorer.score(
                    current_profiles, selected_keys=current_keys
                )

            improvement_found = True
            local_search_iteration = 0

            while improvement_found and local_search_iteration < iterations:
                local_search_iteration += 1
                improvement_found = False
                best_swap_metric = current_metric
                best_swap_in_system = None
                best_swap_unused = None

                for idx_in_system, vres_unused in (
                    (i, u)
                    for i in range(len(current_keys))
                    for u in unused_keys
                ):
                    if use_total:
                        removed_profile = current_profiles[idx_in_system]
                        new_profile = vres_profiles[vres_unused]
                        swapped_profiles = [
                            current_total - removed_profile + new_profile
                        ]
                        swap_keys = None
                    else:
                        swapped_profiles = (
                            current_profiles[:idx_in_system]
                            + current_profiles[idx_in_system + 1 :]
                            + [vres_profiles[vres_unused]]
                        )
                        swap_keys = (
                            current_keys[:idx_in_system]
                            + current_keys[idx_in_system + 1 :]
                            + [vres_unused]
                        )
                    swap_metric = scorer.score(
                        swapped_profiles,
                        selected_keys=swap_keys,
                    )
                    if swap_metric < best_swap_metric:
                        best_swap_metric = swap_metric
                        best_swap_in_system = idx_in_system
                        best_swap_unused = vres_unused
                        improvement_found = True

                if improvement_found and best_swap_in_system is not None:
                    removed_vres = current_keys.pop(best_swap_in_system)
                    removed_profile = current_profiles.pop(best_swap_in_system)
                    current_keys.append(best_swap_unused)
                    current_profiles.append(vres_profiles[best_swap_unused])
                    unused_keys.remove(best_swap_unused)
                    unused_keys.add(removed_vres)
                    if use_total:
                        current_total = (
                            current_total
                            - removed_profile
                            + vres_profiles[best_swap_unused]
                        )
                    current_metric = best_swap_metric
                    last_score = current_metric

            _grasp_progress(
                f"  Restart {rnum}/{grasp_restarts}: local search complete - "
                f"metric={current_metric:.6f}",
                verbose=verbose_logging,
                log_file=log_file,
            )
        else:
            current_metric = last_score

        is_new_best = best_score is None or last_score < best_score
        best_note = " (new best)" if is_new_best else ""
        _grasp_progress(
            f"  Restart {rnum}/{grasp_restarts} finished - "
            f"metric={last_score:.6f}{best_note}",
            verbose=verbose_logging,
            log_file=log_file,
        )

        if is_new_best:
            best_score = last_score
            best_solution = (
                current_keys.copy(),
                [p.copy() for p in current_profiles],
                last_score,
            )
            best_restart = restart_idx + 1

    if best_solution is None:
        raise ValueError(f"No solution found after {grasp_restarts} GRASP restarts")

    _grasp_progress(
        f"[GRASP forward] done - best restart {best_restart}/{grasp_restarts}, "
        f"score={best_score:.6f}, |I|={len(best_solution[0])}",
        verbose=verbose_logging,
        log_file=log_file,
    )
    return best_solution[0], best_solution[1], best_score


def grasp_reverse(
    VRES=None,
    total_demands=None,
    regions=None,
    VRES_types=None,
    capacities=None,
    demands=None,
    metric_name: str = "darklull",
    metric_param=None,
    metric_series_extension: Optional[str] = None,
    metric_scorer: Optional[GraspMetricScorer] = None,
    grasp_restarts: int = 10,
    iterations: int = 50,
    best_options_nr: int = 5,
    phase_3: bool = True,
    log_file: str = "GRASP_reverse_log.txt",
    verbose_logging: bool = False,
    target_size: int = 64,
    *,
    ctx: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[str], List[Any], float, List[str]]:
    """
    Reverse GRASP: start from all eligible VRES, remove until ``target_size``.

    Returns ``(selected_keys, remaining_VRES_series, metric_score, removed_keys)``.
    """
    bundle = resolve_grasp_run_inputs(
        VRES,
        total_demands,
        regions,
        VRES_types,
        capacities,
        demands,
        ctx=ctx,
    )
    metric_name, metric_param, ext = resolve_metric_spec(
        metric_name, metric_param, metric_series_extension=metric_series_extension
    )
    scorer = _prepare_metric_scorer(
        metric_name, metric_param, ext, bundle, metric_scorer
    )
    use_total = scorer.use_total_supply_fastpath
    mkey = scorer.metric_key

    VRES = bundle["VRES"]
    capacities = bundle["capacities"]
    demands = bundle["demands"]
    regions = bundle["regions"]
    VRES_types = bundle["VRES_types"]
    total_demands = bundle["total_demands"]
    make_lists = bundle["make_lists"]
    get_capacity_key = bundle["get_capacity_key"]

    _, _, probe_keys, _ = make_lists(VRES, demands, VRES_types, regions)
    vres_profiles, _, eligible_keys = build_vres_profiles_and_eligible(
        VRES, capacities, probe_keys, get_capacity_key
    )
    pool_size = len(eligible_keys)
    if pool_size < 1:
        raise ValueError("GRASP reverse: eligible VRES pool is empty.")
    target_size = clamp_grasp_target_size(
        target_size,
        pool_size,
        log_callback=lambda msg: log_to_file(log_file, msg),
    )
    if target_size < 1:
        raise ValueError(f"target_size must be >= 1 after clamping, got {target_size}")

    _grasp_progress(
        f"[GRASP reverse] metric={mkey} | pool={pool_size} eligible | "
        f"target_size={target_size} | restarts={grasp_restarts}",
        verbose=verbose_logging,
        log_file=log_file,
    )

    best_solution = None
    best_metric_score = None
    best_restart = None

    for restart_idx in range(grasp_restarts):
        rnum = restart_idx + 1
        _grasp_progress(
            f"  Restart {rnum}/{grasp_restarts} starting (full pool, {pool_size} assets)...",
            verbose=verbose_logging,
            log_file=log_file,
        )

        current_keys = list(eligible_keys)
        removed_keys: List[str] = []

        total_demands_array = np.asarray(total_demands)
        current_profiles = [vres_profiles[k] for k in current_keys]
        current_total = (
            np.sum(current_profiles, axis=0)
            if current_profiles
            else np.zeros_like(total_demands_array)
        )

        inner_iteration = 1
        last_score = 0.0

        while len(current_keys) > target_size:
            candidate_scores = []
            for key in list(current_keys):
                if use_total:
                    test_profiles = [current_total - vres_profiles[key]]
                else:
                    test_profiles = [
                        vres_profiles[k] for k in current_keys if k != key
                    ]
                    test_keys = [k for k in current_keys if k != key]
                metric = scorer.score(
                    test_profiles,
                    selected_keys=test_keys if not use_total else None,
                )
                candidate_scores.append((key, metric))

            if not candidate_scores:
                break

            if len(candidate_scores) > 100:
                scores_array = np.array([x[1] for x in candidate_scores])
                sorted_indices = np.argsort(scores_array)
                candidate_scores = [candidate_scores[i] for i in sorted_indices]
            else:
                candidate_scores.sort(key=lambda x: x[1])

            top_candidates = candidate_scores[: min(best_options_nr, len(candidate_scores))]
            selected_key_to_remove, selected_metric = random.choice(top_candidates)

            current_keys.remove(selected_key_to_remove)
            removed_keys.append(selected_key_to_remove)
            if use_total:
                current_total = current_total - vres_profiles[selected_key_to_remove]
            last_score = selected_metric

            inner_iteration += 1

        _grasp_progress(
            f"  Restart {rnum}/{grasp_restarts}: removal phase complete - "
            f"{len(current_keys)} assets, metric={last_score:.6f}",
            verbose=verbose_logging,
            log_file=log_file,
        )

        try:
            if use_total:
                current_metric_score = scorer.score([current_total])
            else:
                current_metric_score = scorer.score(
                    [vres_profiles[k] for k in current_keys],
                    selected_keys=current_keys,
                )

            if phase_3:
                improvement_found = True
                local_search_iteration = 0

                while improvement_found and local_search_iteration < iterations:
                    local_search_iteration += 1
                    improvement_found = False
                    best_swap_metric = current_metric_score
                    best_swap_in_system = None
                    best_swap_removed = None

                    for idx_in_system, vres_removed in (
                        (i, v)
                        for i in range(len(current_keys))
                        for v in removed_keys
                    ):
                        vres_in_system = current_keys[idx_in_system]
                        if use_total:
                            swapped_profiles = [
                                current_total
                                - vres_profiles[vres_in_system]
                                + vres_profiles[vres_removed]
                            ]
                            swap_keys = None
                        else:
                            swapped_profiles = [
                                vres_profiles[k]
                                for k in current_keys
                                if k != vres_in_system
                            ] + [vres_profiles[vres_removed]]
                            swap_keys = [
                                k
                                for k in current_keys
                                if k != vres_in_system
                            ] + [vres_removed]
                        swap_metric = scorer.score(
                            swapped_profiles,
                            selected_keys=swap_keys,
                        )
                        if swap_metric < best_swap_metric:
                            best_swap_metric = swap_metric
                            best_swap_in_system = idx_in_system
                            best_swap_removed = vres_removed
                            improvement_found = True

                    if improvement_found and best_swap_in_system is not None:
                        removed_vres_from_system = current_keys.pop(best_swap_in_system)
                        current_keys.append(best_swap_removed)
                        removed_keys.remove(best_swap_removed)
                        removed_keys.append(removed_vres_from_system)
                        if use_total:
                            current_total = (
                                current_total
                                - vres_profiles[removed_vres_from_system]
                                + vres_profiles[best_swap_removed]
                            )
                        current_metric_score = best_swap_metric
                        last_score = current_metric_score

                _grasp_progress(
                    f"  Restart {rnum}/{grasp_restarts}: local search complete - "
                    f"metric={current_metric_score:.6f}",
                    verbose=verbose_logging,
                    log_file=log_file,
                )

            is_new_best = (
                best_metric_score is None or current_metric_score < best_metric_score
            )
            best_note = " (new best)" if is_new_best else ""
            _grasp_progress(
                f"  Restart {rnum}/{grasp_restarts} finished - "
                f"metric={current_metric_score:.6f}{best_note}",
                verbose=verbose_logging,
                log_file=log_file,
            )

            if is_new_best:
                best_metric_score = current_metric_score
                best_solution = (
                    current_keys.copy(),
                    removed_keys.copy(),
                    current_metric_score,
                )
                best_restart = restart_idx + 1

        except Exception as e:
            log_to_file(log_file, f"[GRASP Reverse Restart {restart_idx + 1}] ERROR: {e}")
            import traceback

            log_to_file(log_file, traceback.format_exc())

    if best_solution is None:
        raise ValueError(f"No solution found after {grasp_restarts} GRASP restarts")

    _grasp_progress(
        f"[GRASP reverse] done - best restart {best_restart}/{grasp_restarts}, "
        f"score={best_metric_score:.6f}, |I|={len(best_solution[0])}",
        verbose=verbose_logging,
        log_file=log_file,
    )

    best_keys = best_solution[0]
    best_removed = best_solution[1]
    remaining_VRES = [VRES[k] for k in best_keys]
    return best_keys, remaining_VRES, best_metric_score, best_removed


# Backward-compatible aliases
grasp_hybrid_price_then_metric = grasp_forward
grasp_reverse_greedy = grasp_reverse

"""Reverse GRASP: start from full eligible pool → shrink to target_size → local search.

Each construction step removes a key from an RCL of removals that leave the
lowest metric score on the remaining set (minimize score; lower is better).
"""

from __future__ import annotations

import random
from typing import Any

from algorithms.grasp.grasp_helpers import (
    RCL_SIZE,
    clamp_target_size,
    local_search_swaps,
)
from metrics.metrics_helper import evaluate_metric_score


def grasp_backward(
    pool: dict[str, Any], # contains VRES key, caps, hourly data etc
    *,
    target_size: int,
    metric_name: str,
    metric_param: float | None,
    scaling_method: str,
    grasp_restarts: int,
    verbose: bool = True,
) -> dict[str, Any]:
    target = clamp_target_size(target_size, len(pool["eligible_keys"]))
    eligible = list(pool["eligible_keys"])
    day_cache = pool["day_cache"]
    best_keys: list[str] | None = None
    best_removed: list[str] | None = None
    best_score = float("inf")

    for r_idx in range(int(grasp_restarts)):
        if verbose:
            print(f"GRASP backward restart {r_idx + 1}/{grasp_restarts}")
        current = list(eligible)
        removed: list[str] = []

        while len(current) > target:
            candidates: list[tuple[str, float]] = []
            for key in current:  # trial: score after removing key; keep removals that minimize score
                trial = [k for k in current if k != key]
                s = float(
                    evaluate_metric_score( # compute score after removing key
                        day_cache, None, metric_name, metric_param,
                        scaling_method=scaling_method, vres=trial,
                    )
                )
                candidates.append((key, s))
            candidates.sort(key=lambda x: x[1])
            shortlist = candidates[: min(RCL_SIZE, len(candidates))] # build RCL
            pick, _ = random.choice(shortlist) 
            current.remove(pick)
            removed.append(pick)

        score = float(
            evaluate_metric_score(
                day_cache, None, metric_name, metric_param,
                scaling_method=scaling_method, vres=current,
            )
        )
        if verbose:
            print(f"  construction: |I|={len(current)}, score={score:.6g}")
        unused = set(removed)
        current, score, _ = local_search_swaps( # local search on current solution, until local opt 
            pool,
            current,
            unused,
            metric_name=metric_name,
            metric_param=metric_param,
            scaling_method=scaling_method,
            verbose=verbose,
        )
        if verbose:
            print(f"  restart done: score={score:.6g}")
        if score < best_score - 1e-12:
            best_score = score
            best_keys = list(current)
            best_removed = [k for k in eligible if k not in current]

    if best_keys is None:
        raise RuntimeError("GRASP backward produced no solution.")
    return {
        "algorithm": "backward",
        "selected_vres_keys": best_keys,
        "metric_score": float(best_score),
        "metric_name": metric_name,
        "metric_param": metric_param,
        "target_size": target,
        "eligible_pool_size": len(eligible),
        "removed_keys": best_removed,
    }

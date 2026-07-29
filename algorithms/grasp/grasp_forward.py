"""Forward GRASP: seed top PV/onshore → grow to target_size → local search."""

from __future__ import annotations

import random
from typing import Any

from algorithms.grasp.grasp_helpers import (
    RCL_SIZE,
    clamp_target_size,
    local_search_swaps,
    select_initial_seed_keys,
)
from metrics.metrics_helper import evaluate_metric_score


def grasp_forward(
    pool: dict[str, Any], # contains VRES key, caps, hourly data etc
    *,
    target_size: int,
    metric_name: str,
    metric_param: float | None,
    scaling_method: str,
    grasp_restarts: int,
    verbose: bool = True,
) -> dict[str, Any]:
    target = clamp_target_size(target_size, len(pool["eligible_keys"])) # min target size or nuber of total vres
    eligible = list(pool["eligible_keys"]) # removed offshore wind by default
    day_cache = pool["day_cache"]
    best_keys: list[str] | None = None
    best_score = float("inf")

    for r_idx in range(int(grasp_restarts)):
        if verbose:
            print(f"GRASP forward restart {r_idx + 1}/{grasp_restarts}")
        seed = select_initial_seed_keys(pool) # vres with most production of each type
        current = [k for k in seed if k in set(eligible)]
        unused = {k for k in eligible if k not in current}

        while len(current) < target and unused:
            candidates: list[tuple[str, float]] = []
            for key in unused:
                s = float(
                    evaluate_metric_score( # compute score after adding key
                        day_cache, None, metric_name, metric_param,
                        scaling_method=scaling_method, vres=current + [key],
                    )
                )
                candidates.append((key, s))
            candidates.sort(key=lambda x: x[1])
            shortlist = candidates[: min(RCL_SIZE, len(candidates))]
            pick, _ = random.choice(shortlist) # candidate list CL of size RCL_SIZE
            current.append(pick)
            unused.remove(pick)

        score = float(
            evaluate_metric_score(
                day_cache, None, metric_name, metric_param,
                scaling_method=scaling_method, vres=current,
            )
        )
        if verbose:
            print(f"  construction: |I|={len(current)}, score={score:.6g}")
        current, score, _ = local_search_swaps(  # swap till local optimum found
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
        if score < best_score - 1e-12: # candidate better than previous restarts?
            best_score = score
            best_keys = list(current)

    if best_keys is None:
        raise RuntimeError("GRASP forward produced no solution.")
    return {
        "algorithm": "forward",
        "selected_vres_keys": best_keys,
        "metric_score": float(best_score),
        "metric_name": metric_name,
        "metric_param": metric_param,
        "target_size": target,
        "eligible_pool_size": len(eligible),
    }

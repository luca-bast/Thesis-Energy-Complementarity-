from __future__ import annotations

from pathlib import Path

import os
from typing import Any, Dict, Iterable, Optional

from source_code.paths import ensure_project_on_path, project_root as repo_root

ensure_project_on_path()

from source_code.solver.full_gurobi_model import run_full_horizon_from_inputs
from source_code.solver.gurobi_tsa_38regions import LOCATIONS_38, LOCATIONS_SUBSET

MGA_OBJECTIVES = (
    "total_vres_capacity_installed",
    "total_pv_installed",
    "total_onshore_wind_installed",
    "total_offshore_wind_installed",
    "total_liion_capacity_installed",
    "total_salt_cavern_storage_installed",
    "total_link_capacity_installed",
)


def run_full_model_mga(
    optimal_tac: float,
    objective: str,
    direction: str = "both",
    epsilon: float = 0.05,
    project_root: Optional[str] = None,
    year: int = 2018,
    input_folder: str = "_01InputData",
    use_full_regions: bool = True,
    use_full_neighbours: bool = False,
    hydrogen_original_period_hours: int = 24,
) -> Dict[str, Any]:
    """
    Run MGA on the full model.
    `direction` can be "min", "max", or "both".
    """
    if objective not in MGA_OBJECTIVES:
        raise ValueError(
            f"Unknown objective {objective!r}. Supported objectives: {', '.join(MGA_OBJECTIVES)}"
        )
    if float(optimal_tac) < 0.0:
        raise ValueError(f"optimal_tac must be non-negative (got {optimal_tac}).")
    if not (0.0 <= float(epsilon) < 1.0):
        raise ValueError(f"epsilon must satisfy 0 <= epsilon < 1 (got {epsilon}).")

    dir_norm = str(direction).strip().lower()
    if dir_norm not in {"min", "max", "both"}:
        raise ValueError(f"direction must be 'min', 'max', or 'both' (got {direction!r}).")

    directions = ["min", "max"] if dir_norm == "both" else [dir_norm]
    root = project_root or str(repo_root())
    locations = list(LOCATIONS_38) if bool(use_full_regions) else list(LOCATIONS_SUBSET)

    results: Dict[str, Dict[str, Any]] = {}
    for d in directions:
        _, sol = run_full_horizon_from_inputs(
            project_root=root,
            year=int(year),
            input_folder=input_folder,
            locations=locations,
            use_full_neighbours=bool(use_full_neighbours),
            hydrogen_original_period_hours=int(hydrogen_original_period_hours),
            mga_enabled=True,
            mga_optimal_tac=float(optimal_tac),
            mga_epsilon=float(epsilon),
            mga_objective=objective,
            mga_direction=d,
        )
        results[d] = sol

    return {
        "objective": objective,
        "direction_requested": dir_norm,
        "epsilon": float(epsilon),
        "optimal_tac": float(optimal_tac),
        "use_full_regions": bool(use_full_regions),
        "results": results,
    }


def run_full_model_mga_batch(
    optimal_tac: float,
    objectives: Iterable[str],
    direction: str = "both",
    epsilon_values: Iterable[float] = (0.05,),
    project_root: Optional[str] = None,
    year: int = 2018,
    input_folder: str = "_01InputData",
    use_full_regions: bool = True,
    use_full_neighbours: bool = False,
    hydrogen_original_period_hours: int = 24,
) -> Dict[str, Any]:
    """
    Batch convenience wrapper for multiple MGA objectives.
    Supports one or many epsilon values via epsilon_values.
    """
    objective_list = list(objectives)
    if not objective_list:
        raise ValueError("objectives must contain at least one objective key.")
    eps_list = [float(eps) for eps in epsilon_values]
    if not eps_list:
        raise ValueError("epsilon_values must contain at least one value.")

    for eps in eps_list:
        if not (0.0 <= eps < 1.0):
            raise ValueError(f"Each epsilon must satisfy 0 <= epsilon < 1 (got {eps}).")

    out: Dict[str, Any] = {
        "optimal_tac": float(optimal_tac),
        "epsilon_values": eps_list,
        "direction_requested": str(direction).strip().lower(),
        "results_by_epsilon": {},
    }
    for eps in eps_list:
        per_eps: Dict[str, Any] = {}
        for objective in objective_list:
            per_eps[objective] = run_full_model_mga(
                optimal_tac=float(optimal_tac),
                objective=str(objective),
                direction=direction,
                epsilon=float(eps),
                project_root=project_root,
                year=int(year),
                input_folder=input_folder,
                use_full_regions=bool(use_full_regions),
                use_full_neighbours=bool(use_full_neighbours),
                hydrogen_original_period_hours=int(hydrogen_original_period_hours),
            )
        out["results_by_epsilon"][f"{eps:g}"] = per_eps
    return out

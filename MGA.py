"""MGA on the full-hourly model (slim wrapper around ``build_and_solve_full_from_read_in``).
Solve full esom, just with differnt objective and an extra constraint to stay in near cost-optimal space
wrt to some epsilon and an input optimal tac.
MGA add ons directly live in full esom, this is just a wrapper + caller
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from paths import configure_gurobi_license, project_root

configure_gurobi_license(_ROOT)

from read_in import read_distances_km, read_in, read_transmission_eligibility
from solver import build_and_solve_full_from_read_in
from solver import model_data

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
    *,
    year: int = 2018,
    use_full_regions: bool = True,
    use_full_neighbours: bool = False,
) -> Dict[str, Any]:
    """
    MGA on the full-hourly model. ``direction``: ``min`` | ``max`` | ``both``.
    Requires baseline optimal TAC from a prior full-model solve.
    Essentialy runs the full ESOM just with a new objective and a constraint that TAC 
    must stay in range TAC leq optimal_tac * 1+ eps 
    """
    if objective not in MGA_OBJECTIVES:
        raise ValueError(f"Unknown objective {objective!r}; expected one of {MGA_OBJECTIVES}.")
    if float(optimal_tac) < 0.0:
        raise ValueError(f"optimal_tac must be non-negative (got {optimal_tac}).")
    if not (0.0 <= float(epsilon) < 1.0):
        raise ValueError(f"epsilon must satisfy 0 <= epsilon < 1 (got {epsilon}).")

    dir_norm = str(direction).strip().lower()
    if dir_norm not in {"min", "max", "both"}:
        raise ValueError(f"direction must be 'min', 'max', or 'both' (got {direction!r}).")

    directions = ["min", "max"] if dir_norm == "both" else [dir_norm]
    prev_regions = model_data.use_all_regions
    model_data.use_all_regions = bool(use_full_regions)
    try:
        root = str(project_root().resolve())
        hourly_df, capacities, regions = read_in(root, year)
        distances = read_distances_km(root)
        eligibility = read_transmission_eligibility(root)
        mga_kw = dict(
            mga_enabled=True,
            mga_optimal_tac=float(optimal_tac),
            mga_epsilon=float(epsilon),
            mga_objective=objective,
        )
        results: Dict[str, Dict[str, Any]] = {}
        for d in directions:
            _, sol = build_and_solve_full_from_read_in(
                hourly_df,
                capacities,
                regions,
                year,
                distances,
                eligibility=eligibility,
                use_full_neighbours=use_full_neighbours,
                mga_direction=d,
                **mga_kw,
            )
            results[d] = sol
    finally:
        model_data.use_all_regions = prev_regions

    return {
        "objective": objective,
        "direction_requested": dir_norm,
        "epsilon": float(epsilon),
        "optimal_tac": float(optimal_tac),
        "use_full_regions": bool(use_full_regions),
        "results": results,
    }

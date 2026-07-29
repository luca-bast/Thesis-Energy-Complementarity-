"""
Shared Gurobi solver preset and artificial investment bounds for both ESOM builders.

Used by ``build_full`` and ``build_aggregated``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:
    gp = None
    GRB = None

# --- Artificial capacity ceilings (numerics / Big-M), not physical limits ---
LI_CAP_MAX_ARTIFICIAL_GWH = 200.0
H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH = 200_000.0
ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW = 200.0
CCGT_CAP_MAX_ARTIFICIAL_GW = 200.0
DC_TRANSMISSION_CAP_FLAT_UB_GW = 100.0
H2_PIPE_TRANSMISSION_CAP_FLAT_UB_GW = 100.0

# False → investment UBs become +infinity (except VRES, which always use CSV max caps).
USE_ARTIFICIAL_CAPACITY_BOUNDS = True

GUROBI_SOLVER_PARAMS: Dict[str, Any] = {
    "Method": 2,
    "BarConvTol": 1e-5,
    "BarHomogeneous": 1,
    "Crossover": 0,
    "AggFill": 1,
    "Presolve": 2,
}


def grb_inf() -> float:
    if GRB is not None:
        return float(GRB.INFINITY)
    return float("inf")


def apply_gurobi_solver_params(model: Any, *, verbose: bool = True) -> Dict[str, Any]:
    """Apply the fixed solver preset to a Gurobi model."""
    applied: Dict[str, Any] = {}
    if verbose:
        for k, v in (("OutputFlag", 1), ("LogToConsole", 1)):
            try:
                model.setParam(k, v)
                applied[k] = v
            except Exception:
                pass
    else:
        for k, v in (("OutputFlag", 0), ("LogToConsole", 0)):
            try:
                model.setParam(k, v)
                applied[k] = v
            except Exception:
                pass
    for k, v in GUROBI_SOLVER_PARAMS.items():
        try:
            model.setParam(str(k), v)
            applied[str(k)] = v
        except Exception:
            pass
    return applied


def dc_transmission_cap_ub_gw() -> float:
    if USE_ARTIFICIAL_CAPACITY_BOUNDS:
        return float(DC_TRANSMISSION_CAP_FLAT_UB_GW)
    return grb_inf()


def h2_pipe_transmission_cap_ub_gw() -> float:
    if USE_ARTIFICIAL_CAPACITY_BOUNDS:
        return float(H2_PIPE_TRANSMISSION_CAP_FLAT_UB_GW)
    return grb_inf()


def li_cap_ub_gwh_array(n_loc: int) -> np.ndarray:
    ub = float(LI_CAP_MAX_ARTIFICIAL_GWH) if USE_ARTIFICIAL_CAPACITY_BOUNDS else grb_inf()
    return np.full(int(n_loc), ub, dtype=float)


def electrolyzer_cap_ub_gw() -> float:
    return float(ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW) if USE_ARTIFICIAL_CAPACITY_BOUNDS else grb_inf()


def ccgt_cap_ub_gw() -> float:
    return float(CCGT_CAP_MAX_ARTIFICIAL_GW) if USE_ARTIFICIAL_CAPACITY_BOUNDS else grb_inf()


def resolve_h2_cavern_capacity_bounds(
    locs: List[str],
    h2_cavern_max_cap: Optional[Union[pd.Series, Dict[str, float]]],
) -> Tuple[np.ndarray, List[int]]:
    """
    Per-region H2 storage UB [GWh] and list of region indices with cavern variables.

    Matches TSA/full rules: salt CSV missing cell or zero → no storage; ``None`` (no salt
    data from read_in) → no storage variables anywhere.
    """
    n_loc = len(locs)
    h2_cap_ub_gwh = np.zeros(n_loc, dtype=float)
    h2_store_locs: List[int] = []

    if h2_cavern_max_cap is None:
        return h2_cap_ub_gwh, h2_store_locs

    _h2_max_d = (
        h2_cavern_max_cap
        if isinstance(h2_cavern_max_cap, dict)
        else h2_cavern_max_cap.to_dict()
    )
    for i, loc in enumerate(locs):
        val = _h2_max_d.get(loc)
        if val is None or not pd.notna(val):
            continue
        raw = float(val)
        if not np.isfinite(raw) or raw <= 1e-12:
            continue
        if USE_ARTIFICIAL_CAPACITY_BOUNDS:
            h2_cap_ub_gwh[i] = min(raw, float(H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH))
        else:
            h2_cap_ub_gwh[i] = raw
        h2_store_locs.append(i)
    return h2_cap_ub_gwh, h2_store_locs


def flow_energy_box_gw(gw_cap_ub: float, dt_hours: float) -> float:
    """Symmetric flow variable box [|flow| <= cap * dt] when artificial bounds are on."""
    if USE_ARTIFICIAL_CAPACITY_BOUNDS:
        return float(gw_cap_ub) * float(dt_hours)
    return grb_inf()

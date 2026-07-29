"""
Single source of truth for technology cost tables and annualized capacity cost (TAC).

Investment tables use investPerCapacity, opexPerCapacity, interestRate, economicLifetime.
Annual cost per unit capacity is unit_rate(costs) = investPerCapacity / ccf + opexPerCapacity.

Units match the Gurobi models: GW for power capacities, GWh for storage; transmission
rates are per GW-km (pair costs multiply by distance_km and 0.5).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import gurobipy as gp
except ImportError:  # gurobipy only needed when actually building a model
    gp = None

# Investment costs copied from GIT of Kebrich et al. 2025
VRES_COSTS: Dict[str, Dict[str, float]] = {
    "Wind (onshore)": {
        "investPerCapacity": 1.0,
        "opexPerCapacity": 0.025,
        "interestRate": 0.08,
        "economicLifetime": 20,
    },
    "Wind (offshore)": {
        "investPerCapacity": 2.99,
        "opexPerCapacity": 0.75,
        "interestRate": 0.08,
        "economicLifetime": 20,
    },
    "PV": {
        "investPerCapacity": 0.32,
        "opexPerCapacity": 0.32 * 0.017,
        "interestRate": 0.08,
        "economicLifetime": 20,
    },
}

LIION_COSTS: Dict[str, float] = {
    "investPerCapacity": 0.131,
    "opexPerCapacity": 0.00328,
    "interestRate": 0.08,
    "economicLifetime": 15,
}

# investPerCapacity / opexPerCapacity: per GW of capacity per km of length.
DC_COSTS: Dict[str, float] = {
    "investPerCapacity": 0.000860,
    "opexPerCapacity": 0.00003,
    "interestRate": 0.08,
    "economicLifetime": 40,
    "losses": 0.0,
}

ELECTROLYZER_COSTS: Dict[str, float] = {
    "investPerCapacity": 0.350,
    "opexPerCapacity": 0.350 * 0.03,
    "interestRate": 0.08,
    "economicLifetime": 10,
    "eta_h2_from_el": 0.7,
}

CCGT_COSTS: Dict[str, float] = {
    "investPerCapacity": 0.76,
    "opexPerCapacity": 0.76 * 0.03,
    "interestRate": 0.08,
    "economicLifetime": 20,
    "eta_el_from_h2": 0.6,
}

H2CAVERN_COSTS: Dict[str, float] = {
    "investPerCapacity": 0.0007,
    "opexPerCapacity": 0.0007 * 0.02,
    "interestRate": 0.08,
    "economicLifetime": 40,
}

H2PIPELINE_COSTS: Dict[str, float] = {
    "investPerCapacity": 185e-6,
    "opexPerCapacity": 0.000001,
    "interestRate": 0.08,
    "economicLifetime": 40,
    "losses": 0.0,
}


def _ccf(interest_rate: float, economic_lifetime: int) -> float:
    """Capital charge factor (annuity present-value factor)."""
    if economic_lifetime <= 0:
        return 1.0
    if abs(interest_rate) < 1e-12:
        return 1.0 / float(economic_lifetime)
    return 1.0 / interest_rate - 1.0 / (
        pow(1.0 + interest_rate, economic_lifetime) * interest_rate
    )


def unit_rate(costs: Dict[str, float]) -> float:
    """Annualized cost per unit of capacity: investPerCapacity / ccf + opexPerCapacity."""
    factor = _ccf(costs["interestRate"], int(costs["economicLifetime"]))
    return float(costs["investPerCapacity"] / factor + costs["opexPerCapacity"])


def build_tac_objective(
    *,
    cap_vres: Dict[Tuple[int, int], Any],
    cap_li: Any,
    cap_dc: Any,
    vres_names: List[str],
    n_loc: int,
    loc_pairs: List[Tuple[int, int]],
    read_distance_km: Callable[[int, int, str], float],
    use_hydrogen: bool = True,
    cap_ely: Optional[Any] = None,
    cap_ccgt: Optional[Any] = None,
    cap_h2: Optional[Any] = None,
    cap_h2pipe: Optional[Any] = None,
    nh2: int = 0,
) -> Any:
    """Gurobi LinExpr for total annualized capacity cost (TAC objective)."""
    expr = gp.LinExpr()
    expr += gp.quicksum(
        cap_var * unit_rate(VRES_COSTS[vres_names[v]])
        for (i, v), cap_var in cap_vres.items()
    )
    li_rate = unit_rate(LIION_COSTS)
    expr += gp.quicksum(cap_li[i] * li_rate for i in range(n_loc))
    dc_rate = unit_rate(DC_COSTS)
    expr += gp.quicksum(
        cap_dc[idx] * read_distance_km(i, j, "DC") * 0.5 * dc_rate # 0.5 for bidirectional flow, following common implementations
        for idx, (i, j) in enumerate(loc_pairs)
    )
    if use_hydrogen:
        ely_rate = unit_rate(ELECTROLYZER_COSTS)
        ccgt_rate = unit_rate(CCGT_COSTS)
        expr += gp.quicksum(cap_ely[i] * ely_rate for i in range(n_loc))
        expr += gp.quicksum(cap_ccgt[i] * ccgt_rate for i in range(n_loc))
        if nh2 > 0 and cap_h2 is not None:
            h2_rate = unit_rate(H2CAVERN_COSTS)
            expr += gp.quicksum(cap_h2[hi] * h2_rate for hi in range(nh2))
        h2pipe_rate = unit_rate(H2PIPELINE_COSTS)
        expr += gp.quicksum(
            cap_h2pipe[idx]
            * read_distance_km(i, j, "H2 pipeline")
            * 0.5
            * h2pipe_rate
            for idx, (i, j) in enumerate(loc_pairs)
        )
    return expr

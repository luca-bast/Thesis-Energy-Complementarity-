"""
Single source of truth for capacity-cost annuities and TAC cost expressions.

Both Gurobi models — the aggregated 38-region model (``gurobi_tsa_38regions``) and the
full hourly model (``Full_gurobi_model``) — build their total annualized cost (TAC) from
the same arithmetic. That arithmetic lives here once so the two models never duplicate it.

Cost constants (``VRES_COSTS``, ``LIION_COSTS``, ...) remain defined in
``gurobi_tsa_38regions`` and are passed in as dicts; this module is constant-agnostic and
does not import either model, so there is no import cycle.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

try:
    import gurobipy as gp
except ImportError:  # gurobipy only needed when actually building a model
    gp = None


def ccf(interest_rate: float, economic_lifetime: int) -> float:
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
    factor = ccf(costs["interestRate"], int(costs["economicLifetime"]))
    return float(costs["investPerCapacity"] / factor + costs["opexPerCapacity"])


def pair_capacity_cost_expr(
    cap_var: Any,
    costs: Dict[str, float],
    carrier_label: str,
    *,
    loc_pairs: List[Tuple[int, int]],
    read_distance_km: Callable[[int, int, str], float],
) -> Any:
    """Transmission capacity cost: sum over pairs of cap * distance_km * 0.5 * unit_rate."""
    rate = unit_rate(costs)
    return gp.quicksum(
        cap_var[idx] * read_distance_km(i, j, carrier_label) * 0.5 * rate
        for idx, (i, j) in enumerate(loc_pairs)
    )


def node_capacity_cost_expr(cap_var: Any, costs: Dict[str, float], *, n_nodes: int) -> Any:
    """Per-node capacity cost: sum_i cap_i * unit_rate."""
    rate = unit_rate(costs)
    return gp.quicksum(cap_var[i] * rate for i in range(n_nodes))

"""
Error measures for TSA evaluation (not complementarity metrics).

- lolp: energy-based LOLP without /T and without scaling.
- investment_l1: mean absolute capacity difference vs a full-horizon reference.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Mapping, Optional, Union

import numpy as np

InvestmentScope = Literal["excl_h2", "h2_only"]

# Detailed per-key investment families for excl_h2 (all investment capacities except salt cavern capacity)
_EXCL_H2_SOURCES: tuple[tuple[str, str], ...] = (
    ("capacities_vres", "vres"),
    ("capacities_li", "liion"),
    ("capacities_ely", "electrolyzer"),
    ("capacities_ccgt", "ccgt"),
    ("capacities_dc", "transmission"),
    ("capacities_h2pipe", "h2pipe"),
)


def lolp(
    demand: Union[np.ndarray, list[float]],
    supply: Union[np.ndarray, list[float]],
    weights: Optional[Union[np.ndarray, list[float]]] = None,
) -> float:
    """
    Energy-based LOLP:

        (Σ_t w_t * max(d_t - s_t, 0)) / (Σ_t w_t * d_t)

    No /T factor and no scaling_method. Returns 0.0 if weighted demand is zero.
    Supply scaled by actual invested caps of input
    """
    demand_arr = np.asarray(demand, dtype=float)
    supply_arr = np.asarray(supply, dtype=float)
    if demand_arr.shape != supply_arr.shape:
        raise ValueError("demand and supply must have the same shape")
    if weights is None:
        weights_arr = np.ones_like(demand_arr)
    else:
        weights_arr = np.asarray(weights, dtype=float)
        if weights_arr.shape != demand_arr.shape:
            raise ValueError("weights must have the same shape as demand and supply")
    numerator = float(np.sum(weights_arr * np.maximum(demand_arr - supply_arr, 0.0)))
    denominator = float(np.sum(weights_arr * demand_arr))
    if denominator <= 0.0:
        return 0.0
    return numerator / denominator


def _as_capacity_map(d: Any) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not isinstance(d, Mapping):
        return out
    for k, v in d.items():
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def _capacities_from_solution(solution: Mapping[str, Any]) -> Mapping[str, Any]:
    """Accept a full Gurobi solution or an lp_key_decisions / capacities-only dict."""
    if any(k.startswith("capacities_") for k in solution.keys()):
        return solution
    nested = solution.get("lp_key_decisions")
    if isinstance(nested, Mapping):
        return nested
    return solution


def _detailed_excl_h2_vector(capacities: Mapping[str, Any]) -> Dict[str, float]:
    vec: Dict[str, float] = {}
    for source_key, prefix in _EXCL_H2_SOURCES:
        for k, v in _as_capacity_map(capacities.get(source_key)).items():
            vec[f"{prefix}::{k}"] = float(v)
    return vec


def _detailed_h2_only_vector(capacities: Mapping[str, Any]) -> Dict[str, float]:
    vec: Dict[str, float] = {}
    for k, v in _as_capacity_map(capacities.get("capacities_h2")).items():
        vec[f"h2_storage::{k}"] = float(v)
    return vec


def _investment_vector(
    solution: Mapping[str, Any],
    *,
    scope: InvestmentScope,
) -> Dict[str, float]:
    caps = _capacities_from_solution(solution)
    if scope == "excl_h2":
        return _detailed_excl_h2_vector(caps)
    if scope == "h2_only":
        return _detailed_h2_only_vector(caps)
    raise ValueError("scope must be 'excl_h2' or 'h2_only'")


def investment_l1(
    solution_agg: Mapping[str, Any],
    solution_full: Mapping[str, Any],
    *,
    scope: InvestmentScope = "excl_h2",
) -> float:
    """
    Mean absolute investment-capacity difference:

        (1 / |X|) * Σ_{x in X} |C_x^agg - C_x^full|

    Capacities are taken from the given solution dicts (or ``lp_key_decisions``).
    Missing keys are treated as 0. Returns 0.0 if X is empty.

    scope
        ``excl_h2``: VRES, Li-ion, electrolyzer, CCGT, DC links, H2 pipes
            (per region / link), excluding salt caverns.
        ``h2_only``: salt-cavern capacities only (``capacities_h2``).
    """
    agg = _investment_vector(solution_agg, scope=scope)
    full = _investment_vector(solution_full, scope=scope)
    keys = set(agg.keys()).union(full.keys())
    n = len(keys)
    if n == 0:
        return 0.0
    total = sum(abs(float(agg.get(k, 0.0)) - float(full.get(k, 0.0))) for k in keys)
    return float(total) / float(n)

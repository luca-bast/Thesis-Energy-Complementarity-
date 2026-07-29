"""JSON-safe serialization for run_record artifacts."""

from __future__ import annotations

from typing import Any

import numpy as np


def _stringify_key(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, (tuple, list)) and len(key) == 2:
        return f"{key[0]}|{key[1]}"
    return str(key)


def serialize_for_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj)
    if isinstance(obj, dict):
        return {_stringify_key(k): serialize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serialize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return serialize_for_json(obj.tolist())
    return str(obj)


def lp_key_decisions_from_solution(solution: dict[str, Any] | None) -> dict[str, Any] | None:
    """Extract investment capacity dicts from a Gurobi solution (omit dispatch / SoC arrays)."""
    if not solution:
        return None
    keys = (
        "capacities_vres",
        "capacities_li",
        "capacities_dc",
        "capacities_ely",
        "capacities_ccgt",
        "capacities_h2",
        "capacities_h2pipe",
    )
    out: dict[str, Any] = {}
    for key in keys:
        val = solution.get(key)
        if val is not None:
            out[key] = serialize_for_json(val)
    return out or None

"""Parse one row from ``configs/tsa_config.csv`` into a :class:`RunConfig`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    if isinstance(val, str) and not str(val).strip():
        return True
    return False


def _parse_bool(val: Any, *, default: bool) -> bool:
    if _is_missing(val):
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(int(val))
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    raise ValueError(f"Cannot parse bool from {val!r}.")


def _parse_int(val: Any, *, default: int | None = None) -> int | None:
    if _is_missing(val):
        return default
    return int(val)


def _parse_float(val: Any) -> float | None:
    if _is_missing(val):
        return None
    return float(val)


def _parse_float_default(val: Any, default: float) -> float:
    """Parse float; use ``default`` only when the cell is missing (blank/NaN).

    Unlike ``float(x or default)``, an explicit ``0`` is kept as ``0.0`` so
    LS weight flags (``use_weekly = weekly_weight != 0``) work as intended.
    """
    parsed = _parse_float(val)
    return float(default) if parsed is None else float(parsed)


def _parse_fixed_neighbor(val: Any) -> int | None:
    """``None`` = regular calendar days; positive int = fixed-neighbour segment count."""
    if _is_missing(val):
        return None
    if isinstance(val, bool):
        if not val:
            return None
        raise ValueError("use_fixed_neighbor=True requires a positive integer segment count.")
    if isinstance(val, str) and str(val).strip().lower() in ("false", "0", "no", "none"):
        return None
    n = int(float(val))
    return None if n <= 0 else n


def _normalize_token(val: Any, field: str) -> str:
    if _is_missing(val):
        raise ValueError(f"Missing required config field {field!r}.")
    return str(val).strip().lower().replace("-", "_")


def _normalize_scaling_method(val: Any) -> str:
    s = _normalize_token(val, "scaling_method")
    if s in ("full_capacity",):
        return "full_capacity"
    if s in ("horizon_balance", "horizon_demand", "horizon_demand_balance"):
        return "horizon_balance"
    raise ValueError(f"Unknown scaling_method {val!r}; expected full_capacity or horizon_balance.")


def _normalize_typical_method(val: Any) -> str:
    s = _normalize_token(val, "typical_method")
    if s in ("none", "partition_mean", "none_partition_mean"):
        return "none"
    if s in ("k_medoids", "kmedoids"):
        return "k_medoids"
    if s in ("greedy", "metric", "metric_score_based"):
        return "greedy"
    raise ValueError(f"Unknown typical_method {val!r}.")


def _normalize_representation_method(val: Any) -> str:
    s = _normalize_token(val, "representation_method")
    if s in ("k_medoids", "kmedoids"):
        return "k_medoids"
    if s in ("k_means", "kmeans", "mean"):
        return "k_means"
    if s in ("local_search", "ls", "localsearch"):
        return "local_search"
    if s == "greedy":
        return "greedy"
    raise ValueError(f"Unknown representation_method {val!r}.")


@dataclass(frozen=True)
class RunConfig:
    year: int
    hours_per_period: int
    tsa: bool
    use_fixed_neighbor: int | None
    typical_periods: int
    typical_method: str
    representation_method: str
    use_all_regions: bool
    use_full_neighbours: bool
    metric_name: str
    metric_param: float | None
    assignment_n_random_restarts: int
    assignment_n_heuristic_restarts: int
    scaling_method: str
    global_weight: float
    daily_weight: float
    weekly_weight: float
    use_worst_non_global: int | None
    solve_gurobi: bool


def _parse_worst_non_global(val: Any) -> int | None:
    """``None`` = pool over all days; positive int = mean of ``m`` worst errors."""
    if _is_missing(val):
        return None
    m = int(val)
    if m < 1:
        raise ValueError(
            f"use_worst_non_global must be a positive integer when set, got {val!r}."
        )
    return m


def _row_to_config(row: pd.Series) -> RunConfig:
    tsa = _parse_bool(row.get("tsa"), default=True)
    if tsa:
        typical_periods = int(row["typical_periods"])
        typical_method = _normalize_typical_method(row["typical_method"])
        representation_method = _normalize_representation_method(row["representation_method"])
        if _is_missing(row.get("metric_name")):
            raise ValueError("metric_name is required when tsa=True.")
        metric_name = str(row["metric_name"]).strip()
    else:
        typical_periods = int(_parse_int(row.get("typical_periods"), default=0) or 0)
        typical_method = (
            _normalize_typical_method(row["typical_method"])
            if not _is_missing(row.get("typical_method"))
            else "greedy"
        )
        representation_method = (
            _normalize_representation_method(row["representation_method"])
            if not _is_missing(row.get("representation_method"))
            else "greedy"
        )
        metric_name = "" if _is_missing(row.get("metric_name")) else str(row["metric_name"]).strip()

    return RunConfig(
        year=int(row["year"]),
        hours_per_period=int(_parse_int(row.get("hours_per_period"), default=24) or 24),
        tsa=tsa,
        use_fixed_neighbor=_parse_fixed_neighbor(row.get("use_fixed_neighbor")),
        typical_periods=typical_periods,
        typical_method=typical_method,
        representation_method=representation_method,
        use_all_regions=_parse_bool(row.get("use_all_regions"), default=True),
        use_full_neighbours=_parse_bool(row.get("use_full_neighbours"), default=False),
        metric_name=metric_name,
        metric_param=_parse_float(row.get("metric_param")),
        assignment_n_random_restarts=int(_parse_int(row.get("assignment_n_random_restarts"), default=0) or 0),
        assignment_n_heuristic_restarts=int(_parse_int(row.get("assignment_n_heuristic_restarts"), default=0) or 0),
        scaling_method=_normalize_scaling_method(row.get("scaling_method", "horizon_balance")),
        global_weight=_parse_float_default(row.get("global_weight"), 1.0),
        daily_weight=_parse_float_default(row.get("daily_weight"), 1.0),
        weekly_weight=_parse_float_default(row.get("weekly_weight"), 1.0),
        use_worst_non_global=_parse_worst_non_global(row.get("use_worst_non_global")),
        solve_gurobi=_parse_bool(row.get("solve_gurobi"), default=True),
    )


def load_config_row(config_csv: str | Path, task_id: int) -> RunConfig:
    """Load config for ``task_id`` (0-based index into CSV data rows)."""
    path = Path(config_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Config CSV not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Config CSV is empty: {path}")
    tid = int(task_id)
    if tid < 0 or tid >= len(df):
        raise IndexError(f"task_id {tid} out of range for {len(df)} rows in {path}.")
    return _row_to_config(df.iloc[tid])

"""Parse one row from ``configs/grasp_tasks.csv``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config.parse_config import (
    _is_missing,
    _normalize_scaling_method,
    _parse_bool,
    _parse_float,
    _parse_int,
)


def _normalize_mode(val: Any) -> str:
    if _is_missing(val):
        raise ValueError("mode is required.")
    s = str(val).strip().lower().replace("-", "_")
    if s in ("forward", "fwd"):
        return "forward"
    if s in ("backward", "reverse", "rev"):
        return "backward"
    raise ValueError(f"Unknown GRASP mode {val!r}; use forward or backward.")


def _row_to_config(row: pd.Series) -> dict[str, Any]:
    if _is_missing(row.get("metric_name")):
        raise ValueError("metric_name is required.")
    return {
        "year": int(row["year"]),
        "mode": _normalize_mode(row["mode"]),
        "target_size": int(row["target_size"]),
        "metric_name": str(row["metric_name"]).strip(),
        "metric_param": _parse_float(row.get("metric_param")),
        "scaling_method": _normalize_scaling_method(row.get("scaling_method", "horizon_balance")),
        "grasp_restarts": int(_parse_int(row.get("grasp_restarts"), default=1) or 1),
        "solve": _parse_bool(row.get("solve"), default=False),
        "use_all_regions": _parse_bool(row.get("use_all_regions"), default=True),
        "use_full_neighbours": _parse_bool(row.get("use_full_neighbours"), default=True),
    }


def load_grasp_task_row(config_csv: str | Path, task_id: int) -> dict[str, Any]:
    path = Path(config_csv)
    if not path.is_file():
        raise FileNotFoundError(f"GRASP config CSV not found: {path}")
    df = pd.read_csv(path)
    tid = int(task_id)
    if tid < 0 or tid >= len(df):
        raise IndexError(f"task_id {tid} out of range for {len(df)} rows in {path}.")
    return _row_to_config(df.iloc[tid])

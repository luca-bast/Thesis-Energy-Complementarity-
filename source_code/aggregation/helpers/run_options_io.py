"""CSV/JSON option parsing and defaults for optional fields."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

# Defaults for optional columns only (year, K, algorithms, etc. must come from CSV).
CSV_OPTIONAL_DEFAULTS: dict[str, Any] = {
    "hours_per_period": 24,
    "min_segment_hours": 24,
    "simple_formulation": True,
    "full_hydrogen_original_period_hours": 24,
    "use_h2_cavern_max": True,
    "export_csv": False,
    "visualize": True,
    "solve_38regions": True,
    "results_dashboards_only": True,
    "extra_detailed_metric_comparison": False,
    "represent_by_actual_typical_periods": True,
    "regional_connection": "full_connectivity",
    "assignment_random_seed": 42,
    "assignment_randomized_restarts": False,
    "gurobi_method": None,
    "gurobi_crossover": None,
    "gurobi_mip_gap": None,
    "gurobi_numeric_focus": None,
    "gurobi_scale_flag": None,
    "gurobi_aggregate": None,
    "output_dir": None,
    "prefix": None,
    "project_root": None,
    "origin_typical_periods": None,
    "aggregation": None,
    "segment_clusters": None,
    "metric_name": None,
    "metric_param": None,
    "estimation_deviation_perc": None,
    "use_worst_local_superlocal_scores": None,
    "use_local_metric": True,
    "local_window_half": 7,
}


def parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(int(val))
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no", ""):
        return False
    return bool(val)


def is_missing(val: Any) -> bool:
    return val in (None, "", np.nan) or (isinstance(val, float) and np.isnan(val))


def csv_cell_meaningful(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, float) and np.isnan(val):
        return False
    if isinstance(val, str) and not str(val).strip():
        return False
    return True


def optional_default(key: str) -> Any:
    if key not in CSV_OPTIONAL_DEFAULTS:
        raise KeyError(f"No optional CSV default registered for {key!r}.")
    return CSV_OPTIONAL_DEFAULTS[key]

"""
GRASP metric wiring aligned with the aggregation metric registry (series extension).

Metric lists are read from ``run_configs.csv``; scoring uses the same wrappers as TSA.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from source_code.aggregation.metric_registry import (
    get_metric_function,
    resolve_metric_series_extension_for_metric,
)
from source_code.aggregation.helpers.metric_series_extension import (
    METRIC_SERIES_GLOBAL_SUM,
    METRIC_SERIES_REGIONAL_SUM,
    RegionalLayout,
    normalize_metric_series_extension,
    wrap_metric_series_extension,
)
from source_code.aggregation.helpers.run_config_csv_io import read_run_configs_csv
from source_code.paths import default_run_configs_csv, project_root as repo_root
from source_code.grasp.grasp_vres_pool import grasp_get_capacity_key

MetricSpec = Dict[str, Any]
DEFAULT_METRIC_SERIES_EXTENSION = METRIC_SERIES_GLOBAL_SUM


def metric_spec_key(metric_name: str, metric_param: Optional[float] = None) -> str:
    """Stable string id for result keys / logging."""
    name = str(metric_name).strip().lower()
    if metric_param is None or (isinstance(metric_param, float) and np.isnan(metric_param)):
        return name
    p = float(metric_param)
    if name == "lp_error":
        return f"{name}_p{int(p) if p == int(p) else p}"
    if name == "extremevalue_perc_days_under_x":
        if p <= 1.0:
            return f"{name}_{p:g}"
        return f"{name}_{int(p) if p == int(p) else p}"
    return f"{name}_{p:g}"


def _parse_metric_param(raw: Any) -> Optional[float]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    if isinstance(raw, str) and not str(raw).strip():
        return None
    return float(raw)


def load_metric_specs_from_csv(
    csv_path: Optional[str] = None,
    *,
    project_root: Optional[str] = None,
    dedupe_by_metric: bool = True,
) -> List[Dict[str, Any]]:
    """
    Metric rows from ``run_configs.csv``.

    When ``dedupe_by_metric`` is True (default for GRASP), keep one row per
    (metric_name, metric_param), preferring ``global_sum`` over ``legacy``.
    """
    path = Path(csv_path) if csv_path else default_run_configs_csv()
    if not path.is_file():
        raise FileNotFoundError(f"run_configs.csv not found: {path}")
    df = read_run_configs_csv(str(path))
    first_col = df.columns[0]
    for i in range(len(df)):
        val = df.iloc[i][first_col]
        if pd.isna(val):
            continue
        if str(val).strip().lower() == "stop":
            df = df.iloc[:i]
            break

    seen = set()
    specs: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        name = row.get("metric_name")
        if name is None or (isinstance(name, float) and np.isnan(name)):
            continue
        name = str(name).strip()
        if not name:
            continue
        param = _parse_metric_param(row.get("metric_param"))
        ext_raw = row.get("metric_series_extension")
        if ext_raw is None or (isinstance(ext_raw, float) and np.isnan(ext_raw)):
            ext = DEFAULT_METRIC_SERIES_EXTENSION
        else:
            ext = str(ext_raw).strip() or DEFAULT_METRIC_SERIES_EXTENSION
        key = (name, param, ext)
        if key in seen:
            continue
        seen.add(key)
        specs.append(
            {
                "metric_name": name,
                "metric_param": param,
                "metric_series_extension": ext,
            }
        )

    if not dedupe_by_metric:
        return specs

    by_key: Dict[Tuple[str, Optional[float]], Dict[str, Any]] = {}
    for spec in specs:
        key = (spec["metric_name"], spec["metric_param"])
        prev = by_key.get(key)
        if prev is None:
            by_key[key] = spec
            continue
        if (
            str(spec["metric_series_extension"]).lower()
            == METRIC_SERIES_GLOBAL_SUM
        ):
            by_key[key] = spec
    return list(by_key.values())


def resolve_metric_spec(
    metric: Union[str, int, MetricSpec, Tuple[str, Optional[float]]],
    metric_param: Optional[float] = None,
    *,
    metric_series_extension: Optional[str] = None,
) -> Tuple[str, Optional[float], str]:
    """Normalize metric name, param, and series extension."""
    ext = metric_series_extension or DEFAULT_METRIC_SERIES_EXTENSION
    if isinstance(metric, dict):
        name = str(metric["metric_name"]).strip()
        param = metric.get("metric_param")
        raw_ext = metric.get("metric_series_extension")
        if raw_ext is not None and str(raw_ext).strip():
            ext = str(raw_ext).strip().lower()
        return name, _parse_metric_param(param), ext
    if isinstance(metric, (tuple, list)) and len(metric) >= 1:
        name = str(metric[0]).strip()
        param = metric[1] if len(metric) > 1 else None
        if len(metric) > 2 and metric[2] is not None:
            ext = str(metric[2]).strip() or ext
        return name, _parse_metric_param(param), ext
    if isinstance(metric, str):
        return metric.strip(), metric_param, ext
    if isinstance(metric, int):
        name, param = _legacy_int_to_registry(metric)
        return name, param, ext
    raise TypeError(f"Unsupported metric specification: {metric!r}")


def _legacy_int_to_registry(metric_func: int) -> Tuple[str, Optional[float]]:
    mapping = {
        1: ("lp_error", 1.0),
        2: ("lp_error", 3.0),
        3: ("efficiency_metric", None),
        4: ("efficiency_metric", None),
        5: ("max_storage", None),
        6: ("storage_under_axis", None),
        7: ("extremevalue_longest_darklull", None),
        8: ("darklull", None),
    }
    if metric_func not in mapping:
        raise ValueError(f"Unknown legacy metric_func {metric_func}")
    return mapping[metric_func]


def iter_metric_specs(
    metrics: Optional[Sequence[Union[MetricSpec, Tuple[str, Optional[float]]]]] = None,
    *,
    config_csv: Optional[str] = None,
    project_root: Optional[str] = None,
) -> List[Tuple[str, Optional[float], str]]:
    """List of (metric_name, metric_param, metric_series_extension) for batch runs."""
    if metrics is not None:
        src = list(metrics)
    else:
        src = load_metric_specs_from_csv(config_csv, project_root=project_root)
    out: List[Tuple[str, Optional[float], str]] = []
    for item in src:
        name, param, ext = resolve_metric_spec(item)
        out.append((name, param, ext))
    return out


def region_from_grasp_key(vres_key: str) -> str:
    cap_key = grasp_get_capacity_key(vres_key)
    parts = cap_key.rsplit(" ", 1)
    if len(parts) != 2:
        raise ValueError(f"Cannot parse region from GRASP key: {vres_key!r}")
    return parts[1].strip()


def regional_layout_for_keys(
    selected_keys: Sequence[str],
    regions: Sequence[str],
) -> RegionalLayout:
    """Map profile list indices to regions (TSA ``regional_sum`` layout)."""
    region_order = tuple(str(r).strip() for r in regions)
    by_region: Dict[str, List[int]] = {r: [] for r in region_order}
    for i, key in enumerate(selected_keys):
        reg = region_from_grasp_key(key)
        if reg not in by_region:
            raise ValueError(
                f"GRASP key {key!r} region {reg!r} not in regions list."
            )
        by_region[reg].append(i)
    return RegionalLayout(
        regions=region_order,
        vres_indices_by_region={r: tuple(idxs) for r, idxs in by_region.items()},
    )


def stack_regional_demands(
    demands: Mapping[str, Any],
    regions: Sequence[str],
) -> np.ndarray:
    """Demand array (R, T) in ``regions`` order."""
    rows = [np.asarray(demands[r], dtype=np.float64).ravel() for r in regions]
    return np.stack(rows, axis=0)


@dataclass
class GraspMetricScorer:
    """TSA-aligned scorer for one (metric_name, metric_param, extension) triple."""

    metric_name: str
    metric_param: Optional[float]
    metric_series_extension: str
    metric_fn: Callable[[List[np.ndarray], np.ndarray], float]
    use_total_supply_fastpath: bool
    regions: Tuple[str, ...]
    total_demands_1d: np.ndarray
    demands_2d: np.ndarray
    metric_key: str

    def score(
        self,
        profile_arrays: Sequence[Any],
        *,
        selected_keys: Optional[Sequence[str]] = None,
    ) -> float:
        """
        Score capacity-scaled profiles. **Lower is better.**

        For ``global_sum`` / type-A fast path, pass one aggregated series or a list
        whose sum is the aggregate. For ``regional_sum``, pass per-asset profiles and
        ``selected_keys`` in the same order.
        """
        profiles = [np.asarray(p, dtype=np.float64).ravel() for p in profile_arrays]
        if not profiles:
            raise ValueError("score: empty profile_arrays")

        if self.use_total_supply_fastpath:
            if len(profiles) == 1:
                total_supply = profiles[0]
            else:
                total_supply = np.sum(np.stack(profiles, axis=0), axis=0)
            return float(self.metric_fn([total_supply], self.total_demands_1d))

        if selected_keys is None:
            raise ValueError(
                "selected_keys required for metrics that use regional_sum / per-series layout."
            )
        layout = regional_layout_for_keys(selected_keys, self.regions)
        fn = wrap_metric_series_extension(
            get_metric_function(self.metric_name, self.metric_param),
            METRIC_SERIES_REGIONAL_SUM,
            layout,
        )
        return float(fn(profiles, self.demands_2d))


def build_grasp_metric_scorer(
    metric_name: str,
    metric_param: Optional[float] = None,
    *,
    metric_series_extension: Optional[str] = None,
    regions: Sequence[str],
    total_demands: Any,
    demands: Mapping[str, Any],
) -> GraspMetricScorer:
    """Build scorer using the same registry + extension stack as temporal aggregation."""
    effective_ext = resolve_metric_series_extension_for_metric(
        metric_name,
        metric_series_extension or DEFAULT_METRIC_SERIES_EXTENSION,
    )
    ext = normalize_metric_series_extension(effective_ext)
    base = get_metric_function(metric_name, metric_param)
    total_1d = np.asarray(total_demands, dtype=np.float64).ravel()
    demands_2d = stack_regional_demands(demands, regions)
    reg_tuple = tuple(str(r).strip() for r in regions)

    if ext == METRIC_SERIES_GLOBAL_SUM:
        metric_fn = wrap_metric_series_extension(base, METRIC_SERIES_GLOBAL_SUM, None)
        use_total = True
    elif ext == METRIC_SERIES_REGIONAL_SUM:
        metric_fn = wrap_metric_series_extension(
            base,
            METRIC_SERIES_REGIONAL_SUM,
            RegionalLayout(
                regions=reg_tuple,
                vres_indices_by_region={r: () for r in reg_tuple},
            ),
        )
        use_total = False
    else:
        raise ValueError(f"Unsupported metric_series_extension: {ext!r}")

    return GraspMetricScorer(
        metric_name=metric_name,
        metric_param=metric_param,
        metric_series_extension=ext,
        metric_fn=metric_fn,
        use_total_supply_fastpath=use_total,
        regions=reg_tuple,
        total_demands_1d=total_1d,
        demands_2d=demands_2d,
        metric_key=metric_spec_key(metric_name, metric_param),
    )

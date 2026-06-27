"""
How multi-series VRES and multi-region demand are reduced before a scalar metric.

Registered metrics are defined on (vres_list, demands) with a single demand time series
per call. This module extends that to the full data layout:

- One VRES time series per (region, technology), each already capacity-scaled (e.g. per 1 GW).
- One demand time series per region.

Modes (``metric_series_extension``):

- ``global_sum`` (default): sum all VRES into one supply series; sum all regional demand rows
  into one demand series; one metric call.
- ``regional_sum``: for each region, sum that region's VRES technologies, run the metric against
  that region's demand, then sum the regional scores.

``regional_sum`` requires stacked demands with shape (R, T) and a :class:`RegionalLayout`
consistent with row order.

``cantor_tvci_one_minus_index`` does not support ``global_sum`` (see metric registry);
when that extension is configured, :func:`resolve_metric_series_extension_for_metric`
redirects it to ``regional_sum``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from source_code.aggregation.metric_registry import (
    get_metric_function,
    resolve_metric_series_extension_for_metric,
)

METRIC_SERIES_GLOBAL_SUM = "global_sum"
METRIC_SERIES_REGIONAL_SUM = "regional_sum"


@dataclass(frozen=True)
class RegionalLayout:
    """Maps VRES column names to regions; demand rows follow ``regions`` order."""

    regions: Tuple[str, ...]
    vres_indices_by_region: Dict[str, Tuple[int, ...]]

    @property
    def n_regions(self) -> int:
        return len(self.regions)


def normalize_metric_series_extension(name: Optional[str]) -> str:
    if name is None or (isinstance(name, str) and not str(name).strip()):
        return METRIC_SERIES_GLOBAL_SUM
    s = str(name).strip().lower()
    if s in (METRIC_SERIES_GLOBAL_SUM, METRIC_SERIES_REGIONAL_SUM):
        return s
    raise ValueError(
        f"Unknown metric_series_extension {name!r}; use "
        f"{METRIC_SERIES_GLOBAL_SUM!r} or {METRIC_SERIES_REGIONAL_SUM!r}."
    )


def demand_time_length(demand: np.ndarray) -> int:
    """Number of time steps T for 1D (T,) or stacked regional (R, T)."""
    a = np.asarray(demand)
    if a.ndim == 0:
        return 0
    return int(a.shape[-1])


def infer_regional_layout(
    vres_column_names: Sequence[str],
    demand_column_names: Sequence[str],
) -> RegionalLayout:
    """
    Infer region ids from demand column names (``<region>_demand``) and map each VRES column
    to a region by longest-prefix match ``<region>_``.

    If there is only one demand column, use a single synthetic region ``_all`` and assign
    every VRES column to it.
    """
    dcols = [str(c) for c in demand_column_names]
    vnames = [str(v) for v in vres_column_names]
    if len(dcols) <= 1:
        r = "_all"
        idx = tuple(range(len(vnames)))
        return RegionalLayout(regions=(r,), vres_indices_by_region={r: idx})

    regions: List[str] = []
    for c in dcols:
        cl = c.lower()
        if cl.endswith("_demand"):
            regions.append(c[: -len("_demand")])
        else:
            regions.append(c)

    regions_sorted = sorted(set(regions), key=len, reverse=True)
    vres_indices_by_region: Dict[str, List[int]] = {r: [] for r in regions_sorted}

    unassigned: List[int] = []
    for i, name in enumerate(vnames):
        matched = False
        for r in regions_sorted:
            prefix = r + "_"
            if name.startswith(prefix):
                vres_indices_by_region[r].append(i)
                matched = True
                break
        if not matched:
            unassigned.append(i)

    if unassigned:
        raise ValueError(
            "regional layout: could not assign VRES columns to regions for metric_series_extension="
            f"{METRIC_SERIES_REGIONAL_SUM!r}. Unassigned indices {unassigned} among columns {vnames!r}; "
            f"demand columns (regions)={dcols!r}. "
            "Use names like '<Region>_Wind (onshore)' with '<Region>_demand' demand columns."
        )

    # Preserve demand row order as given in demand_column_names
    region_order = []
    seen = set()
    for r in regions:
        if r not in seen:
            seen.add(r)
            region_order.append(r)

    ordered: Dict[str, Tuple[int, ...]] = {}
    for r in region_order:
        ordered[r] = tuple(vres_indices_by_region.get(r, ()))
    return RegionalLayout(regions=tuple(region_order), vres_indices_by_region=ordered)


def wrap_metric_series_extension(
    base_fn: Callable[[List[np.ndarray], np.ndarray], float],
    extension: str,
    layout: Optional[RegionalLayout],
) -> Callable[[List[np.ndarray], np.ndarray], float]:
    """
    Wrap a metric so it applies ``extension`` aggregation over VRES and demand series.

    Parameters
    ----------
    base_fn
        Inner metric (vres_list, demands) -> float with 1D demands of length T.
    extension
        One of global_sum / regional_sum (normalized).
    layout
        Required for regional_sum when demands are 2D; for global_sum with 2D demands, used
        only to sanity-check row count. May be None for single-region paths.
    """
    ext = normalize_metric_series_extension(extension)

    def wrapped(vres_list: List[np.ndarray], demands: np.ndarray) -> float:
        vl = [np.asarray(x, dtype=np.float64) for x in vres_list]
        d = np.asarray(demands, dtype=np.float64)
        if not vl:
            raise ValueError("metric_series_extension: empty vres_list")
        T = demand_time_length(d)
        if T <= 0:
            raise ValueError("metric_series_extension: demand has zero time length")

        for j, a in enumerate(vl):
            if int(np.asarray(a).shape[-1]) != T:
                raise ValueError(
                    f"metric_series_extension: VRES list entry {j} has length {np.asarray(a).shape[-1]}, "
                    f"expected {T} to match demand."
                )

        if ext == METRIC_SERIES_GLOBAL_SUM:
            flat_v = [np.asarray(x, dtype=np.float64).reshape(-1)[:T] for x in vl]
            v_tot = np.sum(np.stack(flat_v, axis=0), axis=0)
            if d.ndim == 1:
                d_tot = d.reshape(-1)[:T]
            elif d.ndim == 2:
                d_tot = np.sum(d, axis=0).reshape(-1)[:T]
            else:
                raise ValueError(
                    f"metric_series_extension global_sum: demand must be 1D or 2D, got shape {d.shape}"
                )
            return float(base_fn([v_tot], d_tot))

        if ext == METRIC_SERIES_REGIONAL_SUM:
            if layout is None:
                raise ValueError("metric_series_extension regional_sum requires regional_layout")
            if d.ndim == 1:
                if layout.n_regions != 1:
                    raise ValueError(
                        "metric_series_extension regional_sum: got 1D demand but layout has "
                        f"{layout.n_regions} regions {layout.regions!r}"
                    )
                flat_v = [np.asarray(x, dtype=np.float64).reshape(-1)[:T] for x in vl]
                v_tot = np.sum(np.stack(flat_v, axis=0), axis=0)
                return float(base_fn([v_tot], d.reshape(-1)[:T]))
            if d.ndim != 2:
                raise ValueError(
                    f"metric_series_extension regional_sum: expected demands (R, T), got {d.shape}"
                )
            R, Td = d.shape
            if Td != T:
                pass  # already checked
            if R != layout.n_regions:
                raise ValueError(
                    f"metric_series_extension regional_sum: demand has R={R} rows but layout has "
                    f"{layout.n_regions} regions {layout.regions!r}"
                )
            total = 0.0
            for row, region in enumerate(layout.regions):
                idxs = layout.vres_indices_by_region.get(region, ())
                if not idxs:
                    continue
                sub = [vl[j].reshape(-1)[:T] for j in idxs]
                v_r = np.sum(np.stack(sub, axis=0), axis=0)
                d_r = d[row].reshape(-1)[:T]
                total += float(base_fn([v_r], d_r))
            return float(total)

        raise RuntimeError(f"wrap_metric_series_extension: unreachable extension {ext!r}")

    # Preserve metric metadata used by downstream fast paths / diagnostics.
    for attr in (
        "_time_normalized",
        "_time_norm_count_target",
        "_time_norm_count_internal",
        "_type_a_total_supply",
    ):
        if hasattr(base_fn, attr):
            setattr(wrapped, attr, getattr(base_fn, attr))
    return wrapped


def resolve_wrapped_metric_function(
    metric_name: str,
    metric_param: Optional[float],
    metric_series_extension: Optional[str],
    vres_column_names: Sequence[str],
    demand_column_names: Sequence[str],
) -> Callable[[List[np.ndarray], np.ndarray], float]:
    """
    Return ``get_metric_function(...)`` optionally wrapped for global/regional aggregation.
    """
    base = get_metric_function(metric_name, metric_param)
    effective_extension = resolve_metric_series_extension_for_metric(
        metric_name, metric_series_extension
    )
    ext = normalize_metric_series_extension(effective_extension)
    layout = infer_regional_layout(vres_column_names, demand_column_names)
    return wrap_metric_series_extension(base, ext, layout)


def resolve_wrapped_metric_function_for_local_search(
    metric_name: str,
    metric_param: Optional[float],
    metric_series_extension: Optional[str],
    vres_names: Sequence[str],
    demand_column_names: Optional[Sequence[str]],
) -> Callable[[List[np.ndarray], np.ndarray], float]:
    """
    Like :func:`resolve_wrapped_metric_function` when only slot-level ``vres_names`` are known.

    If ``demand_column_names`` is None, a single synthetic demand column name is assumed
    (single-region layout).
    """
    dcols = list(demand_column_names) if demand_column_names is not None else ["demand"]
    return resolve_wrapped_metric_function(
        metric_name, metric_param, metric_series_extension, vres_names, dcols
    )

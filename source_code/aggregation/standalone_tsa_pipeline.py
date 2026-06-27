"""
Standalone temporal aggregation pipeline (self-contained).

**Orchestration:** `main()` is the single entry: load data → run regular / irregular TSA →
export → optional 38-region Gurobi → optional dashboard. Branch-specific logic is delegated
to helpers in this module and in `aggregation/helpers/`.

Core steps: (1) cluster the time horizon, (2) build aggregated representation (typical
periods, weights, cluster order). Regular vs irregular **period builders** live in
`period_build_regular.py` and `period_build_irregular.py`; shared types are in
`helpers/period_build_common.py`. Post-build export, Gurobi, and dashboard stay here.
Uses numpy, pandas, sklearn, and project-internal metrics (k-medoids core is vendored).
"""

from __future__ import annotations

from pathlib import Path

import os
import platform
import random
import gc
import subprocess
import sys
import warnings
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from source_code.paths import ensure_project_on_path, project_root as repo_root

ensure_project_on_path()

from source_code.aggregation.helpers.period_build_common import (
    AggregationResultBase,
    IrregularAggregatedResult,
    RegularAggregatedResult,
    to_unified_irregular_result,
    to_unified_regular_result,
    _effective_assignment_n_restarts,
    _hourly_df_from_vres_demands,
    _require_metric_for_registry,
)
from source_code.aggregation.period_build_regular import (
    parse_representation,
    run_regular_tsa_pipeline,
    run_regular_with_fixed_neighbours_tsa_pipeline,
)
from source_code.analysis.seasonal_typical_colors import (
    resolve_typical_period_days,
    typical_period_color_map_rgba,
)
from source_code.aggregation.period_build_irregular import (
    run_irregular_tsa_pipeline,
)
from source_code.aggregation.gurobi_38_branch import run_gurobi_38regions_branch
from source_code.aggregation.helpers.run_record_io import write_run_artifacts
from source_code.aggregation.helpers.runtime_validation import validate_run_options
from source_code.aggregation.helpers.helpers_requirements import ensure_runtime_requirements
from source_code.aggregation.helpers.helpers_runtime import (
    phase_probe,
    safe_peak_rss_bytes,
    safe_rss_bytes,
)


def _machine_context() -> Dict[str, Any]:
    """Runtime machine/process context for reproducibility logs."""
    ctx: Dict[str, Any] = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "processor": platform.processor(),
        "pid": os.getpid(),
        "cwd": os.getcwd(),
    }
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        ctx["cpu_count_logical"] = int(psutil.cpu_count(logical=True) or 0)
        ctx["cpu_count_physical"] = int(psutil.cpu_count(logical=False) or 0)
        ctx["ram_total_bytes"] = int(vm.total)
        ctx["ram_available_bytes"] = int(vm.available)
    except (ImportError, OSError, ValueError):
        pass
    return ctx


_SUBPROCESS_UTF8_PATCH_INSTALLED = False


def _install_subprocess_probe(run_id: str = "") -> None:
    """Force UTF-8 text mode on subprocess calls to avoid Windows cp1252 decode crashes."""
    global _SUBPROCESS_UTF8_PATCH_INSTALLED
    if _SUBPROCESS_UTF8_PATCH_INSTALLED:
        return
    _SUBPROCESS_UTF8_PATCH_INSTALLED = True
    orig_popen = subprocess.Popen
    orig_run = subprocess.run

    def _utf8_popen(*args: Any, **kwargs: Any) -> Any:
        kwargs = dict(kwargs)
        text_mode = bool(kwargs.get("text")) or bool(kwargs.get("universal_newlines"))
        if text_mode and kwargs.get("encoding") is None:
            kwargs["encoding"] = "utf-8"
            kwargs["errors"] = kwargs.get("errors") or "replace"
        return orig_popen(*args, **kwargs)

    def _utf8_run(*args: Any, **kwargs: Any) -> Any:
        kwargs = dict(kwargs)
        text_mode = bool(kwargs.get("text")) or bool(kwargs.get("universal_newlines"))
        if text_mode and kwargs.get("encoding") is None:
            kwargs["encoding"] = "utf-8"
            kwargs["errors"] = kwargs.get("errors") or "replace"
        return orig_run(*args, **kwargs)

    subprocess.Popen = _utf8_popen  # type: ignore[assignment]
    subprocess.run = _utf8_run  # type: ignore[assignment]

# -----------------------------------------------------------------------------
# Export
# -----------------------------------------------------------------------------

def export_aggregated_result(
    result: Union[RegularAggregatedResult, Any],
    output_dir: str = "Results",
    prefix: str = "standalone_tsa",
    regular: bool = True,
    export_csv: bool = True,
) -> Dict[str, str]:
    """
    Export aggregated TSA result to CSV.

    Parameters
    ----------
    result : RegularAggregatedResult or VariableLengthTypicalPeriods
        Output from run_regular_tsa_pipeline or run_irregular_tsa_pipeline.
    output_dir : str
        Directory to write files (created if missing).
    prefix : str
        Filename prefix (e.g. prefix_typical_periods.csv, prefix_weights.csv).
    regular : bool
        True for regular (fixed-length) result; False for irregular (variable-length).
    export_csv : bool
        If True, write typical period profiles and weights to CSV.

    Returns
    -------
    dict
        Description -> absolute path for each written file (e.g. "typical_periods", "weights").
    """
    os.makedirs(output_dir, exist_ok=True)
    written: Dict[str, str] = {}

    if isinstance(result, RegularAggregatedResult):
        if result.column_names:
            cols = result.column_names
        else:
            cols = [f"col_{j}" for j in range(result.typical_periods[0].shape[1])]
        if export_csv:
            # Typical periods: one CSV with all periods (rows = K * hours_per_period, columns = series)
            rows = []
            for k, prof in enumerate(result.typical_periods):
                for t in range(prof.shape[0]):
                    rows.append([k, t] + list(prof[t]))
            df_profiles = pd.DataFrame(rows, columns=["typical_period", "timestep"] + cols)
            path_profiles = os.path.join(output_dir, f"{prefix}_typical_periods.csv")
            df_profiles.to_csv(path_profiles, index=False)
            written["typical_periods"] = path_profiles

            df_weights = pd.DataFrame({
                "typical_period": range(len(result.period_occurrences)),
                "occurrence_count": result.period_occurrences,
                "duration_hours": result.duration_hours_per_typical_period(),
            })
            path_weights = os.path.join(output_dir, f"{prefix}_weights.csv")
            df_weights.to_csv(path_weights, index=False)
            written["weights"] = path_weights

        # Period mapping (cluster_order) not saved; dashboard uses in-memory result only.

    else:
        # VariableLengthTypicalPeriods
        vlp = result
        if export_csv:
            if hasattr(vlp, "to_list_of_dataframes"):
                list_df = vlp.to_list_of_dataframes()
                for k, df in enumerate(list_df):
                    path_k = os.path.join(output_dir, f"{prefix}_irregular_period_{k}.csv")
                    df.to_csv(path_k, index=False)
                    written[f"period_{k}"] = path_k
            if hasattr(vlp, "period_lengths"):
                path_weights = os.path.join(output_dir, f"{prefix}_irregular_weights.csv")
                pd.DataFrame({
                    "typical_period": range(len(vlp.period_lengths)),
                    "period_length_hours": vlp.period_lengths,
                    "duration_hours": vlp.duration_hours_per_period(),
                }).to_csv(path_weights, index=False)
                written["weights"] = path_weights

    return written


# -----------------------------------------------------------------------------
# Serialize 38-region Gurobi capacities for log output (parseable from .out files)
# -----------------------------------------------------------------------------

def _capacities_to_jsonable(sol: Dict[str, Any]) -> Dict[str, Any]:
    """Convert 38-region solution capacity dicts to JSON-serializable form (tuple keys -> 'a|b')."""
    out: Dict[str, Any] = {}
    for key in (
        "capacities_vres",
        "capacities_li",
        "capacities_dc",
        "capacities_ely",
        "capacities_ccgt",
        "capacities_h2",
        "capacities_h2pipe",
    ):
        raw = sol.get(key)
        if not raw or not isinstance(raw, dict):
            continue
        serialized = {}
        for k, v in raw.items():
            if v is None:
                continue
            try:
                skey = "|".join(str(x) for x in (k if isinstance(k, tuple) else (k,)))
                serialized[skey] = float(v)
            except (TypeError, ValueError):
                continue
        if serialized:
            out[key] = serialized
    return out


# -----------------------------------------------------------------------------
# Aggregated demand and supply (for dashboard)
# -----------------------------------------------------------------------------

def compute_aggregated_demand_supply_38regions(
    typical_periods: List[np.ndarray],
    timestep_weight_per_period: List[float],
    capacities_vres: Optional[Dict[Tuple[str, str], float]] = None,
    regular: bool = True,
    locations: Optional[List[str]] = None,
) -> Tuple[float, float]:
    """
    Compute demand and supply over the aggregated time horizon: each typical period k
    contributes with multiplier timestep_weight_per_period[k] per timestep.
    - Dashboard representation (regular): pass period_occurrences so full year is
      "each day replaced by its typical day" then summed.
    - Irregular: weight = duration_hours[k] / L_k (L_i/L_k).
    Column layout: n_loc locations × n_vres VRES, then n_loc demand columns.
    If locations is None, uses LOCATIONS_38. Returns (total_demand_GWh, total_supply_GWh). total_supply is VRES only (cap × cf).
    """
    try:
        from source_code.solver.gurobi_tsa_38regions import LOCATIONS_38, VRES_NAMES
    except ImportError:
        return 0.0, 0.0
    locs = list(locations) if locations is not None else list(LOCATIONS_38)
    n_loc = len(locs)
    n_vres = len(VRES_NAMES)
    K = len(typical_periods)
    weights = list(timestep_weight_per_period)
    if len(weights) < K:
        weights = weights + [0.0] * (K - len(weights))
    total_demand = 0.0
    total_supply = 0.0
    cap = np.zeros((n_loc, n_vres))
    if capacities_vres:
        for (loc, vname), val in capacities_vres.items():
            if loc in locs and vname in VRES_NAMES and val is not None:
                i = locs.index(loc)
                v = VRES_NAMES.index(vname)
                cap[i, v] = float(val)
    for k in range(K):
        prof = np.asarray(typical_periods[k])
        if prof.ndim != 2:
            continue
        n_cols = prof.shape[1]
        if n_cols < n_loc * n_vres + n_loc:
            continue
        w = float(weights[k]) if k < len(weights) else 0.0
        for t in range(prof.shape[0]):
            for i in range(n_loc):
                col_d = n_loc * n_vres + i
                if col_d < n_cols:
                    total_demand += w * float(prof[t, col_d])
                for v in range(n_vres):
                    col_v = i * n_vres + v
                    if col_v < n_cols:
                        total_supply += w * cap[i, v] * float(prof[t, col_v])
    return total_demand, total_supply


def compute_original_demand_supply_38regions(
    hourly_data: np.ndarray,
    capacities_vres: Optional[Dict[Tuple[str, str], float]] = None,
    locations: Optional[List[str]] = None,
) -> Tuple[float, float]:
    """
    Compute total demand and VRES supply over the original (unaggregated) hourly horizon.

    Each hour counted once. Supply = sum over t of (capacities_vres × hourly_data capacity factors). Column layout of hourly_data: n_loc × n_vres VRES columns, then n_loc demand columns (same as 38-region model).

    Parameters
    ----------
    hourly_data : np.ndarray
        Shape (T, n_cols); hourly time series with VRES and demand columns per location.
    capacities_vres : dict, optional
        (location, vres_name) -> capacity (GW); if None, supply is 0.
    locations : list of str, optional
        Region IDs; if None, uses LOCATIONS_38.

    Returns
    -------
    total_demand : float
        Sum of demand over the year (GWh).
    total_supply : float
        Sum of VRES supply over the year (GWh).
    """
    try:
        from source_code.solver.gurobi_tsa_38regions import LOCATIONS_38, VRES_NAMES
    except ImportError as e:
        raise ImportError(
            "compute_original_demand_supply_38regions requires source_code.solver.gurobi_tsa_38regions "
            "(LOCATIONS_38, VRES_NAMES)."
        ) from e
    locs = list(locations) if locations is not None else list(LOCATIONS_38)
    n_loc = len(locs)
    n_vres = len(VRES_NAMES)
    T, n_cols = hourly_data.shape
    need = n_loc * n_vres + n_loc
    if n_cols < need:
        raise ValueError(
            f"hourly_data has {n_cols} columns; expected at least {need} "
            f"(n_loc={n_loc} × n_vres={n_vres} VRES + {n_loc} demand)."
        )
    total_demand = 0.0
    total_supply = 0.0
    cap = np.zeros((n_loc, n_vres))
    if capacities_vres:
        for (loc, vname), val in capacities_vres.items():
            if loc in locs and vname in VRES_NAMES and val is not None:
                i = locs.index(loc)
                v = VRES_NAMES.index(vname)
                cap[i, v] = float(val)
    for t in range(T):
        for i in range(n_loc):
            col_d = n_loc * n_vres + i
            if col_d < n_cols:
                total_demand += float(hourly_data[t, col_d])
            for v in range(n_vres):
                col_v = i * n_vres + v
                if col_v < n_cols:
                    total_supply += cap[i, v] * float(hourly_data[t, col_v])
    return total_demand, total_supply


# -----------------------------------------------------------------------------
# Dashboard filename prefix (concise, distinguishable, with timestamp)
# -----------------------------------------------------------------------------

def make_dashboard_prefix(
    mode: str,
    year: int,
    typical_periods: int,
    algorithm: str,
    segment_clusters: Optional[int] = None,
    timestamp: Optional[str] = None,
) -> str:
    """
    Build a short, distinguishable filename prefix for dashboard/output files.

    Format: standalone_<mode>_k<K>[_seg<seg>]_<algo>_<year>_<timestamp>.

    Parameters
    ----------
    mode : str
        "regular" or "irregular".
    year : int
        Data year (e.g. 2015).
    typical_periods : int
        Number of typical periods K.
    algorithm : str
        Clustering algorithm (e.g. k_means, metric_score_based).
    segment_clusters : int, optional
        For irregular mode only; number of segments (e.g. 300).
    timestamp : str, optional
        If None, uses current datetime (YYYYmmdd_HHMMSS).

    Returns
    -------
    str
        Prefix string for saving figures/CSVs (e.g. standalone_regular_k20_k_means_2015_20250101_120000).
    """
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    algo = (algorithm or "k_means").replace("-", "_")
    parts = ["standalone", mode, f"k{typical_periods}"]
    if mode == "irregular" and segment_clusters is not None:
        parts.append(f"seg{segment_clusters}")
    parts.extend([algo, str(year), ts])
    return "_".join(parts)


# -----------------------------------------------------------------------------
# Visualization of standalone TSA results (from CSVs)
# -----------------------------------------------------------------------------

def visualize_cluster_mapping_only(
    typical_periods_path: str,
    cluster_order_path: str,
    weights_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    title_suffix: str = "",
    save_prefix: Optional[str] = None,
    regular: bool = True,
) -> List[str]:
    """
    Load TSA result CSVs and create the cluster-mapping figure only (no full dashboard).

    Plots: (1) weights bar (occurrence count per typical period), (2) period-to-typical mapping bar.
    Saves one PNG in output_dir. Only regular (fixed-length) TSA is supported.

    Parameters
    ----------
    typical_periods_path : str
        Path to CSV with columns typical_period, timestep, and series columns.
    cluster_order_path : str
        Path to CSV with original_period and typical_period_index.
    weights_path : str, optional
        Path to CSV with typical_period, occurrence_count (and optionally duration_hours).
    output_dir : str, optional
        Directory to save the figure; default same as typical_periods_path.
    title_suffix : str
        Appended to plot title.
    save_prefix : str, optional
        Filename prefix for saved PNG; default derived from typical_periods_path.
    regular : bool
        Must be True (irregular not implemented for this helper).

    Returns
    -------
    list of str
        Path(s) of saved file(s) (one element: the PNG path).
    """
    if not regular:
        raise NotImplementedError(
            "visualize_cluster_mapping_only currently supports only regular TSA (set regular=True)."
        )
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required for visualization. Install with: pip install matplotlib")

    df_tp = pd.read_csv(typical_periods_path)
    df_order = pd.read_csv(cluster_order_path)
    out_dir = output_dir or os.path.dirname(typical_periods_path)
    if save_prefix is None:
        save_prefix = os.path.splitext(os.path.basename(typical_periods_path))[0].replace("_typical_periods", "")
    saved = []

    n_periods = int(df_order["original_period"].max()) + 1
    cluster_order = df_order.set_index("original_period")["typical_period_index"].reindex(range(n_periods)).fillna(-1).astype(int).values
    n_typical = int(df_tp["typical_period"].max()) + 1

    typ_days = resolve_typical_period_days(None, cluster_order, n_typical, n_periods)
    color_map = typical_period_color_map_rgba(typ_days, n_typical, n_periods)

    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), height_ratios=[1, 1])
    if weights_path and os.path.isfile(weights_path):
        df_w = pd.read_csv(weights_path)
        occ = df_w["occurrence_count"].values
        ax1.bar(range(len(occ)), occ, color=[color_map.get(i, "gray") for i in range(len(occ))], edgecolor="black", linewidth=0.5)
        ax1.set_xlabel("Typical period index")
        ax1.set_ylabel("Occurrence count")
        ax1.set_title(f"Period weights (hours per typical period){title_suffix}")
    else:
        occ = np.bincount(cluster_order[cluster_order >= 0], minlength=n_typical)
        ax1.bar(range(len(occ)), occ, color=[color_map.get(i, "gray") for i in range(len(occ))], edgecolor="black", linewidth=0.5)
        ax1.set_xlabel("Typical period index")
        ax1.set_ylabel("Occurrence count")
        ax1.set_title(f"Period weights (derived from cluster order){title_suffix}")
    ax1.grid(True, axis="y", alpha=0.3)

    bar_colors = [color_map.get(int(k), "lightgray") for k in cluster_order]
    bar_edges = ["black" if k >= 0 else "red" for k in cluster_order]
    x_pos = np.arange(n_periods)
    ax2.barh(0, [1.0] * n_periods, left=x_pos, height=0.6, color=bar_colors, edgecolor=bar_edges, linewidth=0.5)
    ax2.set_xlim(-0.5, n_periods - 0.5)
    ax2.set_ylim(-0.5, 0.5)
    ax2.set_yticks([])
    ax2.set_xlabel("Original period (day index)")
    ax2.set_title("Mapping: each period colored by its assigned typical period" + title_suffix)
    ax2.grid(True, axis="x", alpha=0.3, linestyle="--")
    tick_step = max(1, n_periods // 20)
    ax2.set_xticks(x_pos[::tick_step])
    ax2.set_xticklabels([str(i) for i in x_pos[::tick_step]], rotation=45, ha="right")
    plt.tight_layout()
    path1 = os.path.join(out_dir, f"{save_prefix}_visualization_cluster_mapping.png")
    fig1.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close(fig1)
    saved.append(path1)
    return saved


def expand_irregular_segment_mapping_to_days(
    segment_typical: Sequence[int],
    segment_lengths: Sequence[int],
    *,
    hours_per_day: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Expand irregular segment mapping to one label per calendar day (365 for a full year).

    Returns (day_typical, day_segment) each of length sum(segment_lengths) // hours_per_day.
    """
    hp = int(hours_per_day)
    if hp <= 0:
        raise ValueError(f"hours_per_day must be > 0 (got {hp}).")
    day_typical: List[int] = []
    day_segment: List[int] = []
    for seg_i, (lab, length_h) in enumerate(zip(segment_typical, segment_lengths)):
        L = int(length_h)
        if L % hp != 0:
            raise ValueError(
                f"Segment {seg_i} length {L} h is not divisible by hours_per_day={hp}."
            )
        n_days = L // hp
        day_typical.extend([int(lab)] * n_days)
        day_segment.extend([int(seg_i)] * n_days)
    return np.asarray(day_typical, dtype=int), np.asarray(day_segment, dtype=int)


def _irregular_typical_period_days_for_colors(
    segment_typical: Sequence[int],
    segment_lengths: Sequence[int],
    *,
    typical_calendar_day_indices: Optional[Sequence[int]] = None,
    hours_per_day: int = 24,
) -> Tuple[List[int], int, int, np.ndarray]:
    """Calendar day index per typical (for seasonal colours) and expanded day labels."""
    day_typical, _day_segment = expand_irregular_segment_mapping_to_days(
        segment_typical, segment_lengths, hours_per_day=hours_per_day
    )
    n_days = int(day_typical.size)
    if n_days == 0:
        return [], 0, 0, day_typical
    K = int(np.max(day_typical)) + 1
    typ_days = resolve_typical_period_days(
        typical_calendar_day_indices,
        day_typical,
        K,
        n_days,
    )
    return typ_days, K, n_days, day_typical


def visualize_irregular_representation_mapping(
    segment_typical: Sequence[int],
    segment_lengths: Sequence[int],
    *,
    output_dir: str,
    save_prefix: str,
    title_suffix: str = "",
    typical_calendar_day_indices: Optional[Sequence[int]] = None,
    hours_per_day: int = 24,
) -> str:
    """
    Irregular representation timeline in the same style as regular dashboard panel 2.

    One horizontal bar over calendar day index: each **hierarchical segment** is a single
    block (width = segment length in days). Days within a segment are merged (no inner
  edge). Colour = assigned typical period (seasonal palette from representative days).
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required for visualization. Install with: pip install matplotlib")

    typ_days, K, n_days, _day_typical = _irregular_typical_period_days_for_colors(
        segment_typical,
        segment_lengths,
        typical_calendar_day_indices=typical_calendar_day_indices,
        hours_per_day=hours_per_day,
    )
    if n_days == 0:
        raise ValueError("visualize_irregular_representation_mapping: empty day horizon.")

    color_map = typical_period_color_map_rgba(typ_days, K, n_days)

    fig, ax = plt.subplots(1, 1, figsize=(14, 2.2))
    hp = int(hours_per_day)
    day_left = 0
    for lab, length_h in zip(segment_typical, segment_lengths):
        n_seg_days = int(length_h) // hp
        if n_seg_days <= 0:
            continue
        k = int(lab)
        ax.barh(
            0,
            float(n_seg_days),
            left=float(day_left),
            height=0.6,
            color=color_map.get(k, "lightgray"),
            edgecolor="black",
            linewidth=0.5,
        )
        day_left += n_seg_days

    ax.set_xlim(-0.5, n_days - 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    ax.set_xlabel("Original period (day index)")
    ax.set_title(f"Timeline: each day colored by its assigned typical period{title_suffix}")
    tick_step = max(1, n_days // 20)
    x_pos = np.arange(n_days)
    ax.set_xticks(x_pos[::tick_step])
    ax.set_xticklabels([str(i) for i in x_pos[::tick_step]], rotation=45, ha="right")
    ax.grid(True, axis="x", alpha=0.3, linestyle="--")

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "visualization_cluster_mapping.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def visualize_irregular_representation_from_run_record(
    run_record_path: str,
    output_dir: Optional[str] = None,
) -> str:
    """Build irregular representation mapping PNG from ``run_record.json``."""
    from source_code.aggregation.helpers.run_record_io import load_run_record

    rec = load_run_record(run_record_path)
    pipe = rec.get("pipeline") or {}
    rep = pipe.get("representation") or pipe.get("common", {}).get("representation") or {}
    seg_typ = rep.get("segment_typical") or pipe.get("representation_mapping", {}).get("labels")
    seg_len = rep.get("segment_lengths") or pipe.get("representation_mapping", {}).get("segment_lengths")
    if seg_typ is None or seg_len is None:
        raise ValueError("run_record missing segment_typical / segment_lengths in pipeline.representation.")

    ctx = rec.get("run_context") or {}
    prefix = str(ctx.get("prefix") or "irregular")
    export = pipe.get("export_paths") or {}
    out_dir = output_dir or os.path.dirname(run_record_path) or export.get("main_output_dir")
    cal_days = rep.get("typical_calendar_day_indices")

    return visualize_irregular_representation_mapping(
        seg_typ,
        seg_len,
        output_dir=out_dir,
        save_prefix=prefix,
        title_suffix=f" ({ctx.get('clustering_algorithm', '')}, {ctx.get('year', '')})",
        typical_calendar_day_indices=cal_days,
    )


def visualize_standalone_tsa_dashboard(
    output_dir: str,
    save_prefix: str = "standalone_tsa",
    title_suffix: str = "",
    # Regular TSA: pass result or paths
    regular_result: Optional[RegularAggregatedResult] = None,
    typical_periods_path: Optional[str] = None,
    cluster_order_path: Optional[str] = None,
    weights_path: Optional[str] = None,
    # Irregular TSA: pass in-memory segment data
    segment_typical_period: Optional[np.ndarray] = None,
    segment_lengths: Optional[List[int]] = None,
    typical_profiles: Optional[List[np.ndarray]] = None,
    column_names: Optional[List[str]] = None,
    hours_per_period: int = 24,
    # Optional: which segment indices are the chosen typical representatives (for highlighting)
    typical_segment_indices: Optional[List[int]] = None,
    # Optional Gurobi solution (status, objective, capacities bar, cost_breakdown, total_demand/supply)
    gurobi_solution: Optional[Dict[str, Any]] = None,
    # Optional run record for title timing suffix
    run_record: Optional[Dict[str, Any]] = None,
    # Options used for optimization (mode, algorithm, no_typical_periods, etc.) for title
    options_info: Optional[Dict[str, Any]] = None,
    # Explicit flag to distinguish regular vs irregular aggregation
    regular: bool = True,
    # If True, call plt.show() after saving so the dashboard pops up (e.g. for unit testing / inspection)
    show: bool = False,
) -> Optional[str]:
    """
    Standalone TSA dashboard: year partitioned into segments (colored by typical period),
    timeline mapping, Gurobi capacities + cost pie, and demand vs supply.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
    except ImportError as e:
        raise RuntimeError(
            "matplotlib is required for dashboard visualization. Install with: pip install matplotlib"
        ) from e

    is_irregular = not regular
    if is_irregular:
        if segment_typical_period is None or segment_lengths is None:
            return None
        N_seg = len(segment_lengths)
        if len(segment_typical_period) != N_seg:
            return None
        typical_profiles = typical_profiles or []
        K_seg = int(np.max(segment_typical_period)) + 1 if N_seg else 0
        K_req = (options_info or {}).get("no_typical_periods") or 0
        K = max(K_seg, len(typical_profiles), K_req) if (K_seg or typical_profiles or K_req) else 0
        if N_seg > 0 and K == 0:
            K = 1  # avoid empty duration_hours when segment labels are e.g. all -1
        # Warn only when we have fewer typical profiles than requested (missing data).
        # K_seg < K_req with len(typical_profiles)==K_req is valid (e.g. partition-mean can leave some clusters empty).
        if K_req and len(typical_profiles) < K_req:
            warnings.warn(
                f"Irregular TSA dashboard: requested no_typical_periods={K_req} but data has "
                f"len(typical_profiles)={len(typical_profiles)}, max(segment_typical)+1={K_seg}. "
                "Check clustering produced the requested number of typical periods.",
                UserWarning,
                stacklevel=2,
            )
        T = hours_per_period  # for aggregation timesteps (K×T) in title
    else:
        partition_mean_only = False
        if regular_result is not None:
            typical_periods = regular_result.typical_periods
            cluster_order = np.asarray(regular_result.cluster_order, dtype=int)
            period_occurrences = regular_result.period_occurrences
            column_names = column_names or getattr(regular_result, "column_names", None)
            K = len(typical_periods)
            T = regular_result.hours_per_period
            partition_mean_only = getattr(regular_result, "partition_mean_only", False)
        elif typical_periods_path and cluster_order_path:
            df_tp = pd.read_csv(typical_periods_path)
            df_order = pd.read_csv(cluster_order_path)
            n_periods = int(df_order["original_period"].max()) + 1
            cluster_order = df_order.set_index("original_period")["typical_period_index"].reindex(range(n_periods)).fillna(-1).astype(int).values
            K = int(df_tp["typical_period"].max()) + 1
            T = int(df_tp["timestep"].max()) + 1
            period_occurrences = np.bincount(cluster_order[cluster_order >= 0], minlength=K).tolist()
            cols = [c for c in df_tp.columns if c not in ("typical_period", "timestep")]
            typical_periods = []
            for k in range(K):
                rows = df_tp[df_tp["typical_period"] == k].sort_values("timestep")
                typical_periods.append(rows[cols].values if len(rows) else np.zeros((T, len(cols))))
            column_names = column_names or cols
            if weights_path and os.path.isfile(weights_path):
                df_w = pd.read_csv(weights_path)
                period_occurrences = df_w["occurrence_count"].values.tolist() if "occurrence_count" in df_w.columns else period_occurrences
        else:
            return None

    # Keep panel 1 also for partition-mean runs (show full partition there);
    # skip panel 2 in that case to avoid duplicate mapping bars.
    n_rows = 2
    if gurobi_solution:
        n_rows += 1
    if gurobi_solution and (gurobi_solution.get("total_demand") is not None or gurobi_solution.get("total_supply") is not None):
        n_rows += 1
    # Li-ion and H2 coarse panels are always appended when gurobi_solution is set (placeholders if no trace).
    if gurobi_solution:
        n_rows += 2
    fig = plt.figure(figsize=(16, 4 * n_rows), dpi=120)
    gs = GridSpec(n_rows, 1, figure=fig, hspace=0.35)

    if is_irregular:
        colors = plt.cm.tab20(np.linspace(0, 1, max(K, 1)))
        color_map = {i: colors[i % len(colors)] for i in range(K)}
    else:
        n_reg = len(cluster_order)
        tp_ids_reg = getattr(regular_result, "typical_period_ids", None) if regular_result is not None else None
        typ_days = resolve_typical_period_days(tp_ids_reg, np.asarray(cluster_order), K, n_reg)
        color_map = typical_period_color_map_rgba(typ_days, K, n_reg)

    row = 0

    # ----- Panel 1 -----
    ax_seg = fig.add_subplot(gs[row, 0])
    if is_irregular:
        hour_starts = np.concatenate([[0], np.cumsum(segment_lengths)[:-1]])
        seg_widths = np.array(segment_lengths, dtype=float)
        is_typical = set(typical_segment_indices or [])
        seg_colors = [
            color_map.get(int(segment_typical_period[s]), "white") if s in is_typical else "white"
            for s in range(N_seg)
        ]
        ax_seg.barh(0, seg_widths, left=hour_starts, height=0.6, color=seg_colors, edgecolor="black", linewidth=0.3)
        ax_seg.set_xlim(0, min(np.sum(segment_lengths), 8760))
        ax_seg.set_ylim(-0.5, 0.5)
        ax_seg.set_yticks([])
        ax_seg.set_xlabel("Hour of year")
        ax_seg.set_title(f"Typical periods only (selected representatives; rest uncolored){title_suffix}")
        tick_step = max(1, (min(np.sum(segment_lengths), 8760) // 12))
        ax_seg.set_xticks(range(0, min(np.sum(segment_lengths), 8760) + 1, tick_step))
    else:
        n_periods = len(cluster_order)
        x_pos = np.arange(n_periods)
        if partition_mean_only:
            # For partition-mean: show the full partition (all original days colored by assigned partition).
            bar_colors = [color_map.get(int(k), "lightgray") for k in cluster_order]
            ax_seg.set_title(f"Partition mapping: each day colored by its partition (mean clustering){title_suffix}")
        else:
            typical_period_ids = getattr(regular_result, "typical_period_ids", None) if regular_result is not None else None
            if typical_period_ids is not None and len(typical_period_ids) == K:
                bar_colors = ["white"] * n_periods
                for k, pid in enumerate(typical_period_ids):
                    if 0 <= pid < n_periods:
                        bar_colors[pid] = color_map.get(k, "lightgray")
            else:
                bar_colors = ["white"] * n_periods
            ax_seg.set_title(f"Typical periods only (cluster centers; rest uncolored){title_suffix}")
        ax_seg.barh(0, [1.0] * n_periods, left=x_pos, height=0.6, color=bar_colors, edgecolor="black", linewidth=0.5)
        ax_seg.set_xlim(-0.5, n_periods - 0.5)
        ax_seg.set_ylim(-0.5, 0.5)
        ax_seg.set_yticks([])
        ax_seg.set_xlabel("Original period (day index)")
        tick_step = max(1, n_periods // 20)
        ax_seg.set_xticks(x_pos[::tick_step])
        ax_seg.set_xticklabels([str(i) for i in x_pos[::tick_step]], rotation=45, ha="right")
    ax_seg.grid(True, axis="x", alpha=0.3, linestyle="--")
    row += 1

    # ----- Panel 2: Timeline (skip for partition-mean to avoid duplicate bar) -----
    if not (not is_irregular and partition_mean_only):
        ax_map = fig.add_subplot(gs[row, 0])
        if is_irregular:
            # Full year partitioned into segments; width = segment length (hours)
            hour_starts = np.concatenate([[0], np.cumsum(segment_lengths)[:-1]])
            seg_widths = np.array(segment_lengths, dtype=float)
            seg_colors = [color_map.get(int(segment_typical_period[s]), "lightgray") for s in range(N_seg)]
            ax_map.barh(0, seg_widths, left=hour_starts, height=0.6, color=seg_colors, edgecolor="black", linewidth=0.3)
            ax_map.set_xlim(0, min(np.sum(segment_lengths), 8760))
            ax_map.set_ylim(-0.5, 0.5)
            ax_map.set_yticks([])
            ax_map.set_xlabel("Hour of year")
            ax_map.set_title(f"Segment–typical mapping: full year by segment (width = segment length in hours){title_suffix}")
            tick_step = max(1, (min(np.sum(segment_lengths), 8760) // 12))
            ax_map.set_xticks(range(0, min(np.sum(segment_lengths), 8760) + 1, tick_step))
            ax_map.grid(True, axis="x", alpha=0.3, linestyle="--")
        else:
            n_periods = len(cluster_order)
            bar_colors = [color_map.get(int(k), "lightgray") for k in cluster_order]
            bar_edges = ["black" if k >= 0 else "red" for k in cluster_order]
            x_pos = np.arange(n_periods)
            ax_map.barh(0, [1.0] * n_periods, left=x_pos, height=0.6, color=bar_colors, edgecolor=bar_edges, linewidth=0.5)
            ax_map.set_xlim(-0.5, n_periods - 0.5)
            ax_map.set_ylim(-0.5, 0.5)
            ax_map.set_yticks([])
            ax_map.set_xlabel("Original period (day index)")
            ax_map.set_title(f"Timeline: each day colored by its assigned typical period{title_suffix}")
            tick_step = max(1, n_periods // 20)
            ax_map.set_xticks(x_pos[::tick_step])
            ax_map.set_xticklabels([str(i) for i in x_pos[::tick_step]], rotation=45, ha="right")
            ax_map.grid(True, axis="x", alpha=0.3, linestyle="--")
        row += 1

    # ----- Panel 4 (optional): Gurobi solution — capacities by VRES + cost pie -----
    if gurobi_solution:
        inner = gs[row, 0].subgridspec(1, 2, wspace=0.3, width_ratios=[1.2, 0.8])
        ax_grb = fig.add_subplot(inner[0, 0])
        status = gurobi_solution.get("status", "?")
        obj = gurobi_solution.get("objective_value")
        tac = gurobi_solution.get("TAC")
        caps = gurobi_solution.get("capacities") or _gurobi_solution_to_capacities_bar(gurobi_solution)
        lines = [f"Status: {status}", f"Objective: {obj}"]
        if tac is not None:
            lines.append(f"TAC: {tac}")
        ax_grb.text(0.02, 0.98, "\n".join(lines), transform=ax_grb.transAxes, fontsize=10, verticalalignment="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
        if caps:
            names = list(caps.keys())
            vals = [float(caps[n]) for n in names]
            x_cap = np.arange(len(names))
            bars = ax_grb.bar(x_cap, vals, color="steelblue", edgecolor="black")
            ax_grb.set_xticks(x_cap)
            ax_grb.set_xticklabels(names, rotation=45, ha="right")
            ax_grb.set_ylabel("Capacity (GW / GWh)")
            bar_labels = _capacity_bar_labels(names, vals)
            ax_grb.bar_label(bars, labels=bar_labels, rotation=45, fontsize=7, padding=2)
        ax_grb.set_title("Gurobi: capacities by technology (VRES split)")
        ax_grb.grid(True, axis="y", alpha=0.3)
        ax_grb.axis("on")

        ax_pie = fig.add_subplot(inner[0, 1])
        cost_breakdown = gurobi_solution.get("cost_breakdown")
        if cost_breakdown:
            # Show all categories (including Li-ion when 0) so user can see the split
            labels = list(cost_breakdown.keys())
            sizes_raw = [float(cost_breakdown[k]) for k in labels]
            total_cost = sum(sizes_raw)
            # Use tiny value for 0 so slice is visible; autopct shows real share
            sizes = [s if s > 0 else 1e-9 for s in sizes_raw]
            colors_pie = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6"][: len(labels)]
            def _pct(pct):
                return f"{pct:.1f}%" if total_cost > 0 else "0%"
            ax_pie.pie(sizes, labels=labels, autopct=_pct, colors=colors_pie, startangle=90)
            ax_pie.set_title("TAC by category (Transmission = DC + H2 pipes; H2 = cavern + ely + CCGT)")
        else:
            ax_pie.text(0.5, 0.5, "No cost breakdown", transform=ax_pie.transAxes, ha="center", va="center")
        row += 1

    # ----- Demand vs supply: 2×2 table (Original | Representation × Demand | Supply) -----
    if gurobi_solution and (gurobi_solution.get("total_demand") is not None or gurobi_solution.get("total_supply") is not None):
        ax_ds = fig.add_subplot(gs[row, 0])
        total_demand_gwh = gurobi_solution.get("total_demand")
        total_supply_gwh = gurobi_solution.get("total_supply")
        orig_demand_gwh = gurobi_solution.get("original_demand")
        orig_supply_gwh = gurobi_solution.get("original_supply")

        def _gwh_to_twh(x):
            if x is None:
                return None
            return float(x) / 1000.0

        def _fmt(val):
            if val is None:
                return "—"
            return f"{val:.2f} TWh"

        def _fmt_pct(orig, rep):
            """Rep. vs orig.: (rep - orig) / orig * 100. Positive = representation overestimates."""
            if orig is None or rep is None:
                return "—"
            o, r = float(orig), float(rep)
            if abs(o) < 1e-9:
                return "—"
            pct = (r - o) / o * 100.0
            return f"{pct:+.1f}%"

        rep_d = _gwh_to_twh(total_demand_gwh)
        rep_s = _gwh_to_twh(total_supply_gwh)
        orig_d = _gwh_to_twh(orig_demand_gwh)
        orig_s = _gwh_to_twh(orig_supply_gwh)
        total_supply_trivial_gwh = gurobi_solution.get("total_supply_trivial")
        orig_supply_trivial_gwh = gurobi_solution.get("original_supply_trivial")
        rep_s_trivial = _gwh_to_twh(total_supply_trivial_gwh)
        orig_s_trivial = _gwh_to_twh(orig_supply_trivial_gwh)

        # Table: rows = Demand, Supply; columns = Original, Representation, Rep. vs orig. (%)
        pct_d = _fmt_pct(orig_d, rep_d)
        pct_s = _fmt_pct(orig_s, rep_s)
        pct_s_trivial = _fmt_pct(orig_s_trivial, rep_s_trivial)
        cell_text = [
            [_fmt(orig_d), _fmt(rep_d), pct_d],
            [_fmt(orig_s), _fmt(rep_s), pct_s],
            [_fmt(orig_s_trivial), _fmt(rep_s_trivial), pct_s_trivial],
        ]
        col_labels = [
            "Original\n(full time horizon)",
            "Representation\n(typical periods)",
            "Rep. vs orig.\n(+ overestimates)",
        ]
        row_labels = [
            "Demand",
            "Supply (VRES, opt caps)",
            "Supply (VRES, trivial 1GW)",
        ]
        table = ax_ds.table(
            cellText=cell_text,
            rowLabels=row_labels,
            colLabels=col_labels,
            loc="center",
            cellLoc="center",
            colColours=["#f0f0f0", "#f0f0f0", "#f0f0f0"],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 2.0)
        ax_ds.axis("off")
        ax_ds.set_title(
            "Demand vs supply (TWh)\n"
            "Original: full time horizon (8760 h). Representation: full year with typical periods repeated "
            "(regular: each day → its typical day, summed; irregular: duration-weighted L_i/L_k). "
            "Supply (opt) = invested VRES × CF. Supply (trivial) = 1GW per active VRES tech × CF."
        )
        row += 1

    # ----- Coarse storage dashboards: exactly one Li-ion grid + one H2 grid -----
    _soc_sub = None
    if gurobi_solution:
        _soc_sub = gurobi_solution.get("soc_storage_subsample_24h")
    _mode = None
    if isinstance(run_record, dict):
        _rc = run_record.get("run_context")
        if isinstance(_rc, dict):
            _mode = _rc.get("mode")
        if _mode is None:
            _opts_mode = (options_info or {}).get("mode")
            _mode = _opts_mode
    is_full_run = str(_mode or "").strip().lower() == "full_horizon"
    is_tsa_run = not is_full_run

    # Li-ion coarse plot
    ax_li = fig.add_subplot(gs[row, 0])
    li_plotted = False
    if is_tsa_run and gurobi_solution and gurobi_solution.get("soc_inter_li") is not None:
        soc_li = gurobi_solution.get("soc_inter_li")
        agg_li = np.sum(soc_li, axis=0)
        period_idx = np.arange(len(agg_li))
        ax_li.plot(period_idx, agg_li, color="steelblue", linewidth=1.5, label="inter")

        li_mm = gurobi_solution.get("li_intra_min_max")
        if li_mm is None and isinstance(_soc_sub, dict):
            li_mm = _soc_sub.get("li_intra_min_max")
        if li_mm is None and isinstance(run_record, dict):
            _pipe = run_record.get("pipeline")
            if isinstance(_pipe, dict):
                _lkd = _pipe.get("lp_key_decisions")
                if not isinstance(_lkd, dict):
                    _common = _pipe.get("common") if isinstance(_pipe.get("common"), dict) else {}
                    _lkd = _common.get("lp_key_decisions") if isinstance(_common.get("lp_key_decisions"), dict) else None
                if isinstance(_lkd, dict):
                    li_mm = _lkd.get("li_intra_min_max")

        labels = None
        if isinstance(run_record, dict):
            rep_map = run_record.get("representation_mapping")
            if isinstance(rep_map, dict):
                labels = rep_map.get("labels")
            if labels is None:
                pipe = run_record.get("pipeline")
                if isinstance(pipe, dict):
                    rep_map_nested = pipe.get("representation_mapping")
                    if isinstance(rep_map_nested, dict):
                        labels = rep_map_nested.get("labels")
                    if labels is None:
                        pipe_common = pipe.get("common") if isinstance(pipe.get("common"), dict) else {}
                        rep_map_common = pipe_common.get("representation_mapping")
                        if isinstance(rep_map_common, dict):
                            labels = rep_map_common.get("labels")

        li_sum_max_by_k = None
        li_sum_min_by_k = None
        if isinstance(li_mm, dict):
            _mx = li_mm.get("sum_max_gwh_by_typical_period")
            _mn = li_mm.get("sum_min_gwh_by_typical_period")
            if isinstance(_mx, list) and isinstance(_mn, list):
                li_sum_max_by_k = [float(x) for x in _mx]
                li_sum_min_by_k = [float(x) for x in _mn]
        inter_plus_max = np.full(len(agg_li), np.nan, dtype=float)
        inter_minus_absmin = np.full(len(agg_li), np.nan, dtype=float)
        if (
            labels is not None
            and li_sum_max_by_k is not None
            and li_sum_min_by_k is not None
            and len(labels) > 0
            and len(agg_li) >= 2
        ):
            n_seg = min(len(labels), len(agg_li) - 1)
            for seg in range(n_seg):
                k = int(labels[seg])
                if 0 <= k < len(li_sum_max_by_k) and 0 <= k < len(li_sum_min_by_k):
                    inter_plus_max[seg] = float(agg_li[seg]) + float(li_sum_max_by_k[k])
                    inter_minus_absmin[seg] = float(agg_li[seg]) - abs(float(li_sum_min_by_k[k]))
            k0 = int(labels[0])
            if 0 <= k0 < len(li_sum_max_by_k) and 0 <= k0 < len(li_sum_min_by_k):
                inter_plus_max[len(agg_li) - 1] = float(agg_li[len(agg_li) - 1]) + float(li_sum_max_by_k[k0])
                inter_minus_absmin[len(agg_li) - 1] = float(agg_li[len(agg_li) - 1]) - abs(float(li_sum_min_by_k[k0]))
        if np.any(np.isfinite(inter_plus_max)):
            ax_li.plot(period_idx, inter_plus_max, color="darkorange", linewidth=1.4, label="inter + ub")
        if np.any(np.isfinite(inter_minus_absmin)):
            ax_li.plot(period_idx, inter_minus_absmin, color="seagreen", linewidth=1.4, label="inter - lb")
        ax_li.set_xlabel("Period index")
        ax_li.set_ylabel("SoC (GWh)")
        ax_li.set_title("Li-ion coarse SoC (inter and envelope)")
        ax_li.grid(True, alpha=0.3)
        ax_li.legend(loc="best", fontsize=8)
        li_plotted = True
    elif is_full_run and isinstance(_soc_sub, dict):
        x_c = np.asarray(_soc_sub.get("x_coord_cumulative") or [], dtype=float)
        li_y = np.asarray(_soc_sub.get("li_sum_gwh") or [], dtype=float)
        if x_c.size and li_y.size == x_c.size:
            ax_li.plot(x_c, li_y, color="steelblue", linewidth=1.2, marker="o", markersize=3)
            ax_li.set_xlabel("Cumulative SoC time index (p·(T+1)+t)")
            ax_li.set_ylabel("Li-ion SoC sum (GWh)")
            ax_li.set_title("Li-ion coarse SoC (every 24th hour)")
            ax_li.grid(True, alpha=0.3)
            li_plotted = True
    if not li_plotted:
        ax_li.text(0.5, 0.5, "No coarse Li-ion trace available", transform=ax_li.transAxes, ha="center", va="center")
        ax_li.set_title("Li-ion coarse SoC")
        ax_li.set_xlabel("Index")
        ax_li.set_ylabel("SoC (GWh)")
        ax_li.grid(True, alpha=0.3)
    row += 1

    # H2 coarse plot
    ax_h2 = fig.add_subplot(gs[row, 0])
    h2_plotted = False
    if gurobi_solution and gurobi_solution.get("soc_inter_h2") is not None:
        soc_h2 = gurobi_solution.get("soc_inter_h2")
        agg_h2 = np.sum(soc_h2, axis=0)
        period_idx_h2 = np.arange(len(agg_h2))
        ax_h2.plot(period_idx_h2, agg_h2, color="darkgreen", linewidth=1.5, label="inter")
        ax_h2.set_xlabel("Period index")
        ax_h2.set_ylabel("SoC (GWh)")
        ax_h2.set_title("Hydrogen coarse SoC (daily inter)")
        ax_h2.grid(True, alpha=0.3)
        # Envelope lines for hydrogen are plotted when available in future solution payloads.
        h2_plus_ub = gurobi_solution.get("soc_h2_inter_plus_ub_sum")
        h2_minus_lb = gurobi_solution.get("soc_h2_inter_minus_lb_sum")
        if h2_plus_ub is not None:
            h2_ub_arr = np.asarray(h2_plus_ub, dtype=float)
            if h2_ub_arr.size == period_idx_h2.size:
                ax_h2.plot(period_idx_h2, h2_ub_arr, color="darkorange", linewidth=1.3, label="inter + ub")
        if h2_minus_lb is not None:
            h2_lb_arr = np.asarray(h2_minus_lb, dtype=float)
            if h2_lb_arr.size == period_idx_h2.size:
                ax_h2.plot(period_idx_h2, h2_lb_arr, color="seagreen", linewidth=1.3, label="inter - lb")
        if len(ax_h2.lines) > 1:
            ax_h2.legend(loc="best", fontsize=8)
        h2_plotted = True
    elif isinstance(_soc_sub, dict):
        # Full run (or any run exposing hourly H2 trace): coarse every-24h plot.
        x_c = np.asarray(_soc_sub.get("x_coord_cumulative") or [], dtype=float)
        h2_y = _soc_sub.get("h2_sum_gwh")
        if h2_y is not None:
            h2_arr = np.asarray(h2_y, dtype=float)
            if x_c.size and h2_arr.size == x_c.size:
                ax_h2.plot(x_c, h2_arr, color="darkgreen", linewidth=1.2, marker="o", markersize=3)
                ax_h2.set_xlabel("Cumulative SoC time index (p·(T+1)+t)")
                ax_h2.set_ylabel("H2 SoC sum (GWh)")
                ax_h2.set_title("Hydrogen coarse SoC (every 24th hour)")
                ax_h2.grid(True, alpha=0.3)
                h2_plotted = True
    if not h2_plotted:
        ax_h2.text(0.5, 0.5, "No coarse H2 trace available", transform=ax_h2.transAxes, ha="center", va="center")
        ax_h2.set_title("Hydrogen coarse SoC")
        ax_h2.set_xlabel("Index")
        ax_h2.set_ylabel("SoC (GWh)")
        ax_h2.grid(True, alpha=0.3)
        row += 1

    from source_code.aggregation.helpers.run_record_io import format_dashboard_timing_suffix

    title = "Standalone TSA dashboard" + title_suffix + format_dashboard_timing_suffix(run_record or {})
    if options_info:
        opts = ", ".join(f"{k}={v}" for k, v in sorted(options_info.items()) if v is not None)
        if opts:
            title += "\n" + opts
    else:
        # Fallback when not from pipeline main(): show aggregation timesteps from K, T
        try:
            agg_ts = K * T
            title += "\naggregation_timesteps_K×T={}, no_typical_periods={}, timesteps_per_period={}".format(
                agg_ts, K, T
            )
        except NameError:
            pass
    if gurobi_solution:
        nv = gurobi_solution.get("num_vars")
        nc = gurobi_solution.get("num_constrs")
        if nv is not None or nc is not None:
            gurobi_info = " | Gurobi: vars={}, constrs={}".format(
                nv if nv is not None else "—",
                nc if nc is not None else "—",
            )
            title += gurobi_info
    plt.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
    # Use a compact filename to avoid Windows MAX_PATH issues on long prefixes.
    path = os.path.join(output_dir, "dashboard.png")
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return path


def _gurobi_solution_to_capacities_bar(solution: Dict[str, Any]) -> Dict[str, float]:
    """Normalize single-region or 38-region Gurobi solution to a flat name -> total capacity (GW, or GWh for H2 cavern) for bar chart. Includes PV and Total VRES."""
    cap = solution.get("capacities")
    if cap:
        out = dict(cap)
        if "PV" not in out and ("Open field PV" in out or "RoofTop PV" in out):
            out["PV"] = out.get("Open field PV", 0.0) + out.get("RoofTop PV", 0.0)
        if "Total VRES" not in out:
            pv = out.get("PV", 0.0) or (out.get("Open field PV", 0.0) + out.get("RoofTop PV", 0.0))
            out["Total VRES"] = out.get("Wind (onshore)", 0.0) + out.get("Wind (offshore)", 0.0) + pv
        return out
    # 38-region: VRES split by technology (Wind onshore, Wind offshore, PV), then PV combined, Total VRES, then others
    out = {}
    cvres = solution.get("capacities_vres") or {}
    if isinstance(cvres, dict) and cvres:
        by_tech: Dict[str, float] = {}

        def _vres_key_to_tech_name(key: Any) -> str:
            if isinstance(key, tuple) and len(key) >= 2:
                return str(key[1])
            if isinstance(key, str) and "|" in key:
                return key.split("|", 1)[1]
            return str(key)

        for key, val in cvres.items():
            if val is not None:
                name = _vres_key_to_tech_name(key)
                by_tech[name] = by_tech.get(name, 0.0) + float(val)
        # 38-region uses "PV"; some data may use "Open field PV" / "RoofTop PV"
        pv_gw = by_tech.get("PV", 0.0) or (by_tech.get("Open field PV", 0.0) + by_tech.get("RoofTop PV", 0.0))
        for name in ["Wind (onshore)", "Wind (offshore)"]:
            out[name] = by_tech.get(name, 0.0)
        out["PV"] = pv_gw
        total_vres = out["Wind (onshore)"] + out["Wind (offshore)"] + out["PV"]
        out["Total VRES"] = total_vres
    for key, sub in [
        ("Li-ion", solution.get("capacities_li")),
        ("DC", solution.get("capacities_dc")),
        ("Electrolyzer", solution.get("capacities_ely")),
        ("CCGT", solution.get("capacities_ccgt")),
        ("H2 cavern", solution.get("capacities_h2")),
        ("H2 pipeline", solution.get("capacities_h2pipe")),
    ]:
        if sub and isinstance(sub, dict):
            try:
                total = sum(float(v) for v in sub.values() if v is not None)
            except (TypeError, ValueError):
                total = 0.0
            out[key] = total
    return out


def _capacity_bar_labels(names: list, vals: list) -> list:
    """Return list of label strings (e.g. '1.2 GW' or '450 GWh') for each bar. H2 cavern is GWh, rest GW."""
    out = []
    for name, v in zip(names, vals):
        val = float(v)
        if name == "H2 cavern":
            s = f"{val:.1f} GWh" if val >= 10 else (f"{val:.2f} GWh" if val >= 1 else f"{val:.3f} GWh")
        else:
            s = f"{val:.2f} GW" if val < 100 else f"{val:.1f} GW"
        out.append(s)
    return out


def visualize_gurobi_solution(
    solution: Dict[str, Any],
    output_dir: Optional[str] = None,
    save_path: Optional[str] = None,
) -> Optional[str]:
    """
    Create a figure for Gurobi TSA solution: status/objective and bar chart of capacities (GW).
    Supports both single-region (capacities) and 38-region (capacities_vres, capacities_li, ...).
    Units are GW for power/capacity.
    Returns the path where the figure was saved, or None on failure.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    if save_path is None:
        if output_dir is None:
            return None
        save_path = os.path.join(output_dir, "gurobi_tsa_results.png")
    os.makedirs(os.path.dirname(os.path.abspath(save_path)) or ".", exist_ok=True)

    capacities = solution.get("capacities") or _gurobi_solution_to_capacities_bar(solution)
    status = solution.get("status", "?")
    obj = solution.get("objective_value")
    tac = solution.get("TAC")
    total_cap = solution.get("total_capacity_GW") or solution.get("total_capacity_MW")  # prefer GW

    fig, (ax_text, ax_bar) = plt.subplots(2, 1, figsize=(10, 6), height_ratios=[1, 2])
    # Status and objective
    lines = [f"Status: {status}", f"Objective value: {obj}"]
    if tac is not None:
        lines.append(f"TAC: {tac}")
    if total_cap is not None:
        lines.append(f"Total capacity (MW): {total_cap}")
    ax_text.text(0.5, 0.5, "\n".join(lines), transform=ax_text.transAxes, fontsize=12,
                 verticalalignment="center", horizontalalignment="center",
                 bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    ax_text.axis("off")

    if capacities:
        names = list(capacities.keys())
        vals = [float(capacities[n]) for n in names]
        bars = ax_bar.bar(range(len(names)), vals, color="steelblue", edgecolor="black")
        ax_bar.set_xticks(range(len(names)))
        ax_bar.set_xticklabels(names, rotation=45, ha="right")
        ax_bar.set_ylabel("Capacity (GW / GWh)")
        bar_labels = _capacity_bar_labels(names, vals)
        ax_bar.bar_label(bars, labels=bar_labels, rotation=45, fontsize=7, padding=2)
        ax_bar.set_title("Optimal capacities by technology")
        ax_bar.grid(True, axis="y", alpha=0.3)
    else:
        ax_bar.text(0.5, 0.5, "No capacity solution (model may not be optimal).", transform=ax_bar.transAxes,
                    verticalalignment="center", horizontalalignment="center")
        ax_bar.axis("off")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


# -----------------------------------------------------------------------------
# Optional main / CLI
# -----------------------------------------------------------------------------

def load_default_data(
    year: int = 2018,
    input_folder: str = "_01InputData",
    project_root: Optional[str] = None,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, str]:
    """Load VRES and demand from default CSV paths (same as the former legacy entry point).
    Data is read strictly from `project_root/input_folder` without fallback roots.
    Returns (vres, demands, effective_project_root) so callers can use the same root for other paths.
    """
    effective_root = project_root or str(repo_root())
    base = os.path.join(effective_root, input_folder)
    paths_used = {
        "Wind (onshore)": os.path.join(base, "WindOnshore", f"Winddata{year}.csv"),
        "Wind (offshore)": os.path.join(base, "WindOffshore", f"Offshoredata{year}.csv"),
        "Open field PV": os.path.join(base, "PV", f"PVdata{year}.csv"),
        "Demand": os.path.join(base, "Demand", "El_demand_2050_DE_processed.csv"),
    }
    if not all(os.path.isfile(p) for p in paths_used.values()):
        raise FileNotFoundError(
            f"VRES/demand files not found under root={effective_root!r}. "
            f"Expected e.g. <root>/{input_folder}/WindOnshore/Winddata{year}.csv and "
            f"<root>/{input_folder}/Demand/El_demand_2050_DE_processed.csv."
        )

    vres = {
        "Wind (onshore)": pd.read_csv(paths_used["Wind (onshore)"], index_col=0),
        "Wind (offshore)": pd.read_csv(paths_used["Wind (offshore)"], index_col=0),
        "Open field PV": pd.read_csv(paths_used["Open field PV"], index_col=0),
    }
    vres["RoofTop PV"] = vres["Open field PV"].copy()
    demands = pd.read_csv(paths_used["Demand"], index_col=0)
    return vres, demands, effective_root


def _attach_representation_details(
    run_info: Dict[str, Any],
    *,
    agg_result: Union[AggregationResultBase, IrregularAggregatedResult],
) -> None:
    """Attach representation/selection/mapping metadata for post-processing."""
    cluster_order = [int(x) for x in np.asarray(agg_result.cluster_order, dtype=int).tolist()]
    typ_ids = [int(x) for x in (agg_result.typical_period_ids or [])]

    if agg_result.mode in ("regular", "regular_with_fixed_neighbours", "full_horizon"):
        run_info["representation"] = {
            "mode": agg_result.mode,
            "typical_period_ids": typ_ids,
            "cluster_order": cluster_order,
            "hours_per_period": int(agg_result.hours_per_period),
        }
        run_info["typical_period_selection"] = {
            "selection_space": "original_periods",
            "selected_period_ids": typ_ids,
            "n_selected": int(len(typ_ids)),
        }
        run_info["representation_mapping"] = {
            "mapping_type": "original_period_to_typical_period_index",
            "labels": cluster_order,
            "n_original_periods": int(len(cluster_order)),
        }
        return

    if agg_result.mode == "irregular":
        seg_typical = cluster_order
        seg_lengths_list = [int(x) for x in getattr(agg_result, "segment_lengths", [])]
        typ_ids = list(agg_result.typical_period_ids or [])
        run_info["representation"] = {
            "mode": "irregular",
            "segment_typical": seg_typical,
            "segment_lengths": seg_lengths_list,
            "hours_per_period": int(agg_result.hours_per_period),
        }
        run_info["typical_period_selection"] = {
            "selection_space": "calendar_days",
            "selected_typical_indices": typ_ids,
            "n_selected": int(len(typ_ids)) if typ_ids else int(len(set(seg_typical))),
        }
        run_info["representation_mapping"] = {
            "mapping_type": "segment_to_typical_period_index",
            "labels": seg_typical,
            "segment_lengths": seg_lengths_list,
            "n_segments": int(len(seg_typical)),
        }


def _maybe_attach_vres_cap_metadata(kwargs: Dict[str, Any], project_root: str) -> None:
    """
    Attach `vres_max_capacity_by_name` to kwargs when deviation constraints are active.
    Non-fatal failures keep current behavior and continue without this metadata.
    """
    if kwargs.get("estimation_deviation_perc") is None or "vres_max_capacity_by_name" in kwargs:
        return
    try:
        from source_code.solver.gurobi_tsa_38regions import load_vres_capacity_max_caps

        caps = load_vres_capacity_max_caps(project_root, input_folder="_01InputData", locations=None)
        cap_on = float(np.nansum(caps[:, 0])) if caps.size else 0.0
        cap_off = float(np.nansum(caps[:, 1])) if caps.size else 0.0
        cap_pv = float(np.nansum(caps[:, 2])) if caps.size else 0.0
        kwargs["vres_max_capacity_by_name"] = {
            "Wind (onshore)": cap_on,
            "Wind (offshore)": cap_off,
            # Both PV series are the same in default data; treat both as combined PV capacity.
            "Open field PV": cap_pv,
            "RoofTop PV": cap_pv,
        }
    except (OSError, FileNotFoundError, ValueError) as e:
        warnings.warn(
            f"Could not load NUTS2 max VRES caps for estimation_deviation_perc ({e!r}); "
            "continuing without vres_max_capacity_by_name (deviation check uses time series only).",
            UserWarning,
            stacklevel=2,
        )
    except ImportError as e:
        raise ImportError(
            "estimation_deviation_perc requires gurobi_tsa_38regions.load_vres_capacity_max_caps"
        ) from e


def main(
    year: int = 2018,
    mode: str = "regular",
    clustering_algorithm: str = "k_means",
    no_typical_periods: int = 20,
    hours_per_period: int = 24,
    n_segment_clusters: int = 100,
    output_dir: str = "Results",
    prefix: str = "standalone_tsa",
    export_csv: bool = True,
    verbose: bool = True,
    visualize: bool = False,
    project_root: Optional[str] = None,
    output_aux_dir: Optional[str] = None,
    **kwargs: Any,
) -> Tuple[Union[RegularAggregatedResult, Any], Dict[str, Any]]:
    """
    CLI entry: load data, run regular or irregular TSA, export.
    mode: "regular", "regular_with_fixed_neighbours", "irregular", or "full_horizon".
    With --solve_38regions: run 38-region Gurobi (same model, standardized inputs).
    Returns (aggregation_result, run_info) where run_info has gurobi_38regions_TAC and gurobi_38regions_status when solve_38regions=True.
    """
    solve_38regions = kwargs.pop("solve_38regions", False)
    use_all_regions = kwargs.pop("use_all_regions", True)
    use_full_neighbours = kwargs.pop("use_full_neighbours", False)
    use_h2_cavern_max = kwargs.pop("use_h2_cavern_max", True)
    represent_by_actual_typical_periods = kwargs.pop("represent_by_actual_typical_periods", True)
    kwargs["year"] = int(year)
    # Single source of truth: mean vs medoid / partition-mean LS vs fixed-typical LS
    if kwargs.get("aggregation") is None:
        kwargs["aggregation"] = "medoid" if represent_by_actual_typical_periods else "mean"
    if not represent_by_actual_typical_periods and mode != "irregular":
        # Only force partition-mean mode for the unified assignment/local-search pipeline (regular).
        # For direct tsam-core clustering (k_means / k_medoids / hierarchical), the cluster centers/medoids
        # already provide the "mean vs medoid" representation without needing origin_typical_periods.
        if clustering_algorithm not in ("k_means", "k_medoids", "hierarchical"):
            kwargs["origin_typical_periods"] = "partition_mean"
    else:
        if kwargs.get("origin_typical_periods") == "partition_mean":
            kwargs["origin_typical_periods"] = None
    _am_in = kwargs.get("assignment_method")
    if _am_in is None or (isinstance(_am_in, str) and not str(_am_in).strip()):
        kwargs["assignment_method"] = (
            "local_search"
            if (
                clustering_algorithm == "metric_score_based"
                or (kwargs.get("origin_typical_periods") not in (None, ""))
            )
            else "greedy"
        )
    gurobi_mip_gap = kwargs.pop("gurobi_mip_gap", None)
    if gurobi_mip_gap is not None:
        gurobi_mip_gap = float(gurobi_mip_gap)
    gurobi_method = kwargs.pop("gurobi_method", None)
    if gurobi_method is not None:
        gurobi_method = int(gurobi_method)
    gurobi_crossover = kwargs.pop("gurobi_crossover", None)
    if gurobi_crossover is not None:
        gurobi_crossover = int(gurobi_crossover)
    gurobi_numeric_focus = kwargs.pop("gurobi_numeric_focus", None)
    if gurobi_numeric_focus is not None:
        gurobi_numeric_focus = int(gurobi_numeric_focus)
    gurobi_scale_flag = kwargs.pop("gurobi_scale_flag", None)
    if gurobi_scale_flag is not None:
        gurobi_scale_flag = int(gurobi_scale_flag)
    gurobi_aggregate = kwargs.pop("gurobi_aggregate", None)
    if gurobi_aggregate is not None:
        gurobi_aggregate = int(gurobi_aggregate)
    simple_formulation_requested = bool(kwargs.pop("simple_formulation", True))
    simple_formulation = True
    # Legacy kwargs accepted but ignored (removed formulations).
    kwargs.pop("tsam_segmentation", None)
    kwargs.pop("tsam_segmentation_segments", None)
    full_hydrogen_original_period_hours = int(kwargs.pop("full_hydrogen_original_period_hours", 24))
    if full_hydrogen_original_period_hours <= 0:
        raise ValueError(
            "full_hydrogen_original_period_hours must be a positive integer "
            f"(got {full_hydrogen_original_period_hours!r})."
        )
    if mode == "irregular":
        simple_formulation = True
        if kwargs.get("origin_typical_periods") == "partition_mean":
            raise ValueError("partition_mean is not supported for irregular mode.")
    def _required_kw(name: str) -> Any:
        if name not in kwargs:
            raise ValueError(f"main(): missing required kwarg {name!r}.")
        return kwargs[name]
    run_info: Dict[str, Any] = {}
    run_start_utc = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    run_context = {
        "prefix": prefix,
        "mode": mode,
        "clustering_algorithm": clustering_algorithm,
        "year": int(year),
        "no_typical_periods": int(no_typical_periods),
        "hours_per_period": int(hours_per_period),
        "n_segment_clusters": int(n_segment_clusters),
        "simple_formulation_requested": bool(simple_formulation_requested),
        "simple_formulation_effective": bool(simple_formulation),
        "simple_formulation": bool(simple_formulation),
        "full_hydrogen_original_period_hours": int(full_hydrogen_original_period_hours),
        "storage_capacity_formulation": "simple_intra_minmax_envelope",
        "solve_38regions": bool(solve_38regions),
        "use_all_regions": bool(use_all_regions),
        "use_full_neighbours": bool(use_full_neighbours),
        "represent_by_actual_typical_periods": bool(represent_by_actual_typical_periods),
        "assignment_method": kwargs.get("assignment_method"),
        "metric_name": kwargs.get("metric"),
        "metric_param": kwargs.get("metric_param"),
        "metric_series_extension": kwargs.get("metric_series_extension"),
        "estimation_deviation_perc": kwargs.get("estimation_deviation_perc"),
        "gurobi_method": gurobi_method,
        "gurobi_crossover": gurobi_crossover,
        "gurobi_numeric_focus": gurobi_numeric_focus,
        "gurobi_scale_flag": gurobi_scale_flag,
        "gurobi_aggregate": gurobi_aggregate,
        "gurobi_mip_gap": gurobi_mip_gap,
        "start_utc": run_start_utc,
        "machine": _machine_context(),
    }
    run_info["run_context"] = run_context
    if mode == "irregular" and (not simple_formulation_requested):
        run_info["simple_formulation_override_reason"] = (
            "Irregular TSA forces simple storage-capacity formulation."
        )
    
    def _checkpoint_stage_name(stage: str) -> str:
        return str(stage).strip().lower().replace(" ", "_")

    def _write_checkpoint(stage: str) -> None:
        """
        Persist an intermediate run_record.json snapshot.
        Non-fatal by design: checkpoint write failures must not stop the run.
        """
        target_dir = output_aux_dir if output_aux_dir else output_dir
        if not target_dir:
            return
        try:
            os.makedirs(target_dir, exist_ok=True)
            run_info["checkpoint_stage"] = _checkpoint_stage_name(stage)
            run_info["checkpoint_utc"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
            write_run_artifacts(run_info, target_dir)
        except Exception:
            pass
    # Force UTF-8 on subprocess calls (avoids Windows cp1252 decode crashes).
    _install_subprocess_probe(str(prefix))
    validate_run_options(
        {
            "mode": mode,
            "algorithm": clustering_algorithm,
            "typical_periods": no_typical_periods,
            "hours_per_period": hours_per_period,
            "segment_clusters": n_segment_clusters,
            "assignment_method": _required_kw("assignment_method"),
            "metric": kwargs.get("metric"),
            "metric_param": kwargs.get("metric_param"),
            "metric_series_extension": kwargs.get("metric_series_extension"),
            "scaling_method": kwargs.get("scaling_method"),
            "solve_38regions": solve_38regions,
            "gurobi_method": gurobi_method,
            "gurobi_crossover": gurobi_crossover,
            "gurobi_numeric_focus": gurobi_numeric_focus,
            "gurobi_scale_flag": gurobi_scale_flag,
            "gurobi_aggregate": gurobi_aggregate,
        },
        context="standalone_tsa_pipeline.main",
    )
    # Hard-fail imports early with install hints
    ensure_runtime_requirements(
        solve_38regions=bool(solve_38regions),
        visualize=bool(visualize),
        metrics=[m for m in (kwargs.get("metric"), kwargs.get("metric_name")) if m],
    )
    seed_val = _required_kw("assignment_random_seed")
    try:
        seed_int = int(seed_val)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid assignment_random_seed {seed_val!r}; expected integer.")
    np.random.seed(seed_int)
    random.seed(seed_int)
    run_info["seed"] = seed_int
    if project_root is None:
        project_root = str(repo_root())
    if verbose:
        print(f"[1/4] Loading default data (year={year})...")
    with phase_probe(run_info, "data_loading"):
        vres, demands, project_root = load_default_data(year=year, project_root=project_root)
    _write_checkpoint("data_loaded")
    irregular_extra: Optional[Tuple[np.ndarray, List[int], np.ndarray]] = None  # (segment_typical, segment_lengths, hourly_labels)
    agg_result: Optional[Union[AggregationResultBase, IrregularAggregatedResult]] = None
    nominal_hours_per_period = int(hours_per_period)

    _maybe_attach_vres_cap_metadata(kwargs, project_root)

    if mode == "full_horizon":
        if verbose:
            print("[2/4] Running full-horizon mode (no temporal aggregation)...")
        with phase_probe(run_info, "period_building"):
            full_series = _hourly_df_from_vres_demands(vres, demands)
            full_profile = np.asarray(full_series.values, dtype=float)
            full_hours = int(full_profile.shape[0])
            result = RegularAggregatedResult(
                typical_periods=[full_profile],
                period_occurrences=[1],
                cluster_order=np.array([0], dtype=int),
                typical_period_ids=[0],
                hours_per_period=full_hours,
                column_names=full_series.columns.tolist(),
            )
            export_result = result
            agg_result = to_unified_regular_result(result, mode="full_horizon")
            hours_per_period = full_hours
    elif mode in ("regular", "regular_with_fixed_neighbours"):
        if verbose:
            if mode == "regular":
                print(f"[2/4] Running regular TSA ({clustering_algorithm}, {no_typical_periods} typical periods)...")
            else:
                print(
                    f"[2/4] Running regular TSA with fixed neighbours (neigh_clusters={n_segment_clusters}, "
                    f"{clustering_algorithm}, {no_typical_periods} typical periods)..."
                )
        with phase_probe(run_info, "period_building"):
            if mode == "regular":
                result = run_regular_tsa_pipeline(
                    vres=vres,
                    demands=demands,
                    hours_per_period=hours_per_period,
                    no_typical_periods=no_typical_periods,
                    clustering_algorithm=clustering_algorithm,
                    verbose=False,
                    **kwargs,
                )
            else:
                result = run_regular_with_fixed_neighbours_tsa_pipeline(
                    vres=vres,
                    demands=demands,
                    hours_per_period=hours_per_period,
                    no_typical_periods=no_typical_periods,
                    clustering_algorithm=clustering_algorithm,
                    neighbour_cluster_count=n_segment_clusters,
                    verbose=False,
                    **kwargs,
                )
            export_result = result
            # Canonical local-search metrics (regular + fixed-neighbours).
            if isinstance(export_result, RegularAggregatedResult) and hasattr(export_result, "local_search_info"):
                run_info["local_search_info"] = dict(export_result.local_search_info)
            agg_result = to_unified_regular_result(result, mode=mode)
    else:
        if verbose:
            print(f"[2/4] Running irregular TSA (segments={n_segment_clusters}, typical periods={no_typical_periods}, {clustering_algorithm})...")
        time_series = _hourly_df_from_vres_demands(vres, demands)
        with phase_probe(run_info, "period_building"):
            raw = run_irregular_tsa_pipeline(
                hourly_series=time_series,
                n_segment_clusters=n_segment_clusters,
                n_typical_periods=no_typical_periods,
                method=clustering_algorithm,
                column_names=time_series.columns.tolist(),
                return_cluster_labels=True,
                **kwargs,
            )
            if isinstance(raw, (list, tuple)) and len(raw) == 3:
                vlp, segment_lengths, hourly_labels = raw[0], raw[1], raw[2]
                result = vlp

            assignment_method = (kwargs.get("assignment_method") or "greedy").strip().lower()
            if isinstance(raw, (list, tuple)) and len(raw) == 3 and assignment_method == "local_search":
                from source_code.aggregation.helpers.local_search_assignment import run_local_search_assignment
                n_segments = len(segment_lengths)
                K = vlp.number_of_typical_periods
                S = n_segments
                # Rebuild segment profiles from hourly series and labels
                arr = np.asarray(time_series.values)
                segment_profiles = [arr[hourly_labels == s] for s in range(n_segments)]
                col_names = time_series.columns.tolist()
                demand_col = "Demand" if "Demand" in col_names else col_names[-1]
                vres_columns = [c for c in col_names if c != demand_col]
                if not vres_columns:
                    vres_columns = col_names[:-1]
                demand_col_idx = col_names.index(demand_col) if demand_col in col_names else len(col_names) - 1
                periods_data = {}
                demands_data = {}
                for s in range(n_segments):
                    prof = np.asarray(segment_profiles[s])
                    periods_data[s] = {
                        v: prof[:, col_names.index(v)].copy()
                        for v in vres_columns if v in col_names
                    }
                    demands_data[s] = prof[:, demand_col_idx].copy()
                vlp_cols = vlp.column_names or col_names
                for k in range(K):
                    tid = S + k
                    prof = np.asarray(vlp.profiles[k])
                    periods_data[tid] = {
                        v: prof[:, vlp_cols.index(v)].copy()
                        for v in vres_columns if v in vlp_cols
                    }
                    demands_data[tid] = (
                        prof[:, vlp_cols.index(demand_col)].copy()
                        if demand_col in vlp_cols
                        else prof[:, -1].copy()
                    )
                typical_period_indices = [S + k for k in range(K)]
                typical_period_lengths = list(vlp.period_lengths)
                vres_names = list(periods_data[0].keys())
                t0 = time.perf_counter()
                mapping, _, ls_info = run_local_search_assignment(
                    periods_data=periods_data,
                    demands_data=demands_data,
                    original_period_ids=list(range(n_segments)),
                    typical_period_indices=typical_period_indices,
                    vres_names=vres_names,
                    scaling_method=_required_kw("scaling_method"),
                    vres_scales=None,
                    metric_name=_require_metric_for_registry(
                        kwargs, context="main() irregular refine segment→typical (local_search)"
                    )[0],
                    metric_param=kwargs.get("metric_param"),
                    initial_solution="random",
                    initial_assignment=None,
                    n_passes=int(_required_kw("assignment_n_passes")),
                    n_passes_2swap=int(_required_kw("assignment_n_passes_2swap")),
                    n_passes_3day=int(_required_kw("assignment_n_passes_3day")),
                    random_seed=int(_required_kw("assignment_random_seed")),
                    verbose=False,
                    randomized_restarts=bool(_required_kw("assignment_randomized_restarts")),
                    n_restarts=_effective_assignment_n_restarts(kwargs),
                    n_random_restarts=int(_required_kw("assignment_n_random_restarts")),
                    n_heuristic_restarts=0,
                    use_local_metric=bool(_required_kw("use_local_metric")),
                    local_window_half=int(_required_kw("local_window_half")),
                    local_alpha=float(_required_kw("local_alpha")),
                    local_beta=float(_required_kw("local_beta")),
                    local_gamma=float(_required_kw("local_gamma")),
                    use_worst_local_superlocal_scores=kwargs.get("use_worst_local_superlocal_scores", None),
                    irregular=True,
                    segment_lengths=segment_lengths,
                    typical_period_lengths=typical_period_lengths,
                    estimation_deviation_perc=kwargs.get("estimation_deviation_perc"),
                    vres_max_capacity_by_name=kwargs.get("vres_max_capacity_by_name"),
                )
                elapsed_s = time.perf_counter() - t0
                run_info["irregular_refine_local_search_info"] = dict(ls_info)
                run_info["irregular_refine_local_search_info"]["algorithm_time_s"] = float(elapsed_s)
                run_info["irregular_refine_local_search_info"]["initial_solution"] = "random"
                run_info["irregular_refine_local_search_info"]["n_heuristic_restarts_effective"] = 0
                run_info["local_search_info"] = dict(run_info["irregular_refine_local_search_info"])
                segment_typical = np.array([mapping[s] - S for s in range(n_segments)], dtype=int)
                irregular_extra = (segment_typical, segment_lengths, hourly_labels)
                agg_result = to_unified_irregular_result(
                    vlp=vlp,
                    segment_typical_period=segment_typical,
                    segment_lengths=[int(x) for x in segment_lengths],
                    hours_per_period=hours_per_period,
                )
            elif isinstance(raw, (list, tuple)) and len(raw) == 3:
                n_segments = len(raw[1])
                K = vlp.number_of_typical_periods
                rng = np.random.default_rng(int(_required_kw("assignment_random_seed")))
                segment_typical = rng.integers(0, max(K, 1), size=n_segments, dtype=int)
                segment_lengths = raw[1]
                hourly_labels = raw[2]
                irregular_extra = (segment_typical, segment_lengths, hourly_labels)
                agg_result = to_unified_irregular_result(
                    vlp=vlp,
                    segment_typical_period=np.asarray(segment_typical, dtype=int),
                    segment_lengths=[int(x) for x in segment_lengths],
                    hours_per_period=hours_per_period,
                )
            else:
                result = raw[0] if isinstance(raw, (list, tuple)) else raw
            export_result = result

    if agg_result is None and isinstance(export_result, RegularAggregatedResult):
        fallback_mode = mode if mode in ("regular", "regular_with_fixed_neighbours") else "full_horizon"
        agg_result = to_unified_regular_result(export_result, mode=fallback_mode)

    if agg_result is not None:
        if agg_result.typical_period_nominal_hours is None:
            agg_result.typical_period_nominal_hours = float(nominal_hours_per_period)

    # Use prefix as-is when it already includes origin/cluster/mean|medoid (e.g. reg_K19_..., irr_K..., fixed_irr_K...).
    if prefix and ("reg_K" in prefix or "irr_K" in prefix or "fixed_irr_K" in prefix):
        export_prefix = prefix
    else:
        export_prefix = f"{prefix}_{mode}_{clustering_algorithm}_{year}"

    # When output_aux_dir is set (batch/dashboards-only), put auxiliary CSVs there; dashboard stays in output_dir.
    export_dir = output_aux_dir if output_aux_dir else output_dir
    if output_aux_dir:
        os.makedirs(output_aux_dir, exist_ok=True)
    if verbose:
        print("[3/4] Post-processing and export...")
    with phase_probe(run_info, "export"):
        written = export_aggregated_result(
            export_result,
            output_dir=export_dir,
            prefix=export_prefix,
            regular=(agg_result.mode in ("regular", "regular_with_fixed_neighbours", "full_horizon") if agg_result is not None else (mode in ("regular", "regular_with_fixed_neighbours", "full_horizon"))),
            export_csv=export_csv,
        )

    # Saved for dashboard / post-processing.
    try:
        if agg_result is not None:
            _attach_representation_details(run_info, agg_result=agg_result)
    except Exception:
        # Non-fatal: keep run going even if representation add-on fails
        pass
    _write_checkpoint("representation_mapped")

    # Only the full dashboard is produced (no separate period-mapping CSV or figure).
    gurobi_for_dashboard: Optional[Dict[str, Any]] = None

    # 38-region Gurobi (kept for dashboard inputs; standalone Gurobi plot is disabled elsewhere)
    # full_horizon runs the dedicated full model directly (no TSA detour).
    with phase_probe(run_info, "lp_total"):
        if bool(solve_38regions) and mode == "full_horizon":
            from source_code.solver.full_gurobi_model import run_full_horizon_from_inputs
            from source_code.solver.gurobi_tsa_38regions import LOCATIONS_38, LOCATIONS_SUBSET

            if verbose:
                print("[full_horizon] Running direct Full_gurobi_model solver (no TSA formulation).")
            locs_full = list(LOCATIONS_38) if bool(use_all_regions) else list(LOCATIONS_SUBSET)
            m_full = None
            try:
                m_full, sol_full = run_full_horizon_from_inputs(
                    project_root=project_root,
                    year=year,
                    input_folder="_01InputData",
                    locations=locs_full,
                    use_full_neighbours=bool(use_full_neighbours),
                    hydrogen_original_period_hours=int(full_hydrogen_original_period_hours),
                )
                gurobi_for_dashboard = dict(sol_full)
                run_info["gurobi_38regions_solver_variant"] = "full_gurobi_model_direct"
                run_info["gurobi_38regions_TAC"] = sol_full.get("TAC")
                run_info["gurobi_38regions_status"] = sol_full.get("status")
                run_info["gurobi_38regions_success"] = sol_full.get("status") == 2
                if sol_full.get("message"):
                    run_info["gurobi_38regions_message"] = sol_full.get("message")
                for k in ("num_vars", "num_constrs", "runtime_s", "model_build_time_s"):
                    if k in sol_full:
                        run_info[f"gurobi_38regions_{k}"] = sol_full.get(k)
                cap_jsonable = _capacities_to_jsonable(sol_full)
                if cap_jsonable:
                    run_info["lp_key_decisions"] = {
                        "capacities_vres": cap_jsonable.get("capacities_vres"),
                        "capacities_li": cap_jsonable.get("capacities_li"),
                        "capacities_transmission": cap_jsonable.get("capacities_dc"),
                        "capacities_h2": cap_jsonable.get("capacities_h2"),
                        "capacities_ely": cap_jsonable.get("capacities_ely"),
                        "capacities_ccgt": cap_jsonable.get("capacities_ccgt"),
                        "capacities_h2pipe": cap_jsonable.get("capacities_h2pipe"),
                    }
                    run_info["lp_key_decisions"] = {
                        k: v for k, v in run_info["lp_key_decisions"].items() if v
                    }
                if isinstance(sol_full.get("cost_breakdown"), dict):
                    run_info["gurobi_38regions_cost_breakdown"] = dict(sol_full.get("cost_breakdown"))
                run_info["lp_input_summary"] = {
                    "mode": mode,
                    "solver_variant": "full_gurobi_model_direct",
                    "regular_flag": True,
                    "seasonal_storage": bool(sol_full.get("use_seasonal_storage", True)),
                    "n_typical_periods": int(sol_full.get("K", 1)),
                    "hours_per_period": int(sol_full.get("T", hours_per_period)),
                    "n_inter_period_slots": int(sol_full.get("N_o", 0)),
                    "n_locations": int(sol_full.get("n_loc", len(locs_full))),
                    "n_transmission_pairs": int(sol_full.get("n_transmission_pairs", 0)),
                    "transmission_eligibility_only": bool(sol_full.get("transmission_eligibility_only", (not bool(use_full_neighbours)))),
                    "used_tsa_formulation": False,
                    "simple_formulation_requested": bool(simple_formulation_requested),
                    "simple_formulation_effective": bool(simple_formulation),
                    "simple_formulation": bool(simple_formulation),
                    "storage_capacity_formulation": (
                        "simple_intra_minmax_envelope" if bool(simple_formulation) else "precise_all_t"
                    ),
                    "full_hydrogen_original_period_hours": int(full_hydrogen_original_period_hours),
                }
                if isinstance(run_info.get("lp_key_decisions"), dict):
                    run_info["lp_key_decisions"]["use_seasonal_storage"] = bool(sol_full.get("use_seasonal_storage", True))
                    run_info["lp_key_decisions"]["hydrogen_storage_formulation"] = sol_full.get(
                        "hydrogen_storage_formulation",
                        "seasonal_inter_daily_no_intra_soc",
                    )
                    for _soc_key in (
                        "soc_storage_subsample_24h",
                        "li_intra_min_max",
                        "soc_h2_inter_sum_gwh",
                    ):
                        _soc_val = sol_full.get(_soc_key)
                        if _soc_val is None and _soc_key == "li_intra_min_max":
                            _sub = sol_full.get("soc_storage_subsample_24h")
                            if isinstance(_sub, dict):
                                _soc_val = _sub.get("li_intra_min_max")
                        if _soc_val is not None:
                            run_info["lp_key_decisions"][_soc_key] = _soc_val
            finally:
                disp_m = getattr(m_full, "dispose", None)
                if m_full is not None and callable(disp_m):
                    try:
                        disp_m()
                    except Exception:
                        pass
                gc.collect()
        else:
            gurobi_for_dashboard = run_gurobi_38regions_branch(
                solve_38regions=solve_38regions,
                mode=mode,
                year=year,
                hours_per_period=hours_per_period,
                clustering_algorithm=clustering_algorithm,
                prefix=prefix,
                export_prefix=export_prefix,
                project_root=project_root,
                use_all_regions=use_all_regions,
                use_full_neighbours=use_full_neighbours,
                use_h2_cavern_max=use_h2_cavern_max,
                represent_by_actual_typical_periods=represent_by_actual_typical_periods,
                simple_formulation=simple_formulation,
                gurobi_mip_gap=gurobi_mip_gap,
                gurobi_method=gurobi_method,
                gurobi_crossover=gurobi_crossover,
                gurobi_numeric_focus=gurobi_numeric_focus,
                gurobi_scale_flag=gurobi_scale_flag,
                gurobi_aggregate=gurobi_aggregate,
                verbose=verbose,
                output_dir=output_dir,
                output_aux_dir=output_aux_dir,
                export_result=export_result,
                irregular_extra=irregular_extra,
                agg_result=agg_result,
                written=written,
                run_info=run_info,
            )
    _write_checkpoint("gurobi_finished")

    run_info["array_output_dir"] = output_dir
    run_info["export_paths"] = {
        "main_output_dir": output_dir,
        "export_dir": export_dir,
        "export_prefix": export_prefix,
    }

    # Full standalone TSA dashboard (same prefix as export when prefix is self-describing)
    if visualize:
        save_prefix = export_prefix
        title_suffix = f" ({clustering_algorithm}, {year})"
        aggregation_timesteps = no_typical_periods * hours_per_period  # K × T (regular and irregular representation)
        options_info = {
            "mode": mode,
            "algorithm": clustering_algorithm,
            "no_typical_periods": no_typical_periods,
            "timesteps_per_period": hours_per_period,
            "aggregation_timesteps_K×T": aggregation_timesteps,
            "n_segment_clusters": n_segment_clusters if mode == "irregular" else None,
            "year": year,
            "hours_per_period": hours_per_period,
            "solve_38regions": False,
        }
        try:
            if isinstance(export_result, RegularAggregatedResult):
                dash_path = visualize_standalone_tsa_dashboard(
                    output_dir=output_dir,
                    save_prefix=save_prefix,
                    title_suffix=title_suffix,
                    regular_result=export_result,
                    gurobi_solution=gurobi_for_dashboard,
                    options_info=options_info,
                    run_record=run_info,
                    regular=True,
                )
            elif irregular_extra is not None:
                segment_typical, segment_lengths, _ = irregular_extra
                cal_days = None
                if agg_result is not None:
                    cal_days = getattr(agg_result, "typical_calendar_day_indices", None)
                try:
                    mapping_path = visualize_irregular_representation_mapping(
                        segment_typical,
                        segment_lengths,
                        output_dir=output_dir,
                        save_prefix=save_prefix,
                        title_suffix=title_suffix,
                        typical_calendar_day_indices=cal_days,
                        hours_per_day=hours_per_period,
                    )
                    run_info["representation_mapping_plot"] = mapping_path
                except Exception as map_exc:
                    warnings.warn(
                        f"Irregular representation mapping plot failed: {map_exc!r}",
                        UserWarning,
                        stacklevel=2,
                    )
                typical_profiles_list = [
                    np.asarray(p) if not isinstance(p, pd.DataFrame) else p.values
                    for p in export_result.profiles
                ] if hasattr(export_result, "profiles") else []
                # For irregular TSA, mark one representative segment per typical period
                # (first occurrence of each typical-period label) so the first bar
                # can highlight exactly the K typical-period "centers".
                K_irreg = len(typical_profiles_list)
                typical_segment_indices: List[int] = []
                if K_irreg > 0 and segment_typical is not None:
                    seen = set()
                    for idx, lab in enumerate(segment_typical):
                        lab_int = int(lab)
                        if lab_int not in seen and 0 <= lab_int < K_irreg:
                            typical_segment_indices.append(idx)
                            seen.add(lab_int)
                            if len(seen) >= K_irreg:
                                break
                dash_path = visualize_standalone_tsa_dashboard(
                    output_dir=output_dir,
                    save_prefix=save_prefix,
                    title_suffix=title_suffix,
                    segment_typical_period=segment_typical,
                    segment_lengths=segment_lengths,
                    typical_profiles=typical_profiles_list,
                    hours_per_period=hours_per_period,
                    typical_segment_indices=typical_segment_indices or None,
                    gurobi_solution=gurobi_for_dashboard,
                    options_info=options_info,
                    regular=False,
                    run_record=run_info,
                )
            else:
                dash_path = None
            # Keep routine dashboard path details in JSON only (run_info/export_paths).
        except Exception:
            # Keep verbose console focused on stage-level progress.
            pass

    run_info["run_end_utc"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    run_info["timing_total_s"] = float(
        (
            run_info.get("timing_data_loading_s", 0.0)
            + run_info.get("timing_period_building_s", 0.0)
            + run_info.get("timing_export_s", 0.0)
            + run_info.get("timing_lp_total_s", 0.0)
        )
    )
    _write_checkpoint("completed")
    return (result, run_info)

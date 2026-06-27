"""
Shared helpers for TAC board, TAC vs LOLP, and cost-vector plots from run_record.json trees.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from source_code.aggregation.helpers.run_config_csv_io import read_run_configs_csv
from source_code.mga.metric_abbreviations import (
    build_metric_legend_handles,
    build_study_type_legend_handles,
    metric_color_map,
    metric_legend_label,
    sort_metric_keys_for_legend,
)


# Gurobi status codes (gurobipy / GRB): 2 = OPTIMAL, 13 = SUBOPTIMAL.
TAC_LOLP_POINT_MARKER = "o"
STATUS_OPTIMAL = 2
STATUS_SUBOPTIMAL = 13

# Full (unaggregated) regular model is detected by its prefix typical-period count.
_FULL_MODEL_TYPICAL_PERIODS = 365
_FULL_MODEL_K_PATTERN = re.compile(r"(?:^|_)K(?P<k>\d+)_year")

METHOD_ORDER = ["k_medoids", "partition_mean", "metric_score_based"]
METHOD_LABELS = {
    "k_medoids": "k-medoid origin + LS",
    "partition_mean": "partition_mean + LS",
    "metric_score_based": "metric-based origin + LS",
}


def _normalize_mode_for_plot(mode_raw) -> Optional[str]:
    """
    Normalize mode strings into a small set of plot modes.
    Returns one of:
      - "regular"
      - "irregular"
      - "regular_with_fixed_neighbours"
    """
    if mode_raw is None or (isinstance(mode_raw, float) and pd.isna(mode_raw)):
        return None
    s = str(mode_raw).strip().lower()
    if not s:
        return None
    if s in ("regular", "reg"):
        return "regular"
    if s in ("irregular", "irr"):
        return "irregular"
    if s == "regular_with_fixed_neighbours" or ("fixed" in s and "neigh" in s):
        return "regular_with_fixed_neighbours"
    if s == "fixed_irr":
        return "regular_with_fixed_neighbours"
    # Unknown mode: do not guess (avoids mis-labelling regular vs irregular).
    return None

# Parameterized metrics: default param when missing (used by _metric_display_key).
_DEFAULT_PARAM = {"lp_error": 1.0, "extremevalue_perc_days_under_x": 0.5}

# Benchmark runs: literature k-means (empty origin) / tsam k-medoids (origin_typical_periods=tsam_k_medoids); 40 periods, no metric.
BENCHMARK_ALGORITHMS = ("k_means", "k_medoids")
BENCHMARK_LABELS = {
    "k_means": "k-means (lit.)",
    "k_medoids": "k-medoids (lit.)",
}
# Same linestyles on TAC board and TAC vs LOLP (horizontal TAC + vertical |LOLP_diff|).
BENCHMARK_LINESTYLES = {
    "k_means": ":",
    "k_medoids": "--",
}


def benchmark_literature_linestyle(algo: str) -> str:
    """Return linestyle for literature k-means vs k-medoids reference lines (TAC board + TAC vs LOLP)."""
    key = str(algo).strip().lower().replace("-", "_")
    return BENCHMARK_LINESTYLES.get(key, ":")


def _discrete_cmap_rgba_list(name: str, n: int) -> List[Any]:
    """
    Return ``n`` evenly spaced RGBA colors from a named colormap.

    Uses ``matplotlib.colormaps[name].resampled(n)`` (Matplotlib >= 3.7) to avoid
    deprecated ``cm.get_cmap(..., lut)``. Falls back to ``matplotlib.cm.get_cmap``
    on older versions.
    """
    n = max(int(n), 1)
    import matplotlib as mpl
    import matplotlib.cm as cm_module

    cmap: Any
    if hasattr(mpl, "colormaps"):
        base = mpl.colormaps[name]
        cmap = base.resampled(n) if hasattr(base, "resampled") else cm_module.get_cmap(name, n)
    else:
        cmap = cm_module.get_cmap(name, n)

    if n == 1:
        return [cmap(0.5)]
    return [cmap(i / (n - 1)) for i in range(n)]


def _normalize_metric(metric: str) -> str:
    """Normalize metric name for display/key (no legacy aliasing)."""
    return str(metric).strip().lower()


def _format_param_for_display(metric_name: str, p: float) -> str:
    """Format param value for display (e.g. p=1, 30%)."""
    if metric_name == "lp_error":
        return f"p={int(p)}" if p == int(p) else f"p={p:.1f}"
    if metric_name == "extremevalue_perc_days_under_x":
        return f"{int(round(p * 100))}%" if 0 < p <= 1 else f"{p}"
    return f"{int(p)}" if p == int(p) else f"{p}"


def _metric_display_key(metric: str, metric_param) -> str:
    """Dict key + axis label; appends param when the metric needs one."""
    name = _normalize_metric(metric)
    if pd.isna(metric_param) or metric_param is None or str(metric_param).strip() == "":
        p = _DEFAULT_PARAM.get(name)
        if p is not None:
            return f"{name} ({_format_param_for_display(name, p)})"
        return name
    try:
        p = float(metric_param)
    except (TypeError, ValueError):
        return name
    return f"{name} ({_format_param_for_display(name, p)})"


def _parse_metric_suffix_from_prefix(suffix: str) -> Tuple[str, Optional[float]]:
    """Reverse _metric_prefix_suffix from run_standalone_tsa_example. Returns (metric_name, param)."""
    if not suffix or not suffix.strip():
        return ("efficiency_metric", None)
    s = suffix.strip().lower()
    # lp_error with param: lp_error_p2, lp_error_p3
    if s.startswith("lp_error"):
        if s == "lp_error":
            return ("lp_error", None)
        if s.startswith("lp_error_p"):
            try:
                p = float(s.split("_p")[-1])
                return ("lp_error", p)
            except ValueError:
                pass
        return ("lp_error", None)
    # extremevalue_perc_days_under_x with param: ..._50 or ..._30 (percent 0-100)
    if s.startswith("extremevalue_perc_days_under_x"):
        if s == "extremevalue_perc_days_under_x":
            return ("extremevalue_perc_days_under_x", None)
        parts = s.rsplit("_", 1)
        if len(parts) == 2 and parts[0] == "extremevalue_perc_days_under_x":
            try:
                x = float(parts[1])
                if x > 1:
                    x = x / 100.0
                return ("extremevalue_perc_days_under_x", x)
            except ValueError:
                pass
        return ("extremevalue_perc_days_under_x", None)
    # use suffix as metric name
    return (_normalize_metric(s), None)


def parse_prefix_to_run_info(prefix_str: str) -> Optional[Tuple[str, str, str]]:
    """
    Parse the output-dir prefix (last path component of ARRAY_OUTPUT_DIR) to get
    (origin, metric_display_key, mode). Returns None if not parseable.
    Prefix e.g. reg_K40_metric_score_based_lp_error_medoid_origin_k_medoids_ls_2018_1
    or irr_K40_seg250_metric_score_based_darklull_mean_origin_metric_score_based_ls_2018_52.
    """
    if not prefix_str or not prefix_str.strip():
        return None
    # Take last path component if full path
    s = prefix_str.strip().rstrip("/")
    if "/" in s:
        s = s.split("/")[-1]

    # New prefix format emitted by `run_standalone_tsa_example.make_output_prefix(..., task_id=...)`:
    #   reg|irr|fixed_irr_K<K>[_seg<seg>]_year<year>_origin_<kmedoid|metricbased|mean>_representation_<...>_metric_<metricSuffix|none>_task<taskId>
    new_re = re.compile(
        r"^(?P<mode>reg|irr|fixed_irr)_K(?P<K>\d+)(?:_seg(?P<seg>\d+))?"
        r"_year(?P<year>\d+)"
        r"_origin_(?P<origin>kmedoid|metricbased|mean)"
        r"_representation_(?P<rep>.+?)"
        r"_metric_(?P<metric>.+?)"
        r"_task(?P<task>\d+)$"
    )
    mnew = new_re.match(s)
    if mnew:
        mode_short = mnew.group("mode").lower()
        mode = (
            "regular"
            if mode_short == "reg"
            else ("irregular" if mode_short == "irr" else "regular_with_fixed_neighbours")
        )
        origin_token = mnew.group("origin").lower()
        origin = {"kmedoid": "k_medoids", "metricbased": "metric_score_based", "mean": "partition_mean"}.get(origin_token)
        if origin is None:
            return None
        metric_suffix = (mnew.group("metric") or "").strip()
        if not metric_suffix or metric_suffix.lower() == "none":
            return None
        metric_name, param = _parse_metric_suffix_from_prefix(metric_suffix)
        metric_display_key = _metric_display_key(metric_name, param)
        return (origin, metric_display_key, mode)

    # Strip trailing _<year>_<task_id> so metric suffix (e.g. _50) is not removed
    s = re.sub(r"_\d{4}_\d+$", "", s)  # e.g. _2018_1
    tokens = s.split("_")
    if len(tokens) < 5:
        return None
    # Mode prefix is used by TAC plotting to classify points.
    # Encodings:
    #   reg_... -> regular
    #   irr_... -> irregular
    #   fixed_irr_... -> regular_with_fixed_neighbours
    s_lower = s.lower()
    if s_lower.startswith("fixed_irr_") or s_lower.startswith("fixed_irr"):
        mode = "regular_with_fixed_neighbours"
    # Prefer explicit "fixed_neighbours" marker if present in prefix.
    elif "fixed" in s_lower and ("neigh" in s_lower or "neighbour" in s_lower):
        mode = "regular_with_fixed_neighbours"
    else:
        # First token: reg / irr (legacy encoding)
        mode = "regular" if tokens[0] == "reg" else ("irregular" if tokens[0] == "irr" else None)
    if mode is None:
        return None
    # Find "metric_score_based" and collect metric suffix until "medoid" or "mean"
    try:
        i = tokens.index("metric_score_based")
    except ValueError:
        return None
    j = i + 1
    while j < len(tokens) and tokens[j] not in ("medoid", "mean"):
        j += 1
    if j <= i + 1:
        return None
    metric_suffix = "_".join(tokens[i + 1 : j])
    metric_name, param = _parse_metric_suffix_from_prefix(metric_suffix)
    metric_display_key = _metric_display_key(metric_name, param)
    # Find "origin" and tokens until "ls" (origin can be k_medoids, partition_mean, metric_score_based)
    try:
        oi = tokens.index("origin")
    except ValueError:
        return None
    try:
        ls_idx = tokens.index("ls")
    except ValueError:
        return None
    if ls_idx <= oi + 1:
        return None
    origin = "_".join(tokens[oi + 1 : ls_idx])
    if origin not in METHOD_ORDER:
        return None
    return (origin, metric_display_key, mode)


def parse_prefix_assignment_medoid_mean(prefix_str: str) -> Optional[str]:
    """
    From ARRAY_OUTPUT_DIR prefix, return 'medoid' or 'mean' when encoded after the metric suffix
    (same position as parse_prefix_to_run_info). Used when run_configs 'aggregation' is empty.
    """
    if not prefix_str or not prefix_str.strip():
        return None
    s = prefix_str.strip().rstrip("/")
    if "/" in s:
        s = s.split("/")[-1]
    s = re.sub(r"_\d{4}_\d+$", "", s)
    tokens = s.split("_")
    if len(tokens) < 5:
        return None
    try:
        i = tokens.index("metric_score_based")
    except ValueError:
        return None
    j = i + 1
    while j < len(tokens) and tokens[j] not in ("medoid", "mean"):
        j += 1
    if j >= len(tokens):
        return None
    tok = tokens[j]
    return tok if tok in ("medoid", "mean") else None


def _represent_by_actual_to_optional_bool(val: Any) -> Optional[bool]:
    """Parse CSV/config cell to bool; return None if missing or unknown."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no", ""):
        return False
    return None


def _assignment_fillstyle_from_sources(
    row: Optional[pd.Series],
    prefix_str: Optional[str],
) -> Tuple[str, str]:
    """
    Map irregular aggregated-profile assignment to matplotlib marker fillstyle.

    - represent_by_actual_typical_periods True -> medoid / actual typicals -> 'full'
    - represent_by_actual_typical_periods False -> partition mean -> 'left'
    - else: fall back to legacy CSV 'aggregation' or prefix token mean|medoid
    """
    if row is not None:
        # New schema: which_typical_periods.algorithm defines mean-vs-medoid behavior.
        wt = row.get("which_typical_periods.algorithm")
        wt_s = str(wt).strip().lower() if pd.notna(wt) and str(wt).strip() else ""
        if wt_s == "none_partition_mean":
            return ("left", "Partition mean")
        if wt_s in ("k_means", "k_medoids", "metric_score_based", "hierarchical"):
            return ("full", "Medoid assignment")
        rb = _represent_by_actual_to_optional_bool(row.get("represent_by_actual_typical_periods"))
        if rb is True:
            return ("full", "Medoid assignment")
        if rb is False:
            return ("left", "Partition mean")
    agg: Optional[str] = None
    if row is not None:
        a = row.get("aggregation")
        if pd.notna(a) and str(a).strip():
            agg = str(a).strip().lower()
    if agg is None and prefix_str:
        parsed = parse_prefix_assignment_medoid_mean(prefix_str)
        if parsed is not None:
            agg = parsed
    if agg == "medoid":
        return ("full", "Medoid assignment")
    if agg == "mean":
        return ("left", "Partition mean")
    return ("right", "Other / unspecified")


def load_config(config_path: Path) -> pd.DataFrame:
    """Load run_configs.csv (with header). Row index 0 = header, row 1 = task 0, etc."""
    return read_run_configs_csv(str(config_path))


def build_metrics_order_from_config_and_prefixes(
    config: pd.DataFrame,
    task_tac: Dict[int, Tuple[int, Optional[float], Optional[float], Optional[str]]],
) -> List[str]:
    """
    Column order for TAC boards: one entry per distinct (metric, param) from config rows,
    then any metric keys parseable from ARRAY_OUTPUT_DIR / run_record prefixes not already listed.
    """
    metrics_order: List[str] = []
    seen: set[str] = set()
    for _, row in config.iterrows():
        m = row.get("metric_name", row.get("metric"))
        if pd.isna(m) or not str(m).strip():
            continue
        key = _metric_display_key(str(m).strip(), row.get("metric_param"))
        if key not in seen:
            metrics_order.append(key)
            seen.add(key)
    for _tid, (_status, _tac, _lolp, prefix_str) in task_tac.items():
        if not prefix_str:
            continue
        info = parse_prefix_to_run_info(prefix_str)
        if not info:
            continue
        _origin, metric_display_key, _mode = info
        if metric_display_key not in seen:
            metrics_order.append(metric_display_key)
            seen.add(metric_display_key)
    return metrics_order


def merge_board_metrics_order(
    metrics_order: Optional[List[str]],
    method_metric_tac: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    method_metric_flag: Dict[str, Dict[str, Dict[str, str]]],
    method_metric_outlier_pct: Dict[str, Dict[str, Dict[str, float]]],
) -> List[str]:
    """
    Full metric column order for TAC boards (and TAC vs LOLP legend/colors): preferred order from
    metrics_order, then sorted keys from tac/flag/outlier dicts for any method.
    """
    board_metrics: List[str] = []
    seen_board: set[str] = set()
    for m in metrics_order or []:
        if m not in seen_board:
            board_metrics.append(m)
            seen_board.add(m)
    extras: List[str] = []
    for method in METHOD_ORDER:
        for d in (
            method_metric_tac.get(method, {}),
            method_metric_flag.get(method, {}),
            method_metric_outlier_pct.get(method, {}),
        ):
            for mkey in d.keys():
                if mkey not in seen_board:
                    extras.append(mkey)
                    seen_board.add(mkey)
    extras.sort()
    board_metrics.extend(extras)
    return board_metrics


def _is_benchmark_row(row, task_id: int) -> Optional[str]:
    """
    If this config row is a benchmark run (literature k-means or tsam k-medoids, 40 periods, no metric),
    return the benchmark key ('k_means' or 'k_medoids'); else None.
    """
    try:
        k = int(row.get("typical_periods", 0))
    except (TypeError, ValueError):
        return None
    if k != 40:
        return None
    m = row.get("metric_name", row.get("metric"))
    if pd.notna(m) and str(m).strip():
        return None
    typ_alg = row.get("which_typical_periods.algorithm")
    t = str(typ_alg).strip().lower() if pd.notna(typ_alg) and str(typ_alg).strip() else ""
    if t == "k_medoids":
        return "k_medoids"
    if t in ("", "k_means"):
        return "k_means"
    origin = row.get("origin_typical_periods")
    o = str(origin).strip().lower() if pd.notna(origin) and str(origin).strip() else ""
    if o == "tsam_k_medoids":
        return "k_medoids"
    if o == "":
        return "k_means"
    return None


def build_method_metric_tac(
    task_tac: Dict[int, Tuple[int, Optional[float], Optional[float], Optional[str]]],
    optimal_tac: float,
    deviation_threshold: float = 0.5,
    config: Optional[pd.DataFrame] = None,
    full_model_task_ids: Optional[set[int]] = None,
) -> Tuple[
    Dict[str, Dict[str, Dict[str, Optional[float]]]],
    Dict[str, Dict[str, Dict[str, str]]],
    Dict[str, Dict[str, Dict[str, float]]],
    Optional[float],
    Dict[str, float],
    Dict[str, float],
    List[int],
]:
    """
    Map (method, metric, mode) -> TAC from run_record data. Run identity comes from
    the prefix in each record; if missing, falls back to the config row for that task_id.
    full_model_tac is taken from the CLI input (`optimal_tac`) by default, and overridden if
    a log task in `full_model_task_ids` has an available TAC. Benchmark TAC (standard k-means,
    k-medoids) comes from config-identified task_ids. Only status 2 (optimal) is a success for the main grid;
    benchmark TAC/LOLP may use status 2 or 13 (suboptimal) when TAC is present.
    For the same benchmark tasks, benchmark_lolp_diff_pct maps algorithm -> |LOLP_diff| in percent
    (from log LOLP_diff= line) when present.
    Returns: method_metric_tac, method_metric_flag, method_metric_outlier_pct, full_model_tac,
    benchmark_tac, benchmark_lolp_diff_pct, failed_task_ids.
    """
    # method -> metric -> mode -> TAC or None
    method_metric_tac: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {
        method: {} for method in METHOD_ORDER
    }
    method_metric_flag: Dict[str, Dict[str, Dict[str, str]]] = {
        method: {} for method in METHOD_ORDER
    }
    method_metric_outlier_pct: Dict[str, Dict[str, Dict[str, float]]] = {
        method: {} for method in METHOD_ORDER
    }
    full_model_tac: Optional[float] = float(optimal_tac) if optimal_tac is not None else None
    benchmark_tac: Dict[str, float] = {}
    benchmark_lolp_diff_pct: Dict[str, float] = {}
    failed_task_ids: List[int] = []

    full_model_task_ids = set(full_model_task_ids or set())
    for task_id, triple in task_tac.items():
        status, tac, lolp_diff, prefix_str = triple
        if task_id in full_model_task_ids:
            # Keep CLI input unless we have a valid TAC in the log.
            if tac is not None and status == STATUS_OPTIMAL:
                full_model_tac = tac
            continue
        # Benchmark runs: standard k-means / k-medoids (no metric, 40 periods)
        if config is not None and task_id < len(config):
            row = config.iloc[task_id]
            bench_algo = _is_benchmark_row(row, task_id)
            if bench_algo is not None:
                if (status in (STATUS_OPTIMAL, STATUS_SUBOPTIMAL)) and tac is not None:
                    benchmark_tac[bench_algo] = tac
                    if lolp_diff is not None:
                        try:
                            benchmark_lolp_diff_pct[bench_algo] = abs(float(lolp_diff)) * 100.0
                        except (TypeError, ValueError):
                            pass
                else:
                    failed_task_ids.append(task_id)
                continue
        run_info = None
        run_info_from_prefix = False
        if prefix_str:
            run_info = parse_prefix_to_run_info(prefix_str)
            run_info_from_prefix = run_info is not None
        if not run_info and config is not None and task_id < len(config):
            row = config.iloc[task_id]
            origin = row.get("which_typical_periods.algorithm", row.get("origin_typical_periods"))
            if str(origin).strip().lower() == "none_partition_mean":
                origin = "partition_mean"
            metric_raw = row.get("metric_name", row.get("metric"))
            metric_param = row.get("metric_param")
            mode_raw = row.get("mode")
            if pd.notna(origin) and origin in METHOD_ORDER and pd.notna(metric_raw):
                metric = _metric_display_key(str(metric_raw).strip(), metric_param)
                mode = _normalize_mode_for_plot(mode_raw)
                if mode is None:
                    continue
                run_info = (origin, metric, mode)
                run_info_from_prefix = False
        if not run_info:
            continue
        origin, metric, mode = run_info
        # Only override mode from config if the prefix parser couldn't provide it.
        if (not run_info_from_prefix) and config is not None and task_id < len(config):
            mode_from_cfg = _normalize_mode_for_plot(config.iloc[task_id].get("mode"))
            if mode_from_cfg is not None:
                mode = mode_from_cfg

        failed = (status != STATUS_OPTIMAL) or (tac is None)
        if failed:
            failed_task_ids.append(task_id)
            if metric not in method_metric_flag[origin]:
                method_metric_flag[origin][metric] = {}
            method_metric_flag[origin][metric][mode] = "failed"
            continue
        outlier = abs(tac - optimal_tac) / optimal_tac > deviation_threshold
        if outlier:
            if metric not in method_metric_flag[origin]:
                method_metric_flag[origin][metric] = {}
            method_metric_flag[origin][metric][mode] = "outlier"
            pct = (tac - optimal_tac) / optimal_tac * 100.0
            if metric not in method_metric_outlier_pct[origin]:
                method_metric_outlier_pct[origin][metric] = {}
            method_metric_outlier_pct[origin][metric][mode] = pct
            continue
        if metric not in method_metric_tac[origin]:
            method_metric_tac[origin][metric] = {}
        method_metric_tac[origin][metric][mode] = tac

    return (
        method_metric_tac,
        method_metric_flag,
        method_metric_outlier_pct,
        full_model_tac,
        benchmark_tac,
        benchmark_lolp_diff_pct,
        failed_task_ids,
    )


def collect_points_tac_vs_lolp_diff(
    task_tac: Dict[int, Tuple[int, Optional[float], Optional[float], Optional[str]]],
    *,
    optimal_tac: float,
    deviation_threshold: float,
    config: Optional[pd.DataFrame],
    full_model_task_ids: Optional[set[int]] = None,
) -> List[Dict[str, object]]:
    """
    Collect one point per successful run for the TAC-vs-LOLP_diff plot.
    """
    points: List[Dict[str, object]] = []

    full_model_task_ids = set(full_model_task_ids or set())
    for task_id, triple in task_tac.items():
        status, tac, lolp_diff, prefix_str = triple
        if task_id in full_model_task_ids:
            continue
        if tac is None or lolp_diff is None:
            continue
        if config is not None and task_id < len(config):
            row = config.iloc[task_id]
        else:
            row = None

        # Identify run metadata: origin_typical_periods (method), metric, regular/irregular.
        run_info: Optional[Tuple[str, str, str]] = None
        run_info_from_prefix = False
        if prefix_str:
            run_info = parse_prefix_to_run_info(prefix_str)
            run_info_from_prefix = run_info is not None

        if not run_info and row is not None:
            origin = row.get("which_typical_periods.algorithm", row.get("origin_typical_periods"))
            if str(origin).strip().lower() == "none_partition_mean":
                origin = "partition_mean"
            metric_raw = row.get("metric_name", row.get("metric"))
            metric_param = row.get("metric_param")
            mode_raw = row.get("mode")
            if pd.notna(origin) and origin in METHOD_ORDER and pd.notna(metric_raw):
                metric = _metric_display_key(str(metric_raw).strip(), metric_param)
                mode = _normalize_mode_for_plot(mode_raw)
                if mode is None:
                    continue
                run_info = (origin, metric, mode)

        if not run_info:
            continue

        origin, metric, mode = run_info
        # Only override mode from config if prefix parsing didn't already determine it.
        if (not run_info_from_prefix) and row is not None:
            mode_from_cfg = _normalize_mode_for_plot(row.get("mode"))
            if mode_from_cfg is not None:
                mode = mode_from_cfg

        fillstyle, assignment_label = _assignment_fillstyle_from_sources(row, prefix_str)

        points.append(
            {
                "task_id": task_id,
                "status": status,
                "origin": origin,
                "metric": metric,
                "mode": mode,
                "tac": float(tac),
                # Signed delta in percent (aggregated - original).
                "lolp_diff_pct": float(lolp_diff) * 100.0,
                "assignment_fillstyle": fillstyle,
                "assignment_label": assignment_label,
            }
        )

    return points


def _symmetric_pct_deviation_ticks(half: float) -> tuple[List[float], List[str]]:
    """Return tick positions and labels for secondary axis in [%%], symmetric ±``half``."""
    h = float(half)
    if h <= 0:
        h = 50.0
    tick_vals = sorted({-h, -h / 2.0, 0.0, h / 2.0, h})
    labels: List[str] = []
    for v in tick_vals:
        if abs(v - round(v)) < 1e-9:
            iv = int(round(v))
            labels.append(f"+{iv}" if iv > 0 else str(iv))
        else:
            labels.append(f"{v:g}")
    return list(tick_vals), labels


def plot_tac_vs_lolp_diff(
    points: List[Dict[str, object]],
    *,
    optimal_tac: float,
    deviation_threshold: float,
    save_path: Optional[Path] = None,
    x_max_pct: float = 20.0,
    benchmark_tac: Optional[Dict[str, float]] = None,
    benchmark_lolp_diff_pct: Optional[Dict[str, float]] = None,
    board_metrics_order: Optional[List[str]] = None,
    file_benchmark_tac: Optional[float] = None,
    file_benchmark_lolp_diff_pct: Optional[float] = None,
    file_benchmark_label: str = "k-medoids K=30 (bench)",
    show_correlation: bool = True,
    tac_y_is_pct_deviation_from_full: bool = False,
    tac_deviation_pct_half_range: float = 50.0,
    study_marker_legend: Optional[Dict[str, str]] = None,
    metric_legend_marker: Optional[str] = None,
) -> None:
    """
    Thesis-style 2D scatter with:
      y = TAC [bn EUR], centered around optimal TAC with symmetric range set by
      ``tac_deviation_pct_half_range`` (default 50 → optimal×[0.5, 1.5], i.e. ±50%% on the
      right-hand %% axis; use e.g. 10 for ±10%%).
      (or, if tac_y_is_pct_deviation_from_full: y = %% deviation from a per-run full-model TAC,
      reference line at 0 %%)
      x = LOLP_diff (signed; displayed as %)
    Dot encoding:
      face color = metric (legend only keeps this mapping)
    Horizontal lines: optimal TAC; optional benchmark k-means / k-medoids TAC from run records.
    Vertical lines: optional benchmark LOLP_diff from run records (clipped to axis range if needed).
    Optional OLS fit: least-squares line on
    optimal-status points, with equation and R² in a text box.
    """
    if not points:
        print("No points collected for TAC vs LOLP_diff plot.")
        return

    try:
        import matplotlib
        if save_path:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        raise ImportError("plot_tac_helpers requires matplotlib. Install with: pip install matplotlib")

    present_metrics = sorted({str(p["metric"]) for p in points if p.get("metric") is not None})
    metrics = sort_metric_keys_for_legend(present_metrics)
    metric_color = metric_color_map(metrics)

    fig, ax = plt.subplots(figsize=(9.8, 5.8))

    reg_x: List[float] = []
    reg_y: List[float] = []
    secax = None
    for p in points:
        metric = str(p["metric"])
        x = float(p["lolp_diff_pct"])
        y = float(p["tac"])

        status = int(p.get("status", -1))
        if status != STATUS_OPTIMAL:
            continue

        reg_x.append(x)
        reg_y.append(y)
        fc = metric_color.get(metric, (0.5, 0.5, 0.5, 1.0))
        marker = str(p.get("marker") or TAC_LOLP_POINT_MARKER)
        ax.scatter(
            [x],
            [y],
            marker=marker,
            s=54,
            c=[fc],
            edgecolors="black",
            linewidths=0.7,
            alpha=0.9,
            zorder=3,
        )

    bench_handle: Optional[Line2D] = None
    if (
        not tac_y_is_pct_deviation_from_full
        and file_benchmark_tac is not None
        and file_benchmark_lolp_diff_pct is not None
    ):
        ax.scatter(
            [float(file_benchmark_lolp_diff_pct)],
            [float(file_benchmark_tac)],
            marker="*",
            s=280,
            c="gold",
            edgecolors="darkred",
            linewidths=1.2,
            zorder=5,
        )
        bench_handle = Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="gold",
            markeredgecolor="darkred",
            markersize=12,
            markeredgewidth=1.0,
            linestyle="None",
            label=str(file_benchmark_label),
        )

    ax.set_xlabel("LOLP difference [%]")
    ax.set_title("")

    if tac_y_is_pct_deviation_from_full:
        ax.axhline(0.0, color="green", linestyle="--", linewidth=1.5, zorder=2.5)
        ax.set_ylabel("TAC deviation vs year-matched full model [%]")
        if reg_y:
            y_arr_all = np.asarray(reg_y, dtype=float)
            lo_y, hi_y = float(np.min(y_arr_all)), float(np.max(y_arr_all))
            pad = max(2.0, (hi_y - lo_y) * 0.12, 0.05 * max(abs(lo_y), abs(hi_y), 1.0))
            ax.set_ylim(lo_y - pad, hi_y + pad)
        else:
            ax.set_ylim(-15.0, 15.0)
    else:
        ax.axhline(optimal_tac, color="green", linestyle="--", linewidth=1.5, zorder=2.5)
        ax.set_ylabel("TAC [bn €]")
        if optimal_tac and optimal_tac > 0:
            half = float(tac_deviation_pct_half_range)
            if half <= 0:
                half = 50.0
            ax.set_ylim(
                optimal_tac * (1.0 - half / 100.0),
                optimal_tac * (1.0 + half / 100.0),
            )

            def tac_to_pct(tac: float) -> float:
                return (tac - optimal_tac) / optimal_tac * 100.0

            def pct_to_tac(pct: float) -> float:
                return optimal_tac * (1.0 + pct / 100.0)

            secax = ax.secondary_yaxis("right", functions=(tac_to_pct, pct_to_tac))
            secax.set_ylabel("Deviation from optimal TAC [%]")
            tv, tl = _symmetric_pct_deviation_ticks(half)
            secax.set_ylim(-half, half)
            secax.set_yticks(tv)
            secax.set_yticklabels(tl)
    lo, hi = -float(x_max_pct), float(x_max_pct)
    if file_benchmark_lolp_diff_pct is not None:
        bxl = float(file_benchmark_lolp_diff_pct)
        lo = min(lo, bxl)
        hi = max(hi, bxl)
    ax.set_xlim(lo, hi)

    # x=0 reference line in same style as y=optimal reference line.
    ax.axvline(0.0, color="green", linestyle="--", linewidth=1.5, zorder=2.5)

    if (
        show_correlation
        and len(reg_x) >= 2
        and all(np.isfinite(reg_x))
        and all(np.isfinite(reg_y))
    ):
        x_arr = np.asarray(reg_x, dtype=float)
        y_arr = np.asarray(reg_y, dtype=float)
        x_spread = float(np.ptp(x_arr))
        if x_spread > 1e-12:
            slope, intercept = np.polyfit(x_arr, y_arr, 1)
            x_fit = np.linspace(float(np.min(x_arr)), float(np.max(x_arr)), 200)
            y_fit = slope * x_fit + intercept
            ax.plot(
                x_fit,
                y_fit,
                color="#555555",
                linestyle=":",
                linewidth=1.8,
                alpha=0.85,
                zorder=3.5,
            )
            r_mat = np.corrcoef(x_arr, y_arr)
            r2 = (
                float(r_mat[0, 1] ** 2)
                if r_mat.shape == (2, 2) and np.isfinite(r_mat[0, 1])
                else float("nan")
            )
            ax.text(
                0.02,
                0.98,
                f"y = {slope:.2f} x + {intercept:.2f}\n"
                f"R² = {r2:.3f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                color="#444444",
                bbox={
                    "facecolor": "#f7f7f7",
                    "edgecolor": "#aaaaaa",
                    "alpha": 0.9,
                    "boxstyle": "round,pad=0.25",
                },
            )

    ax.grid(alpha=0.3)

    metric_handles = build_metric_legend_handles(
        metrics,
        marker=metric_legend_marker if metric_legend_marker is not None else TAC_LOLP_POINT_MARKER,
    )
    study_handles = (
        build_study_type_legend_handles(study_marker_legend) if study_marker_legend else []
    )
    lolp_legend_handles = metric_handles + study_handles + ([bench_handle] if bench_handle is not None else [])
    fig.subplots_adjust(bottom=0.12, top=0.80, left=0.10, right=0.82)
    legend_tac_lolp = ax.legend(
        handles=lolp_legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        fontsize=8,
        frameon=True,
        title="Metric",
        title_fontsize=9,
        borderaxespad=0.0,
    )
    save_artists = [legend_tac_lolp]
    if secax is not None:
        save_artists.append(secax)
    if save_path:
        plt.savefig(
            str(save_path),
            dpi=150,
            bbox_inches="tight",
            bbox_extra_artists=save_artists,
            pad_inches=0.12,
        )
        plt.close()
        print(f"Saved: {save_path}")
    else:
        plt.show()


def plot_board(
    method_metric_tac: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    method_metric_flag: Dict[str, Dict[str, Dict[str, str]]],
    method_metric_outlier_pct: Dict[str, Dict[str, Dict[str, float]]],
    optimal_tac: float,
    full_model_tac: Optional[float],
    metrics_order: List[str],
    save_path: Optional[Path] = None,
    benchmark_tac: Optional[Dict[str, float]] = None,
    file_benchmark_tac: Optional[float] = None,
    file_benchmark_label: str = "k-medoids K=30 (bench)",
) -> None:
    """
    Create one TAC figure with a single grid:
      x = metric
      y = TAC [bn EUR]
    Dot encoding:
      face color = metric (legend only keeps this mapping).
    """
    try:
        import matplotlib
        if save_path:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("plot_tac_helpers requires matplotlib. Install with: pip install matplotlib")

    fig, ax = plt.subplots(1, 1, figsize=(10.5, 5.2), squeeze=True)

    board_metrics = merge_board_metrics_order(
        metrics_order, method_metric_tac, method_metric_flag, method_metric_outlier_pct
    )

    metrics = board_metrics
    # Metric color mapping aligned with TAC-vs-LOLP styling.
    n_m = len(metrics)
    if n_m <= 10:
        _metric_cmap_name = "tab10"
    elif n_m <= 20:
        _metric_cmap_name = "tab20"
    else:
        _metric_cmap_name = "hsv"
    _metric_colors = _discrete_cmap_rgba_list(_metric_cmap_name, len(metrics))
    metric_color = {m: _metric_colors[i] for i, m in enumerate(metrics)}

    metric_center_offset = 0.5
    # Collect successful TAC points across all methods/modes and jitter by method+mode for readability.
    all_modes = ("regular", "irregular", "regular_with_fixed_neighbours")
    x_vals: List[float] = []
    y_vals: List[float] = []
    c_vals: List[Any] = []
    for i, m in enumerate(metrics):
        center = i + metric_center_offset
        k = 0
        for method in METHOD_ORDER:
            tac_by_mode = method_metric_tac.get(method, {}).get(m, {})
            flag_by_mode = method_metric_flag.get(method, {}).get(m, {})
            for mode in all_modes:
                if mode in flag_by_mode:
                    continue
                tac_val = tac_by_mode.get(mode)
                if tac_val is None:
                    continue
                # Symmetric tiny jitter around metric center.
                jitter = (k - 1.0) * 0.05
                x_vals.append(center + jitter)
                y_vals.append(float(tac_val))
                c_vals.append(metric_color[m])
                k += 1

    if x_vals:
        ax.scatter(x_vals, y_vals, marker="o", s=42, c="#2f6db3", edgecolors="black", linewidths=0.6, alpha=0.9, zorder=3)

    # Literature benchmark lines disabled — thesis figures use only runs from the tree.
    # Optimal TAC line (most prominent)
    ax.axhline(optimal_tac, color="green", linestyle="--", linewidth=1.5, zorder=2.5)
    if file_benchmark_tac is not None:
        ax.axhline(
            float(file_benchmark_tac),
            color="darkorange",
            linestyle="-.",
            linewidth=1.5,
            zorder=2.55,
            label=str(file_benchmark_label),
        )
    ax.set_xticks([i + metric_center_offset for i in range(len(metrics))])
    ax.set_xticklabels([metric_legend_label(m) for m in metrics], rotation=45, ha="right")
    ax.set_xlim(0, len(metrics))
    ax.set_ylabel("TAC [bn €]")
    ax.set_xlabel("Metric")
    ax.set_title("")
    # Keep ±20% around optimal for consistency with TAC-vs-LOLP.
    if optimal_tac and optimal_tac > 0:
        ax.set_ylim(optimal_tac * 0.5, optimal_tac * 1.5)
    else:
        ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)

    # Right y-axis: % difference from optimal TAC (±20%).
    secax = None
    if optimal_tac and optimal_tac > 0:
        def tac_to_pct(tac: float) -> float:
            return (tac - optimal_tac) / optimal_tac * 100.0

        def pct_to_tac(pct: float) -> float:
            return optimal_tac * (1.0 + pct / 100.0)

        secax = ax.secondary_yaxis("right", functions=(tac_to_pct, pct_to_tac))
        secax.set_ylabel("Deviation from optimal TAC [%]")
        secax.set_ylim(-50, 50)
        secax.set_yticks([-50, -25, 0, 25, 50])
        secax.set_yticklabels(["-50", "-25", "0", "+25", "+50"])

    if file_benchmark_tac is not None:
        ax.legend(loc="upper right", fontsize=7, framealpha=0.92)

    fig.subplots_adjust(bottom=0.20, top=0.92, left=0.08, right=0.82)
    if save_path:
        save_artists = [secax] if secax is not None else []
        plt.savefig(
            save_path,
            dpi=150,
            bbox_inches="tight",
            bbox_extra_artists=save_artists,
            pad_inches=0.12,
        )
        plt.close()
        print(f"Saved: {save_path}")
    else:
        plt.show()

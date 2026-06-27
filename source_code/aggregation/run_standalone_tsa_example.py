"""TSA runner — batch runs via main.py aggregation."""
import os
import re
import sys
from typing import Any, Optional

import pandas as pd
import numpy as np

from source_code.paths import ensure_project_on_path, results_dir

def _write_run_info(run_info: dict, output_dir: str = None) -> None:
    from source_code.aggregation.helpers.run_record_io import write_run_artifacts

    try:
        write_run_artifacts(run_info or {}, output_dir)
    except Exception as e:
        print(f"Warning: could not write run record files: {e}", file=sys.stderr)

_root = str(ensure_project_on_path())

from source_code.aggregation.helpers.run_config_csv_io import read_run_configs_csv
from source_code.aggregation.helpers.run_options_io import (
    CSV_OPTIONAL_DEFAULTS,
    csv_cell_meaningful,
    is_missing as _is_missing,
    optional_default,
    parse_bool as _parse_bool,
)
def _normalize_typical_algorithm_token(s: str) -> str:
    s = (s or "").strip().lower().replace("-", "_")
    if s == "metric":
        return "metric_score_based"
    if s in ("none", "none_partition", "partition_mean", "none_partition_mean"):
        return "none_partition_mean"
    return s


def _normalize_representation_algorithm_token(s: str) -> str:
    s = (s or "").strip().lower().replace("-", "_")
    if s in ("ls", "local", "localsearch"):
        return "local_search"
    return s


def _metric_prefix_suffix(metric_name: str, metric_param) -> str:
    """
    Return a short, path-safe suffix for the given metric (and optional param).
    E.g. efficiency_metric -> "efficiency_metric"; lp_error with 2 -> "lp_error_p2"; perc_days_under_x with 50 -> "perc_days_under_x_50".
    """
    if not metric_name or not str(metric_name).strip():
        return ""
    name = str(metric_name).strip().lower()
    if metric_param is None:
        return name
    try:
        p = float(metric_param)
    except (TypeError, ValueError):
        return name
    # Format param for readability: integer when possible, else one decimal
    if name == "lp_error":
        param_str = f"p{int(p)}" if p == int(p) else f"p{p:.1f}".replace(".", "_")
    elif name == "extremevalue_perc_days_under_x":
        # Show as percent 0-100 if in (0,1], else as fraction
        if 0 < p <= 1:
            param_str = f"{int(round(p * 100))}"
        else:
            param_str = f"{int(p)}" if p == int(p) else f"{p:.1f}".replace(".", "_")
    else:
        param_str = f"{int(p)}" if p == int(p) else f"{p:.1f}".replace(".", "_")
    return f"{name}_{param_str}"


def make_output_prefix(
    mode: str,
    year: int,
    typical_periods: int,
    algorithm: str,
    segment_clusters: Optional[int] = None,
    aggregation: Optional[str] = None,
    assignment_method: Optional[str] = None,
    metric: Optional[str] = None,
    metric_param: Optional[float] = None,
    origin_typical_periods: Optional[str] = None,
    which_typical_periods_algorithm: Optional[str] = None,
    which_representation_algorithm: Optional[str] = None,
    task_id: Optional[int] = None,
) -> str:
    """
    Build the run prefix consumed by downstream log/plot tooling.

    Shape: {mode}_{K}{_seg{seg}}_year{year}_origin_{origin}_representation_{rep}_metric_{metric}_task{task_id}
    """
    if mode == "regular":
        mode_short = "reg"
    elif mode == "regular_with_fixed_neighbours":
        mode_short = "fixed_irr"
    elif mode == "full_horizon":
        mode_short = "full"
    else:
        mode_short = "irr"

    # Normalize inputs
    algo = (algorithm or "").strip().lower().replace("-", "_")
    ot = None if origin_typical_periods is None else str(origin_typical_periods).strip().lower().replace("-", "_")
    wt = _normalize_typical_algorithm_token(
        which_typical_periods_algorithm if which_typical_periods_algorithm is not None else (ot or "")
    )
    wr = _normalize_representation_algorithm_token(
        which_representation_algorithm if which_representation_algorithm is not None else (assignment_method or "")
    )

    def _origin_token_from_typical_method(typ_method: str, algo_token: str) -> str:
        if typ_method == "none_partition_mean":
            return "mean"
        if typ_method == "metric_score_based":
            return "metricbased"
        if typ_method in ("k_medoids", "hierarchical"):
            return "kmedoid"
        # Empty/unknown token: infer from clustering algorithm.
        if algo_token in ("k_medoids", "hierarchical"):
            return "kmedoid"
        if algo_token == "metric_score_based":
            return "metricbased"
        return "mean"

    # Origin token groups the method family used to select typical periods.
    origin_token = _origin_token_from_typical_method(wt, algo)

    # Representation: assignment strategy (what the solver does to map original periods -> typical periods)
    rep_token = "local_search" if wr == "local_search" else "metric_representation"

    metric_suffix = ""
    if metric is not None and str(metric).strip():
        metric_suffix = _metric_prefix_suffix(str(metric).strip().lower(), metric_param)
    metric_token = metric_suffix if metric_suffix else "none"

    parts = [mode_short, f"K{int(typical_periods)}"]
    if mode == "irregular" and segment_clusters is not None:
        parts.append(f"seg{int(segment_clusters)}")
    parts.append(f"year{int(year)}")
    parts.append(f"origin_{origin_token}")
    parts.append(f"representation_{rep_token}")
    parts.append(f"metric_{metric_token}")
    if task_id is not None:
        parts.append(f"task{int(task_id)}")
    return "_".join(parts)


def _derive_clustering_algorithm_from_origin_state(o: dict) -> None:
    """
    Set o['algorithm'] from origin_typical_periods after represent_by_actual coercion.

    Special CSV origins (before unified TSA):
      - tsam_k_medoids: classic k-medoids (tsam core), no precomputed typicals origin.
      - tsam_k_means: explicit tsam k-means (same as empty origin).
    """
    which_typ = _normalize_typical_algorithm_token(
        o.get("which_typical_periods.algorithm")
        or ("none_partition_mean" if o.get("origin_typical_periods") == "partition_mean" else o.get("origin_typical_periods"))
        or ""
    )
    if which_typ in ("",):
        which_typ = "k_means"

    if which_typ == "none_partition_mean":
        # Typical IDs are not precomputed; regular path can keep k_means for base clustering.
        o["algorithm"] = "k_means"
        o["origin_typical_periods"] = "partition_mean"
        return
    if which_typ in ("k_means", "k_medoids", "hierarchical", "metric_score_based"):
        o["algorithm"] = which_typ
        o["origin_typical_periods"] = which_typ
        return
    raise ValueError(
        f"Cannot derive clustering algorithm from which_typical_periods.algorithm={which_typ!r}."
    )


def apply_derived_config_fields(o: dict, *, validate_metric: bool = True) -> None:
    """Fill in algorithm / assignment_method from the 3-step CSV columns."""
    # Preferred: explicit 3-step keys; legacy columns still mapped in the CSV loader.
    which_typ = _normalize_typical_algorithm_token(o.get("which_typical_periods.algorithm") or "")
    if not which_typ:
        which_typ = "none_partition_mean" if o.get("origin_typical_periods") == "partition_mean" else "k_means"
    o["which_typical_periods.algorithm"] = which_typ

    which_repr = _normalize_representation_algorithm_token(o.get("which_representation.algorithm") or "")
    if not which_repr:
        which_repr = "local_search" if which_typ != "k_means" else "greedy"
    if which_repr not in ("greedy", "local_search"):
        raise ValueError(
            f"which_representation.algorithm must be 'greedy' or 'local_search'; got {which_repr!r}."
        )
    o["which_representation.algorithm"] = which_repr

    metric_name = o.get("metric_name", o.get("metric"))
    if metric_name in (None, ""):
        metric_name = None
    else:
        metric_name = str(metric_name).strip().lower()
    o["metric_name"] = metric_name
    o["metric"] = metric_name

    # Pure k-means/k-medoids + greedy: run tsam-core directly, skip assignment.
    use_tsam_core = (
        which_repr == "greedy"
        and metric_name is None
        and which_typ in ("none_partition_mean", "k_means", "k_medoids", "hierarchical")
    )

    if use_tsam_core:
        o["algorithm"] = "k_means" if which_typ == "none_partition_mean" else which_typ
        o["origin_typical_periods"] = None
        o["represent_by_actual_typical_periods"] = which_typ != "none_partition_mean"
        o["aggregation"] = "mean" if which_typ == "none_partition_mean" else "medoid"
    else:
        o["represent_by_actual_typical_periods"] = which_typ != "none_partition_mean"
        o["aggregation"] = "medoid" if o["represent_by_actual_typical_periods"] else "mean"
        _derive_clustering_algorithm_from_origin_state(o)

    o["assignment_method"] = which_repr
    o["assignment_randomized_restarts"] = False

    metric_required = (which_typ == "metric_score_based") or (which_repr == "local_search")
    if validate_metric and metric_required:
        from source_code.aggregation.metric_registry import list_metric_names

        known = list_metric_names()
        m = (o.get("metric_name") or "").strip().lower()
        if not m:
            raise ValueError(
                "This run requires non-empty metric_name (or metric) in config."
            )
        if m not in known:
            raise ValueError(
                f"Unknown metric {o['metric_name']!r}; allowed: {sorted(known)}."
            )

    o.pop("_tsam_k_medoids_only", None)
    o.pop("_tsam_k_means_only", None)


def load_options_from_csv(csv_path: str, task_id: int, project_root: str = None) -> dict:
    """Load one row from run_configs.csv (task_id is 0-based). Stops at a 'stop' row."""
    df = read_run_configs_csv(csv_path)
    # Stop at first row whose first column is "stop" (case-insensitive)
    first_col = df.columns[0]
    for i in range(len(df)):
        val = df.iloc[i][first_col]
        if pd.isna(val):
            continue
        if str(val).strip().lower() == "stop":
            df = df.iloc[:i]
            break
    if task_id < 0 or task_id >= len(df):
        raise IndexError(f"task_id={task_id} out of range [0, {len(df)-1}] (CSV has {len(df)} rows before stop)")

    row = df.iloc[task_id].copy()
    proj = project_root or _root
    out_base = str(results_dir())

    def get(key, default=None):
        if key not in row or pd.isna(row[key]):
            return default
        return row[key]

    def require_cell(key: str) -> Any:
        if key not in row.index:
            raise ValueError(f"CSV missing column {key!r} (task_id={task_id}).")
        raw = row[key]
        if not csv_cell_meaningful(raw):
            raise ValueError(f"Empty {key!r} in CSV task_id={task_id}.")
        return raw

    def optional_cell(key: str) -> Any:
        if key not in row.index:
            return optional_default(key)
        raw = row[key]
        if not csv_cell_meaningful(raw):
            raise ValueError(f"Empty {key!r} in CSV task_id={task_id}.")
        return raw

    def parse_int_field(key: str, default, *, min_value: Optional[int] = None, required: bool = False) -> int:
        raw = require_cell(key) if required else get(key, default)
        if _is_missing(raw):
            value = default
        else:
            try:
                value = int(float(raw))
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Invalid {key} {raw!r} (CSV task_id={task_id})."
                ) from e
        if min_value is not None and value < min_value:
            raise ValueError(
                f"Invalid {key} {value!r} (CSV task_id={task_id}): must be >= {min_value}."
            )
        return value

    def parse_float_field(key: str, default, *, allow_none: bool = False, required: bool = False):
        raw = require_cell(key) if required else get(key, default)
        if _is_missing(raw):
            return None if allow_none else default
        try:
            return float(raw)
        except (ValueError, TypeError) as e:
            raise ValueError(
                f"Invalid {key} {raw!r} (CSV task_id={task_id})."
            ) from e

    o = dict(CSV_OPTIONAL_DEFAULTS)
    o["project_root"] = proj
    _mode_raw = require_cell("which_original_periods.mode")
    o["mode"] = str(_mode_raw).strip().lower()
    o["which_original_periods.mode"] = o["mode"]

    def _reject_bool_scalar(name: str, val) -> None:
        # bool is a subclass of int — int(False)==0 can hide shifted CSV columns
        _nb = getattr(np, "bool_", ())
        if isinstance(val, bool) or (_nb and isinstance(val, _nb)):
            raise ValueError(
                f"CSV row task_id={task_id}: column {name!r} is boolean {val!r}. "
                f"That usually means columns are shifted (e.g. missing year/typical_periods fields, "
                f"or an extra/missing comma). Expected order: "
                f"mode,year,typical_periods,segment_clusters,use_all_regions,use_full_neighbours,..."
            )

    _y_raw = require_cell("year")
    _reject_bool_scalar("year", _y_raw)
    try:
        o["year"] = int(_y_raw)
    except (ValueError, TypeError) as e:
        raise ValueError(
            f"Invalid year {_y_raw!r} (CSV row task_id={task_id}). Must be an integer."
        ) from e
    if not (1980 <= o["year"] <= 2200):
        raise ValueError(
            f"CSV row task_id={task_id}: year={o['year']} is outside 1980–2200. "
            f"If you meant segment count 250, check that the row still has "
            f"`year` and `typical_periods` right after `mode` "
            f"(e.g. irregular,2018,40,250,...)."
        )

    _tp_raw = require_cell("typical_periods")
    _reject_bool_scalar("typical_periods", _tp_raw)
    try:
        o["typical_periods"] = int(_tp_raw)
    except (ValueError, TypeError) as e:
        raise ValueError(
            f"Invalid typical_periods {_tp_raw!r} (CSV row task_id={task_id}). Must be an integer."
        ) from e
    if o["typical_periods"] < 1:
        raise ValueError(
            f"CSV row task_id={task_id}: typical_periods={o['typical_periods']} must be >= 1."
        )
    seg = get("segment_clusters", None)
    if o["mode"] in ("irregular", "regular_with_fixed_neighbours"):
        if seg in (None, "", np.nan) or (isinstance(seg, float) and np.isnan(seg)) or not str(seg).strip():
            raise ValueError(
                f"segment_clusters is required for mode={o['mode']!r} (CSV task_id={task_id})."
            )
        try:
            o["segment_clusters"] = int(float(seg))
        except (ValueError, TypeError) as e:
            raise ValueError(
                f"Invalid segment_clusters {seg!r} (CSV task_id={task_id})."
            ) from e
    else:
        if seg in (None, "", np.nan) or (isinstance(seg, float) and np.isnan(seg)) or not str(seg).strip():
            o["segment_clusters"] = None
        else:
            try:
                o["segment_clusters"] = int(float(seg))
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Invalid segment_clusters {seg!r} (CSV task_id={task_id})."
                ) from e
    o["hours_per_period"] = 24
    if "simple_formulation" in row.index:
        _sf_raw = get("simple_formulation", True)
        o["simple_formulation"] = _parse_bool(_sf_raw) if csv_cell_meaningful(_sf_raw) else True
    else:
        o["simple_formulation"] = True
    if "full_hydrogen_original_period_hours" in row.index:
        _fho_raw = get("full_hydrogen_original_period_hours", 24)
        if csv_cell_meaningful(_fho_raw):
            o["full_hydrogen_original_period_hours"] = parse_int_field(
                "full_hydrogen_original_period_hours", 24, min_value=1
            )
        else:
            o["full_hydrogen_original_period_hours"] = 24
    else:
        o["full_hydrogen_original_period_hours"] = 24
    if "visualize" in row.index:
        _vz_raw = get("visualize", None)
        o["visualize"] = (
            _parse_bool(_vz_raw) if csv_cell_meaningful(_vz_raw) else optional_default("visualize")
        )
    else:
        o["visualize"] = optional_default("visualize")
    if "solve_38regions" in row.index:
        _s38_raw = get("solve_38regions", None)
        o["solve_38regions"] = (
            _parse_bool(_s38_raw) if csv_cell_meaningful(_s38_raw) else optional_default("solve_38regions")
        )
    else:
        o["solve_38regions"] = optional_default("solve_38regions")
    o["use_all_regions"] = _parse_bool(require_cell("use_all_regions"))
    o["use_full_neighbours"] = _parse_bool(require_cell("use_full_neighbours"))
    o["use_h2_cavern_max"] = True
    o["export_csv"] = False
    o["results_dashboards_only"] = _parse_bool(require_cell("results_dashboards_only"))
    # Gurobi: empty CSV cell → None = do not setParam (library defaults).
    _gm = get("gurobi_method", optional_default("gurobi_method"))
    if csv_cell_meaningful(_gm):
        s = str(_gm).strip().lower()
        if s in ("simplex", "primal"):
            o["gurobi_method"] = 0
        elif s in ("dual",):
            o["gurobi_method"] = 1
        elif s in ("barrier",):
            o["gurobi_method"] = 2
        elif s in ("concurrent",):
            o["gurobi_method"] = 3
        else:
            try:
                o["gurobi_method"] = int(float(_gm))
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Invalid gurobi_method {_gm!r} (CSV task_id={task_id})."
                ) from e
    elif "gurobi_method" in row.index:
        o["gurobi_method"] = None
    _gx = get("gurobi_crossover", optional_default("gurobi_crossover"))
    if csv_cell_meaningful(_gx):
        s = str(_gx).strip().lower()
        if s == "auto":
            o["gurobi_crossover"] = -1
        elif s in ("off", "0"):
            o["gurobi_crossover"] = 0
        elif s in ("on", "1"):
            o["gurobi_crossover"] = 1
        else:
            try:
                o["gurobi_crossover"] = int(float(_gx))
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Invalid gurobi_crossover {_gx!r} (CSV task_id={task_id})."
                ) from e
    elif "gurobi_crossover" in row.index:
        o["gurobi_crossover"] = None
    if "gurobi_mip_gap" in row.index:
        raw_mg = get("gurobi_mip_gap", o.get("gurobi_mip_gap"))
        if csv_cell_meaningful(raw_mg):
            try:
                o["gurobi_mip_gap"] = float(raw_mg)
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Invalid gurobi_mip_gap {raw_mg!r} (CSV task_id={task_id})."
                ) from e
        else:
            o["gurobi_mip_gap"] = None
    if "gurobi_numeric_focus" in row.index:
        raw_nf = get("gurobi_numeric_focus", o.get("gurobi_numeric_focus"))
        if csv_cell_meaningful(raw_nf):
            try:
                o["gurobi_numeric_focus"] = int(float(raw_nf))
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Invalid gurobi_numeric_focus {raw_nf!r} (CSV task_id={task_id})."
                ) from e
        else:
            o["gurobi_numeric_focus"] = None
    if "gurobi_scale_flag" in row.index:
        raw_sf = get("gurobi_scale_flag", o.get("gurobi_scale_flag"))
        if csv_cell_meaningful(raw_sf):
            try:
                o["gurobi_scale_flag"] = int(float(raw_sf))
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Invalid gurobi_scale_flag {raw_sf!r} (CSV task_id={task_id})."
                ) from e
        else:
            o["gurobi_scale_flag"] = None
    if "gurobi_aggregate" in row.index:
        raw_ag = get("gurobi_aggregate", o.get("gurobi_aggregate"))
        if csv_cell_meaningful(raw_ag):
            try:
                o["gurobi_aggregate"] = int(float(raw_ag))
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Invalid gurobi_aggregate {raw_ag!r} (CSV task_id={task_id})."
                ) from e
        else:
            o["gurobi_aggregate"] = None
    if "extra_detailed_metric_comparison" in row.index:
        o["extra_detailed_metric_comparison"] = _parse_bool(
            get("extra_detailed_metric_comparison", o["extra_detailed_metric_comparison"])
        )
    else:
        o["extra_detailed_metric_comparison"] = False
    # Canonical schema fields (all required in run_configs.csv)
    which_typ_alg = require_cell("which_typical_periods.algorithm")
    which_repr_alg = require_cell("which_representation.algorithm")
    o["which_typical_periods.algorithm"] = _normalize_typical_algorithm_token(str(which_typ_alg))
    o["which_representation.algorithm"] = _normalize_representation_algorithm_token(str(which_repr_alg))

    _metric_raw = get("metric_name", None)
    if _metric_raw in (None, "", np.nan) or (isinstance(_metric_raw, float) and np.isnan(_metric_raw)):
        o["metric_name"] = None
    else:
        o["metric_name"] = str(_metric_raw).strip().lower()
    o["metric_param"] = parse_float_field("metric_param", None, allow_none=True)

    apply_derived_config_fields(o, validate_metric=True)

    o["assignment_n_random_restarts"] = parse_int_field(
        "assignment_n_random_restarts", 0, required=True
    )
    o["assignment_n_heuristic_restarts"] = parse_int_field(
        "assignment_n_heuristic_restarts", 0, required=True
    )
    o["assignment_n_passes"] = parse_int_field("assignment_n_passes", 0, required=True)
    if "assignment_random_seed" in row.index:
        o["assignment_random_seed"] = parse_int_field("assignment_random_seed", 42)
    else:
        o["assignment_random_seed"] = 42
    o["assignment_n_passes_2swap"] = parse_int_field("assignment_n_passes_2swap", 0, required=True)
    o["assignment_n_passes_3day"] = parse_int_field("assignment_n_passes_3day", 0, required=True)
    if "use_local_metric" in row.index:
        o["use_local_metric"] = _parse_bool(require_cell("use_local_metric"))
    if "local_window_half" in row.index:
        o["local_window_half"] = parse_int_field("local_window_half", 7, required=True)
    o["local_alpha"] = parse_float_field("local_alpha", 1.0, required=True)
    o["local_beta"] = parse_float_field("local_beta", 1.0, required=True)
    o["local_gamma"] = parse_float_field("local_gamma", 1.0, required=True)
    _uw = get("use_worst_local_superlocal_scores", None)
    if _is_missing(_uw):
        o["use_worst_local_superlocal_scores"] = None
    else:
        _uws = str(_uw).strip().lower()
        if _uws in ("none", "null", "all", "mean"):
            o["use_worst_local_superlocal_scores"] = None
        else:
            o["use_worst_local_superlocal_scores"] = parse_int_field(
                "use_worst_local_superlocal_scores", 1, min_value=1
            )
    o["assignment_randomized_restarts"] = False
    _sm = require_cell("scaling_method")
    from source_code.aggregation.clustering_core import normalize_scaling_method

    try:
        o["scaling_method"] = normalize_scaling_method(str(_sm))
    except ValueError as e:
        raise ValueError(f"Invalid scaling_method {_sm!r} (CSV task_id={task_id}).") from e
    o["regional_connection"] = "full_connectivity"
    o["vres_comparison"] = "same_technology"
    o["estimation_deviation_perc"] = parse_float_field(
        "estimation_deviation_perc", None, allow_none=True
    )
    _mse = require_cell("metric_series_extension")
    from source_code.aggregation.helpers.metric_series_extension import normalize_metric_series_extension

    try:
        o["metric_series_extension"] = normalize_metric_series_extension(str(_mse))
    except ValueError as e:
        raise ValueError(
            f"Invalid metric_series_extension {_mse!r} (CSV task_id={task_id})."
        ) from e
    # Prefix from run setup.
    o["prefix"] = make_output_prefix(
        mode=o["mode"],
        year=o["year"],
        typical_periods=o["typical_periods"],
        algorithm=o["algorithm"],
        segment_clusters=o.get("segment_clusters") if o["mode"] in ("irregular", "regular_with_fixed_neighbours") else None,
        aggregation=o.get("aggregation"),
        assignment_method=o.get("assignment_method"),
        metric=o.get("metric_name"),
        metric_param=o.get("metric_param"),
        origin_typical_periods=o.get("origin_typical_periods"),
        which_typical_periods_algorithm=o.get("which_typical_periods.algorithm"),
        which_representation_algorithm=o.get("which_representation.algorithm"),
        task_id=task_id,
    )
    safe_prefix = re.sub(r"[^\w\-]", "_", o["prefix"])
    if not safe_prefix:
        safe_prefix = f"run_{task_id}"
    # `prefix` already includes `task_id` in the new format.
    o["output_dir"] = os.path.join(out_base, safe_prefix)
    return o


from source_code.aggregation.standalone_tsa_pipeline import main


def execute_options(
    o: dict,
    *,
    config_csv: Optional[str] = None,
    task_id: Optional[int] = None,
) -> None:
    """Execute one run from options loaded via load_options_from_csv."""
    # So run_tsa_array.sh can move logs into the result folder (prefix_task_id)
    if config_csv is not None and task_id is not None and o.get("output_dir"):
        print("ARRAY_OUTPUT_DIR=" + o["output_dir"], flush=True)

    if o.get("mode") == "irregular" and not bool(o.get("simple_formulation", False)):
        print(
            "Note: irregular mode enforces simple storage-capacity formulation; overriding simple_formulation=True.",
            flush=True,
        )
        o["simple_formulation"] = True

    project_root = o["project_root"] or _root
    output_dir = o["output_dir"] or os.path.join(project_root, "Results")
    output_aux_dir = None

    def _common_main_kwargs(*, solve_38regions: bool, output_aux_dir: Optional[str]) -> dict:
        kwargs = {
            "project_root": project_root,
            "visualize": o["visualize"],
            "gurobi_method": o.get("gurobi_method"),
            "gurobi_crossover": o.get("gurobi_crossover"),
            "gurobi_mip_gap": o.get("gurobi_mip_gap"),
            "gurobi_numeric_focus": o.get("gurobi_numeric_focus"),
            "gurobi_scale_flag": o.get("gurobi_scale_flag"),
            "gurobi_aggregate": o.get("gurobi_aggregate"),
            "extra_detailed_metric_comparison": o.get("extra_detailed_metric_comparison", False),
            "represent_by_actual_typical_periods": o.get("represent_by_actual_typical_periods", True),
            "metric": o.get("metric"),
            "metric_param": o.get("metric_param"),
            # Irregular local-search refinement requires this key (see `_required_kw("scaling_method")`).
            "scaling_method": o.get("scaling_method", "full_capacity"),
            "assignment_method": o.get("assignment_method", "greedy"),
            "assignment_n_random_restarts": o.get("assignment_n_random_restarts", 0),
            "assignment_n_heuristic_restarts": o.get("assignment_n_heuristic_restarts", 0),
            "assignment_n_passes": o.get("assignment_n_passes", 20),
            "assignment_n_passes_2swap": o.get("assignment_n_passes_2swap", 0),
            "assignment_n_passes_3day": o.get("assignment_n_passes_3day", 0),
            "assignment_randomized_restarts": o.get("assignment_randomized_restarts", False),
            "use_local_metric": o.get("use_local_metric", True),
            "local_window_half": o.get("local_window_half", 7),
            "local_alpha": o.get("local_alpha", 1.0),
            "local_beta": o.get("local_beta", 1.0),
            "local_gamma": o.get("local_gamma", 1.0),
            "use_worst_local_superlocal_scores": o.get("use_worst_local_superlocal_scores", 5),
            "assignment_random_seed": o.get("assignment_random_seed"),
            "estimation_deviation_perc": o.get("estimation_deviation_perc"),
            "vres_max_capacity_by_name": o.get("vres_max_capacity_by_name"),
            "metric_series_extension": o.get("metric_series_extension", "global_sum"),
            "vres_comparison": o.get("vres_comparison", "same_technology"),
            "regional_connection": o.get("regional_connection", "full_connectivity"),
            "return_representation": True,
            "solve_38regions": solve_38regions,
            "output_aux_dir": output_aux_dir,
            "use_all_regions": o.get("use_all_regions", True),
            "use_full_neighbours": o.get("use_full_neighbours", False),
            "use_h2_cavern_max": o.get("use_h2_cavern_max", True),
            "simple_formulation": bool(o.get("simple_formulation", False)),
            "full_hydrogen_original_period_hours": int(o.get("full_hydrogen_original_period_hours", 24)),
        }
        if o.get("origin_typical_periods") is not None:
            kwargs["origin_typical_periods"] = o["origin_typical_periods"]
        return kwargs

    def _persist_run_info(run_info: dict, aux_dir: Optional[str]) -> None:
        _write_run_info(run_info, aux_dir if aux_dir else o.get("output_dir"))

    def _run_main(
        *,
        mode: str,
        prefix: str,
        clustering_algorithm: str,
        no_typical_periods: int,
        hours_per_period: int,
        n_segment_clusters: int,
        min_segment_hours: Optional[int] = None,
        aggregation: Optional[str] = None,
        solve_38regions: bool,
    ):
        aux_dir = (
            os.path.join(output_dir, "aux")
            if solve_38regions and o.get("results_dashboards_only", True)
            else None
        )
        export_csv_value = False if aux_dir else bool(o.get("export_csv", False))
        kwargs = _common_main_kwargs(solve_38regions=solve_38regions, output_aux_dir=aux_dir)
        if aggregation is not None:
            kwargs["aggregation"] = aggregation
        _, run_info = main(
            year=o["year"],
            mode=mode,
            clustering_algorithm=clustering_algorithm,
            no_typical_periods=no_typical_periods,
            hours_per_period=hours_per_period,
            n_segment_clusters=n_segment_clusters,
            min_segment_hours=min_segment_hours,
            output_dir=output_dir,
            prefix=prefix,
            export_csv=export_csv_value,
            verbose=True,
            **kwargs,
        )
        _persist_run_info(run_info, aux_dir)
        return run_info

    def _run_full_horizon() -> None:
        prefix = o.get("prefix") or make_output_prefix(
            mode=o["mode"],
            year=o["year"],
            typical_periods=1,
            algorithm="k_means",
            segment_clusters=None,
            aggregation=o.get("aggregation"),
            assignment_method=o.get("assignment_method"),
            metric=o.get("metric"),
            metric_param=o.get("metric_param"),
            origin_typical_periods=o.get("origin_typical_periods"),
        )
        aux_dir = os.path.join(output_dir, "aux") if bool(o.get("results_dashboards_only")) else None
        export_csv_batch = False if aux_dir else bool(o.get("export_csv"))
        kwargs = _common_main_kwargs(
            solve_38regions=bool(o["solve_38regions"]),
            output_aux_dir=aux_dir,
        )
        kwargs.update(
            {
                "represent_by_actual_typical_periods": True,
                "metric_series_extension": o.get("metric_series_extension", "global_sum"),
                "assignment_method": "greedy",
                "assignment_n_random_restarts": 0,
                "assignment_n_heuristic_restarts": 0,
                "assignment_n_passes": 1,
                "assignment_n_passes_2swap": 0,
                "assignment_n_passes_3day": 0,
                "assignment_randomized_restarts": False,
                "use_local_metric": False,
                "local_window_half": 0,
                "local_alpha": 1.0,
                "local_beta": 1.0,
                "local_gamma": 1.0,
                "use_worst_local_superlocal_scores": None,
                "estimation_deviation_perc": None,
                "origin_typical_periods": None,
                "aggregation": "medoid",
            }
        )
        _, run_info = main(
            year=o["year"],
            mode="full_horizon",
            clustering_algorithm="k_means",
            no_typical_periods=1,
            hours_per_period=8760,
            n_segment_clusters=1,
            min_segment_hours=int(o.get("min_segment_hours", 24)),
            output_dir=output_dir,
            prefix=prefix,
            export_csv=export_csv_batch,
            verbose=True,
            **kwargs,
        )
        _persist_run_info(run_info, aux_dir)
        print("Done (full_horizon: no aggregation).")

    def _run_regular_modes() -> None:
        prefix = o.get("prefix") or make_output_prefix(
            mode=o["mode"],
            year=o["year"],
            typical_periods=o["typical_periods"],
            algorithm=o["algorithm"],
            segment_clusters=None,
            aggregation=o.get("aggregation"),
            assignment_method=o.get("assignment_method"),
            metric=o.get("metric"),
            metric_param=o.get("metric_param"),
            origin_typical_periods=o.get("origin_typical_periods"),
        )
        n_segment_clusters_fixed = (
            o["segment_clusters"] if o["mode"] == "regular_with_fixed_neighbours" else 365
        )
        _run_main(
            mode=o["mode"],
            prefix=prefix,
            clustering_algorithm=o["algorithm"],
            no_typical_periods=o["typical_periods"],
            hours_per_period=o["hours_per_period"],
            n_segment_clusters=n_segment_clusters_fixed,
            solve_38regions=bool(o["solve_38regions"]),
        )

    def _run_irregular() -> None:
        _run_main(
            mode="irregular",
            prefix=o["prefix"],
            clustering_algorithm=o["algorithm"],
            no_typical_periods=o["typical_periods"],
            hours_per_period=24,
            n_segment_clusters=o["segment_clusters"],
            min_segment_hours=o.get("min_segment_hours", 24),
            aggregation=o.get("aggregation"),
            solve_38regions=bool(o["solve_38regions"]),
        )
        print("Done (irregular TSA).")

    if o["mode"] == "full_horizon":
        _run_full_horizon()
        return

    if o["mode"] in ("regular", "regular_with_fixed_neighbours"):
        _run_regular_modes()
        return

    _run_irregular()

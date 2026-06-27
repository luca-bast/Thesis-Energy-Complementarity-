"""Validate run options before the pipeline starts."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import numpy as np


_ALLOWED_MODES = {"regular", "irregular", "regular_with_fixed_neighbours", "full_horizon"}
_ALLOWED_ALGORITHMS = {"k_means", "k_medoids", "metric_score_based", "none_partition_mean", "hierarchical"}
_ALLOWED_ASSIGNMENT = {"greedy", "local_search"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _required(options: Dict[str, Any], key: str, *, context: str, allow_none: bool = False) -> Any:
    if key not in options:
        raise ValueError(f"{context}: missing required option {key!r}.")
    value = options[key]
    if value is None and not allow_none:
        raise ValueError(f"{context}: required option {key!r} is None.")
    return value


def validate_run_options(options: Dict[str, Any], *, context: str = "run_from_configs") -> None:
    """Validate cross-field constraints for a run options dictionary."""
    mode = str(_required(options, "mode", context=context)).strip()
    _require(mode in _ALLOWED_MODES, f"{context}: invalid mode {mode!r}.")
    if mode == "full_horizon":
        solve_38 = bool(_required(options, "solve_38regions", context=context))
        if solve_38:
            gm = options.get("gurobi_method")
            if gm is not None:
                method = int(gm)
                _require(method in {-1, 0, 1, 2, 3, 4, 5}, f"{context}: invalid gurobi_method {method}.")
            gx = options.get("gurobi_crossover")
            if gx is not None:
                crossover = int(gx)
                _require(crossover in {-1, 0, 1}, f"{context}: invalid gurobi_crossover {crossover}.")
            nf_raw = options.get("gurobi_numeric_focus")
            if nf_raw is not None:
                nf = int(nf_raw)
                _require(-1 <= nf <= 3, f"{context}: gurobi_numeric_focus must be -1..3 (got {nf}).")
            sf_raw = options.get("gurobi_scale_flag")
            if sf_raw is not None:
                sf = int(sf_raw)
                _require(-1 <= sf <= 3, f"{context}: gurobi_scale_flag must be -1..3 (got {sf}).")
            ag_raw = options.get("gurobi_aggregate")
            if ag_raw is not None:
                ag = int(ag_raw)
                _require(ag in {0, 1}, f"{context}: gurobi_aggregate must be 0 or 1 (got {ag}).")
            mg_raw = options.get("gurobi_mip_gap")
            if mg_raw is not None:
                mg = float(mg_raw)
                _require(np.isfinite(mg), f"{context}: gurobi_mip_gap must be finite (got {mg_raw!r}).")
                _require(mg >= 0.0, f"{context}: gurobi_mip_gap must be >= 0 (got {mg}).")
        mse_fh = options.get("metric_series_extension")
        if mse_fh is not None and str(mse_fh).strip():
            from source_code.aggregation.helpers.metric_series_extension import normalize_metric_series_extension

            normalize_metric_series_extension(str(mse_fh))
        return

    algo = str(_required(options, "algorithm", context=context)).strip()
    _require(algo in _ALLOWED_ALGORITHMS, f"{context}: invalid algorithm {algo!r}.")

    typical_periods = int(_required(options, "typical_periods", context=context))
    _require(typical_periods >= 1, f"{context}: typical_periods must be >= 1 (got {typical_periods}).")
    hours_per_period = int(_required(options, "hours_per_period", context=context))
    _require(hours_per_period >= 1, f"{context}: hours_per_period must be >= 1 (got {hours_per_period}).")

    n_segments = options.get("segment_clusters")
    if mode in {"irregular", "regular_with_fixed_neighbours"}:
        _require(n_segments is not None, f"{context}: segment_clusters is required for mode={mode!r}.")
        _require(int(n_segments) >= 1, f"{context}: segment_clusters must be >= 1 (got {n_segments}).")

    assignment = str(_required(options, "assignment_method", context=context)).strip()
    _require(assignment in _ALLOWED_ASSIGNMENT, f"{context}: invalid assignment_method {assignment!r}.")

    metric_name = _required(options, "metric", context=context, allow_none=True)
    metric_param = options.get("metric_param")
    if metric_param is not None:
        _require(metric_name not in (None, ""), f"{context}: metric_param is set but metric is empty.")
    if metric_name == "lp_error":
        _require(metric_param is not None, f"{context}: metric 'lp_error' requires metric_param.")

    solve_38 = bool(_required(options, "solve_38regions", context=context))
    if solve_38:
        gm = options.get("gurobi_method")
        if gm is not None:
            method = int(gm)
            _require(method in {-1, 0, 1, 2, 3, 4, 5}, f"{context}: invalid gurobi_method {method}.")
        gx = options.get("gurobi_crossover")
        if gx is not None:
            crossover = int(gx)
            _require(crossover in {-1, 0, 1}, f"{context}: invalid gurobi_crossover {crossover}.")
        nf_raw = options.get("gurobi_numeric_focus")
        if nf_raw is not None:
            nf = int(nf_raw)
            _require(-1 <= nf <= 3, f"{context}: gurobi_numeric_focus must be -1..3 (got {nf}).")
        sf_raw = options.get("gurobi_scale_flag")
        if sf_raw is not None:
            sf = int(sf_raw)
            _require(-1 <= sf <= 3, f"{context}: gurobi_scale_flag must be -1..3 (got {sf}).")
        ag_raw = options.get("gurobi_aggregate")
        if ag_raw is not None:
            ag = int(ag_raw)
            _require(ag in {0, 1}, f"{context}: gurobi_aggregate must be 0 or 1 (got {ag}).")
        mg_raw = options.get("gurobi_mip_gap")
        if mg_raw is not None:
            mg = float(mg_raw)
            _require(np.isfinite(mg), f"{context}: gurobi_mip_gap must be finite (got {mg_raw!r}).")
            _require(mg >= 0.0, f"{context}: gurobi_mip_gap must be >= 0 (got {mg}).")

    mse = options.get("metric_series_extension")
    if mse is not None and str(mse).strip():
        from source_code.aggregation.helpers.metric_series_extension import normalize_metric_series_extension

        normalize_metric_series_extension(str(mse))

    sm = options.get("scaling_method")
    if sm is not None and str(sm).strip():
        from source_code.aggregation.clustering_core import normalize_scaling_method

        normalize_scaling_method(str(sm))


def validate_gurobi_adapter_inputs(
    *,
    typical_profiles: Iterable[np.ndarray],
    cluster_order: np.ndarray,
    segment_lengths: Optional[Iterable[int]],
    hours_per_period: int,
    irregular_mode: bool,
) -> None:
    """Validate adapter outputs before building the Gurobi model."""
    profiles = [np.asarray(p) for p in typical_profiles]
    _require(len(profiles) > 0, "solver adapter: typical_profiles is empty.")
    _require(np.asarray(cluster_order).size > 0, "solver adapter: cluster_order is empty.")
    _require(hours_per_period >= 1, "solver adapter: hours_per_period must be >= 1.")

    for i, p in enumerate(profiles):
        _require(p.ndim == 2, f"solver adapter: typical_profiles[{i}] must be 2D (got {p.ndim}D).")
        _require(p.shape[0] == hours_per_period, f"solver adapter: profile[{i}] has {p.shape[0]} rows, expected {hours_per_period}.")
        _require(np.all(np.isfinite(p)), f"solver adapter: profile[{i}] contains non-finite values.")

    c = np.asarray(cluster_order)
    _require(np.issubdtype(c.dtype, np.integer), "solver adapter: cluster_order must be integer-typed.")
    _require(int(np.min(c)) >= 0, "solver adapter: cluster_order contains negative labels.")
    _require(int(np.max(c)) < len(profiles), "solver adapter: cluster_order contains out-of-range labels.")

    if irregular_mode:
        _require(segment_lengths is not None, "solver adapter: irregular mode requires segment_lengths.")
        seg = [int(x) for x in segment_lengths]
        _require(len(seg) == len(c), "solver adapter: segment_lengths length must match cluster_order.")
        _require(all(x > 0 for x in seg), "solver adapter: segment_lengths must be > 0.")
    else:
        _require(segment_lengths is None, "solver adapter: regular mode must not pass segment_lengths.")

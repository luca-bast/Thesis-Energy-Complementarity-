"""
Regular (fixed-length) period building: clustering, typical periods, assignment, representation.

Called from `standalone_tsa_pipeline.main` via the public functions re-exported there.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd

from source_code.aggregation.clustering_core import (
    find_typical_periods,
    horizon_balance_weight_context,
    map_periods_to_typical_periods,
    unstack_hourly_to_periods,
)
from source_code.aggregation.helpers._tsam_aggregation_core import aggregate_periods as tsam_aggregate_periods
from source_code.aggregation.helpers.period_build_common import (
    RegularAggregatedResult,
    _effective_assignment_n_restarts,
    _hourly_df_from_vres_demands,
    _require_metric_for_registry,
    normalize_origin_typical_periods,
    period_demands_from_unstacked_block,
    resolve_initial_period,
)
from source_code.aggregation.helpers.metric_series_extension import resolve_wrapped_metric_function

def _metric_fn_for_columns(kwargs: Dict[str, Any], vres_columns: List[str], demand_columns: List[str], context: str):
    mn, mp = _require_metric_for_registry(kwargs, context=context)
    return resolve_wrapped_metric_function(
        mn,
        mp,
        kwargs.get("metric_series_extension"),
        vres_columns,
        demand_columns,
    )

def run_regular_tsa_pipeline(
    time_series: Optional[pd.DataFrame] = None,
    vres: Optional[Mapping[str, Union[pd.DataFrame, pd.Series, np.ndarray]]] = None,
    demands: Optional[Union[pd.DataFrame, pd.Series, np.ndarray]] = None,
    hours_per_period: int = 24,
    no_typical_periods: int = 20,
    clustering_algorithm: str = "k_means",
    vres_columns: Optional[List[str]] = None,
    demand_columns: Optional[List[str]] = None,
    random_state: Optional[int] = 42,
    return_representation: bool = True,
    # metric_score_based options
    vres_comparison: str = "same_technology",
    scaling_method: str = "full_capacity",
    regional_connection: str = "full_connectivity",
    initial_period: Optional[int] = None,
    verbose: bool = False,
    **kwargs: Any,
) -> RegularAggregatedResult:
    """
    Run the full regular (fixed-length period) TSA pipeline.

    Either pass `time_series` (DataFrame with columns = VRES + demand), or
    `vres` and `demands` (then a combined DataFrame is built).

    Clustering algorithms: "k_means", "k_medoids", "hierarchical", "adjacent_periods", "metric_score_based".
    """
    if time_series is None:
        if vres is None or demands is None:
            raise ValueError("Provide either time_series or both vres and demands.")
        time_series = _hourly_df_from_vres_demands(
            vres, demands, vres_columns=vres_columns, demand_columns=demand_columns
        )
        if vres_columns is None:
            vres_columns = time_series.columns[:-1].tolist()
        if demand_columns is None:
            demand_columns = [time_series.columns[-1]]
    else:
        time_series = time_series.copy()
        if vres_columns is None:
            vres_columns = [
                c for c in time_series.columns
                if any(k in c.lower() for k in ["vres", "wind", "pv", "solar", "renewable", "wind ", "pv "])
            ]
            if not vres_columns:
                vres_columns = time_series.columns[:-1].tolist()
        if demand_columns is None:
            demand_columns = [c for c in time_series.columns if "demand" in c.lower() or "load" in c.lower()]
            if not demand_columns:
                demand_columns = [time_series.columns[-1]]

    # tsam-compatible: extend to integer multiple of period length by appending head
    unstacked = unstack_hourly_to_periods(
        time_series, hours_per_period, extend_with_head=True
    )
    N = unstacked.index.get_level_values(0).nunique()
    if no_typical_periods >= N:
        no_typical_periods = N

    origin_typical_periods = normalize_origin_typical_periods(
        kwargs.pop("origin_typical_periods", None)
    )
    if origin_typical_periods is not None:
        if origin_typical_periods not in ("metric_score_based", "k_medoids", "hierarchical", "partition_mean"):
            raise ValueError(
                f"origin_typical_periods must be metric_score_based, k_medoids, hierarchical, or partition_mean; got {origin_typical_periods!r}"
            )
        if origin_typical_periods == "metric_score_based" and kwargs.get("metric_function") is None:
            kwargs["metric_function"] = _metric_fn_for_columns(
                kwargs,
                list(vres_columns or []),
                list(demand_columns or []),
                context="run_regular_tsa_pipeline (origin_typical_periods=metric_score_based)",
            )
        return _regular_tsa_unified(
            unstacked=unstacked,
            time_series=time_series,
            vres_columns=vres_columns,
            demand_columns=demand_columns,
            hours_per_period=hours_per_period,
            no_typical_periods=no_typical_periods,
            origin_typical_periods=origin_typical_periods,
            vres_comparison=vres_comparison,
            scaling_method=scaling_method,
            regional_connection=regional_connection,
            verbose=verbose,
            random_state=random_state,
            return_representation=return_representation,
            **kwargs,
        )

    if clustering_algorithm == "metric_score_based":
        if kwargs.get("metric_function") is None:
            kwargs["metric_function"] = _metric_fn_for_columns(
                kwargs,
                list(vres_columns or []),
                list(demand_columns or []),
                context="run_regular_tsa_pipeline (clustering_algorithm=metric_score_based)",
            )
        return _regular_tsa_metric_score_based(
            unstacked=unstacked,
            time_series=time_series,
            vres_columns=vres_columns,
            demand_columns=demand_columns,
            hours_per_period=hours_per_period,
            no_typical_periods=no_typical_periods,
            initial_period=initial_period,
            vres_comparison=vres_comparison,
            scaling_method=scaling_method,
            regional_connection=regional_connection,
            verbose=verbose,
            return_representation=return_representation,
            extra_detailed_metric_comparison=kwargs.pop("extra_detailed_metric_comparison", False),
            **kwargs,
        )
    if clustering_algorithm in ("k_means", "k_medoids", "hierarchical"):
        return _regular_tsa_tsam_core(
            unstacked=unstacked,
            hours_per_period=hours_per_period,
            no_typical_periods=no_typical_periods,
            cluster_method=clustering_algorithm,
            random_state=random_state,
            return_representation=return_representation,
        )
    raise ValueError(
        f"Unknown clustering_algorithm: {clustering_algorithm!r}. "
        "Use one of: k_means, k_medoids, hierarchical, metric_score_based."
    )


def run_regular_with_fixed_neighbours_tsa_pipeline(
    time_series: Optional[pd.DataFrame] = None,
    vres: Optional[Mapping[str, Union[pd.DataFrame, pd.Series, np.ndarray]]] = None,
    demands: Optional[Union[pd.DataFrame, pd.Series, np.ndarray]] = None,
    hours_per_period: int = 24,
    no_typical_periods: int = 20,
    clustering_algorithm: str = "k_medoids",
    neighbour_cluster_count: int = 100,
    vres_columns: Optional[List[str]] = None,
    demand_columns: Optional[List[str]] = None,
    random_state: Optional[int] = 42,
    return_representation: bool = True,
    # metric_score_based options
    vres_comparison: str = "same_technology",
    scaling_method: str = "full_capacity",
    regional_connection: str = "full_connectivity",
    initial_period: Optional[int] = None,
    verbose: bool = False,
    **kwargs: Any,
) -> RegularAggregatedResult:
    """
    Regular TSA with fixed neighbour clusters.

    Neighbour clustering (segments):
      - Use the same agglomerative-with-neighbour-connectivity logic as irregular TSA to identify
        contiguous groups of days.
      - In the assignment/local-search, all days in the same neighbour group map to the same
        representative typical period.

    Typical selection:
      - Identical to the regular unified path (metric_score_based / k_medoids / hierarchical).
      - origin_typical_periods="partition_mean" is intentionally not supported here (typical periods must be fixed).
    """
    if hours_per_period != 24:
        raise ValueError("regular_with_fixed_neighbours currently supports hours_per_period=24 only")
    if neighbour_cluster_count is None or int(neighbour_cluster_count) < 1:
        raise ValueError("neighbour_cluster_count must be >= 1")

    if time_series is None:
        if vres is None or demands is None:
            raise ValueError("Provide either time_series or both vres and demands.")
        time_series = _hourly_df_from_vres_demands(
            vres, demands, vres_columns=vres_columns, demand_columns=demand_columns
        )
        if vres_columns is None:
            vres_columns = time_series.columns[:-1].tolist()
        if demand_columns is None:
            demand_columns = [time_series.columns[-1]]
    else:
        time_series = time_series.copy()
        if vres_columns is None:
            if demand_columns:
                vres_columns = [c for c in time_series.columns if c not in set(demand_columns)]
            else:
                raise ValueError(
                    "vres_columns is required when passing time_series without explicit demand_columns. "
                    "Auto-detection by arbitrary name tokens is disabled."
                )
        if demand_columns is None:
            demand_columns = [c for c in time_series.columns if "demand" in c.lower() or "load" in c.lower()]
            if not demand_columns:
                demand_columns = [time_series.columns[-1]]

    # tsam-compatible: extend to integer multiple of period length by appending head
    unstacked = unstack_hourly_to_periods(time_series, hours_per_period, extend_with_head=True)
    N = unstacked.index.get_level_values(0).nunique()
    if no_typical_periods >= N:
        no_typical_periods = N

    origin_typical_periods = normalize_origin_typical_periods(
        kwargs.pop("origin_typical_periods", None)
    )

    if origin_typical_periods is None:
        algo = (clustering_algorithm or "").strip().lower()
        if algo == "metric_score_based":
            origin_typical_periods = "metric_score_based"
        elif algo in ("k_medoids", "hierarchical"):
            origin_typical_periods = algo
        else:
            raise ValueError(
                "regular_with_fixed_neighbours requires origin_typical_periods (metric_score_based, k_medoids, hierarchical) "
                "or clustering_algorithm in (metric_score_based, k_medoids, hierarchical)."
            )

    if origin_typical_periods not in ("metric_score_based", "k_medoids", "hierarchical", "partition_mean"):
        raise ValueError(
            f"origin_typical_periods must be metric_score_based, k_medoids, hierarchical, or partition_mean; got {origin_typical_periods!r}"
        )

    if origin_typical_periods == "metric_score_based" and kwargs.get("metric_function") is None:
        kwargs["metric_function"] = _metric_fn_for_columns(
            kwargs,
            list(vres_columns or []),
            list(demand_columns or []),
            context="run_regular_with_fixed_neighbours_tsa_pipeline (metric_score_based origin)",
        )

    periods_data: Dict[int, Dict[str, np.ndarray]] = {}
    demands_data: Dict[int, np.ndarray] = {}
    _ms_ext = kwargs.get("metric_series_extension")
    for period_id in unstacked.index.get_level_values(0).unique():
        block = unstacked.loc[period_id]
        vres_dict: Dict[str, np.ndarray] = {}
        for vname in vres_columns or []:
            if vname in block.columns:
                vres_dict[str(vname)] = block[vname].values
        periods_data[int(period_id)] = vres_dict
        demands_data[int(period_id)] = period_demands_from_unstacked_block(
            block, list(demand_columns or []), _ms_ext
        )

    period_ids_sorted = sorted(periods_data.keys())

    # Neighbour clustering (day-based segments) using irregular's hierarchical logic.
    from source_code.aggregation.helpers.variable_length_periods import hierarchical_clustering_to_segments

    hourly_for_neigh = pd.DataFrame(
        unstacked.sort_index().values,
        columns=unstacked.columns.tolist(),
    )
    _, segment_lengths, _, hourly_labels = hierarchical_clustering_to_segments(
        hourly_for_neigh,
        n_clusters=int(neighbour_cluster_count),
        circular=True,
        feature_columns=None,
        linkage="ward",
        min_segment_hours=24,
    )

    neighbour_clusters_days: List[List[int]] = [[] for _ in range(len(segment_lengths))]
    for d in range(N):
        seg_id = int(hourly_labels[d * hours_per_period])
        neighbour_clusters_days[seg_id].append(d)
    neighbour_clusters_days = [c for c in neighbour_clusters_days if c]

    origin_kw = dict(
        kwargs,
        vres_comparison=vres_comparison,
        scaling_method=scaling_method,
        regional_connection=regional_connection,
        verbose=verbose,
        initial_period=resolve_initial_period(
            initial_period,
            year=kwargs.get("year"),
            context="regular_with_fixed_neighbours",
        ),
        layout_vres_columns=list(vres_columns or []),
        layout_demand_columns=list(demand_columns or []),
    )

    if origin_typical_periods == "partition_mean":
        # For partition-mean typicals, we don't preselect fixed typical period IDs.
        # Instead, we initialize the day->cluster assignment using k-means (as in regular partition-mean).
        # Then local search moves neighbour clusters while keeping the fixed-neighbour constraint.
        candidates = np.array([unstacked.loc[pid].values.ravel() for pid in period_ids_sorted], dtype=np.float64)
        _, _, initial_assignment_origin = tsam_aggregate_periods(
            candidates,
            n_clusters=no_typical_periods,
            n_iter=100,
            cluster_method="k_means",
            random_state=random_state,
        )

        kwargs_build = {k: v for k, v in kwargs.items() if k != "metric_function"}
        return _build_regular_tsa_result_from_fixed_neighbours_partition_mean_assignment(
            periods_data=periods_data,
            demands_data=demands_data,
            period_ids_sorted=period_ids_sorted,
            unstacked=unstacked,
            vres_columns=vres_columns or [],
            demand_columns=demand_columns or [],
            hours_per_period=hours_per_period,
            neighbour_clusters=neighbour_clusters_days,
            initial_assignment_origin=initial_assignment_origin,
            no_typical_periods=no_typical_periods,
            scaling_method=scaling_method,
            regional_connection=regional_connection,
            verbose=verbose,
            **kwargs_build,
        )

    typical_periods_list, cluster_order_origin = _get_typical_period_ids_from_origin(
        origin_typical_periods,
        unstacked,
        periods_data,
        demands_data,
        no_typical_periods,
        random_state,
        **origin_kw,
    )

    kwargs_build = {k: v for k, v in kwargs.items() if k != "metric_function"}
    return _build_regular_tsa_result_from_fixed_neighbours_assignment(
        periods_data=periods_data,
        demands_data=demands_data,
        period_ids_sorted=period_ids_sorted,
        typical_periods_list=typical_periods_list,
        unstacked=unstacked,
        vres_columns=vres_columns or [],
        demand_columns=demand_columns or [],
        hours_per_period=hours_per_period,
        neighbour_clusters=neighbour_clusters_days,
        initial_assignment_origin=cluster_order_origin,
        scaling_method=scaling_method,
        regional_connection=regional_connection,
        verbose=verbose,
        **kwargs_build,
    )


def _get_typical_period_ids_from_origin(
    origin: str,
    unstacked: pd.DataFrame,
    periods_data: Dict[int, Any],
    demands_data: Dict[int, np.ndarray],
    no_typical_periods: int,
    random_state: Optional[int],
    **kwargs: Any,
) -> Tuple[List[int], Optional[np.ndarray]]:
    """
    Get K typical period IDs (actual day indices) from the chosen origin.
    origin: "metric_score_based" | "k_medoids" | "hierarchical".
    Returns (typical_period_ids, cluster_order). cluster_order is None for
    metric_score_based or when no clustering; for k_medoids/hierarchical it is
    length-N array (period index in period_ids_sorted order -> cluster 0..K-1).
    """
    period_ids_sorted = sorted(periods_data.keys())
    N = len(period_ids_sorted)
    if no_typical_periods >= N:
        return period_ids_sorted, None
    if origin == "metric_score_based":
        metric_function = kwargs.get("metric_function")
        if metric_function is None:
            layout_v = kwargs.get("layout_vres_columns") or list(
                periods_data[period_ids_sorted[0]].keys()
            )
            layout_d = kwargs.get("layout_demand_columns") or ["demand"]
            metric_function = _metric_fn_for_columns(
                kwargs,
                list(layout_v),
                list(layout_d),
                context="_get_typical_period_ids_from_origin (metric_score_based)",
            )
        if "initial_period" not in kwargs:
            raise ValueError("Missing required setting: initial_period (metric_score_based origin).")
        if "vres_comparison" not in kwargs:
            raise ValueError("Missing required setting: vres_comparison.")
        if "scaling_method" not in kwargs:
            raise ValueError("Missing required setting: scaling_method.")
        if "regional_connection" not in kwargs:
            raise ValueError("Missing required setting: regional_connection.")
        if "verbose" not in kwargs:
            raise ValueError("Missing required setting: verbose.")
        if "extra_detailed_metric_comparison" not in kwargs:
            raise ValueError("Missing required setting: extra_detailed_metric_comparison.")
        typical_periods_list = find_typical_periods(
            periods_data=periods_data,
            demands_data=demands_data,
            metric_function=metric_function,
            no_typical_periods=no_typical_periods,
            initial_period=kwargs["initial_period"],
            vres_comparison=kwargs["vres_comparison"],
            scaling_method=kwargs["scaling_method"],
            regional_connection=kwargs["regional_connection"],
            verbose=bool(kwargs["verbose"]),
            extra_detailed_metric_comparison=bool(kwargs["extra_detailed_metric_comparison"]),
        )
        return typical_periods_list, None
    if origin in ("k_medoids", "hierarchical"):
        period_ids = period_ids_sorted
        candidates = np.array([unstacked.loc[pid].values.ravel() for pid in period_ids])
        _centers, cluster_center_indices, cluster_order = tsam_aggregate_periods(
            candidates,
            n_clusters=no_typical_periods,
            n_iter=100,
            cluster_method=origin,
            random_state=random_state,
        )
        typical_period_ids = [int(period_ids[i]) for i in cluster_center_indices]
        return typical_period_ids, cluster_order
    raise ValueError(
        f"origin_typical_periods must be metric_score_based, k_medoids, or hierarchical; got {origin!r}"
    )


def _build_regular_tsa_result_from_assignment(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    period_ids_sorted: List[int],
    typical_periods_list: List[int],
    unstacked: pd.DataFrame,
    vres_columns: List[str],
    demand_columns: List[str],
    hours_per_period: int,
    metric_function: Any,
    vres_comparison: str,
    scaling_method: str,
    regional_connection: str,
    verbose: bool,
    **kwargs: Any,
) -> RegularAggregatedResult:
    """
    Run assignment (greedy / local_search) and build RegularAggregatedResult.
    Used by _regular_tsa_metric_score_based and _regular_tsa_unified.
    """
    def _required_kw(name: str) -> Any:
        if name not in kwargs:
            raise ValueError(f"_build_regular_tsa_result_from_assignment: missing required kwarg {name!r}.")
        return kwargs[name]

    assignment_method_raw = _required_kw("assignment_method")
    if assignment_method_raw is None or not str(assignment_method_raw).strip():
        raise ValueError("assignment_method is required; no fallback default is allowed.")
    assignment_method = str(assignment_method_raw).strip().lower()
    if assignment_method == "local_search":
        metric_name, metric_param = _require_metric_for_registry(
            kwargs, context="_build_regular_tsa_result_from_assignment (local_search)"
        )
    else:
        m = kwargs.get("metric")
        metric_name = str(m).strip().lower() if m is not None and str(m).strip() else ""
        metric_param = kwargs.get("metric_param")

    if assignment_method == "local_search":
        from source_code.aggregation.helpers.local_search_assignment import run_local_search_assignment
        n_rand = int(_required_kw("assignment_n_random_restarts"))
        n_heur = int(_required_kw("assignment_n_heuristic_restarts"))
        initial_assign = kwargs.get("initial_assignment_origin")
        assignment_initial = "from_k_m" if initial_assign is not None else "random"
        randomized_restarts = bool(_required_kw("assignment_randomized_restarts"))
        n_restarts_eff = _effective_assignment_n_restarts(kwargs)
        randomize_day_order = True
        t0 = time.perf_counter()
        with horizon_balance_weight_context(
            scaling_method, periods_data, demands_data, list(vres_columns)
        ):
            mapping, _, ls_info = run_local_search_assignment(
                periods_data=periods_data,
                demands_data=demands_data,
                original_period_ids=period_ids_sorted,
                typical_period_indices=typical_periods_list,
                vres_names=vres_columns,
                scaling_method=scaling_method,
                vres_scales=None,
                metric_name=metric_name,
                metric_param=metric_param,
                initial_solution=assignment_initial,
                initial_assignment=initial_assign,
                n_passes=int(_required_kw("assignment_n_passes")),
                n_passes_2swap=int(_required_kw("assignment_n_passes_2swap")),
                n_passes_3day=int(_required_kw("assignment_n_passes_3day")),
                use_local_metric=bool(_required_kw("use_local_metric")),
                local_window_half=int(_required_kw("local_window_half")),
                local_alpha=float(_required_kw("local_alpha")),
                local_beta=float(_required_kw("local_beta")),
                local_gamma=float(_required_kw("local_gamma")),
                use_worst_local_superlocal_scores=kwargs.get("use_worst_local_superlocal_scores", None),
                random_seed=int(_required_kw("assignment_random_seed")),
                verbose=verbose,
                randomized_restarts=randomized_restarts,
                n_restarts=n_restarts_eff,
                n_random_restarts=n_rand,
                n_heuristic_restarts=n_heur,
                randomize_day_order=randomize_day_order,
                estimation_deviation_perc=_required_kw("estimation_deviation_perc"),
                vres_max_capacity_by_name=kwargs.get("vres_max_capacity_by_name"),
                metric_series_extension=kwargs.get("metric_series_extension"),
                demand_columns_for_metric=list(demand_columns),
            )
        elapsed_s = time.perf_counter() - t0
        # local-search timing is stored in JSON metadata
        for tid in typical_periods_list:
            mapping[tid] = tid
    elif assignment_method == "greedy":
        mapping = map_periods_to_typical_periods(
            periods_data=periods_data,
            demands_data=demands_data,
            typical_periods=typical_periods_list,
            metric_function=metric_function,
            vres_comparison=vres_comparison,
            scaling_method=scaling_method,
            regional_connection=regional_connection,
            verbose=verbose,
        )
        for tid in typical_periods_list:
            mapping[tid] = tid
    else:
        raise ValueError(
            f"Unknown assignment_method={assignment_method!r}. Allowed: greedy, local_search."
        )

    cluster_order = np.array([typical_periods_list.index(mapping[pid]) for pid in period_ids_sorted], dtype=int)
    occurrence_counts = [sum(1 for pid in period_ids_sorted if mapping[pid] == tp) for tp in typical_periods_list]
    typical_profiles = [unstacked.loc[tp].values for tp in typical_periods_list]
    cols = unstacked.columns.tolist()
    result = RegularAggregatedResult(
        typical_periods=typical_profiles,
        period_occurrences=occurrence_counts,
        cluster_order=cluster_order,
        typical_period_ids=typical_periods_list,
        hours_per_period=hours_per_period,
        column_names=cols,
    )
    if assignment_method == "local_search":
        # Persist local search diagnostics into run_record.json.
        result.local_search_info = dict(ls_info) if isinstance(ls_info, dict) else ls_info
    if "return_representation" not in kwargs:
        raise ValueError("Missing required setting: return_representation.")
    if bool(kwargs["return_representation"]):
        rep = _build_copy_paste_representation(
            period_ids_sorted=period_ids_sorted,
            typical_period_ids=typical_periods_list,
            cluster_order=cluster_order,
            hours_per_period=hours_per_period,
        )
        result.representation = rep
        # representation is stored in result metadata (JSON)
    return result


def _build_regular_tsa_result_from_fixed_neighbours_local_search(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    period_ids_sorted: List[int],
    unstacked: pd.DataFrame,
    vres_columns: List[str],
    demand_columns: List[str],
    hours_per_period: int,
    neighbour_clusters: List[List[int]],
    initial_assignment_origin: Optional[np.ndarray],
    partition_mean_only: bool,
    typical_periods_list: Optional[List[int]],
    no_typical_periods: Optional[int],
    scaling_method: str,
    regional_connection: str,
    verbose: bool,
    **kwargs: Any,
) -> RegularAggregatedResult:
    """Shared builder for regular_with_fixed_neighbours local-search variants."""
    from source_code.aggregation.helpers.local_search_assignment import (
        run_local_search_assignment_fixed_neighbours,
        run_local_search_assignment_fixed_neighbours_partition_mean,
    )

    metric_name, metric_param = _require_metric_for_registry(
        kwargs,
        context=(
            "_build_regular_tsa_result_from_fixed_neighbours_local_search(partition_mean)"
            if partition_mean_only
            else "_build_regular_tsa_result_from_fixed_neighbours_local_search(medoid)"
        ),
    )
    assignment_method_raw = kwargs.get("assignment_method")
    if assignment_method_raw is None or not str(assignment_method_raw).strip():
        raise ValueError("Missing required setting: assignment_method.")
    assignment_method = str(assignment_method_raw).strip().lower()

    if assignment_method != "local_search":
        raise ValueError(
            "regular_with_fixed_neighbours currently supports assignment_method='local_search' only"
        )

    n_rand = int(kwargs.get("assignment_n_random_restarts", 0))
    n_heur = int(kwargs.get("assignment_n_heuristic_restarts", 0))
    initial_assignment_for_call = initial_assignment_origin
    randomized_restarts = kwargs.get("assignment_randomized_restarts", False)
    n_restarts_eff = _effective_assignment_n_restarts(kwargs)
    randomize_cluster_order = True

    t0 = time.perf_counter()
    common_call_kwargs: Dict[str, Any] = dict(
        periods_data=periods_data,
        demands_data=demands_data,
        original_period_ids=period_ids_sorted,
        vres_names=vres_columns,
        neighbour_clusters=neighbour_clusters,
        scaling_method=scaling_method,
        vres_scales=None,
        metric_name=metric_name,
        metric_param=metric_param,
        initial_solution=(
            "from_k_m" if initial_assignment_for_call is not None else "random"
        ),
        initial_assignment=initial_assignment_for_call,
        n_passes=kwargs.get("assignment_n_passes", 20),
        use_local_metric=kwargs.get("use_local_metric", True),
        local_window_half=kwargs.get("local_window_half", 7),
        local_alpha=kwargs.get("local_alpha", 1.0),
        local_beta=kwargs.get("local_beta", 1.0),
        local_gamma=kwargs.get("local_gamma", 1.0),
        use_worst_local_superlocal_scores=kwargs.get("use_worst_local_superlocal_scores", None),
        random_seed=kwargs.get("assignment_random_seed"),
        verbose=verbose,
        randomized_restarts=randomized_restarts,
        n_restarts=n_restarts_eff,
        n_random_restarts=n_rand,
        n_heuristic_restarts=n_heur,
        randomize_cluster_order=randomize_cluster_order,
        metric_series_extension=kwargs.get("metric_series_extension"),
        demand_columns_for_metric=list(demand_columns or []),
    )
    if partition_mean_only:
        if no_typical_periods is None:
            raise ValueError("Missing required setting: no_typical_periods for partition_mean_only mode.")
        mapping, _, info = run_local_search_assignment_fixed_neighbours_partition_mean(
            no_typical_periods=int(no_typical_periods),
            **common_call_kwargs,
        )
    else:
        if not typical_periods_list:
            raise ValueError("Missing required setting: typical_periods_list for medoid fixed-neighbours mode.")
        mapping, _, info = run_local_search_assignment_fixed_neighbours(
            typical_period_indices=typical_periods_list,
            estimation_deviation_perc=kwargs.get("estimation_deviation_perc"),
            vres_max_capacity_by_name=kwargs.get("vres_max_capacity_by_name"),
            **common_call_kwargs,
        )
    elapsed_s = time.perf_counter() - t0
    if verbose:
        label = "fixed_neighbours partition_mean" if partition_mean_only else "fixed_neighbours_assignment"
        # local-search timing is stored in JSON metadata

    if not mapping:
        msg = "Fixed-neighbours partition_mean local search returned empty mapping" if partition_mean_only else "Fixed-neighbours local search returned empty mapping"
        raise RuntimeError(f"{msg}. info={info}")

    cols = unstacked.columns.tolist()
    if partition_mean_only:
        cluster_order = np.asarray(info.get("cluster_order", []), dtype=int)
        if cluster_order.size == 0:
            cluster_order = np.asarray([mapping[int(pid)] for pid in period_ids_sorted], dtype=int)
        if cluster_order.size != len(period_ids_sorted):
            raise RuntimeError(
                "Fixed-neighbours partition_mean: cluster_order length "
                f"({cluster_order.size}) does not match number of periods ({len(period_ids_sorted)}); "
                f"info keys={list(info.keys())}"
            )
        K = int(max(cluster_order) + 1) if cluster_order.size else int(no_typical_periods or 0)
        period_occurrences = np.bincount(cluster_order, minlength=K).tolist()
        typical_profiles: List[np.ndarray] = []
        for k in range(K):
            idx_in_sorted = np.where(cluster_order == k)[0]
            if len(idx_in_sorted) == 0:
                typical_profiles.append(np.zeros((hours_per_period, len(cols))))
                continue
            period_ids_k = [period_ids_sorted[i] for i in idx_in_sorted]
            blocks = [unstacked.loc[pid].values for pid in period_ids_k]
            typical_profiles.append(np.mean(blocks, axis=0))
        result = RegularAggregatedResult(
            typical_periods=typical_profiles,
            period_occurrences=period_occurrences,
            cluster_order=cluster_order,
            typical_period_ids=list(range(K)),
            hours_per_period=hours_per_period,
            column_names=cols,
            partition_mean_only=True,
        )
        if bool(kwargs.get("return_representation", False)):
            typical_by_cluster: List[int] = []
            for k in range(K):
                idx = np.where(cluster_order == k)[0]
                typical_by_cluster.append(
                    int(period_ids_sorted[int(idx[0])]) if len(idx) else int(period_ids_sorted[0])
                )
            rep = _build_copy_paste_representation(
                period_ids_sorted=period_ids_sorted,
                typical_period_ids=typical_by_cluster,
                cluster_order=cluster_order,
                hours_per_period=hours_per_period,
            )
            rep["note"] = "fixed_neighbours partition_mean: typical_period_ids chosen as first original period per typical cluster; typical profiles are cluster means."
            result.representation = rep
            # representation is stored in result metadata (JSON)
        result.local_search_info = dict(info) if isinstance(info, dict) else info
        return result

    if not typical_periods_list:
        raise ValueError("typical_periods_list is required when partition_mean_only=False.")
    cluster_order = np.array([typical_periods_list.index(mapping[int(pid)]) for pid in period_ids_sorted], dtype=int)
    occurrence_counts = [sum(1 for pid in period_ids_sorted if mapping[int(pid)] == tp) for tp in typical_periods_list]
    typical_profiles = [unstacked.loc[tp].values for tp in typical_periods_list]
    result = RegularAggregatedResult(
        typical_periods=typical_profiles,
        period_occurrences=occurrence_counts,
        cluster_order=cluster_order,
        typical_period_ids=typical_periods_list,
        hours_per_period=hours_per_period,
        column_names=cols,
    )
    if bool(kwargs.get("return_representation", False)):
        rep = _build_copy_paste_representation(
            period_ids_sorted=period_ids_sorted,
            typical_period_ids=typical_periods_list,
            cluster_order=cluster_order,
            hours_per_period=hours_per_period,
        )
        result.representation = rep
        # representation is stored in result metadata (JSON)
    # Persist local search diagnostics into run_record.json.
    if "info" in locals():
        result.local_search_info = dict(info) if isinstance(info, dict) else info
    return result


def _build_regular_tsa_result_from_fixed_neighbours_assignment(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    period_ids_sorted: List[int],
    typical_periods_list: List[int],
    unstacked: pd.DataFrame,
    vres_columns: List[str],
    demand_columns: List[str],
    hours_per_period: int,
    neighbour_clusters: List[List[int]],
    initial_assignment_origin: Optional[np.ndarray],
    scaling_method: str,
    regional_connection: str,
    verbose: bool,
    **kwargs: Any,
) -> RegularAggregatedResult:
    """Backwards-compatible wrapper for fixed-neighbours + medoid-typical profiles."""
    return _build_regular_tsa_result_from_fixed_neighbours_local_search(
        periods_data=periods_data,
        demands_data=demands_data,
        period_ids_sorted=period_ids_sorted,
        unstacked=unstacked,
        vres_columns=vres_columns,
        demand_columns=demand_columns,
        hours_per_period=hours_per_period,
        neighbour_clusters=neighbour_clusters,
        initial_assignment_origin=initial_assignment_origin,
        partition_mean_only=False,
        typical_periods_list=typical_periods_list,
        no_typical_periods=None,
        scaling_method=scaling_method,
        regional_connection=regional_connection,
        verbose=verbose,
        **kwargs,
    )


def _build_regular_tsa_result_from_fixed_neighbours_partition_mean_assignment(
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    period_ids_sorted: List[int],
    unstacked: pd.DataFrame,
    vres_columns: List[str],
    demand_columns: List[str],
    hours_per_period: int,
    neighbour_clusters: List[List[int]],
    initial_assignment_origin: Optional[np.ndarray],
    no_typical_periods: int,
    scaling_method: str,
    regional_connection: str,
    verbose: bool,
    **kwargs: Any,
) -> RegularAggregatedResult:
    """Backwards-compatible wrapper for fixed-neighbours + partition-mean profiles."""
    return _build_regular_tsa_result_from_fixed_neighbours_local_search(
        periods_data=periods_data,
        demands_data=demands_data,
        period_ids_sorted=period_ids_sorted,
        unstacked=unstacked,
        vres_columns=vres_columns,
        demand_columns=demand_columns,
        hours_per_period=hours_per_period,
        neighbour_clusters=neighbour_clusters,
        initial_assignment_origin=initial_assignment_origin,
        partition_mean_only=True,
        typical_periods_list=None,
        no_typical_periods=no_typical_periods,
        scaling_method=scaling_method,
        regional_connection=regional_connection,
        verbose=verbose,
        **kwargs,
    )


def _regular_tsa_partition_mean(
    unstacked: pd.DataFrame,
    periods_data: Dict[int, Dict[str, np.ndarray]],
    demands_data: Dict[int, np.ndarray],
    period_ids_sorted: List[int],
    vres_columns: List[str],
    demand_columns: List[str],
    hours_per_period: int,
    no_typical_periods: int,
    verbose: bool,
    **kwargs: Any,
) -> RegularAggregatedResult:
    """
    Run local search with given_typical_periods=False (typical = mean over partition),
    then build result from returned cluster_order and compute typical_profiles as mean per partition.
    n_heuristic_restarts use k-means partition as initial; n_random_restarts use random initial.
    """
    from source_code.aggregation.helpers.local_search_assignment import run_local_search_assignment

    n_rand = int(kwargs.get("assignment_n_random_restarts", 0))
    n_heur = int(kwargs.get("assignment_n_heuristic_restarts", 0))
    need_kmeans_seed = n_heur > 0 or (n_rand == 0 and n_heur == 0)
    initial_assignment = None
    if need_kmeans_seed:
        candidates = np.array([unstacked.loc[pid].values.ravel() for pid in period_ids_sorted])
        _, _, initial_assignment = tsam_aggregate_periods(
            candidates,
            n_clusters=no_typical_periods,
            n_iter=100,
            cluster_method="k_means",
            random_state=kwargs.get("assignment_random_seed"),
        )
    initial_solution = "from_k_m" if initial_assignment is not None else "random"

    t0 = time.perf_counter()
    mapping, _, info = run_local_search_assignment(
        periods_data=periods_data,
        demands_data=demands_data,
        original_period_ids=period_ids_sorted,
        vres_names=vres_columns,
        typical_period_indices=None,
        scaling_method=kwargs.get("scaling_method", "full_capacity"),
        vres_scales=None,
        metric_name=_require_metric_for_registry(
            kwargs, context="_regular_tsa_partition_mean (local_search)"
        )[0],
        metric_param=kwargs.get("metric_param"),
        initial_solution=initial_solution,
        initial_assignment=initial_assignment,
        n_passes=kwargs.get("assignment_n_passes", 20),
        n_passes_2swap=kwargs.get("assignment_n_passes_2swap", 0),
        n_passes_3day=kwargs.get("assignment_n_passes_3day", 0),
        use_local_metric=kwargs.get("use_local_metric", True),
        local_window_half=kwargs.get("local_window_half", 7),
        local_alpha=kwargs.get("local_alpha", 1.0),
        local_beta=kwargs.get("local_beta", 1.0),
        local_gamma=kwargs.get("local_gamma", 1.0),
        use_worst_local_superlocal_scores=kwargs.get("use_worst_local_superlocal_scores", None),
        random_seed=kwargs.get("assignment_random_seed"),
        verbose=verbose,
        randomized_restarts=kwargs.get("assignment_randomized_restarts", False),
        n_restarts=_effective_assignment_n_restarts(kwargs),
        n_random_restarts=n_rand,
        n_heuristic_restarts=n_heur,
        given_typical_periods=False,
        no_typical_periods=no_typical_periods,
        metric_series_extension=kwargs.get("metric_series_extension"),
        demand_columns_for_metric=list(demand_columns),
    )
    elapsed_s = time.perf_counter() - t0
    # local-search timing is stored in JSON metadata
    if "error" in info:
        raise RuntimeError(
            f"Local search (partition-mean) failed: {info['error']}"
        )
    if "cluster_order" not in info:
        raise RuntimeError(
            "Local search (partition-mean) did not return cluster_order."
        )
    cluster_order = np.asarray(info["cluster_order"], dtype=int)
    typical_period_ids = info.get("typical_period_ids")
    if typical_period_ids is None:
        typical_period_ids = list(np.unique(cluster_order))
    K = int(np.max(cluster_order)) + 1
    period_occurrences = np.bincount(cluster_order, minlength=K).tolist()
    cols = unstacked.columns.tolist()
    typical_profiles = []
    for k in range(K):
        mask = cluster_order == k
        idx_in_sorted = np.where(mask)[0]
        if len(idx_in_sorted) == 0:
            typical_profiles.append(np.zeros((hours_per_period, len(cols))))
            continue
        period_ids_k = [period_ids_sorted[i] for i in idx_in_sorted]
        blocks = [unstacked.loc[pid].values for pid in period_ids_k]
        typical_profiles.append(np.mean(blocks, axis=0))
    result = RegularAggregatedResult(
        typical_periods=typical_profiles,
        period_occurrences=period_occurrences,
        cluster_order=cluster_order,
        typical_period_ids=typical_period_ids,
        hours_per_period=hours_per_period,
        column_names=cols,
        partition_mean_only=True,
    )
    # Persist local search diagnostics into run_record.json.
    result.local_search_info = dict(info) if isinstance(info, dict) else info
    if bool(kwargs.get("return_representation", False)):
        # For partition_mean, typical_period_ids may be cluster labels; pick one actual original period ID per cluster.
        typical_by_cluster: List[int] = []
        for k in range(K):
            idx = np.where(cluster_order == k)[0]
            typical_by_cluster.append(int(period_ids_sorted[int(idx[0])]) if len(idx) else int(period_ids_sorted[0]))
        rep = _build_copy_paste_representation(
            period_ids_sorted=period_ids_sorted,
            typical_period_ids=typical_by_cluster,
            cluster_order=cluster_order,
            hours_per_period=hours_per_period,
        )
        rep["note"] = "partition_mean: typical_period_ids are chosen as first original period per cluster; typical profiles are cluster means."
        result.representation = rep
        # representation is stored in result metadata (JSON)
    return result


def _regular_tsa_unified(
    unstacked: pd.DataFrame,
    time_series: pd.DataFrame,
    vres_columns: List[str],
    demand_columns: List[str],
    hours_per_period: int,
    no_typical_periods: int,
    origin_typical_periods: str,
    vres_comparison: str,
    scaling_method: str,
    regional_connection: str,
    verbose: bool,
    random_state: Optional[int],
    **kwargs: Any,
) -> RegularAggregatedResult:
    """
    Unified path: get K typical period IDs from origin (metric_score_based / k_medoids /
    hierarchical / partition_mean), then run assignment and build result.
    """
    periods_data: Dict[int, Dict[str, np.ndarray]] = {}
    demands_data: Dict[int, np.ndarray] = {}
    _ms_ext = kwargs.get("metric_series_extension")
    for period_id in unstacked.index.get_level_values(0).unique():
        block = unstacked.loc[period_id]
        vres_dict = {}
        for vname in vres_columns:
            if vname in block.columns:
                vres_dict[vname] = block[vname].values
        periods_data[int(period_id)] = vres_dict
        demands_data[int(period_id)] = period_demands_from_unstacked_block(
            block, list(demand_columns), _ms_ext
        )

    period_ids_sorted = sorted(periods_data.keys())
    if origin_typical_periods == "partition_mean":
        return _regular_tsa_partition_mean(
            unstacked=unstacked,
            periods_data=periods_data,
            demands_data=demands_data,
            period_ids_sorted=period_ids_sorted,
            vres_columns=vres_columns,
            demand_columns=demand_columns,
            hours_per_period=hours_per_period,
            no_typical_periods=no_typical_periods,
            verbose=verbose,
            **kwargs,
        )

    origin_kw = dict(
        kwargs,
        vres_comparison=vres_comparison,
        scaling_method=scaling_method,
        regional_connection=regional_connection,
        verbose=verbose,
        layout_vres_columns=list(vres_columns),
        layout_demand_columns=list(demand_columns),
    )
    if origin_typical_periods == "metric_score_based":
        origin_kw["initial_period"] = resolve_initial_period(
            kwargs.get("initial_period"),
            year=kwargs.get("year"),
            context="_regular_tsa_unified",
        )
    if origin_typical_periods == "metric_score_based" and origin_kw.get("metric_function") is None:
        origin_kw["metric_function"] = _metric_fn_for_columns(
            origin_kw,
            list(vres_columns),
            list(demand_columns),
            context="_regular_tsa_unified (metric_score_based origin)",
        )
    typical_periods_list, cluster_order_origin = _get_typical_period_ids_from_origin(
        origin_typical_periods,
        unstacked,
        periods_data,
        demands_data,
        no_typical_periods,
        random_state,
        **origin_kw,
    )
    metric_function = origin_kw.get("metric_function")
    if metric_function is None:
        metric_function = _metric_fn_for_columns(
            kwargs,
            list(vres_columns),
            list(demand_columns),
            context="_regular_tsa_unified (assignment metric_function)",
        )
    kwargs_build = {k: v for k, v in kwargs.items() if k != "metric_function"}
    initial_assign = cluster_order_origin  # pass when available so heuristic restarts can use k-medoids init
    return _build_regular_tsa_result_from_assignment(
        periods_data=periods_data,
        demands_data=demands_data,
        period_ids_sorted=period_ids_sorted,
        typical_periods_list=typical_periods_list,
        unstacked=unstacked,
        vres_columns=vres_columns,
        demand_columns=demand_columns,
        hours_per_period=hours_per_period,
        metric_function=metric_function,
        vres_comparison=vres_comparison,
        scaling_method=scaling_method,
        regional_connection=regional_connection,
        verbose=verbose,
        initial_assignment_origin=initial_assign,
        **kwargs_build,
    )


def _regular_tsa_tsam_core(
    unstacked: pd.DataFrame,
    hours_per_period: int,
    no_typical_periods: int,
    cluster_method: str,
    random_state: Optional[int],
    return_representation: bool = False,
) -> RegularAggregatedResult:
    """
    Regular TSA using tsam-derived aggregate_periods (same logic as
    tsam.periodAggregation.aggregatePeriods and representations).
    Produces period_occurrences: (cluster_order == tp).sum() per typical period.
    """
    period_ids = unstacked.index.get_level_values(0).unique().tolist()
    N = len(period_ids)
    n_cols = unstacked.shape[1]
    # Candidates matrix as in tsam: one row per period, flattened (timeStepsPerPeriod * n_columns)
    candidates = np.array([unstacked.loc[pid].values.ravel() for pid in period_ids])

    cluster_centers, cluster_center_indices, cluster_order = tsam_aggregate_periods(
        candidates,
        n_clusters=no_typical_periods,
        n_iter=100,
        cluster_method=cluster_method,
        random_state=random_state,
    )
    K = len(cluster_centers)
    # periodOccurrences[ip] = count of original periods assigned to typical period ip
    typical_period_idx = np.sort(np.unique(cluster_order))
    period_occurrences = [int((cluster_order == tp).sum()) for tp in typical_period_idx]
    # Reshape cluster centers (K, hours_per_period * n_cols) -> list of (hours_per_period, n_cols)
    typical_profiles = [
        c.reshape(hours_per_period, n_cols) for c in cluster_centers
    ]
    # typical_period_ids = original period index for each cluster center (tsam clusterCenterIndices)
    typical_period_ids = [int(period_ids[i]) for i in cluster_center_indices]
    cols = unstacked.columns.tolist()

    result = RegularAggregatedResult(
        typical_periods=typical_profiles,
        period_occurrences=period_occurrences,
        cluster_order=cluster_order,
        typical_period_ids=typical_period_ids,
        hours_per_period=hours_per_period,
        column_names=cols,
    )
    if return_representation:
        period_ids_sorted = [int(pid) for pid in period_ids]
        rep = _build_copy_paste_representation(
            period_ids_sorted=period_ids_sorted,
            typical_period_ids=typical_period_ids,
            cluster_order=cluster_order,
            hours_per_period=hours_per_period,
        )
        rep["note"] = f"tsam_core: mapping derived from cluster labels to representative period IDs (method={cluster_method})."
        result.representation = rep
        # representation is stored in result metadata (JSON)
    return result


def _regular_tsa_metric_score_based(
    unstacked: pd.DataFrame,
    time_series: pd.DataFrame,
    vres_columns: List[str],
    demand_columns: List[str],
    hours_per_period: int,
    no_typical_periods: int,
    initial_period: Optional[int],
    vres_comparison: str,
    scaling_method: str,
    regional_connection: str,
    verbose: bool,
    **kwargs: Any,
) -> RegularAggregatedResult:
    periods_data: Dict[int, Dict[str, np.ndarray]] = {}
    demands_data: Dict[int, np.ndarray] = {}
    _ms_ext = kwargs.get("metric_series_extension")
    for period_id in unstacked.index.get_level_values(0).unique():
        block = unstacked.loc[period_id]
        vres_dict = {}
        for vname in vres_columns:
            if vname in block.columns:
                vres_dict[vname] = block[vname].values
        periods_data[int(period_id)] = vres_dict
        demands_data[int(period_id)] = period_demands_from_unstacked_block(
            block, list(demand_columns), _ms_ext
        )

    metric_function = kwargs.get("metric_function")
    if metric_function is None:
        metric_function = _metric_fn_for_columns(
            kwargs,
            list(vres_columns),
            list(demand_columns),
            context="_regular_tsa_metric_score_based (metric_function required)",
        )

    initial_period = resolve_initial_period(
        initial_period,
        year=kwargs.get("year"),
        context="_regular_tsa_metric_score_based",
    )
    typical_periods_list = find_typical_periods(
        periods_data=periods_data,
        demands_data=demands_data,
        metric_function=metric_function,
        no_typical_periods=no_typical_periods,
        initial_period=initial_period,
        vres_comparison=vres_comparison,
        scaling_method=scaling_method,
        regional_connection=regional_connection,
        verbose=verbose,
        extra_detailed_metric_comparison=kwargs.get("extra_detailed_metric_comparison", False),
    )
    period_ids_sorted = sorted(periods_data.keys())
    kwargs_build = {k: v for k, v in kwargs.items() if k != "metric_function"}
    return _build_regular_tsa_result_from_assignment(
        periods_data=periods_data,
        demands_data=demands_data,
        period_ids_sorted=period_ids_sorted,
        typical_periods_list=typical_periods_list,
        unstacked=unstacked,
        vres_columns=vres_columns,
        demand_columns=demand_columns,
        hours_per_period=hours_per_period,
        metric_function=metric_function,
        vres_comparison=vres_comparison,
        scaling_method=scaling_method,
        regional_connection=regional_connection,
        verbose=verbose,
        **kwargs_build,
    )


def _build_copy_paste_representation(
    *,
    period_ids_sorted: List[int],
    typical_period_ids: List[int],
    cluster_order: Union[np.ndarray, List[int]],
    hours_per_period: int,
) -> Dict[str, Any]:
    cluster_order_list = (
        cluster_order.tolist() if isinstance(cluster_order, np.ndarray) else list(cluster_order)
    )
    mapping: Dict[str, int] = {}
    for i, pid in enumerate(period_ids_sorted):
        k = int(cluster_order_list[i])
        mapping[str(int(pid))] = int(typical_period_ids[k])
    return {
        "hours_per_period": int(hours_per_period),
        "period_ids_sorted": [int(x) for x in period_ids_sorted],
        "typical_period_ids": [int(x) for x in typical_period_ids],
        "cluster_order": [int(x) for x in cluster_order_list],
        "mapping_original_to_typical": mapping,
    }


def parse_representation(text_or_path: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Load a representation previously printed by `return_representation=True`.
    Accepts either:
    - dict (returned unchanged)
    - JSON string
    - path to a JSON file
    """
    if isinstance(text_or_path, dict):
        return text_or_path
    s = str(text_or_path)
    if os.path.exists(s):
        with open(s, "r", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(s)

"""Aggregation pipeline: typical selection, representation, optional Gurobi solve."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from algorithms.greedy_representation import map_periods_to_typical_periods
from algorithms.greedy_typical_day_selection import greedy_typical_day_selection
from algorithms.local_search import (
    local_search_medoid_assignment,
    local_search_partition_mean_assignment,
)
from clustering.aggregate import MappingPair
from clustering.tsam import cluster_and_aggregate, kmeans_typical_days
from config.parse_config import RunConfig
from outputs.run_record import n_regions_solver_from_read_in
from paths import project_root
from read_in import read_distances_km, read_in, read_transmission_eligibility
from solver import build_and_solve_aggregated_mean, build_and_solve_aggregated_medoid
from solver import build_and_solve_full_from_read_in
from solver import model_data


def _metric_kw(cfg: RunConfig) -> dict[str, Any]:
    return dict(
        metric_name=cfg.metric_name,
        metric_param=cfg.metric_param,
        scaling_method=cfg.scaling_method,
        hours_per_period=cfg.hours_per_period,
    )


def _apply_region_flags(cfg: RunConfig) -> None:
    model_data.use_all_regions = bool(cfg.use_all_regions)


def _select_typical_periods(
    cfg: RunConfig,
    hourly_df: pd.DataFrame,
    capacities: dict[str, float],
) -> list[int]:
    """Stage 1: choose fixed typical calendar days (greedy metric or k-medoids)."""
    if cfg.typical_method == "greedy":
        return greedy_typical_day_selection(
            hourly_df,
            capacities,
            cfg.metric_name,
            cfg.metric_param,
            int(cfg.typical_periods),
            scaling_method=cfg.scaling_method,
            hours_per_period=cfg.hours_per_period,
        )
    if cfg.typical_method == "k_medoids":
        _, typical_ids, _ = cluster_and_aggregate( # return only typical days, not representation
            hourly_df,
            int(cfg.typical_periods),
            "k_medoids",
            hours_per_period=cfg.hours_per_period,
        )
        return [int(x) for x in typical_ids]
    raise ValueError(
        f"typical_method={cfg.typical_method!r} is not supported for separate typical selection "
        "(use representation k_means/k_medoids for partition/mean paths, or typical_method greedy/k_medoids)."
    )


def _run_tsam(
    cfg: RunConfig,
    hourly_df: pd.DataFrame,
) -> tuple[str, list[MappingPair], list[int] | None, Any]:
    """Rule A: representation ``k_means`` / ``k_medoids`` selects typicals and mapping."""
    k = int(cfg.typical_periods)
    hpp = int(cfg.hours_per_period)
    if cfg.representation_method == "k_means":
        labels, synthetic = kmeans_typical_days(hourly_df, k, hours_per_period=hpp)
        mapping = [(o, int(labels[o])) for o in range(len(labels))]
        return "mean", mapping, None, synthetic
    mapping, typical_ids, _ = cluster_and_aggregate(
        hourly_df, k, "k_medoids", hours_per_period=hpp
    )
    return "medoid", mapping, [int(x) for x in typical_ids], None


def _run_representation(
    cfg: RunConfig,
    hourly_df: pd.DataFrame,
    capacities: dict[str, float],
    typical_ids: list[int],
) -> list[MappingPair]:
    if cfg.representation_method == "greedy":
        return map_periods_to_typical_periods(
            hourly_df,
            capacities,
            typical_ids,
            **_metric_kw(cfg),
        )
    raise RuntimeError(f"Unexpected representation dispatch for {cfg.representation_method!r}.")


def _solve_aggregated(
    cfg: RunConfig,
    hourly_df: pd.DataFrame,
    capacities: dict[str, float],
    regions: list[str],
    project_root: str,
    solver_mode: str,
    mapping: list[MappingPair],
    typical_ids: list[int] | None,
    synthetic: Any,
) -> dict[str, Any] | None:
    if not cfg.solve_gurobi:
        return None
    distances = read_distances_km(project_root)
    eligibility = read_transmission_eligibility(project_root)
    if solver_mode == "mean":
        if synthetic is None:
            raise ValueError("k_means solver requires synthetic mean typical days.")
        _, sol = build_and_solve_aggregated_mean(
            synthetic,
            mapping,
            hours_per_period=cfg.hours_per_period,
            regions=regions,
            year=cfg.year,
            capacities=capacities,
            distances_km=distances,
            eligibility=eligibility,
            use_full_neighbours=cfg.use_full_neighbours,
        )
    else:
        if typical_ids is None:
            raise ValueError("medoid solver requires typical_period_ids.")
        _, sol = build_and_solve_aggregated_medoid(
            hourly_df,
            regions,
            cfg.year,
            cfg.hours_per_period,
            mapping,
            typical_ids,
            capacities=capacities,
            distances_km=distances,
            eligibility=eligibility,
            use_full_neighbours=cfg.use_full_neighbours,
        )
    return sol


def _run_full(
    cfg: RunConfig,
    hourly_df: pd.DataFrame,
    capacities: dict[str, float],
    regions: list[str],
    project_root: str,
) -> dict[str, Any] | None:
    if not cfg.solve_gurobi:
        return None
    _, sol = build_and_solve_full_from_read_in(
        hourly_df,
        capacities,
        regions,
        cfg.year,
        read_distances_km(project_root),
        eligibility=read_transmission_eligibility(project_root),
        use_full_neighbours=cfg.use_full_neighbours,
    )
    return sol


def _run_tsa(
    cfg: RunConfig,
    hourly_df: pd.DataFrame,
    capacities: dict[str, float],
    regions: list[str],
    project_root: str,
    timing_s: dict[str, float],
) -> dict[str, Any]:
    solver_mode: str
    mapping: list[MappingPair]
    typical_ids: list[int] | None
    synthetic: Any = None
    local_search_meta: dict[str, Any] | None = None

    if cfg.representation_method in ("k_means", "k_medoids"): # if representation is tsam kmeans or kmedoids, then disregard typical selection
        t0 = time.perf_counter()
        solver_mode, mapping, typical_ids, synthetic = _run_tsam(cfg, hourly_df)
        timing_s["clustering"] = float(time.perf_counter() - t0)
    elif cfg.representation_method == "greedy":
        t0 = time.perf_counter()
        typical_ids = _select_typical_periods(cfg, hourly_df, capacities)
        timing_s["typical_selection"] = float(time.perf_counter() - t0)
        t0 = time.perf_counter()
        mapping = _run_representation(cfg, hourly_df, capacities, typical_ids)
        timing_s["representation"] = float(time.perf_counter() - t0)
        solver_mode = "medoid"
    elif cfg.representation_method == "local_search":
        if cfg.typical_method == "none":  # partition-mean LS
            if cfg.use_fixed_neighbor is not None: # partition mean LS doesnt support fixed neighbors
                raise ValueError(
                    "use_fixed_neighbor is not supported for partition-mean local search "
                    "(typical_method=none)."
                )
            t0 = time.perf_counter()
            mapping, synthetic, local_search_meta = local_search_partition_mean_assignment(
                hourly_df,
                capacities,
                int(cfg.typical_periods),
                cfg.metric_name,
                cfg.metric_param,
                scaling_method=cfg.scaling_method,
                hours_per_period=cfg.hours_per_period,
                global_weight=cfg.global_weight,
                daily_weight=cfg.daily_weight,
                weekly_weight=cfg.weekly_weight,
                use_worst_non_global=cfg.use_worst_non_global,
                n_random_restarts=cfg.assignment_n_random_restarts,
                n_heuristic_restarts=cfg.assignment_n_heuristic_restarts,
                verbose=True,
            )
            timing_s["local_search"] = float(time.perf_counter() - t0)
            typical_ids = None
            solver_mode = "mean"
        else: # medoid LS with fixed typicals
            t0 = time.perf_counter()
            typical_ids = _select_typical_periods(cfg, hourly_df, capacities)
            timing_s["typical_selection"] = float(time.perf_counter() - t0)
            t0 = time.perf_counter()
            mapping, local_search_meta = local_search_medoid_assignment(
                hourly_df,
                capacities,
                typical_ids,
                cfg.metric_name,
                cfg.metric_param,
                scaling_method=cfg.scaling_method,
                hours_per_period=cfg.hours_per_period,
                global_weight=cfg.global_weight,
                daily_weight=cfg.daily_weight,
                weekly_weight=cfg.weekly_weight,
                use_worst_non_global=cfg.use_worst_non_global,
                use_fixed_neighbor=cfg.use_fixed_neighbor,
                n_random_restarts=cfg.assignment_n_random_restarts,
                n_heuristic_restarts=cfg.assignment_n_heuristic_restarts,
                verbose=True,
            )
            timing_s["local_search"] = float(time.perf_counter() - t0)
            solver_mode = "medoid"
            synthetic = None
        timing_s["representation"] = timing_s["local_search"]
    else:
        raise ValueError(f"Unknown representation_method {cfg.representation_method!r}.")

    t0 = time.perf_counter()
    solution = _solve_aggregated( # solve aggregated ESOM wrt typicals and mapping
        cfg,
        hourly_df,
        capacities,
        regions,
        project_root,
        solver_mode,
        mapping,
        typical_ids,
        synthetic,
    )
    timing_s["gurobi_wall"] = float(time.perf_counter() - t0)
    if solution is not None:
        if solution.get("model_build_time_s") is not None:
            timing_s["gurobi_build"] = float(solution["model_build_time_s"])
        opt = solution.get("optimize_wall_time_s")
        if opt is None:
            opt = solution.get("runtime_s")
        if opt is not None:
            timing_s["gurobi_optimize"] = float(opt)

    out: dict[str, Any] = {
        "config": asdict(cfg),
        "tsa": True,
        "solver_mode": solver_mode,
        "typical_period_ids": typical_ids,
        "mapping": mapping,
        "n_original_periods": len(mapping),
        "solution": solution,
        "timing_s": timing_s,
        "n_regions_read_in": len(regions),
        "n_regions_solver": n_regions_solver_from_read_in(regions, cfg),
    }
    if cfg.representation_method == "local_search" and local_search_meta is not None:
        out["local_search"] = local_search_meta
    if solution is not None:
        out["TAC"] = solution.get("TAC")
        out["status"] = solution.get("status")
    return out


def run_aggregation(cfg: RunConfig) -> dict[str, Any]:
    """Run one config row: full hourly LP (``tsa=False``) or TSA aggregation pipeline.
    Main dispatcher. If not tsa, then directly solve full ESOM, otherwise further dispatch to run tsa.
    
    """
    root = str(project_root().resolve())
    _apply_region_flags(cfg)

    timing_s: dict[str, float] = {}
    t_run = time.perf_counter()

    t0 = time.perf_counter()
    hourly_df, capacities, regions = read_in(root, cfg.year)
    timing_s["read_in"] = float(time.perf_counter() - t0)

    if not cfg.tsa:
        t0 = time.perf_counter()
        solution = _run_full(cfg, hourly_df, capacities, regions, root)
        timing_s["gurobi_wall"] = float(time.perf_counter() - t0)
        if solution is not None:
            if solution.get("model_build_time_s") is not None:
                timing_s["gurobi_build"] = float(solution["model_build_time_s"])
            opt = solution.get("optimize_wall_time_s")
            if opt is None:
                opt = solution.get("runtime_s")
            if opt is not None:
                timing_s["gurobi_optimize"] = float(opt)
        timing_s["total"] = float(time.perf_counter() - t_run)
        out: dict[str, Any] = {
            "config": asdict(cfg),
            "tsa": False,
            "solver_mode": "full",
            "typical_period_ids": None,
            "mapping": None,
            "n_original_periods": None,
            "solution": solution,
            "timing_s": timing_s,
            "n_regions_read_in": len(regions),
            "n_regions_solver": n_regions_solver_from_read_in(regions, cfg),
        }
        if solution is not None:
            out["TAC"] = solution.get("TAC")
            out["status"] = solution.get("status")
        return out

    result = _run_tsa(cfg, hourly_df, capacities, regions, root, timing_s)
    result["timing_s"]["total"] = float(time.perf_counter() - t_run)
    return result


def run_aggregation_from_csv(
    config_csv: str | Path,
    task_id: int,
) -> dict[str, Any]:
    from config.parse_config import load_config_row

    cfg = load_config_row(config_csv, task_id)
    result = run_aggregation(cfg)
    result["task_id"] = int(task_id)
    result["config_csv"] = str(Path(config_csv).resolve())
    return result

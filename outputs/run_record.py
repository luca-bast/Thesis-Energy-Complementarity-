"""Build and write ``run_record.json`` after an aggregation run."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.parse_config import RunConfig
from paths import project_root
from outputs.prefix import (
    make_run_prefix,
    representation_method_prefix_token,
    typical_method_prefix_token,
)
from outputs.serialize import lp_key_decisions_from_solution, serialize_for_json
from solver import model_data

RUN_RECORD_SCHEMA_VERSION = 1
RUN_RECORD_FILENAME = "run_record.json"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _config_block(cfg: RunConfig) -> dict[str, Any]:
    """Full parsed config row (all ``RunConfig`` / CSV fields)."""
    return asdict(cfg)


def _accepted_moves(swaps: int | None, moves: int | None) -> int | None:
    """Medoid LS uses ``n_swaps_accepted``; partition-mean uses ``n_moves_accepted``."""
    if swaps is None and moves is None:
        return None
    return int(swaps or 0) + int(moves or 0)


def _normalize_restart_outcomes(outcomes: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not outcomes:
        return outcomes
    normalized: list[dict[str, Any]] = []
    for row in outcomes:
        entry = dict(row)
        swaps = entry.pop("n_swaps_accepted", None)
        moves = entry.pop("n_moves_accepted", None)
        accepted = _accepted_moves(swaps, moves)
        if accepted is not None:
            entry["n_swaps_accepted"] = accepted
        normalized.append(entry)
    return normalized


def _local_search_block(cfg: RunConfig, pipeline_result: dict[str, Any] | None = None) -> dict[str, Any]:
    enabled = cfg.representation_method == "local_search"
    block: dict[str, Any] = {
        "enabled": enabled,
        "n_random_restarts": int(cfg.assignment_n_random_restarts),
        "n_heuristic_restarts": int(cfg.assignment_n_heuristic_restarts),
        "global_weight": float(cfg.global_weight),
        "daily_weight": float(cfg.daily_weight),
        "weekly_weight": float(cfg.weekly_weight),
        "use_worst_non_global": cfg.use_worst_non_global,
        "initial_objective": None,
        "final_objective": None,
        "n_swaps_accepted": None,
        "runtime_s": None,
    }
    if pipeline_result and pipeline_result.get("local_search"):
        ls = pipeline_result["local_search"]
        block["initial_objective"] = ls.get("initial_objective")
        block["final_objective"] = ls.get("final_objective")
        block["n_swaps_accepted"] = _accepted_moves(
            ls.get("n_swaps_accepted"),
            ls.get("n_moves_accepted"),
        )
        block["runtime_s"] = ls.get("runtime_s")
        block["n_passes_done"] = ls.get("n_passes_done")
        block["n_restarts"] = ls.get("n_restarts")
        block["n_swap_units"] = ls.get("n_swap_units")
        block["best_restart_index"] = ls.get("best_restart_index")
        block["best_restart_kind"] = ls.get("best_restart_kind")
        block["restart_outcomes"] = _normalize_restart_outcomes(ls.get("restart_outcomes"))
    return block


def _mapping_block(
    mapping: list[tuple[int, int]] | list[list[int]] | None,
    *,
    solver_mode: str,
) -> dict[str, Any] | None:
    if not mapping:
        return None
    if solver_mode == "mean":
        fmt = "original_period_to_synthetic_typical_id"
    else:
        fmt = "original_period_to_typical_calendar_day"
    pairs = [[int(o), int(k)] for o, k in mapping]
    return {
        "mapping_format": fmt,
        "pairs": pairs,
        "number_original_periods": len(pairs),
    }


def _gurobi_summary(solution: dict[str, Any] | None, *, solver_mode: str) -> dict[str, Any] | None:
    if not solution:
        return None
    out: dict[str, Any] = {
        "status": solution.get("status"),
        "tac": solution.get("TAC"),
        "objective_value": solution.get("objective_value"),
        "model_build_time_s": solution.get("model_build_time_s"),
        "optimize_wall_time_s": solution.get("optimize_wall_time_s"),
        "solver_runtime_s": solution.get("runtime_s"),
        "number_regions": solution.get("n_loc"),
        "number_transmission_pairs": solution.get("n_transmission_pairs"),
        "hydrogen_storage_formulation": solution.get("hydrogen_storage_formulation"),
        "transmission_eligibility_only": solution.get("transmission_eligibility_only"),
    }
    if solver_mode == "full":
        out["number_timesteps"] = solution.get("T")
        out["number_hydrogen_periods"] = solution.get("N_o")
        out["hydrogen_original_period_hours"] = solution.get("hydrogen_original_period_hours")
        out["use_seasonal_storage"] = solution.get("use_seasonal_storage")
    else:
        out["number_typical_days"] = solution.get("K")
        out["number_original_periods"] = solution.get("N")
        out["hours_per_typical_period"] = solution.get("T")
    return {k: v for k, v in out.items() if v is not None}


def build_run_record(
    *,
    cfg: RunConfig,
    task_id: int,
    config_csv: str | Path,
    pipeline_result: dict[str, Any],
    timing_s: dict[str, float],
    n_regions_read_in: int,
    n_regions_solver: int,
) -> dict[str, Any]:
    """Assemble nested run_record dict (not yet JSON-serialized)."""
    prefix = make_run_prefix(cfg, task_id)
    solution = pipeline_result.get("solution")
    solver_mode = str(pipeline_result.get("solver_mode") or "")

    record: dict[str, Any] = {
        "schema_version": RUN_RECORD_SCHEMA_VERSION,
        "config": _config_block(cfg),
        "run_context": {
            "prefix": prefix,
            "task_id": int(task_id),
            "config_csv": str(Path(config_csv).resolve()),
            "project_root": str(project_root().resolve()),
            "run_end_utc": _utc_now_iso(),
            "tsa": bool(cfg.tsa),
            "year": int(cfg.year),
            "hours_per_period": int(cfg.hours_per_period),
            "number_typical_periods": int(cfg.typical_periods) if cfg.tsa else None,
            "typical_method": cfg.typical_method if cfg.tsa else None,
            "representation_method": cfg.representation_method if cfg.tsa else None,
            "typical_method_prefix": typical_method_prefix_token(cfg) if cfg.tsa else None,
            "representation_method_prefix": representation_method_prefix_token(cfg) if cfg.tsa else None,
            "metric_name": cfg.metric_name or None,
            "metric_param": cfg.metric_param,
            "scaling_method": cfg.scaling_method,
            "use_all_regions": bool(cfg.use_all_regions),
            "use_full_neighbours": bool(cfg.use_full_neighbours),
            "use_fixed_neighbor": cfg.use_fixed_neighbor,
            "solve_gurobi": bool(cfg.solve_gurobi),
            "number_regions_read_in": int(n_regions_read_in),
            "number_regions_solver": int(n_regions_solver),
        },
        "timing_s": dict(timing_s),
        "pipeline": {
            "solver_mode": solver_mode,
            "typical_period_ids": pipeline_result.get("typical_period_ids"),
            "mapping": _mapping_block(pipeline_result.get("mapping"), solver_mode=solver_mode),
            "local_search": _local_search_block(cfg, pipeline_result),
        },
        "gurobi": _gurobi_summary(solution, solver_mode=solver_mode),
        "lp_key_decisions": lp_key_decisions_from_solution(solution),
    }
    return record


def write_run_record(record: dict[str, Any], output_dir: str | Path) -> Path:
    """Write ``run_record.json`` under ``output_dir``; return file path."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / RUN_RECORD_FILENAME
    payload = serialize_for_json(record)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    return path


def write_run_artifacts(
    *,
    cfg: RunConfig,
    task_id: int,
    config_csv: str | Path,
    pipeline_result: dict[str, Any],
    timing_s: dict[str, float],
    output_root: str | Path,
    n_regions_read_in: int,
    n_regions_solver: int,
) -> tuple[str, Path]:
    """
    Build run_record, write under ``output_root / prefix /``.

    Returns ``(prefix, path_to_run_record.json)``.
    """
    prefix = make_run_prefix(cfg, task_id)
    record = build_run_record(
        cfg=cfg,
        task_id=task_id,
        config_csv=config_csv,
        pipeline_result=pipeline_result,
        timing_s=timing_s,
        n_regions_read_in=n_regions_read_in,
        n_regions_solver=n_regions_solver,
    )
    run_dir = Path(output_root) / prefix
    path = write_run_record(record, run_dir)
    return prefix, path


def n_regions_solver_from_read_in(regions: list[str], cfg: RunConfig) -> int:
    """Count regions passed to the LP after ``resolve_locations``."""
    prev = model_data.use_all_regions
    model_data.use_all_regions = bool(cfg.use_all_regions)
    try:
        from solver.model_data import resolve_locations

        return len(resolve_locations(regions))
    finally:
        model_data.use_all_regions = prev

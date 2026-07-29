"""CLI entry: full esom, aggregation runs, MGA solves, and full-model replays.

Grasp entry is from grasp_main.py

Input for full esom or tsa preferably per config row in tsa_config.csv. 
This runs instance with all given params and returns a run_record.json with summary of 
solution and timings.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

from paths import ensure_project_on_path

ensure_project_on_path(ROOT)

from aggregation_main import run_aggregation_from_csv
from config.parse_config import load_config_row
from outputs.run_record import write_run_artifacts


def _run_aggregation(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run one aggregation config row.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "tsa_config.csv"),
        help="Path to configs CSV (default: configs/tsa_config.csv under _16_NEW).",
    )
    parser.add_argument("--task-id", type=int, required=True, help="0-based row index in the CSV.")
    parser.add_argument(
        "--output-root",
        type=str,
        default=str(ROOT / "Results"),
        help="Root folder for run output directories (default: Results/ under _16_NEW).",
    )
    args = parser.parse_args(argv)

    cfg = load_config_row(args.config, args.task_id)
    result = run_aggregation_from_csv(args.config, args.task_id)

    prefix, record_path = write_run_artifacts(
        cfg=cfg,
        task_id=args.task_id,
        config_csv=args.config,
        pipeline_result=result,
        timing_s=result.get("timing_s") or {},
        output_root=args.output_root,
        n_regions_read_in=int(result.get("n_regions_read_in") or 0),
        n_regions_solver=int(result.get("n_regions_solver") or 0),
    )

    summary = {
        "task_id": args.task_id,
        "prefix": prefix,
        "run_record": str(record_path),
        "tsa": result.get("tsa"),
        "solver_mode": result.get("solver_mode"),
        "typical_period_ids": result.get("typical_period_ids"),
        "n_original_periods": result.get("n_original_periods"),
        "status": result.get("status"),
        "TAC": result.get("TAC"),
        "timing_s": result.get("timing_s"),
    }
    print(json.dumps(summary, indent=2))


def _run_mga(argv: list[str]) -> None:
    from MGA import MGA_OBJECTIVES, run_full_model_mga

    parser = argparse.ArgumentParser(description="Run MGA on the full hourly model.")
    parser.add_argument("--optimal-tac", type=float, required=True)
    parser.add_argument("--objective", type=str, required=True, choices=list(MGA_OBJECTIVES))
    parser.add_argument(
        "--direction",
        type=str,
        default="both",
        choices=["min", "max", "both"],
    )
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--year", type=int, default=2018)
    parser.add_argument(
        "--use-all-regions",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--use-full-neighbours", action="store_true", default=False)
    parser.add_argument(
        "--summary-csv",
        type=str,
        default=None,
        help="Append one result row to this CSV (for HPC batch workers).",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=None,
        help="Optional task id stored in --summary-csv rows.",
    )
    args = parser.parse_args(argv)

    result = run_full_model_mga(
        optimal_tac=args.optimal_tac,
        objective=args.objective,
        direction=args.direction,
        epsilon=args.epsilon,
        year=args.year,
        use_full_regions=args.use_all_regions,
        use_full_neighbours=args.use_full_neighbours,
    )

    directions = (
        ["min", "max"]
        if str(args.direction).strip().lower() == "both"
        else [str(args.direction).strip().lower()]
    )
    summary: dict = {
        "objective": args.objective,
        "direction_requested": args.direction,
        "epsilon": args.epsilon,
        "optimal_tac": args.optimal_tac,
        "year": args.year,
        "use_all_regions": args.use_all_regions,
        "use_full_neighbours": args.use_full_neighbours,
        "runs": {},
    }
    for direction in directions:
        sol = result["results"][direction]
        summary["runs"][direction] = {
            "status": sol.get("status"),
            "TAC": sol.get("TAC"),
            "mga_objective_value": sol.get("mga_objective_value"),
            "runtime_s": sol.get("runtime_s"),
            "model_build_time_s": sol.get("model_build_time_s"),
        }

    if args.summary_csv and len(directions) == 1:
        import csv
        import os

        direction = directions[0]
        sol = result["results"][direction]
        row = {
            "task_id": args.task_id,
            "epsilon": args.epsilon,
            "objective": args.objective,
            "direction": direction,
            "status": sol.get("status"),
            "runtime_s": sol.get("runtime_s"),
            "mga_objective_value": sol.get("mga_objective_value", sol.get("objective_value")),
            "tac": sol.get("TAC"),
            "year": args.year,
            "use_all_regions": args.use_all_regions,
            "use_full_neighbours": args.use_full_neighbours,
            "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID", ""),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        }
        csv_path = Path(args.summary_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())
        summary["summary_csv"] = str(csv_path)

    print(json.dumps(summary, indent=2))


def _run_replay(argv: list[str]) -> None:
    from replay import run_replay_from_run_record

    parser = argparse.ArgumentParser(
        description="Replay full hourly model with fixed capacities from run_record.json.",
    )
    parser.add_argument("--run-record", type=str, required=True)
    parser.add_argument(
        "--band-epsilon",
        type=float,
        default=None,
        help="Investment band width ε (>0). Omit or <=0 for exact fixed capacities.",
    )
    parser.add_argument(
        "--feasibility-only",
        action="store_true",
        default=False,
        help="Stop after feasibility check (no full optimize).",
    )
    parser.add_argument(
        "--summary-csv",
        type=str,
        default=None,
        help="Append one result row to this CSV (for HPC batch workers).",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=None,
        help="Optional task id stored in --summary-csv rows.",
    )
    args = parser.parse_args(argv)

    summary = run_replay_from_run_record(
        args.run_record,
        band_epsilon=args.band_epsilon,
        feasibility_only=args.feasibility_only,
        task_id=args.task_id,
        summary_csv=args.summary_csv,
    )
    print(json.dumps(summary, indent=2))
    if summary.get("error") and not args.summary_csv:
        raise SystemExit(1)


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "mga":
        _run_mga(sys.argv[2:])
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "replay":
        _run_replay(sys.argv[2:])
        return
    _run_aggregation()


if __name__ == "__main__":
    main()

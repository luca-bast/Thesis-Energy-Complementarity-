"""Full-horizon replay with fixed (or banded) investments from ``run_record.json``.

Takes investmetn decisions by some instance, and re runs full esom fixed to those 
decisions, optinally with a slack eps such that constraints are added to full esom 
investment decisions - eps * upper caps \leq cap vars \leq investment decisiosn + eps * upper caps 
"""

from __future__ import annotations

import csv
import gc
import json
import os
from pathlib import Path
from typing import Any

from paths import project_root
from read_in import read_distances_km, read_in, read_transmission_eligibility
from solver import build_and_solve_full_from_read_in
from solver import model_data

REPLAY_SUMMARY_FIELDS = (
    "task_id",
    "run_record_path",
    "prefix",
    "source_task_id",
    "year",
    "tsa",
    "solver_mode",
    "metric_name",
    "band_epsilon",
    "feasibility_only",
    "source_tac",
    "replay_tac",
    "status",
    "feasible",
    "runtime_s",
    "error",
    "slurm_array_job_id",
    "slurm_array_task_id",
)


def discover_run_records(results_root: str | Path) -> list[Path]:
    root = Path(results_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Results root not found: {root}")
    return sorted(p for p in root.rglob("run_record.json") if p.is_file())


def fixed_investments_from_record(rec: dict[str, Any]) -> dict[str, dict[Any, float]]:
    lp = rec.get("lp_key_decisions")
    if not isinstance(lp, dict) or not lp:
        raise ValueError("run_record missing lp_key_decisions")

    out: dict[str, dict[Any, float]] = {}
    keys = ( # fix only capacity variables, not operational vars
        "capacities_vres",
        "capacities_li",
        "capacities_dc",
        "capacities_transmission",
        "capacities_ely",
        "capacities_ccgt",
        "capacities_h2",
        "capacities_h2pipe",
    )
    for key in keys:
        vals = lp.get(key)
        if not isinstance(vals, dict):
            continue
        parsed: dict[Any, float] = {}
        for k, v in vals.items():
            try:
                parsed[k] = float(v)
            except (TypeError, ValueError):
                continue
        if parsed:
            dst = "capacities_dc" if key == "capacities_transmission" else key
            out[dst] = parsed
    if not out:
        raise ValueError("lp_key_decisions contains no parseable capacity entries")
    return out


def _safe_float(val: Any) -> float | None:
    try:
        if val is None:
            return None
        return float(val)
    except (TypeError, ValueError):
        return None


def _instance_fields_from_record(rec: dict[str, Any], run_record_path: Path) -> dict[str, Any]:
    ctx = rec.get("run_context") if isinstance(rec.get("run_context"), dict) else {}
    pipeline = rec.get("pipeline") if isinstance(rec.get("pipeline"), dict) else {}
    gurobi = rec.get("gurobi") if isinstance(rec.get("gurobi"), dict) else {}
    return {
        "run_record_path": str(run_record_path.resolve()),
        "prefix": str(ctx.get("prefix") or run_record_path.parent.name),
        "source_task_id": ctx.get("task_id"),
        "year": ctx.get("year"),
        "tsa": ctx.get("tsa"),
        "solver_mode": pipeline.get("solver_mode"),
        "metric_name": ctx.get("metric_name"),
        "source_tac": _safe_float(gurobi.get("tac")),
    }


def build_replay_summary_row(
    *,
    rec: dict[str, Any],
    run_record_path: Path,
    band_epsilon: float | None,
    feasibility_only: bool,
    task_id: int | None = None,
    solution: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    row = _instance_fields_from_record(rec, run_record_path)
    status = None
    replay_tac = None
    runtime_s = None
    if solution is not None:
        status = solution.get("status")
        replay_tac = _safe_float(solution.get("TAC"))
        runtime_s = _safe_float(solution.get("runtime_s"))
    feasible = "yes" if status == 2 else "no"
    row.update(
        {
            "task_id": task_id,
            "band_epsilon": band_epsilon,
            "feasibility_only": bool(feasibility_only),
            "replay_tac": replay_tac,
            "status": status,
            "feasible": feasible,
            "runtime_s": runtime_s,
            "error": error or "",
            "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID", ""),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        }
    )
    return row


def append_replay_summary_row(csv_path: str | Path, row: dict[str, Any]) -> Path:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.is_file() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(REPLAY_SUMMARY_FIELDS), extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in REPLAY_SUMMARY_FIELDS})
        f.flush()
        os.fsync(f.fileno())
    return path


def run_replay_from_run_record(
    run_record_path: str | Path,
    *,
    band_epsilon: float | None = None,
    feasibility_only: bool = False,
    task_id: int | None = None,
    summary_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Replay one full-hourly solve using capacities from ``run_record.json``."""
    path = Path(run_record_path)
    if not path.is_file():
        raise FileNotFoundError(f"run_record not found: {path}")

    rec = json.loads(path.read_text(encoding="utf-8"))
    ctx = rec.get("run_context") if isinstance(rec.get("run_context"), dict) else {}
    if not ctx:
        raise ValueError("run_record missing run_context")

    year = int(ctx["year"])
    use_all_regions = bool(ctx.get("use_all_regions", True))
    use_full_neighbours = bool(ctx.get("use_full_neighbours", False))

    band = None if band_epsilon is None else float(band_epsilon)
    if band is not None and band <= 0.0: 
        band = None

    summary: dict[str, Any] = {
        "band_epsilon": band,
        "feasibility_only": bool(feasibility_only),
        **_instance_fields_from_record(rec, path),
    }

    model = None
    prev_regions = model_data.use_all_regions
    try:
        fixed = fixed_investments_from_record(rec)
        root = str(project_root().resolve())
        hourly_df, capacities, regions = read_in(root, year)
        model_data.use_all_regions = use_all_regions
        model, sol = build_and_solve_full_from_read_in(
            hourly_df,
            capacities,
            regions,
            year,
            read_distances_km(root),
            eligibility=read_transmission_eligibility(root),
            use_full_neighbours=use_full_neighbours,
            fixed_investments=fixed, # same ESOM, just fixed/restricted cap vars
            fixed_investment_band_epsilon=band,
            feasibility_only=bool(feasibility_only),
        )
        summary["status"] = sol.get("status")
        summary["replay_tac"] = sol.get("TAC")
        summary["runtime_s"] = sol.get("runtime_s")
        summary["model_build_time_s"] = sol.get("model_build_time_s")
        summary["feasible"] = summary["status"] == 2
    except Exception as exc:
        summary["status"] = None
        summary["replay_tac"] = None
        summary["runtime_s"] = None
        summary["feasible"] = False
        summary["error"] = repr(exc)
        if summary_csv is not None:
            row = build_replay_summary_row(
                rec=rec,
                run_record_path=path,
                band_epsilon=band,
                feasibility_only=feasibility_only,
                task_id=task_id,
                solution=None,
                error=summary["error"],
            )
            summary["summary_csv"] = str(append_replay_summary_row(summary_csv, row))
        return summary
    finally:
        model_data.use_all_regions = prev_regions
        dispose = getattr(model, "dispose", None) if model is not None else None
        if callable(dispose):
            try:
                dispose()
            except Exception:
                pass
        gc.collect()

    if summary_csv is not None:
        row = build_replay_summary_row(
            rec=rec,
            run_record_path=path,
            band_epsilon=band,
            feasibility_only=feasibility_only,
            task_id=task_id,
            solution={
                "status": summary.get("status"),
                "TAC": summary.get("replay_tac"),
                "runtime_s": summary.get("runtime_s"),
            },
        )
        summary["summary_csv"] = str(append_replay_summary_row(summary_csv, row))

    return summary

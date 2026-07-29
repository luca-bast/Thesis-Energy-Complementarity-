"""CLI: one GRASP task from ``configs/grasp_tasks.csv`` (one row = one HPC job)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

from paths import ensure_project_on_path

ensure_project_on_path(ROOT)

from algorithms.grasp import grasp_backward, grasp_forward, load_grasp_pool
from algorithms.grasp.grasp_helpers import solve_grasp_selection
from config.parse_grasp_config import load_grasp_task_row


def _run_prefix(cfg: dict, task_id: int) -> str:
    param = "" if cfg["metric_param"] is None else f"_{cfg['metric_param']:g}"
    return (
        f"grasp_{cfg['mode']}_K{cfg['target_size']}_year{cfg['year']}_"
        f"{cfg['metric_name']}{param}_task{task_id}"
    )


def run_grasp_task(cfg: dict, *, task_id: int, verbose: bool = True) -> dict:
    if not cfg.get("use_full_neighbours", True):
        raise ValueError(
            "GRASP does not support use_full_neighbours=False; "
            "set use_full_neighbours=True in grasp_tasks.csv."
        )
    timing: dict[str, float] = {}
    t0 = time.perf_counter()
    pool = load_grasp_pool(year=cfg["year"])
    timing["load_pool"] = float(time.perf_counter() - t0)

    t0 = time.perf_counter()
    if cfg["mode"] == "forward":
        selection = grasp_forward(
            pool,
            target_size=cfg["target_size"],
            metric_name=cfg["metric_name"],
            metric_param=cfg["metric_param"],
            scaling_method=cfg["scaling_method"],
            grasp_restarts=cfg["grasp_restarts"],
            verbose=verbose,
        )
    else:
        selection = grasp_backward(
            pool,
            target_size=cfg["target_size"],
            metric_name=cfg["metric_name"],
            metric_param=cfg["metric_param"],
            scaling_method=cfg["scaling_method"],
            grasp_restarts=cfg["grasp_restarts"],
            verbose=verbose,
        )
    timing["grasp"] = float(time.perf_counter() - t0)

    solver_result = None
    if cfg["solve"]:
        t0 = time.perf_counter()
        solver_result = solve_grasp_selection( # solve full esom restricted to selected vres 
            pool,
            selection["selected_vres_keys"],
            year=cfg["year"],
            use_all_regions=cfg["use_all_regions"],
            use_full_neighbours=cfg["use_full_neighbours"],
            verbose=verbose,
        )
        timing["solve"] = float(time.perf_counter() - t0)

    out: dict = {
        "task_id": int(task_id),
        "config": dict(cfg),
        "prefix": _run_prefix(cfg, task_id),
        "selected_vres_keys": selection["selected_vres_keys"],
        "n_selected": len(selection["selected_vres_keys"]),
        "grasp_metric_score": selection["metric_score"],
        "grasp_algorithm": selection["algorithm"],
        "eligible_pool_size": selection["eligible_pool_size"],
        "timing_s": timing,
    }
    if solver_result is not None:
        out["solver"] = {
            "TAC": solver_result.get("TAC"),
            "status": solver_result.get("status"),
            "objective_value": solver_result.get("objective_value"),
            "runtime_s": solver_result.get("runtime_s"),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one GRASP task from grasp_tasks.csv.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "grasp_tasks.csv"),
    )
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--output-root", type=str, default=str(ROOT / "Results"))
    args = parser.parse_args()

    cfg = load_grasp_task_row(args.config, args.task_id)
    result = run_grasp_task(cfg, task_id=args.task_id)

    out_dir = Path(args.output_root) / result["prefix"]
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "grasp_result.json"
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

    summary = {
        "task_id": args.task_id,
        "prefix": result["prefix"],
        "grasp_result": str(result_path),
        "n_selected": result["n_selected"],
        "grasp_metric_score": result["grasp_metric_score"],
        "solver_TAC": (result.get("solver") or {}).get("TAC"),
        "timing_s": result["timing_s"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

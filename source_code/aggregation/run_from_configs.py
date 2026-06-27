"""Run one row from run_configs.csv (called from main.py aggregation)."""

from __future__ import annotations

import argparse
import sys

from source_code.paths import ensure_project_on_path

_root = str(ensure_project_on_path())

from source_code.aggregation.helpers.runtime_validation import validate_run_options

def main() -> None:
    parser = argparse.ArgumentParser(description="Run TSA configs from run_configs.csv.")
    parser.add_argument("--config-csv", type=str, required=True, help="Path to run_configs.csv.")
    parser.add_argument("--task-id", type=int, required=True, help="0-based row index in the config CSV.")
    args = parser.parse_args()

    from source_code.aggregation.run_standalone_tsa_example import (
        execute_options,
        load_options_from_csv,
    )
    from source_code.aggregation.helpers.helpers_requirements import ensure_runtime_requirements

    try:
        o = load_options_from_csv(args.config_csv, args.task_id)
    except IndexError as e:
        print(f"Skipping: {e}")
        sys.exit(0)

    ensure_runtime_requirements(
        solve_38regions=bool(o.get("solve_38regions")),
        visualize=bool(o.get("visualize")),
        metrics=[m for m in (o.get("metric"), o.get("metric_name")) if m],
    )
    validate_run_options(o, context="run_from_configs.main")

    execute_options(o, config_csv=args.config_csv, task_id=args.task_id)

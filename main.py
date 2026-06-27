#!/usr/bin/env python3
"""main.py — run from _14_GIT root. Use --help on each subcommand."""
from __future__ import annotations

import sys

from source_code.paths import ensure_project_on_path

ensure_project_on_path()  # sys.path + gurobi.lic

COMMANDS = {
    "aggregation": "source_code.aggregation.run_from_configs:main",
    "grasp": "source_code.grasp.grasp_pipeline:main",
    "full-model": "source_code.solver.full_gurobi_model:main",
    "plot-tac": "source_code.analysis.plot_from_results:main",
    "visualize": "source_code.analysis.run_visualizations_from_results:main",
    "mga-plots": "source_code.mga.mga_plots:main",
}


def _run_mga(argv: list[str]) -> None:
    import argparse

    from source_code.mga.full_model_mga import run_full_model_mga

    parser = argparse.ArgumentParser(description="Run MGA on the full model.")
    parser.add_argument("--optimal-tac", type=float, required=True)
    parser.add_argument("--objective", type=str, required=True)
    parser.add_argument("--direction", type=str, default="both", choices=["min", "max", "both"])
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--year", type=int, default=2018)
    parser.add_argument("--project-root", type=str, default=None)
    args = parser.parse_args(argv)

    result = run_full_model_mga(
        optimal_tac=args.optimal_tac,
        objective=args.objective,
        direction=args.direction,
        epsilon=args.epsilon,
        project_root=args.project_root,
        year=args.year,
    )
    print(result)


def _run_dotted(entry: str, argv: list[str]) -> None:
    mod_name, _, func_name = entry.partition(":")
    mod = __import__(mod_name, fromlist=[func_name])
    sys.argv = [mod_name.rsplit(".", 1)[-1], *argv]
    getattr(mod, func_name)()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        print("Commands:", ", ".join(sorted(set(COMMANDS) | {"mga"})))
        raise SystemExit(0)

    cmd = sys.argv[1]
    argv = sys.argv[2:]

    if cmd == "mga":
        _run_mga(argv)
        return

    entry = COMMANDS.get(cmd)
    if entry is None:
        print(f"Unknown command: {cmd!r}. Use --help.")
        raise SystemExit(2)

    _run_dotted(entry, argv)


if __name__ == "__main__":
    main()

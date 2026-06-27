"""Fail early if gurobipy / matplotlib etc. are missing."""

from __future__ import annotations

from typing import Iterable, Optional


def ensure_runtime_requirements(
    *,
    solve_38regions: bool,
    visualize: bool,
    metrics: Optional[Iterable[str]] = None,
) -> None:
    """
    Import required packages and raise clear ImportError with install hints.

    - Always required: numpy, pandas, scikit-learn
    - Visualization: matplotlib
    - Solver: gurobipy
    - Memory stats: psutil (hard-required so run_record memory fields are filled)
    - Metric-specific optional modules are checked at metric call sites; we do not duplicate here.
    """
    missing: list[tuple[str, str]] = []

    def _req(mod: str, pip: str) -> None:
        try:
            __import__(mod)
        except Exception:
            missing.append((mod, pip))

    # Core
    _req("numpy", "pip install numpy")
    _req("pandas", "pip install pandas")
    _req("sklearn", "pip install scikit-learn")
    # Memory (we hard-require for reliable study artifacts)
    _req("psutil", "pip install psutil")

    if visualize:
        _req("matplotlib", "pip install matplotlib")

    if solve_38regions:
        _req("gurobipy", "pip install gurobipy  # or use your Gurobi installer/license")

    if missing:
        lines = [f"- {mod}: {cmd}" for mod, cmd in missing]
        raise ImportError(
            "Missing required packages:\n" + "\n".join(lines)
        )


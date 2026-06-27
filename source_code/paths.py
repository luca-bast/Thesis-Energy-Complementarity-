"""Paths relative to the _14_GIT project root."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def project_root() -> Path:
    """Return _14_GIT root directory (parent of ``source_code/``)."""
    return Path(__file__).resolve().parent.parent


def configs_dir() -> Path:
    return project_root() / "configs"


def default_run_configs_csv() -> Path:
    return configs_dir() / "run_configs.csv"


def input_data_dir() -> Path:
    return project_root() / "_01InputData"


def results_dir(name: str = "Results") -> Path:
    return project_root() / name


GUROBI_LICENSE_NAME = "gurobi.lic"


def gurobi_license_path(root: Path | None = None) -> Path:
    """Fixed license location: ``<project_root>/gurobi.lic``."""
    return (root or project_root()).resolve() / GUROBI_LICENSE_NAME


def configure_gurobi_license(root: Path | None = None, *, verbose: bool = False) -> Path | None:
    """
    Point Gurobi at ``gurobi.lic`` in the project root.

    No env-var or system fallback — if the file is missing, ``GRB_LICENSE_FILE`` is cleared
    so a stray external license is not picked up silently.
    """
    lic = gurobi_license_path(root)
    if lic.is_file():
        resolved = lic.resolve()
        os.environ["GRB_LICENSE_FILE"] = str(resolved)
        if verbose:
            print(f"Using Gurobi license: {resolved}")
        return resolved

    os.environ.pop("GRB_LICENSE_FILE", None)
    if verbose:
        print(
            f"Gurobi license not found at {lic}. "
            "Copy gurobi.lic.example to gurobi.lic and add your credentials."
        )
    return None


def ensure_project_on_path() -> Path:
    root = project_root()
    root_s = str(root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    configure_gurobi_license(root)
    return root

"""Project-root paths and Gurobi license configuration."""

from __future__ import annotations

import os
import sys
from pathlib import Path

GUROBI_LICENSE_NAME = "gurobi.lic"


def project_root() -> Path:
    """Return ``_16_NEW`` root (directory containing this file)."""
    return Path(__file__).resolve().parent


def gurobi_license_path(root: Path | None = None) -> Path:
    """Fixed license location: ``<project_root>/gurobi.lic``."""
    return (root or project_root()).resolve() / GUROBI_LICENSE_NAME


def configure_gurobi_license(root: Path | None = None, *, verbose: bool = False) -> Path:
    """
    Point Gurobi at ``gurobi.lic`` in the project root via ``GRB_LICENSE_FILE``.

    Clears any pre-existing ``GRB_LICENSE_FILE`` first so a restricted system
    license is not picked up instead of the project WLS file.
    """
    lic = gurobi_license_path(root)
    os.environ.pop("GRB_LICENSE_FILE", None)
    if not lic.is_file():
        raise FileNotFoundError(
            f"Gurobi license not found at {lic}. "
            f"Place {GUROBI_LICENSE_NAME} in the project root ({project_root()})."
        )
    resolved = lic.resolve()
    os.environ["GRB_LICENSE_FILE"] = str(resolved)
    if verbose:
        print(f"Using Gurobi license: {resolved}")
    return resolved


def ensure_project_on_path(root: Path | None = None) -> Path:
    """Add project root to ``sys.path`` and configure the Gurobi license."""
    base = (root or project_root()).resolve()
    base_s = str(base)
    if base_s not in sys.path:
        sys.path.insert(0, base_s)
    configure_gurobi_license(base)
    return base

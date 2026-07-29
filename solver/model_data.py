"""Region lists and reshape ``read_in`` outputs for Gurobi builders (no CSV I/O)."""

from __future__ import annotations

from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import gurobipy as gp  # noqa: F401

    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False

VRES_NAMES: List[str] = [
    "Wind (onshore)",
    "Wind (offshore)",
    "PV",
]

use_all_regions: bool = True
subset_n_regions: int = 7


def resolve_locations(regions: Sequence[str]) -> List[str]:
    """All regions from ``read_in``, or the first ``subset_n_regions`` (deterministic CSV order)."""
    regs = [str(r).strip() for r in regions]
    if not regs:
        raise ValueError("regions must be non-empty.")
    if use_all_regions:
        return list(regs)
    n = min(int(subset_n_regions), len(regs))
    return list(regs[:n])


def slice_distances(distances_km: pd.DataFrame, locations: List[str]) -> pd.DataFrame:
    out = distances_km.reindex(index=locations, columns=locations)
    missing = [
        (locations[i], locations[j])
        for i in range(len(locations))
        for j in range(len(locations))
        if i != j and pd.isna(out.iloc[i, j])
    ]
    if missing:
        raise ValueError(f"Distance matrix missing entries (examples): {missing[:10]}")
    return out


def read_in_column_names(locations: List[str], year: int) -> List[str]:
    """Column order matching ``read_in``: per region, 3 VRES then demand."""
    year_s = str(int(year))
    cols: List[str] = []
    for loc in locations:
        for tech in VRES_NAMES:
            cols.append(f"{tech} {year_s}{loc}")
        cols.append(f"El {year_s}{loc}")
    return cols


def hourly_df_to_solver_matrix(
    hourly_df: pd.DataFrame,
    locations: List[str],
    year: int,
) -> Tuple[np.ndarray, List[str]]:
    """Stack ``read_in`` columns in region blocks (3 VRES + demand per region)."""
    cols = read_in_column_names(locations, year)
    missing = [c for c in cols if c not in hourly_df.columns]
    if missing:
        raise ValueError(f"Missing columns in hourly_df: {missing[:5]}...")
    parts = [hourly_df[c].to_numpy(dtype=np.float64) for c in cols]
    t_min = min(len(p) for p in parts)
    return np.column_stack([p[:t_min] for p in parts]), cols


def vres_capacity_max_array(
    capacities: Mapping[str, float],
    locations: List[str],
) -> np.ndarray:
    """``(n_loc, 3)`` VRES max caps [GW] from ``read_in`` ``capacities`` dict."""
    out = np.zeros((len(locations), len(VRES_NAMES)), dtype=float)
    for i, loc in enumerate(locations):
        for v, tech in enumerate(VRES_NAMES):
            out[i, v] = float(capacities.get(f"{tech} {loc}"))
    if not np.all(np.isfinite(out)) or np.any(out < 0):
        raise ValueError("VRES capacity maxima from read_in must be finite and >= 0.")
    return out


def h2_cavern_max_from_capacities(
    capacities: Mapping[str, float],
    locations: List[str],
) -> Optional[pd.Series]:
    """Per-region salt cavern max [GWh] from ``read_in``; ``None`` if no salt data at all."""
    vals = {loc: float(capacities.get(f"Salt caverns {loc}", 0.0)) for loc in locations}
    if not any(v > 0 for v in vals.values()):
        return None
    return pd.Series(vals)


def all_neighbour_loc_pairs(n_loc: int) -> List[Tuple[int, int]]:
    return [(i, j) for i in range(n_loc) for j in range(i + 1, n_loc)]


def loc_pairs_from_eligibility(
    locations: List[str],
    eligibility: pd.DataFrame,
) -> List[Tuple[int, int]]:
    df = eligibility.reindex(index=locations, columns=locations)
    pairs: List[Tuple[int, int]] = []
    n = len(locations)
    for i in range(n):
        for j in range(i + 1, n):
            v = df.iloc[i, j]
            if pd.notna(v) and float(v) != 0.0:
                pairs.append((i, j))
    return pairs


def resolve_loc_pairs(
    locations: List[str],
    *,
    use_full_neighbours: bool,
    eligibility: Optional[pd.DataFrame] = None,
) -> List[Tuple[int, int]]:
    """
    DC/H2 link pairs for the LP.

    ``use_full_neighbours=True``: every region pair (complete graph; useful for small
    subset tests with ``use_all_regions=False``). ``False``: pairs from the
    transmission eligibility matrix only.
    """
    if use_full_neighbours:
        return all_neighbour_loc_pairs(len(locations))
    if eligibility is None:
        raise ValueError(
            "transmission eligibility matrix required when use_full_neighbours is False."
        )
    return loc_pairs_from_eligibility(locations, eligibility)

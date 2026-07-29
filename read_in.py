"""
Read hourly input data and regional VRES max-capacity map from ``_01InputData``.

Only module to read input CSVs from ``_01InputData``. 
PV is merged from openfield and rooftop to one unique merged PV tech with caps
added from openfield and rooftoop.
"""

from __future__ import annotations

from os.path import join
from warnings import simplefilter

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning


def _normalize_region_index(maxcap_df: pd.DataFrame) -> pd.DataFrame:
    out = maxcap_df.copy()
    out.index = out.index.astype(str).str.strip()
    return out


def _scalar_maxcap_gw(maxcap_df: pd.DataFrame | None, region: str, cap_col: str = "Cap_max_GW") -> float:
    if maxcap_df is None:
        return 0.0
    region = str(region).strip()
    if region not in maxcap_df.index:
        return 0.0
    row = maxcap_df.loc[region]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    val = row[cap_col] if cap_col in maxcap_df.columns else row.iloc[0]
    try:
        v = float(val)
    except (TypeError, ValueError):
        return 0.0
    return v if np.isfinite(v) and v > 0.0 else 0.0


def _combined_pv_maxcap_gw(cap_open: pd.DataFrame, cap_roof: pd.DataFrame, region: str) -> float:
    total = _scalar_maxcap_gw(cap_open, region) + _scalar_maxcap_gw(cap_roof, region)
    return total if total > 0.0 else 0.0


def read_in(folderpath: str, year: int) -> tuple[pd.DataFrame, dict[str, float], list[str]]:
    """
    Load hourly supply/demand table and regional MaxCap [GW] map.
    PV generation is same for rooftop and openfield, capacities of both are 
    added together to get one unique PV tech.

    Returns
    -------
    df
        Hourly DataFrame (GW / h), one column per VRES region and demand region.
    capacities
        MaxCap [GW] keyed by ``\"PV <region>\"``, ``\"Wind (onshore) <region>\"``, etc.
    regions
        NUTS2 region codes in the same order as the wind onshore CSV columns.
    """
    simplefilter(action="ignore", category=PerformanceWarning)
    simplefilter(action="ignore", category=FutureWarning)

    year = int(year)
    input_root = join(folderpath, "_01InputData")
    df = pd.DataFrame()
    eldata = pd.read_csv(join(input_root, "Demand", "El_demand_2050_DE_processed.csv"), index_col=0)
    wind = pd.read_csv(join(input_root, "WindOnshore", f"Winddata{year}.csv"), index_col=0)
    wind_off = pd.read_csv(join(input_root, "WindOffshore", f"Offshoredata{year}.csv"), index_col=0)
    pv = pd.read_csv(join(input_root, "PV", f"PVdata{year}.csv"), index_col=0)
    for region in wind.columns:
        region_s = str(region).strip()
        df[f"Wind (onshore) {year}{region_s}"] = wind[region]
        df[f"Wind (offshore) {year}{region_s}"] = wind_off[region]
        df[f"PV {year}{region_s}"] = pv[region]
        df[f"El {year}{region_s}"] = eldata[region]

    cap_open = _normalize_region_index(
        pd.read_csv(join(input_root, "PV", "MaxCap_NUTS2_OpenfieldPV.csv"), index_col=0)
    )
    cap_roof = _normalize_region_index(
        pd.read_csv(join(input_root, "PV", "MaxCap_NUTS2_RoofTopPV.csv"), index_col=0)
    )
    cap_wind_on = _normalize_region_index(
        pd.read_csv(join(input_root, "WindOnshore", "MaxCap_NUTS2_WindOnshore.csv"), index_col=0)
    )
    cap_wind_off = _normalize_region_index(
        pd.read_csv(join(input_root, "WindOffshore", "MaxCap_NUTS2_WindOffshore.csv"), index_col=0)
    )
    salt_path = join(input_root, "Salt caverns", "Hydrogencaverns_NUTS2_maxCap.csv")
    try:
        salt_df = pd.read_csv(salt_path, header=0)
    except OSError:
        salt_df = None

    regions = [str(r).strip() for r in wind.columns]
    capacities: dict[str, float] = {}
    for region in wind.columns:
        region_s = str(region).strip()
        capacities[f"PV {region_s}"] = _combined_pv_maxcap_gw(cap_open, cap_roof, region_s)
        capacities[f"Wind (onshore) {region_s}"] = _scalar_maxcap_gw(cap_wind_on, region_s)
        capacities[f"Wind (offshore) {region_s}"] = _scalar_maxcap_gw(cap_wind_off, region_s)
        if salt_df is not None and region_s in salt_df.columns:
            try:
                capacities[f"Salt caverns {region_s}"] = float(salt_df[region_s].iloc[0])
            except (TypeError, ValueError):
                capacities[f"Salt caverns {region_s}"] = 0.0
        else:
            capacities[f"Salt caverns {region_s}"] = 0.0
    return df, capacities, regions


def read_distances_km(folderpath: str) -> pd.DataFrame:
    """NUTS2 distance matrix [km] from ``_01InputData/Distances/Distances_NUTS2_DE.csv``."""
    path = join(folderpath, "_01InputData", "Distances", "Distances_NUTS2_DE.csv")
    return pd.read_csv(path, index_col=0)


def read_transmission_eligibility(folderpath: str) -> pd.DataFrame:
    """Neighbour/eligibility matrix from ``_01InputData/Distances/EligibilityNUTS2.csv``."""
    path = join(folderpath, "_01InputData", "Distances", "EligibilityNUTS2.csv")
    return pd.read_csv(path, index_col=0)


VRES_PREFIXES: tuple[str, ...] = ("Wind (onshore)", "Wind (offshore)", "PV")


def region_from_column(column: str, prefix: str) -> str:
    """Strip technology prefix and optional year from a ``read_in`` column name."""
    suffix = str(column)[len(prefix) + 1 :].strip()
    if len(suffix) >= 4 and suffix[:4].isdigit():
        suffix = suffix[4:].strip()
    return suffix


def capacity_key_for_vres_column(column: str) -> str | None:
    """Map a regional VRES CF column (e.g. ``PV 2018DE11``) to a MaxCap key (``PV DE11``)."""
    col = str(column).strip()
    for prefix in VRES_PREFIXES:
        if col.startswith(f"{prefix} "):
            return f"{prefix} {region_from_column(col, prefix)}"
    return None


def vres_column_names(hourly_df: pd.DataFrame) -> list[str]:
    """Regional VRES CF column names from a ``read_in`` (or aggregated) hourly table."""
    names: list[str] = []
    for prefix in VRES_PREFIXES:
        names.extend(str(c) for c in hourly_df.columns if str(c).startswith(f"{prefix} "))
    return names


def caps_by_vres_column(
    vres_columns: Sequence[str],
    capacities: Mapping[str, float],
) -> dict[str, float]:
    """Per-column MaxCap [GW] aligned with regional VRES series names."""
    cap_by_key = {str(k): float(v) for k, v in capacities.items()}
    out: dict[str, float] = {}
    for col in vres_columns:
        key = capacity_key_for_vres_column(str(col))
        if key is None:
            raise ValueError(f"Not a VRES column: {col!r}")
        out[str(col)] = float(cap_by_key.get(key, 0.0))
    if not out:
        raise ValueError("No VRES columns for caps_by_vres_column.")
    return out


def metric_input_hourly(hourly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Regional metric table: one CF column per region×tech, plus total ``demand``.

    Demand is the sum of all ``El …`` columns (or a single ``demand`` column if already
    present). Clustering still uses the full regional ``read_in`` table directly.
    """
    vres_cols = vres_column_names(hourly_df)
    if not vres_cols:
        raise ValueError("No VRES columns found for metric_input_hourly.")

    demand_el = [c for c in hourly_df.columns if str(c).startswith("El ")]
    if demand_el:
        demand = hourly_df[demand_el].sum(axis=1).to_numpy(dtype=np.float64)
    else:
        demand_names = [c for c in hourly_df.columns if str(c).lower() == "demand"]
        if not demand_names:
            raise ValueError(
                "No demand columns found (expected names starting with 'El ' or 'demand')."
            )
        demand = hourly_df[demand_names[0]].to_numpy(dtype=np.float64)

    out = hourly_df[vres_cols].copy()
    out["demand"] = demand
    return out

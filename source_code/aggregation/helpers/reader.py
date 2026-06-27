"""Read in energy system data as dataframe. Authors: Felix Engelhardt & Sebastian Kebrich"""
from pandas import read_csv, DataFrame
from os.path import join
from warnings import simplefilter
from pandas.errors import PerformanceWarning
import numpy as np


def _normalize_region_index(maxcap_df: DataFrame) -> DataFrame:
    """Strip index labels so NUTS2 codes match Wind/PV CSV column names."""
    out = maxcap_df.copy()
    out.index = out.index.astype(str).str.strip()
    return out


def _scalar_maxcap_gw(maxcap_df, region: str, cap_col: str = "Cap_max_GW") -> float:
    """Read one regional max-cap scalar from a NUTS2 MaxCap CSV (index = region)."""
    if maxcap_df is None:
        return 0.0
    region = str(region).strip()
    if region not in maxcap_df.index:
        return 0.0
    row = maxcap_df.loc[region]
    if isinstance(row, DataFrame):
        row = row.iloc[0]
    if cap_col in maxcap_df.columns:
        val = row[cap_col]
    else:
        val = row.iloc[0]
    try:
        v = float(val)
    except (TypeError, ValueError):
        return 0.0
    return v if np.isfinite(v) and v > 0.0 else 0.0


def _combined_pv_maxcap_gw(cap_open: DataFrame, cap_roof: DataFrame, region: str) -> float:
    """Open-field + rooftop max capacity [GW], matching ``load_vres_capacity_max_caps``."""
    open_cap = _scalar_maxcap_gw(cap_open, region)
    roof_cap = _scalar_maxcap_gw(cap_roof, region)
    total = open_cap + roof_cap
    return total if total > 0.0 else 0.0


def read_in(folderpath: str, years: list):
    """Generic read in function. All data is in GW / h / GWh if not otherwise specified."""

    simplefilter(action="ignore", category=PerformanceWarning)
    simplefilter(action="ignore", category=FutureWarning)

    input_root = join(folderpath, "_01InputData")
    df = DataFrame()
    Eldata = read_csv(join(input_root, "Demand", "El_demand_2050_DE_processed.csv"), index_col=0)
    for year in years:
        Winddata = read_csv(join(input_root, "WindOnshore", "Winddata" + str(year) + ".csv"), index_col=0)
        WindOffdata = read_csv(join(input_root, "WindOffshore", "Offshoredata" + str(year) + ".csv"), index_col=0)
        PVdata = read_csv(join(input_root, "PV", "PVdata" + str(year) + ".csv"), index_col=0)
        for region in Winddata.columns:
            region_s = str(region).strip()
            df["Wind (onshore) " + str(year) + region_s] = Winddata[region]
            df["Wind (offshore) " + str(year) + region_s] = WindOffdata[region]
            # One PV profile per region (same CSV column for open field and rooftop).
            df["PV " + str(year) + region_s] = PVdata[region]
            df["Open field PV " + str(year) + region_s] = PVdata[region]
            df["RoofTop PV " + str(year) + region_s] = PVdata[region]
            df["El " + str(year) + region_s] = Eldata[region]

    cap_open = _normalize_region_index(read_csv(join(input_root, "PV", "MaxCap_NUTS2_OpenfieldPV.csv"), index_col=0))
    cap_roof = _normalize_region_index(read_csv(join(input_root, "PV", "MaxCap_NUTS2_RoofTopPV.csv"), index_col=0))
    cap_wind_on = _normalize_region_index(read_csv(join(input_root, "WindOnshore", "MaxCap_NUTS2_WindOnshore.csv"), index_col=0))
    cap_wind_off = _normalize_region_index(read_csv(join(input_root, "WindOffshore", "MaxCap_NUTS2_WindOffshore.csv"), index_col=0))
    salt_path = join(input_root, "Salt caverns", "Hydrogencaverns_NUTS2_maxCap.csv")
    try:
        salt_df = read_csv(salt_path, header=0)
    except OSError:
        salt_df = None

    capacities = {}
    for region in Winddata.columns:
        region_s = str(region).strip()
        capacities["Open field PV " + region_s] = _scalar_maxcap_gw(cap_open, region_s)
        capacities["RoofTop PV " + region_s] = _scalar_maxcap_gw(cap_roof, region_s)
        capacities["PV " + region_s] = _combined_pv_maxcap_gw(cap_open, cap_roof, region_s)
        capacities["Wind (onshore) " + region_s] = _scalar_maxcap_gw(cap_wind_on, region_s)
        capacities["Wind (offshore) " + region_s] = _scalar_maxcap_gw(cap_wind_off, region_s)
        if salt_df is not None and region_s in salt_df.columns:
            try:
                capacities["Salt caverns " + region_s] = float(salt_df[region_s].iloc[0])
            except (TypeError, ValueError):
                capacities["Salt caverns " + region_s] = 0.0
        else:
            capacities["Salt caverns " + region_s] = 0.0
    return df, capacities

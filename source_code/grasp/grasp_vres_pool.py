"""
Shared VRES pool rules for GRASP pre-selection (forward and reverse).

Default initial set: top PV and top onshore wind by annual total production
(capacity-scaled profile sum). Offshore wind is excluded from the candidate pool.

Data loading mirrors ``load_regional_tsa_data`` / ``load_vres_capacity_max_caps``:
one PV time series per region (same CSV profile), capacity = open-field + rooftop max.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from source_code.aggregation.helpers.reader import read_in

# Hardcoded weather / profile year for GRASP pre-selection and full-model eval.
GRASP_DATA_YEAR = 2018

_VRES_KEY_RE = re.compile(r"^(.+?)\s+(\d{4})([A-Z0-9]+)$")

# Default construction seed (Algorithm 6 initial set I).
DEFAULT_INITIAL_PV_COUNT = 10
DEFAULT_INITIAL_ONSHORE_COUNT = 10

# Suggested forward-GRASP target_size (|I| after construction) on this instance:
# 64 ≈ VRES count in a known good full-model optimum; 76 = all eligible assets
# (positive capacity, offshore excluded — default parameters yield 76 series).
GRASP_TARGET_SIZE_RECOMMENDED_MIN = 64
GRASP_TARGET_SIZE_RECOMMENDED_MAX = 76

# Offshore wind is excluded from GRASP on this instance: parameters.py assigns
# ~3x higher cost factor than onshore (2.99 vs 1.0), making it uneconomic here.
_OFFSHORE_PREFIX = "Wind (offshore)"
_ONSHORE_PREFIX = "Wind (onshore)"
GRASP_PV_TECH = "PV"
# Legacy split-PV keys still recognised for parsing older results.
_PV_PREFIXES = (GRASP_PV_TECH, "Open field PV", "RoofTop PV")

GRASP_VRES_TYPES = ["Wind (onshore)", "Wind (offshore)", GRASP_PV_TECH]


def grasp_get_capacity_key(vres_key: str) -> str:
    """
    Map ``"Wind (onshore) 2018DE11"`` -> ``"Wind (onshore) DE11"``.

    Works for any 4-digit year prefix embedded in GRASP VRES keys.
    """
    key = str(vres_key).strip()
    m = _VRES_KEY_RE.match(key)
    if m:
        return f"{m.group(1).strip()} {m.group(3).strip()}"
    return key


def vres_technology_from_key(vres_key: str) -> str:
    """Return technology label from a VRES dict key (e.g. ``Wind (onshore) 2015DE11``)."""
    key = str(vres_key).strip()
    if key.startswith(_OFFSHORE_PREFIX):
        return "Wind (offshore)"
    if key.startswith(_ONSHORE_PREFIX):
        return "Wind (onshore)"
    if key.startswith("Open field PV"):
        return "Open field PV"
    if key.startswith("RoofTop PV"):
        return "RoofTop PV"
    if key.startswith(f"{GRASP_PV_TECH} "):
        return GRASP_PV_TECH
    return key.split(" ", 1)[0] if " " in key else key


def is_offshore_vres_key(vres_key: str) -> bool:
    return vres_technology_from_key(vres_key) == "Wind (offshore)"


def is_pv_vres_key(vres_key: str) -> bool:
    tech = vres_technology_from_key(vres_key)
    return tech == GRASP_PV_TECH or tech in ("Open field PV", "RoofTop PV")


def is_onshore_wind_vres_key(vres_key: str) -> bool:
    return vres_technology_from_key(vres_key) == "Wind (onshore)"


def filter_grasp_eligible_keys(
    vres_keys: Iterable[str],
    *,
    exclude_offshore: bool = True,
) -> List[str]:
    """Candidate pool G for GRASP (positive-capacity keys should be applied before this)."""
    out: List[str] = []
    for key in vres_keys:
        if exclude_offshore and is_offshore_vres_key(key):
            continue
        out.append(key)
    return out


def annual_total_production(
    vres_profiles: Mapping[str, np.ndarray],
    vres_key: str,
) -> float:
    """Total production over the profile horizon (capacity-scaled)."""
    return float(np.sum(np.asarray(vres_profiles[vres_key], dtype=np.float64)))


def select_default_initial_vres_keys(
    vres_profiles: Mapping[str, np.ndarray],
    eligible_keys: Sequence[str],
    *,
    pv_count: int = DEFAULT_INITIAL_PV_COUNT,
    onshore_count: int = DEFAULT_INITIAL_ONSHORE_COUNT,
) -> List[str]:
    """
    Top ``pv_count`` PV and top ``onshore_count`` onshore wind series by annual production.

    Offshore must already be removed from ``eligible_keys``.
    """
    pv_keys = [k for k in eligible_keys if is_pv_vres_key(k)]
    onshore_keys = [k for k in eligible_keys if is_onshore_wind_vres_key(k)]

    def by_production_desc(keys: List[str]) -> List[str]:
        return sorted(
            keys,
            key=lambda k: annual_total_production(vres_profiles, k),
            reverse=True,
        )

    selected: List[str] = []
    selected.extend(by_production_desc(pv_keys)[: max(0, int(pv_count))])
    selected.extend(by_production_desc(onshore_keys)[: max(0, int(onshore_count))])
    return selected


def region_from_grasp_key(vres_key: str, get_capacity_key_func=grasp_get_capacity_key) -> str:
    """Region id from a GRASP VRES key (e.g. ``DE11``)."""
    return grasp_get_capacity_key(vres_key).rsplit(" ", 1)[-1].strip()


def summarize_portfolio(
    selected_keys: Sequence[str],
    capacities: Mapping[str, float],
    get_capacity_key_func=grasp_get_capacity_key,
) -> Dict[str, Any]:
    """
    Aggregate portfolio statistics for selected VRES keys.

    Capacities are max GW per asset (combined PV per region). Offshore keys in
  ``selected_keys`` are counted if present but excluded from GRASP pool by default.
    """
    keys = list(selected_keys)
    n_pv = 0
    n_onshore = 0
    n_offshore = 0
    gw_pv = 0.0
    gw_onshore = 0.0
    gw_offshore = 0.0
    regions_pv: set = set()
    regions_onshore: set = set()

    for key in keys:
        cap = float(capacities.get(get_capacity_key_func(key), 0.0) or 0.0)
        if is_pv_vres_key(key):
            n_pv += 1
            gw_pv += cap
            regions_pv.add(region_from_grasp_key(key, get_capacity_key_func))
        elif is_onshore_wind_vres_key(key):
            n_onshore += 1
            gw_onshore += cap
            regions_onshore.add(region_from_grasp_key(key, get_capacity_key_func))
        elif is_offshore_vres_key(key):
            n_offshore += 1
            gw_offshore += cap

    gw_total = gw_pv + gw_onshore + gw_offshore
    return {
        "n_assets": len(keys),
        "n_pv": n_pv,
        "n_onshore": n_onshore,
        "n_offshore": n_offshore,
        "n_regions_pv": len(regions_pv),
        "n_regions_onshore": len(regions_onshore),
        "gw_pv": gw_pv,
        "gw_onshore": gw_onshore,
        "gw_offshore": gw_offshore,
        "gw_total": gw_total,
    }


def build_vres_profiles_and_eligible(
    VRES: Mapping[str, np.ndarray],
    capacities: Mapping[str, float],
    vres_keys: Sequence[str],
    get_capacity_key_func,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], List[str]]:
    """
    Capacity-scaled profiles and GRASP-eligible keys (cap > 0, offshore excluded).
    """
    vres_profiles: Dict[str, np.ndarray] = {}
    capacity_cache: Dict[str, float] = {}
    positive_cap_keys: List[str] = []
    for k in vres_keys:
        cap_key = get_capacity_key_func(k)
        cap = capacities.get(cap_key, 0)
        if cap > 0:
            positive_cap_keys.append(k)
            capacity_cache[k] = cap
            vres_profiles[k] = np.asarray(cap * VRES[k], dtype=np.float64)

    eligible = filter_grasp_eligible_keys(positive_cap_keys)
    return vres_profiles, capacity_cache, eligible


def clamp_grasp_target_size(
    target_size: int,
    max_eligible: int,
    *,
    log_callback=None,
) -> int:
    """
    Cap ``target_size`` to ``max_eligible`` (cannot select more VRES than exist in ``G``).

    On default parameters ``max_eligible`` is 76 (offshore excluded). Values above the pool
    are reduced to ``max_eligible``. Prefer ``target_size`` in
    [GRASP_TARGET_SIZE_RECOMMENDED_MIN, GRASP_TARGET_SIZE_RECOMMENDED_MAX] (64-76).
    """
    requested = int(target_size)
    cap = int(max_eligible)
    if cap <= 0:
        msg = (
            "[GRASP WARNING] Eligible VRES pool is empty (0 assets with positive capacity "
            "excluding offshore). Check _01InputData MaxCap CSVs and parameters.read_in."
        )
        print(msg, flush=True)
        if log_callback is not None:
            log_callback(msg)
        return requested
    if requested <= cap:
        return requested
    msg = (
        f"[GRASP WARNING] target_size={requested} exceeds eligible VRES pool size "
        f"({cap} assets without offshore). Clamping target_size to {cap}. "
        f"Suggested range: {GRASP_TARGET_SIZE_RECOMMENDED_MIN}-"
        f"{GRASP_TARGET_SIZE_RECOMMENDED_MAX} "
        f"({GRASP_TARGET_SIZE_RECOMMENDED_MIN} approx. known-good optimum portfolio size)."
    )
    print(msg, flush=True)
    if log_callback is not None:
        log_callback(msg)
    return cap


def _combined_pv_capacity_gw(raw_capacities: Mapping[str, float], region: str) -> float:
    """Open-field + rooftop max capacity [GW], matching ``load_vres_capacity_max_caps``."""
    region = str(region).strip()
    combined = float(raw_capacities.get(f"PV {region}", 0.0) or 0.0)
    if combined > 0.0:
        return combined
    open_cap = float(raw_capacities.get(f"Open field PV {region}", 0.0) or 0.0)
    roof_cap = float(raw_capacities.get(f"RoofTop PV {region}", 0.0) or 0.0)
    total = open_cap + roof_cap
    return total if total > 0.0 else 0.0


def build_grasp_vres_and_capacities(
    df: pd.DataFrame,
    raw_capacities: Mapping[str, float],
    regions: Sequence[str],
    *,
    year: int = GRASP_DATA_YEAR,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """
    Build GRASP VRES dict and capacity map with one combined PV series per region.

    PV profile: same hourly column as in ``load_regional_tsa_data`` (open-field CSV column).
    PV capacity: sum of open-field and rooftop ``Cap_max_GW`` per region.
    """
    vres: Dict[str, Any] = {}
    capacities: Dict[str, float] = {}
    year_s = str(year)
    for region in regions:
        region_s = str(region).strip()
        for wind_tech in ("Wind (onshore)", "Wind (offshore)"):
            col = f"{wind_tech} {year_s}{region_s}"
            vres[col] = df[col]
            capacities[f"{wind_tech} {region_s}"] = float(
                raw_capacities.get(f"{wind_tech} {region_s}", 0.0) or 0.0
            )
        pv_col = f"{GRASP_PV_TECH} {year_s}{region_s}"
        if pv_col not in df.columns:
            pv_col = f"Open field PV {year_s}{region_s}"
        vres[pv_col] = df[pv_col]
        capacities[f"{GRASP_PV_TECH} {region_s}"] = _combined_pv_capacity_gw(raw_capacities, region_s)
    return vres, capacities


def grasp_make_lists(
    VRES: Mapping[str, Any],
    demands: Mapping[str, Any],
    vres_types: Sequence[str],
    regions: Sequence[str],
    capacities: Mapping[str, float],
    get_capacity_key_func,
):
    """Like ``parameters.make_lists`` but uses the GRASP combined-PV capacity map."""
    demands_list = [demands[region].to_numpy() for region in regions]
    vres_keys = list(VRES.keys())
    vres_keys = [k for k in vres_keys if capacities.get(get_capacity_key_func(k), 0) != 0]
    vres_list = [VRES[key] for key in vres_keys]
    return vres_list, None, vres_keys, demands_list


def resolve_grasp_run_inputs(
    VRES: Optional[Mapping[str, Any]] = None,
    total_demands: Optional[Any] = None,
    regions: Optional[Sequence[str]] = None,
    VRES_types: Optional[Sequence[str]] = None,
    capacities: Optional[Mapping[str, float]] = None,
    demands: Optional[Mapping[str, Any]] = None,
    *,
    ctx: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Return a consistent GRASP input bundle (VRES + capacities + helpers).

    Callers must pass capacities with combined ``PV {region}`` keys when using
    year-prefixed PV profile keys (see ``grasp_get_capacity_key``).
    """
    base = dict(ctx or load_grasp_context())
    vres = VRES if VRES is not None else base["VRES"]
    caps = capacities if capacities is not None else base["capacities"]
    dem = demands if demands is not None else base["demands"]
    regs = list(regions if regions is not None else base["regions"])
    types = list(VRES_types if VRES_types is not None else base["VRES_types"])
    td = total_demands if total_demands is not None else base["total_demands"]

    pv_keys = [k for k in vres if is_pv_vres_key(k)]
    if pv_keys:
        sample_cap = float(caps.get(grasp_get_capacity_key(pv_keys[0]), 0.0) or 0.0)
        if sample_cap <= 0.0:
            if capacities is not None or VRES is not None:
                raise ValueError(
                    "GRASP capacities omit combined PV keys "
                    f"(expected e.g. {grasp_get_capacity_key(pv_keys[0])!r}). "
                    "Pass consistent VRES/capacities or omit both to use load_grasp_context()."
                )

    def _make_lists(V, d, t, r):
        return grasp_make_lists(V, d, t, r, caps, grasp_get_capacity_key)

    return {
        "VRES": vres,
        "capacities": caps,
        "demands": dem,
        "regions": regs,
        "VRES_types": types,
        "total_demands": td,
        "get_capacity_key": grasp_get_capacity_key,
        "make_lists": _make_lists,
        "year": base.get("year", GRASP_DATA_YEAR),
    }


def load_grasp_context(
    project_root: Optional[str] = None,
    *,
    year: int = GRASP_DATA_YEAR,
) -> Dict[str, Any]:
    """
    Load GRASP inputs aligned with the temporal-aggregation stack.

    Returns VRES, capacities, demands, regions, VRES_types, total_demands,
    get_capacity_key, and make_lists (GRASP-specific, combined-PV capacities).
    """
    if project_root is None:
        from source_code.paths import project_root as _git_root

        project_root = str(_git_root())
    df, raw_capacities = read_in(project_root, [year])
    wind_path = os.path.join(project_root, "_01InputData", "WindOnshore", f"Winddata{year}.csv")
    regions = list(pd.read_csv(wind_path, index_col=0).columns)

    vres, capacities = build_grasp_vres_and_capacities(
        df, raw_capacities, regions, year=year
    )
    year_s = str(year)
    demands = {region: df[f"El {year_s}{region}"] for region in regions}
    _, _, _, demands_list = grasp_make_lists(
        vres, demands, GRASP_VRES_TYPES, regions, capacities, grasp_get_capacity_key
    )
    total_demands = np.sum(demands_list, axis=0)

    return {
        "VRES": vres,
        "capacities": capacities,
        "demands": demands,
        "regions": regions,
        "VRES_types": GRASP_VRES_TYPES,
        "total_demands": total_demands,
        "get_capacity_key": grasp_get_capacity_key,
        "make_lists": lambda V, d, t, r: grasp_make_lists(
            V, d, t, r, capacities, grasp_get_capacity_key
        ),
        "year": year,
    }

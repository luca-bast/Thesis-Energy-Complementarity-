"""GRASP pool loading, metric scoring, local search, and solver bridge."""

from __future__ import annotations

import re
from typing import Any, Literal

import numpy as np

from metrics.metrics_helper import build_day_cache, evaluate_metric_score
from paths import project_root
from read_in import read_distances_km, read_in, read_transmission_eligibility
from solver.build_full import build_and_solve_full
from solver.model_data import (
    VRES_NAMES,
    hourly_df_to_solver_matrix,
    resolve_loc_pairs,
    resolve_locations,
    slice_distances,
    vres_capacity_max_array,
    h2_cavern_max_from_capacities,
)
from solver import model_data

RCL_SIZE = 10 
DEFAULT_INITIAL_PV = 10
DEFAULT_INITIAL_ONSHORE = 10

_VRES_KEY_RE = re.compile(r"^(.+?)\s+(\d{4})([A-Z0-9]+)$") 


def parse_grasp_asset_key(vres_key: str) -> dict[str, str]:
    """Parse a VRES column key into raw, tech, region, and capacity_key fields."""
    key = str(vres_key).strip()
    m = _VRES_KEY_RE.match(key)
    if m:
        tech = m.group(1).strip()
        region = m.group(3).strip()
        return {
            "raw": key,
            "tech": tech,
            "region": region,
            "capacity_key": f"{tech} {region}",
        }
    parts = key.rsplit(" ", 1)
    if len(parts) == 2:
        return {
            "raw": key,
            "tech": parts[0].strip(),
            "region": parts[1].strip(),
            "capacity_key": key,
        }
    return {"raw": key, "tech": key, "region": key, "capacity_key": key}


def grasp_asset_is_offshore(asset: dict[str, str]) -> bool:
    return asset["tech"] == "Wind (offshore)"


def grasp_asset_is_onshore_wind(asset: dict[str, str]) -> bool:
    return asset["tech"] == "Wind (onshore)"


def grasp_asset_is_pv(asset: dict[str, str]) -> bool:
    return asset["tech"] == "PV"


def load_grasp_pool(*, year: int) -> dict[str, Any]:
    """Eligible PV + onshore assets (positive cap, offshore excluded), raw CF profiles.

    Returns keys: year, regions, profiles, capacity_cache, eligible_keys, day_cache.
    """
    root = str(project_root())
    hourly_df, capacities, regions = read_in(root, year)
    year_s = str(int(year))
    raw_vres: dict[str, np.ndarray] = {}
    cap_map: dict[str, float] = dict(capacities)
    for region in regions:
        rs = str(region).strip()
        for tech in ("Wind (onshore)", "Wind (offshore)", "PV"):
            col = f"{tech} {year_s}{rs}"
            raw_vres[col] = np.asarray(hourly_df[col].to_numpy(), dtype=np.float64)

    profiles: dict[str, np.ndarray] = {}
    capacity_cache: dict[str, float] = {}
    eligible_keys: list[str] = []
    for key, series in raw_vres.items():
        asset = parse_grasp_asset_key(key)
        if grasp_asset_is_offshore(asset): # exclude offshore
            continue
        cap = float(cap_map.get(asset["capacity_key"], 0.0) or 0.0)
        if cap <= 0.0:
            continue
        eligible_keys.append(key)
        capacity_cache[key] = cap
        profiles[key] = np.asarray(series, dtype=np.float64)

    if not eligible_keys:
        raise ValueError("GRASP eligible pool is empty (check MaxCap CSVs).")
    day_cache = build_day_cache(hourly_df, capacities, hours_per_period=24)
    return {
        "year": int(year),
        "regions": tuple(str(r) for r in regions),
        "profiles": profiles,
        "capacity_cache": capacity_cache,
        "eligible_keys": eligible_keys,
        "day_cache": day_cache,
    }


def clamp_target_size(target_size: int, pool_size: int) -> int:
    k = int(target_size)
    if k < 1:
        raise ValueError("target_size must be >= 1.")
    return min(k, int(pool_size))


def select_initial_seed_keys(
    pool: dict[str, Any],
    *,
    pv_count: int = DEFAULT_INITIAL_PV,
    onshore_count: int = DEFAULT_INITIAL_ONSHORE,
) -> list[str]:
    """Top PV and onshore regions by annual cap-scaled production. 
    As each unit of a tech has same costs, this is equal to total generation per cost 
    """
    eligible = pool["eligible_keys"]
    pv_keys = [k for k in eligible if grasp_asset_is_pv(parse_grasp_asset_key(k))]
    on_keys = [k for k in eligible if grasp_asset_is_onshore_wind(parse_grasp_asset_key(k))]

    def by_prod(keys: list[str]) -> list[str]:
        profiles = pool["profiles"]
        caps = pool["capacity_cache"]
        return sorted(
            keys,
            key=lambda k: float(caps[k] * profiles[k].sum()),
            reverse=True,
        )

    out: list[str] = []
    out.extend(by_prod(pv_keys)[: max(0, int(pv_count))])
    out.extend(by_prod(on_keys)[: max(0, int(onshore_count))])
    return out


def local_search_swaps(
    pool: dict[str, Any],
    current_keys: list[str],
    unused_keys: set[str],
    *,
    metric_name: str,
    metric_param: float | None,
    scaling_method: str,
    verbose: bool = False,
) -> tuple[list[str], float, int]:
    """Best-improving 1-swap local search until local optimum."""
    keys = list(current_keys)
    unused = set(unused_keys)
    day_cache = pool["day_cache"]
    score = float(
        evaluate_metric_score(
            day_cache, None, metric_name, metric_param,
            scaling_method=scaling_method, vres=keys,
        )
    )
    n_swaps = 0

    while True:
        best_score = score
        best_out: int | None = None
        best_in: str | None = None
        for out_i, out_key in enumerate(keys): #try out each possible 1-in-1-out swap
            for in_key in unused:
                trial = keys[:out_i] + keys[out_i + 1 :] + [in_key] #key - out + in
                trial_score = float(
                    evaluate_metric_score(
                        day_cache, None, metric_name, metric_param,
                        scaling_method=scaling_method, vres=trial,
                    )
                )
                if trial_score < best_score - 1e-12:
                    best_score = trial_score
                    best_out = out_i
                    best_in = in_key
        if best_out is None or best_in is None:
            break
        removed = keys.pop(best_out)
        keys.append(best_in)
        unused.remove(best_in)
        unused.add(removed)
        score = best_score
        n_swaps += 1
        if verbose:
            print(f"    LS swap: score={score:.6g}, total_swaps={n_swaps}")

    return keys, score, n_swaps


def mask_vres_capacity_for_selection(
    vres_capacity_max: np.ndarray,
    locations: list[str],
    selected_vres_keys: list[str],
) -> np.ndarray:
    """Zero max caps except for selected (region, tech) pairs.
    Helper for solver -> set all capacities to 0 except for selected VRES
    """
    vcm = np.asarray(vres_capacity_max, dtype=np.float64).copy()
    loc_index = {loc: i for i, loc in enumerate(locations)}
    tech_to_j = {name: j for j, name in enumerate(VRES_NAMES)}
    masked = np.zeros_like(vcm)
    for key in selected_vres_keys:
        parsed = parse_grasp_asset_key(key)
        tech = parsed["tech"]
        if tech not in tech_to_j:
            raise ValueError(f"Unknown tech {tech!r} in {key!r}.")
        i = loc_index.get(parsed["region"])
        j = tech_to_j[tech]
        if i is None:
            raise ValueError(f"Region {parsed['region']!r} not in solver locations.")
        masked[i, j] = vcm[i, j]
    return masked


def solve_grasp_selection(
    pool: dict[str, Any],
    selected_vres_keys: list[str],
    *,
    year: int,
    use_all_regions: bool,
    use_full_neighbours: bool,
    verbose: bool = True,
) -> dict[str, Any]:
    """Full-horizon ESOM with non-selected VRES max capacity set to zero."""
    root = str(project_root())
    prev = model_data.use_all_regions
    model_data.use_all_regions = bool(use_all_regions)
    try:
        locs = resolve_locations(list(pool["regions"]))
        hourly_df, capacities, _ = read_in(root, year)
        hourly_data, _ = hourly_df_to_solver_matrix(hourly_df, locs, year)
        loc_pairs = resolve_loc_pairs(
            locs,
            use_full_neighbours=use_full_neighbours,
            eligibility=read_transmission_eligibility(root),
        )
        vcm = mask_vres_capacity_for_selection( # restrict solver by setting capacitites of non selected VRES to 0
            vres_capacity_max_array(capacities, locs),
            locs,
            selected_vres_keys,
        )
        _, sol = build_and_solve_full( # otherwise exact full model esom as usual
            hourly_data=hourly_data,
            distances_km=slice_distances(read_distances_km(root), locs),
            vres_capacity_max=vcm,
            h2_cavern_max_cap=h2_cavern_max_from_capacities(capacities, locs),
            locations=locs,
            loc_pairs=loc_pairs,
            verbose=verbose,
            use_full_neighbours=use_full_neighbours,
        )
        return dict(sol) if sol else {}
    finally:
        model_data.use_all_regions = prev


GraspMode = Literal["forward", "backward"]

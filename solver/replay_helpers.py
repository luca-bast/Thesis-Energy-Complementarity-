"""Fixed investments and replay epsilon bands for full-horizon Gurobi replays."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from solver.model_data import VRES_NAMES


def _parse_pair_key(key: Any) -> Optional[Tuple[str, str]]:
    if isinstance(key, (tuple, list)) and len(key) == 2:
        return (str(key[0]), str(key[1]))
    if isinstance(key, str):
        if "|" in key:
            a, b = key.split("|", 1)
            return (a, b)
        if "," in key:
            a, b = key.split(",", 1)
            return (a.strip(), b.strip())
    return None


def _fix_var_to_value(var: Any, value: float, *, var_name: str, tol_abs: float = 1e-6, tol_rel: float = 1e-8) -> None:
    v = float(value)
    old_lb = float(var.LB)
    old_ub = float(var.UB)
    scale = max(1.0, abs(old_lb), abs(old_ub), abs(v))
    tol = max(float(tol_abs), float(tol_rel) * scale)
    if v < old_lb - tol or v > old_ub + tol:
        raise ValueError(
            f"Cannot fix {var_name}={v:.9g}: outside existing bounds [{old_lb:.9g}, {old_ub:.9g}]."
        )
    # Avoid false bound violations from tiny serialization/solver rounding drift.
    if abs(v - old_lb) <= tol:
        v = old_lb
    elif abs(v - old_ub) <= tol:
        v = old_ub
    var.LB = v
    var.UB = v


def _narrow_var_to_max_based_band(
    var: Any,
    x_star: float,
    epsilon: float,
    cap_max: float,
    *,
    var_name: str,
    tol_abs: float = 1e-6,
    tol_rel: float = 1e-8,
) -> None:
    """
    Restrict var to [x* - ε·M, x* + ε·M] intersected with existing variable bounds,
    where M is the technology capacity ceiling (input max or artificial UB).
    """
    xs = float(x_star)
    old_lb = float(var.LB)
    old_ub = float(var.UB)
    scale = max(1.0, abs(old_lb), abs(old_ub), abs(xs))
    tol = max(float(tol_abs), float(tol_rel) * scale)
    if xs < old_lb - tol or xs > old_ub + tol:
        raise ValueError(
            f"Cannot band {var_name} around reference {xs:.9g}: outside existing bounds "
            f"[{old_lb:.9g}, {old_ub:.9g}]."
        )
    cm = float(cap_max)
    if not np.isfinite(cm) or cm < 0.0:
        raise ValueError(f"{var_name}: cap_max must be finite and non-negative (got {cm}).")
    eps = float(epsilon)
    if eps < 0.0:
        raise ValueError(f"{var_name}: epsilon must be non-negative (got {eps}).")
    half_width = eps * cm
    lo = xs - half_width
    hi = xs + half_width
    new_lb = max(old_lb, lo)
    new_ub = min(old_ub, hi)
    if new_lb > new_ub + tol:
        raise ValueError(
            f"Inconsistent investment band for {var_name}: reference={xs:.9g}, epsilon={eps:g}, cap_max={cm:g} "
            f"-> interval [{lo:.9g}, {hi:.9g}] does not overlap variable bounds [{old_lb:.9g}, {old_ub:.9g}]."
        )
    var.LB = new_lb
    var.UB = new_ub


def _apply_fixed_investments(
    *,
    fixed_investments: Dict[str, Dict[Any, float]],
    locs: List[str],
    loc_pairs: List[Tuple[int, int]],
    cap_vres: Dict[Tuple[int, int], Any],
    cap_li: Any,
    cap_dc: Any,
    cap_h2: Optional[Any],
    h2_store_locs: List[int],
    cap_ely: Any,
    cap_ccgt: Any,
    cap_h2pipe: Any,
    vres_capacity_max: np.ndarray,
    li_cap_ub_gwh: np.ndarray,
    dc_cap_ub_gw: float,
    ely_cap_ub_gw: float,
    ccgt_cap_ub_gw: float,
    h2_cap_ub_gwh: np.ndarray,
    h2pipe_cap_ub_gw: float,
    band_epsilon: Optional[float] = None,
) -> None:
    if not fixed_investments:
        return

    vcm = np.asarray(vres_capacity_max, dtype=float)
    li_ub = np.asarray(li_cap_ub_gwh, dtype=float)
    h2_ub = np.asarray(h2_cap_ub_gwh, dtype=float)

    def _band_eps() -> Optional[float]:
        if band_epsilon is None:
            return None
        e = float(band_epsilon)
        return e if e > 0.0 else None

    eps = _band_eps()

    loc_to_i = {str(loc): i for i, loc in enumerate(locs)}
    pair_to_idx: Dict[Tuple[str, str], int] = {}
    for idx, (i, j) in enumerate(loc_pairs):
        a, b = str(locs[i]), str(locs[j])
        pair_to_idx[(a, b)] = idx
        pair_to_idx[(b, a)] = idx
    tech_to_v = {name: v for v, name in enumerate(VRES_NAMES)}
    h2_loc_to_hi = {str(locs[i]): hi for hi, i in enumerate(h2_store_locs)}

    for k, val in (fixed_investments.get("capacities_vres") or {}).items():
        if not isinstance(k, str) or "|" not in k:
            continue
        loc, tech = k.split("|", 1)
        i = loc_to_i.get(str(loc))
        v = tech_to_v.get(str(tech))
        if i is None or v is None:
            continue
        vk = (i, v)
        if vk not in cap_vres:
            if abs(float(val)) <= 1e-9:
                continue
            raise ValueError(f"Requested fixed cap for missing variable cap_vres[{loc}|{tech}]={val}.")
        cap_max = float(vcm[i, v])
        if eps is None:
            _fix_var_to_value(cap_vres[vk], float(val), var_name=f"cap_vres[{loc}|{tech}]")
        else:
            _narrow_var_to_max_based_band(
                cap_vres[vk], float(val), eps, cap_max, var_name=f"cap_vres[{loc}|{tech}]"
            )

    for loc, val in (fixed_investments.get("capacities_li") or {}).items():
        i = loc_to_i.get(str(loc))
        if i is not None:
            cap_max = float(li_ub[i])
            if eps is None:
                _fix_var_to_value(cap_li[i], float(val), var_name=f"cap_li[{loc}]")
            else:
                _narrow_var_to_max_based_band(cap_li[i], float(val), eps, cap_max, var_name=f"cap_li[{loc}]")

    dc_map = fixed_investments.get("capacities_dc") or fixed_investments.get("capacities_transmission") or {}
    for k, val in dc_map.items():
        pair = _parse_pair_key(k)
        if pair is None:
            continue
        idx = pair_to_idx.get((pair[0], pair[1]))
        if idx is not None:
            cm = float(dc_cap_ub_gw)
            if eps is None:
                _fix_var_to_value(cap_dc[idx], float(val), var_name=f"cap_dc[{pair[0]}|{pair[1]}]")
            else:
                _narrow_var_to_max_based_band(
                    cap_dc[idx], float(val), eps, cm, var_name=f"cap_dc[{pair[0]}|{pair[1]}]"
                )

    for loc, val in (fixed_investments.get("capacities_ely") or {}).items():
        i = loc_to_i.get(str(loc))
        if i is not None:
            cm = float(ely_cap_ub_gw)
            if eps is None:
                _fix_var_to_value(cap_ely[i], float(val), var_name=f"cap_ely[{loc}]")
            else:
                _narrow_var_to_max_based_band(cap_ely[i], float(val), eps, cm, var_name=f"cap_ely[{loc}]")

    for loc, val in (fixed_investments.get("capacities_ccgt") or {}).items():
        i = loc_to_i.get(str(loc))
        if i is not None:
            cm = float(ccgt_cap_ub_gw)
            if eps is None:
                _fix_var_to_value(cap_ccgt[i], float(val), var_name=f"cap_ccgt[{loc}]")
            else:
                _narrow_var_to_max_based_band(cap_ccgt[i], float(val), eps, cm, var_name=f"cap_ccgt[{loc}]")

    for loc, val in (fixed_investments.get("capacities_h2") or {}).items():
        hi = h2_loc_to_hi.get(str(loc))
        if hi is None:
            if abs(float(val)) <= 1e-9:
                continue
            raise ValueError(f"Requested fixed cap_h2 for non-cavern location {loc}: {val}.")
        if cap_h2 is not None:
            reg_i = int(h2_store_locs[hi])
            cap_max = float(h2_ub[reg_i])
            if eps is None:
                _fix_var_to_value(cap_h2[hi], float(val), var_name=f"cap_h2[{loc}]")
            else:
                _narrow_var_to_max_based_band(cap_h2[hi], float(val), eps, cap_max, var_name=f"cap_h2[{loc}]")

    for k, val in (fixed_investments.get("capacities_h2pipe") or {}).items():
        pair = _parse_pair_key(k)
        if pair is None:
            continue
        idx = pair_to_idx.get((pair[0], pair[1]))
        if idx is not None:
            cm = float(h2pipe_cap_ub_gw)
            if eps is None:
                _fix_var_to_value(cap_h2pipe[idx], float(val), var_name=f"cap_h2pipe[{pair[0]}|{pair[1]}]")
            else:
                _narrow_var_to_max_based_band(
                    cap_h2pipe[idx], float(val), eps, cm, var_name=f"cap_h2pipe[{pair[0]}|{pair[1]}]"
                )

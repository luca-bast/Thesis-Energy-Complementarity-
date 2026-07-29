"""Medoid LS 1-swap: incremental (_eval_unit_candidate) vs full recompute.

Compares apply_unit_swap + fill_repr_errors_map with incremental _eval_unit_candidate.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.local_search.helpers.mapping import apply_unit_swap
from algorithms.local_search.helpers.objective import (
    combine_weighted_terms,
    fill_repr_errors_map,
    precompute_orig_baselines,
)
from algorithms.local_search.local_search_medoid import _eval_unit_candidate
from metrics.metrics_helper import build_day_cache
from read_in import read_in


def main() -> None:
    hourly, capacities, _ = read_in(str(ROOT), 2018)
    hpp = 4
    vres = ["Wind (onshore) 2018DE24", "Wind (onshore) 2018DE25"]
    el = ["El 2018DE24", "El 2018DE25"]
    df = hourly[vres + el].iloc[:20].copy()
    n = 5
    cache = build_day_cache(df, capacities, hours_per_period=hpp)

    map0 = [4, 4, 2, 2, 4]
    typicals = [2, 4]
    unit = frozenset({1})
    k_prime = 2
    metric, scaling = "efficiency_metric", "horizon_balance"

    baseline = precompute_orig_baselines(
        cache, n, metric, None, scaling_method=scaling,
        daily_weight=1.0, weekly_weight=1.0, weekly_alpha=3,
    )
    map_src = list(map0)
    _, daily0, weekly0 = fill_repr_errors_map(map_src, baseline, n, weekly_alpha=3)

    fast_obj, fast_g, d_up, w_up = _eval_unit_candidate(
        map_src, unit, k_prime, typical_period_ids=typicals,
        orig_baseline=baseline, n_periods=n,
        daily_err=daily0, weekly_err=weekly0,
        global_weight=1.0, daily_weight=1.0, weekly_weight=1.0, worst_m=None,
    )
    if map_src != map0:
        raise SystemExit("map_src not restored")

    daily_f, weekly_f = daily0.copy(), weekly0.copy()
    for o, e in d_up:
        daily_f[o] = e
    for c, e in w_up:
        weekly_f[c] = e

    map_full = list(map0)
    apply_unit_swap(map_full, unit, k_prime, typicals)
    g_full, daily_full, weekly_full = fill_repr_errors_map(map_full, baseline, n, weekly_alpha=3)
    full_obj = combine_weighted_terms(
        g_full, daily_full, weekly_full,
        global_weight=1.0, daily_weight=1.0, weekly_weight=1.0, worst_m=None,
    )

    print(f"map after swap = {map_full}")
    print(f"full recompute obj     = {full_obj:.10g}")
    print(f"fast (incremental) obj = {fast_obj:.10g}")
    print(f"full global = {g_full:.10g}")
    print(f"fast global = {fast_g:.10g}")
    print(f"full daily  = {np.array2string(daily_full, precision=6, suppress_small=True)}")
    print(f"fast daily  = {np.array2string(daily_f, precision=6, suppress_small=True)}")
    print(f"full weekly = {np.array2string(weekly_full, precision=6, suppress_small=True)}")
    print(f"fast weekly = {np.array2string(weekly_f, precision=6, suppress_small=True)}")
    print(f"|obj diff|={abs(fast_obj - full_obj):.3e}")
    if abs(fast_obj - full_obj) > 1e-10:
        raise SystemExit("obj mismatch")
    if abs(fast_g - g_full) > 1e-10:
        raise SystemExit("global mismatch")
    if np.max(np.abs(daily_f - daily_full)) > 1e-12 or np.max(np.abs(weekly_f - weekly_full)) > 1e-12:
        raise SystemExit("daily/weekly mismatch")
    print("ok")


if __name__ == "__main__":
    main()

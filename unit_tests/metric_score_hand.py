"""Hand-check evaluate_metric_score plumbing (scaling + day slice + map_src).

Compares against iloc mapped day blocks, CF×MaxCap, then _efficiency_metric on that supply.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrics.metric_defs import _efficiency_metric
from metrics.metrics_helper import build_day_cache, evaluate_metric_score
from read_in import read_in


def main() -> None:
    hourly, caps, _ = read_in(str(ROOT), 2018)
    hpp = 4
    # 7 days (0..6) 
    vres = ["Wind (onshore) 2018DE24", "Wind (onshore) 2018DE25"]
    el = ["El 2018DE24", "El 2018DE25"]
    df = hourly[vres + el].iloc[: 7 * hpp].copy()
    cache = build_day_cache(df, caps, hours_per_period=hpp)

    # --- 1) plain calendar days [4,5,6] ---
    days_plain = [4, 5, 6]
    fast_plain = evaluate_metric_score(
        cache, days_plain, "efficiency_metric", None, scaling_method="full_capacity"
    )

    supply_parts, dem_parts = [], []
    for d in days_plain:
        sl = slice(d * hpp, (d + 1) * hpp)
        g = np.zeros(hpp)
        for c in vres:
            region = c[-4:]
            g = g + df[c].iloc[sl].to_numpy(dtype=float) * float(caps[f"Wind (onshore) {region}"])
        supply_parts.append(g)
        dem_parts.append(df[el].iloc[sl].sum(axis=1).to_numpy(dtype=float))
    hand = _efficiency_metric([np.concatenate(supply_parts)], np.concatenate(dem_parts))

    print("-- plain days (no map_src) --")
    print(f"days_plain = {days_plain}")
    print(f"hand  score = {hand:.10g}")
    print(f"fast  score = {fast_plain:.10g}")
    print(f"|diff|      = {abs(fast_plain - hand):.3e}")
    if abs(fast_plain - hand) > 1e-10:
        raise SystemExit("plain mismatch")

    # --- 2) score days [0,1,2] but map them to [4,5,6] ---
    # map_src[d] = which real day is used at calendar position d
    # aggregated days then equal days_plain from above, so should return the same metric score
    map_src = [4, 5, 6, 3, 4, 5, 6]  # 0->4, 1->5, 2->6; rest unused
    days_mapped = [0, 1, 2]
    sources = [map_src[d] for d in days_mapped]
    print("\n-- mapped days [0,1,2] -> [4,5,6] (same TS as days_plain) --")
    print(f"map_src     = {map_src}")
    print(f"days_mapped = {days_mapped}  -> sources {sources}")
    if sources != days_plain:
        raise SystemExit("test setup bug: sources != days_plain")

    fast_mapped = evaluate_metric_score(
        cache,
        days_mapped,
        "efficiency_metric",
        None,
        scaling_method="full_capacity",
        map_src=map_src,
    )
    print(f"fast plain  = {fast_plain:.10g}")
    print(f"fast mapped = {fast_mapped:.10g}")
    print(f"|diff|      = {abs(fast_mapped - fast_plain):.3e}")
    if abs(fast_mapped - fast_plain) > 1e-10:
        raise SystemExit("map_src mismatch (mapped score != plain score)")
    print("ok")


if __name__ == "__main__":
    main()

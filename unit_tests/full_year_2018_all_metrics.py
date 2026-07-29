"""Print all complementarity metrics on full year 2018."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrics.metrics_helper import build_day_cache, evaluate_metric_score
from read_in import read_in

METRICS = [
    ("lp_error", 1.0),
    ("lp_error", 3.0),
    ("efficiency_metric", None),
    ("pearson_one_minus_r", None),
    ("spearman_one_minus_rho", None),
    ("kendall_one_minus_tau", None),
    ("cantor_tvci_one_minus_index", None),
    ("borba_brito_kappa_original", None),
    ("load_tracking_index_nr", None),
    ("lolp", None),
    ("storage_under_axis", None),
    ("max_storage", None),
    ("extremevalue_longest_darklull", None),
    ("extremevalue_perc_days_under_x", 0.3),
    ("extremevalue_perc_days_under_x", 0.5),
    ("darklull", None),
]


def main() -> None:
    hourly, capacities, regions = read_in(str(ROOT), 2018)
    cache = build_day_cache(hourly, capacities, hours_per_period=24)
    T = 8760
    print(f"2018 full year, {len(regions)} regions, scaling=full_capacity\n")
    print(f"{'metric':<48} {'score':>14} {'score*T':>14}")
    print("-" * 78)
    for name, param in METRICS:
        label = name if param is None else f"{name} (param={param:g})"
        t0 = time.perf_counter()
        try:
            s = float(evaluate_metric_score(cache, None, name, param, scaling_method="full_capacity"))
            print(f"{label:<48} {s:14.10g} {s * T:14.10g}  ({time.perf_counter() - t0:.1f}s)")
        except Exception as exc:  # noqa: BLE001
            print(f"{label:<48} ERROR: {exc}")


if __name__ == "__main__":
    main()

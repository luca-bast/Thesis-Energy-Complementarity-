"""
Partition means / synth / LP profiles vs hand.

Hand oracles:
  - iloc cluster averages (ground-up means)
  - aggregate_df_mean (stitched represented year; allowed oracle)

Under test (each compared to hand):
  - build_partition_state mean_cf / mean_demand
  - synthetical_from_labels
  - tsa_profiles_from_means (recon year == aggregate_df_mean in solver layout)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.local_search.helpers.partition_state import build_partition_state
from clustering.aggregate import aggregate_df_mean
from clustering.tsam import synthetical_from_labels
from metrics.metrics_helper import build_day_cache
from read_in import read_in
from solver.build_aggregated import tsa_profiles_from_means
from solver.model_data import hourly_df_to_solver_matrix


def main() -> None:
    hourly, capacities, _ = read_in(str(ROOT), 2018)
    hpp, year, k = 4, 2018, 2
    assign = [0, 0, 1, 1, 0]
    locs = ["DE24", "DE25"]
    cols = []
    for r in locs:
        for tech in ("Wind (onshore)", "Wind (offshore)", "PV"):
            cols.append(f"{tech} {year}{r}")
        cols.append(f"El {year}{r}")
    df = hourly[cols].iloc[:20].copy()
    cache = build_day_cache(df, capacities, hours_per_period=hpp)
    vres = list(cache["vres_names"])
    el = [c for c in df.columns if str(c).startswith("El ")]

    # --- hand means: plain iloc averages ---
    hand_cf = {name: np.zeros((k, hpp)) for name in vres}
    hand_d = np.zeros((k, hpp))
    for ki in range(k):
        members = [o for o, a in enumerate(assign) if a == ki]
        for name in vres:
            hand_cf[name][ki] = sum(
                df[name].iloc[o * hpp : (o + 1) * hpp].to_numpy(dtype=float) for o in members
            ) / len(members)
        hand_d[ki] = sum(
            df[el].iloc[o * hpp : (o + 1) * hpp].sum(axis=1).to_numpy(dtype=float) for o in members
        ) / len(members)

    state = build_partition_state(cache, list(assign), k)
    synth = synthetical_from_labels(df, assign, hours_per_period=hpp)

    print("=== means: hand (iloc) vs state vs synthetical_from_labels ===")
    for ki in range(k):
        print(f"\ncluster {ki} members={[o for o, a in enumerate(assign) if a == ki]}")
        for i, name in enumerate(vres):
            h = hand_cf[name][ki]
            s = state["mean_cf"][i, ki]
            y = synth.loc[ki][name].to_numpy(dtype=float)
            print(f"  {name}")
            print(f"    hand  = {np.array2string(h, precision=4, suppress_small=True)}")
            print(f"    state = {np.array2string(s, precision=4, suppress_small=True)}")
            print(f"    synth = {np.array2string(y, precision=4, suppress_small=True)}")
            if np.max(np.abs(s - h)) > 1e-12 or np.max(np.abs(y - h)) > 1e-12:
                raise SystemExit(f"mean_cf mismatch {name} k={ki}")
        hd, sd = hand_d[ki], state["mean_demand"][ki]
        yd = synth.loc[ki][el].sum(axis=1).to_numpy(dtype=float)
        print(f"  demand")
        print(f"    hand  = {np.array2string(hd, precision=4, suppress_small=True)}")
        print(f"    state = {np.array2string(sd, precision=4, suppress_small=True)}")
        print(f"    synth = {np.array2string(yd, precision=4, suppress_small=True)}")
        if np.max(np.abs(sd - hd)) > 1e-12 or np.max(np.abs(yd - hd)) > 1e-12:
            raise SystemExit(f"mean_demand mismatch k={ki}")

    # --- hand year: aggregate_df_mean; under test: tsa_profiles_from_means ---
    print("\n=== year matrix: hand aggregate_df_mean vs tsa_profiles_from_means ===")
    mapping = [(o, assign[o]) for o in range(5)]
    hand_year = aggregate_df_mean(df, hpp, assign, synth)
    hand_mat, _ = hourly_df_to_solver_matrix(hand_year, locs, year)
    profiles, cluster_order, _ = tsa_profiles_from_means(synth, mapping, hpp, locs, year)
    fast_mat = np.vstack([profiles[int(cluster_order[o])] for o in range(5)])

    # also: each day in aggregate_df_mean must equal hand mean of its cluster
    for o in range(5):
        ki = assign[o]
        block = hand_year.iloc[o * hpp : (o + 1) * hpp]
        for name in vres:
            if np.max(np.abs(block[name].to_numpy(dtype=float) - hand_cf[name][ki])) > 1e-12:
                raise SystemExit(f"aggregate_df_mean day {o} != hand mean cluster {ki}")

    print("hand (aggregate_df_mean -> solver matrix):")
    print(np.array2string(hand_mat, precision=4, suppress_small=True))
    print("fast (tsa_profiles_from_means recon):")
    print(np.array2string(fast_mat, precision=4, suppress_small=True))
    d = float(np.max(np.abs(fast_mat - hand_mat)))
    print(f"max|fast-hand|={d:.3e}  cluster_order={cluster_order.tolist()}")
    if d > 1e-10:
        raise SystemExit("year matrix mismatch")
    print("ok")


if __name__ == "__main__":
    main()

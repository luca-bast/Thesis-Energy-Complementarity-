"""
tsa_profiles_from_medoids vs hand represented year.

Hand oracle: aggregate_df (and a plain iloc stitch — same numbers).
Under test: profiles + cluster_order from tsa_profiles_from_medoids.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.local_search.helpers.mapping import day_mapping_to_pairs
from clustering.aggregate import aggregate_df
from read_in import read_in
from solver.build_aggregated import tsa_profiles_from_medoids


def main() -> None:
    hourly, _, _ = read_in(str(ROOT), 2018)
    hpp = 4
    cols = ["Wind (onshore) 2018DE24", "Wind (onshore) 2018DE25", "El 2018DE24", "El 2018DE25"]
    df = hourly[cols].iloc[:20].copy()
    map_src = [4, 4, 2, 2, 4]
    typical_ids = [2, 4]
    mapping = day_mapping_to_pairs(map_src)
    matrix = df.to_numpy(dtype=float)

    # hand
    hand_iloc = np.vstack([matrix[map_src[o] * hpp : (map_src[o] + 1) * hpp] for o in range(5)])
    hand_agg = aggregate_df(df, hpp, mapping).to_numpy(dtype=float)

    # under test
    profiles, cluster_order, _ = tsa_profiles_from_medoids(matrix, hpp, mapping, typical_ids)
    fast = np.vstack([profiles[int(cluster_order[o])] for o in range(5)])
    expect_k = [typical_ids.index(map_src[o]) for o in range(5)]

    print(f"cluster_order hand = {expect_k}")
    print(f"cluster_order fast = {cluster_order.tolist()}")
    print("hand (iloc stitch):")
    print(np.array2string(hand_iloc, precision=4, suppress_small=True))
    print("hand (aggregate_df):")
    print(np.array2string(hand_agg, precision=4, suppress_small=True))
    print("fast (tsa_profiles_from_medoids recon):")
    print(np.array2string(fast, precision=4, suppress_small=True))

    d_iloc = float(np.max(np.abs(fast - hand_iloc)))
    d_agg = float(np.max(np.abs(fast - hand_agg)))
    d_hands = float(np.max(np.abs(hand_iloc - hand_agg)))
    print(f"max|fast-iloc|={d_iloc:.3e}  max|fast-aggregate_df|={d_agg:.3e}  max|iloc-aggregate_df|={d_hands:.3e}")
    if d_iloc > 1e-12 or d_agg > 1e-12 or d_hands > 1e-12:
        raise SystemExit("mismatch")
    if cluster_order.tolist() != expect_k:
        raise SystemExit("cluster_order mismatch")
    print("ok")


if __name__ == "__main__":
    main()

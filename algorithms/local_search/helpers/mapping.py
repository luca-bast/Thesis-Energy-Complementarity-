"""Mapping vectors and pairs for medoid local search."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from clustering.aggregate import MappingPair


def day_mapping_to_pairs(day_to_typical: Sequence[int]) -> list[MappingPair]:
    return [(int(o), int(day_to_typical[o])) for o in range(len(day_to_typical))]


def apply_typical_self_map(day_to_typical: list[int], typical_period_ids: Sequence[int]) -> None:
    """Enforce ``f(k)=k`` for each calendar typical day ``k``."""
    for k in typical_period_ids:
        ki = int(k)
        if 0 <= ki < len(day_to_typical):
            day_to_typical[ki] = ki


def _collapse_unit_to_typical(day_to_typical: Sequence[int], unit: frozenset[int]) -> int:
    """
    Majority typical for a swap unit (fixed-neighbour start projection).
    Ties: typical of the lowest-index day in the unit.

    Used for fixing initial representations when using fixed neighbors ie enforcing f(k)=k 
    """
    members = sorted(int(o) for o in unit)
    if not members:
        raise ValueError("swap unit must be non-empty.")
    counts: dict[int, int] = {}
    for o in members:
        k = int(day_to_typical[o])
        counts[k] = counts.get(k, 0) + 1
    max_count = max(counts.values())
    winners = [k for k, c in counts.items() if c == max_count]
    if len(winners) == 1:
        return int(winners[0])
    else:
        return int(day_to_typical[members[0]])


def _project_mapping_onto_swap_units(
    day_to_typical: list[int],
    swap_units: list[frozenset[int]],
) -> None:
    """Force one typical per swap unit (fixed-neighbour feasible start)."""
    for unit in swap_units:
        if not unit:
            continue
        k = _collapse_unit_to_typical(day_to_typical, unit)
        for o in unit:
            day_to_typical[int(o)] = k


def random_day_mapping(
    n_periods: int,
    swap_units: list[frozenset[int]],
    typical_period_ids: Sequence[int],
) -> list[int]:
    """Random ``k'`` per swap unit, then ``f(k)=k`` for typicals."""
    k_list = [int(k) for k in typical_period_ids]
    if not k_list:
        raise ValueError("typical_period_ids must be non-empty.")
    day_to_typical = [0] * int(n_periods)
    for unit in swap_units:
        k_prime = int(np.random.choice(k_list))
        for o in unit:
            day_to_typical[int(o)] = k_prime
    apply_typical_self_map(day_to_typical, k_list)
    return day_to_typical


def assign_to_fixed_medoids(
    hourly_df,
    typical_period_ids: Sequence[int],
    *,
    hours_per_period: int = 24,
) -> list[int]:
    """Map each day to the nearest typical (squared Euclidean on ``period_features`` ie data of a day).
    -> Heuristic initial representation.
    
    Equal to k-medoids mapping with fixed given typicals K 
    """
    from clustering.tsam import period_features

    fixed = [int(k) for k in typical_period_ids]
    if not fixed:
        raise ValueError("typical_period_ids must be non-empty.")
    hpp = int(hours_per_period)
    X = period_features(hourly_df, hpp)
    n_periods = int(X.shape[0])
    typical_arr = np.asarray(fixed, dtype=int)
    for t in typical_arr:
        if t < 0 or t >= n_periods:
            raise ValueError(f"typical day {int(t)} out of range [0, {n_periods}).")
    diff = X[:, None, :] - X[typical_arr][None, :, :]
    d2 = (diff * diff).sum(axis=2) # squared euclidean
    return [int(typical_arr[j]) for j in np.argmin(d2, axis=1)]


def heuristic_day_mapping(
    hourly_df,
    n_periods: int,
    typical_period_ids: Sequence[int],
    *,
    hours_per_period: int,
    swap_units: list[frozenset[int]] | None = None,
) -> list[int]:
    """Nearest-typical map for a heuristic restart; optional unit projection for FN."""
    fixed_typical_ids = [int(k) for k in typical_period_ids]
    day_to_typical = assign_to_fixed_medoids(
        hourly_df,
        fixed_typical_ids,
        hours_per_period=int(hours_per_period),
    )
    if len(day_to_typical) != int(n_periods):
        raise ValueError(
            f"fixed-medoid mapping length {len(day_to_typical)} != n_periods {int(n_periods)}."
        )
    if swap_units is not None:
        _project_mapping_onto_swap_units(day_to_typical, swap_units)
    apply_typical_self_map(day_to_typical, fixed_typical_ids)
    return day_to_typical


def unit_current_typical(day_to_typical: Sequence[int], unit: frozenset[int]) -> int:
    vals = {int(day_to_typical[int(o)]) for o in unit}
    if len(vals) != 1:
        raise ValueError(f"swap unit {sorted(unit)} has inconsistent typicals: {vals}")
    return int(next(iter(vals)))


def identity_map(n_periods: int) -> list[int]:
    """``map_src[o] = o`` (original calendar day at each horizon position)."""
    return list(range(int(n_periods)))


def apply_unit_swap(
    map_src: list[int],
    unit: frozenset[int],
    k_prime: int,
    typical_period_ids: Sequence[int],
) -> dict[int, int]:
    """Assign ``k_prime`` to ``unit`` in place; restore ``f(k)=k``; return undo map."""
    saved = {int(o): int(map_src[int(o)]) for o in unit}
    for o in unit:
        map_src[int(o)] = int(k_prime)
    apply_typical_self_map(map_src, typical_period_ids)
    return saved


def revert_unit_swap(map_src: list[int], saved: dict[int, int]) -> None:
    """Restore ``map_src`` after ``apply_unit_swap``."""
    for o, val in saved.items():
        map_src[int(o)] = int(val)

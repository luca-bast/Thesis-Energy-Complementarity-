"""
Seasonal coloring for typical periods keyed by representative calendar day index.

Assumes **Northern Hemisphere** semantics: day index ``0`` is the first day of the
simulation year (often 1 January). Season bands are defined on fractional position
within the horizon so non-365 lengths still behave sensibly.

Each **season band** uses several RGB stops (e.g. blue: turquoise → teal → steel →
navy) so nearby calendar days still move through a **wide hue range** within “blue”.

When building a full palette for **K typical periods** (usually ~10), indices that
share the same band are **evenly spaced** along that band’s stops for strong mutual
contrast. Non-typical days are not part of this palette (they stay gray in plots).

Standalone ``seasonal_rgba_for_typical_day`` (e.g. scatter plots without the full K
list) uses calendar position within the band only, with the same multi-stop ramps.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.colors import ListedColormap
import matplotlib.colors as mcolors

# Fractional-year edges [0, 1). Order: blue → yellow → summer → peak → summer → yellow → blue
_YEAR_EDGES = [0.0, 0.20, 0.32, 0.48, 0.58, 0.72, 0.87, 1.0]
_BAND_KEYS = ["blue", "yellow", "summer", "peak", "summer", "yellow", "blue"]

# Several stops per band (RGB 0–1), left→right = earlier→later within that band on the calendar.
_BAND_STOPS: Dict[str, np.ndarray] = {
    "blue": np.array(
        [
            [0.12, 0.74, 0.82],  # turquoise / cyan
            [0.06, 0.63, 0.69],  # dark cyan
            [0.18, 0.55, 0.85],  # bright azure
            [0.22, 0.42, 0.75],  # royal
            [0.12, 0.28, 0.55],  # navy
            [0.07, 0.12, 0.28],  # deep blue
        ]
    ),
    "yellow": np.array(
        [
            [0.98, 0.93, 0.45],  # light lemon
            [0.95, 0.82, 0.25],  # gold
            [0.90, 0.72, 0.15],  # amber
            [0.78, 0.58, 0.12],  # ochre
            [0.62, 0.48, 0.12],  # bronze-leaning (still reads as yellow family)
        ]
    ),
    "summer": np.array(
        [
            [0.98, 0.68, 0.35],  # light orange
            [0.96, 0.55, 0.22],  # orange
            [0.92, 0.42, 0.15],  # deep orange
            [0.85, 0.33, 0.14],  # red-orange
            [0.75, 0.22, 0.18],  # brick
        ]
    ),
    "peak": np.array(
        [
            [0.92, 0.28, 0.22],  # tomato red
            [0.82, 0.18, 0.16],  # strong red
            [0.68, 0.10, 0.14],  # crimson
            [0.52, 0.08, 0.12],  # dark red
            [0.38, 0.06, 0.10],  # wine
        ]
    ),
}


def _fractional_year(day_index: int, n_days: int) -> float:
    if n_days <= 0:
        return 0.0
    d = int(np.clip(day_index, 0, n_days - 1))
    return (float(d) + 0.5) / float(n_days)


def _segment_index_and_u(t: float) -> Tuple[int, float, str]:
    """Segment index along _YEAR_EDGES, within-segment coordinate u in [0, 1], band key."""
    x = float(t) % 1.0
    nseg = len(_YEAR_EDGES) - 1
    for i in range(nseg):
        lo, hi = _YEAR_EDGES[i], _YEAR_EDGES[i + 1]
        last = i == nseg - 1
        in_seg = (lo <= x < hi) or (last and lo <= x <= hi and hi >= 1.0)
        if in_seg:
            span = hi - lo
            u = 0.5 if span <= 1e-12 else float(np.clip((x - lo) / span, 0.0, 1.0))
            return i, u, _BAND_KEYS[i]
    return nseg - 1, 0.5, _BAND_KEYS[-1]


def _interpolate_stops(stops: np.ndarray, u: float) -> np.ndarray:
    """Linear RGB interpolation along stops; u in [0, 1]."""
    stops = np.asarray(stops, dtype=float)
    if stops.shape[0] == 0:
        return np.array([0.4, 0.4, 0.4])
    if stops.shape[0] == 1:
        return stops[0].copy()
    u = float(np.clip(u, 0.0, 1.0))
    n = stops.shape[0]
    pos = u * (n - 1)
    i0 = int(np.floor(pos))
    i1 = min(i0 + 1, n - 1)
    w = pos - i0
    return (1.0 - w) * stops[i0] + w * stops[i1]


def _rgb_from_band_and_u(band_key: str, u: float) -> np.ndarray:
    stops = _BAND_STOPS.get(band_key, _BAND_STOPS["blue"])
    return _interpolate_stops(stops, u)


def _mild_jitter_rgb(rgb: np.ndarray, typical_index: int, day_index: int) -> Tuple[float, float, float, float]:
    """Small deterministic tweak so adjacent slots are not identical after rounding."""
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    h, s, v = mcolors.rgb_to_hsv([r, g, b])
    seed = (int(typical_index) * 10009 + int(day_index) * 30011 + 17) % 1000
    dh = (seed % 11) / 360.0 - 0.015
    ds = ((seed // 11) % 7) / 200.0 - 0.015
    dv = ((seed // 77) % 7) / 120.0 - 0.025
    h = (h + dh) % 1.0
    s = float(np.clip(s + ds, 0.2, 1.0))
    v = float(np.clip(v + dv, 0.25, 1.0))
    r2, g2, b2 = mcolors.hsv_to_rgb([h, s, v])
    return (float(r2), float(g2), float(b2), 1.0)


def seasonal_rgba_for_typical_day(
    day_index: int,
    typical_index: int,
    n_days: int,
) -> Tuple[float, float, float, float]:
    """
    RGBA for one typical period when the **full K-set is not available** (e.g. scatter).

    Uses calendar position within its season band along the multi-stop ramp.
    """
    t = _fractional_year(day_index, n_days)
    _, u, band = _segment_index_and_u(t)
    rgb = _rgb_from_band_and_u(band, u)
    return _mild_jitter_rgb(rgb, typical_index, day_index)


def _rgba_list_k_spread(typical_period_days: Sequence[int], k: int, n_days: int) -> List[Tuple[float, float, float, float]]:
    """
    K typical colors with extra separation: within each season band, spread indices
    evenly along that band’s color stops.
    """
    k = int(max(1, k))
    d_max = max(0, n_days - 1)
    days: List[int] = []
    for j in range(k):
        if j < len(typical_period_days):
            days.append(int(np.clip(int(typical_period_days[j]), 0, d_max)))
        elif typical_period_days:
            days.append(int(np.clip(int(typical_period_days[-1]), 0, d_max)))
        else:
            days.append(min(j, d_max))

    meta: List[Tuple[int, str, float, int]] = []
    for j in range(k):
        d = days[j]
        t = _fractional_year(d, n_days)
        _, u_nat, band = _segment_index_and_u(t)
        meta.append((j, band, u_nat, d))

    by_band: Dict[str, List[Tuple[int, str, float, int]]] = defaultdict(list)
    for row in meta:
        by_band[row[1]].append(row)

    out: List[Optional[Tuple[float, float, float, float]]] = [None] * k
    margin = 0.07
    usable = 1.0 - 2.0 * margin

    for _band, members in by_band.items():
        m = len(members)
        members_sorted = sorted(members, key=lambda x: x[2])
        for rank, (j, _, u_nat, d) in enumerate(members_sorted):
            if m <= 1:
                u = u_nat
            else:
                u = margin + usable * (rank / (m - 1))
            rgb = _rgb_from_band_and_u(_band, u)
            out[j] = _mild_jitter_rgb(rgb, j, d)

    for j in range(k):
        if out[j] is None:
            d = days[j]
            t = _fractional_year(d, n_days)
            _, u, band = _segment_index_and_u(t)
            rgb = _rgb_from_band_and_u(band, u)
            out[j] = _mild_jitter_rgb(rgb, j, d)

    return [out[j] for j in range(k) if out[j] is not None]


def seasonal_rgba_list_for_typical_days(
    typical_period_days: Sequence[int],
    n_days: int,
) -> List[Tuple[float, float, float, float]]:
    """
    One RGBA per entry in ``typical_period_days`` (length K), with K-aware contrast
    within shared season bands. Order matches input (typical index order).
    """
    days = [int(x) for x in typical_period_days]
    k = len(days)
    if k == 0:
        return []
    return _rgba_list_k_spread(days, k, n_days)


def infer_representative_days_from_cluster_order(cluster_order: np.ndarray, k: int) -> List[int]:
    """
    When true medoid indices are unavailable, use the first original period assigned to
    each typical as a calendar proxy for seasonal coloring.
    """
    co = np.asarray(cluster_order, dtype=int).ravel()
    out: List[int] = []
    for j in range(int(max(0, k))):
        idx = np.where(co == j)[0]
        out.append(int(idx[0]) if idx.size else 0)
    return out


def resolve_typical_period_days(
    typical_period_ids: Optional[Sequence[int]],
    cluster_order: Optional[np.ndarray],
    k: int,
    n_days: int,
) -> List[int]:
    """
    Prefer explicit medoid/original day ids; otherwise infer from ``cluster_order``.
    """
    k = int(max(0, k))
    if k <= 0:
        return []
    d_max = max(0, n_days - 1)

    def clip(d: int) -> int:
        return int(np.clip(d, 0, d_max))

    raw = [int(x) for x in typical_period_ids] if typical_period_ids else []
    inferred: Optional[List[int]] = None
    if cluster_order is not None and np.asarray(cluster_order).size:
        inferred = infer_representative_days_from_cluster_order(np.asarray(cluster_order), k)

    out: List[int] = []
    for j in range(k):
        if j < len(raw):
            out.append(clip(raw[j]))
        elif inferred is not None:
            out.append(clip(inferred[j]))
        else:
            out.append(clip(j))
    return out


def listed_colormap_for_typical_periods(
    typical_period_days: Sequence[int],
    k: int,
    n_days: int,
) -> ListedColormap:
    """``ListedColormap`` for imshow labels ``0 .. k-1`` (typical index order)."""
    k = int(max(1, k))
    days = [int(x) for x in typical_period_days]
    if len(days) < k:
        pad = k - len(days)
        tail = days[-1] if days else 0
        days = list(days) + [tail] * pad
    colors = _rgba_list_k_spread(days[:k], k, n_days)
    return ListedColormap(colors)


def typical_period_color_map_rgba(
    typical_period_days: Sequence[int],
    k: int,
    n_days: int,
) -> Dict[int, Tuple[float, float, float, float]]:
    """Map typical index → RGBA for bar charts."""
    k = int(max(1, k))
    days = [int(x) for x in typical_period_days]
    if len(days) < k:
        pad = k - len(days)
        tail = days[-1] if days else 0
        days = list(days) + [tail] * pad
    clrs = _rgba_list_k_spread(days[:k], k, n_days)
    return {i: clrs[i] for i in range(k)}

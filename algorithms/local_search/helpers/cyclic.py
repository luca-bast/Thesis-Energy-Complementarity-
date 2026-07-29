"""Cyclic calendar day windows for local-search weekly error terms.
-> Day 365 is predecessor of day 1
"""

from __future__ import annotations

# Half-width: weekly window is days [c - alpha, c + alpha] (length 2*alpha+1).
DEFAULT_WEEKLY_ALPHA = 3


def cyclic_day_window(center: int, alpha: int, n_periods: int) -> list[int]:
    """Inclusive cyclic window ``[center - alpha, center + alpha]``."""
    c = int(center)
    a = int(alpha)
    n = int(n_periods)
    if n < 1:
        raise ValueError("n_periods must be >= 1.")
    return [((c + d) % n) for d in range(-a, a + 1)]


def weekly_centers_touching_days(
    days,
    n_periods: int,
    *,
    alpha: int = DEFAULT_WEEKLY_ALPHA,
) -> list[int]:
    """
    Centers ``c`` whose cyclic window intersects any day in ``days``
    (cyclic distance ``|c - d| <= alpha``).
    Helper to compute touched weekly scores - when doing a 1 swap for some 
    day o, then weekly scores centered around o+-1, o+-2, ..., o+-alpha are touched, 
    and need to be re-evaluated
    """
    centers: set[int] = set()
    a = int(alpha)
    n = int(n_periods)
    if n < 1 or a < 0:
        return []
    for d in days:
        di = int(d)
        for off in range(-a, a + 1):
            centers.add((di + off) % n)
    return sorted(centers)

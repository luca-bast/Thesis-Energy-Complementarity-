"""
Runtime helpers that are not part of aggregation logic itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional


def safe_rss_bytes() -> Optional[int]:
    """Best-effort current process RSS in bytes."""
    try:
        import os
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except (ImportError, OSError, ValueError):
        return None


def safe_peak_rss_bytes() -> Optional[int]:
    """Best-effort peak process memory in bytes (platform-dependent)."""
    try:
        import os
        import psutil  # type: ignore

        mi = psutil.Process(os.getpid()).memory_info()
        peak = getattr(mi, "peak_wset", None)  # Windows
        if peak is not None:
            return int(peak)
        return int(getattr(mi, "rss"))
    except (ImportError, OSError, ValueError, AttributeError):
        return None


@contextmanager
def phase_probe(run_info: Dict[str, Any], phase_name: str) -> Iterator[None]:
    """
    Context manager that records timing and memory fields in run_info.

    Writes:
      - timing_<phase_name>_s
      - memory_<phase_name>_rss_before_bytes
      - memory_<phase_name>_rss_after_bytes
      - memory_<phase_name>_rss_peak_bytes
    """
    import time

    before = safe_rss_bytes()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        after = safe_rss_bytes()
        peak = safe_peak_rss_bytes()
        run_info[f"timing_{phase_name}_s"] = float(time.perf_counter() - t0)
        run_info[f"memory_{phase_name}_rss_before_bytes"] = before
        run_info[f"memory_{phase_name}_rss_after_bytes"] = after
        run_info[f"memory_{phase_name}_rss_peak_bytes"] = max(
            [x for x in (before, after, peak) if x is not None],
            default=None,
        )


@dataclass
class SeedStream:
    """
    Monotonic reproducible seed generator.

    Start from one base seed per task/run and consume a new seed every time
    a new stochastic decision stream is needed.
    """

    base_seed: Optional[int]
    counter: int = 0

    def next_seed(self) -> Optional[int]:
        if self.base_seed is None:
            return None
        seed = int(self.base_seed) + int(self.counter)
        self.counter += 1
        return seed

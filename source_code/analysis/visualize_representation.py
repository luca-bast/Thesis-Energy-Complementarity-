"""
Visualize the typical-day representation as two horizontal "bars" (like the dashboard).

Inputs
------
Reads `run_record.json` (nested schema written by `source_code.aggregation.helpers.run_record_io`).

Plot
----
Two horizontal bars (optional first bar):
- Bar 1 (optional): highlight which days are the chosen typical days (non-typical = gray).
- Bar 2: day-to-typical mapping (each day colored by its representing typical day).

Standalone output
-----------------
`plot_typical_days_bar` writes only bar 1 (same colors and gray as in the combined figure).

Rules
-----
- `show_typ_days=False` disables bar 1.
- For mean-based typical days (`run_context.represent_by_actual_typical_periods=False`), bar 1 is
  always disabled (it has no meaning).
- No title, no legend.
- X axis is in days with ticks at 1, 50, 100, ..., 365 (adapted to N days).
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from source_code.analysis.seasonal_typical_colors import (
    listed_colormap_for_typical_periods,
    resolve_typical_period_days,
)


def _load_run_record(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_representation(rec: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ctx = rec.get("run_context") if isinstance(rec.get("run_context"), dict) else {}
    pipe = rec.get("pipeline") if isinstance(rec.get("pipeline"), dict) else {}
    rep = pipe.get("representation") if isinstance(pipe.get("representation"), dict) else None
    if rep is None:
        raise ValueError(
            "run_record.json is missing pipeline.representation. "
            "Re-run with the updated pipeline or ensure representation details are attached."
        )
    return ctx, rep


def _label_colormap(
    mode: str,
    typical_period_ids: List[Any],
    labels: np.ndarray,
    k: int,
) -> ListedColormap:
    """Seasonal palette (winter blue → summer red/yellow) for regular and irregular runs."""
    n_days = int(labels.size)
    raw = [int(x) for x in typical_period_ids] if typical_period_ids else None
    days = resolve_typical_period_days(raw, labels, k, n_days)
    return listed_colormap_for_typical_periods(days, k, n_days)


def _style_representation_x_axis(ax: Any, n_days: int) -> None:
    tick_days = [1]
    for d in (50, 100, 150, 200, 250, 300, 350):
        if d < n_days:
            tick_days.append(d)
    if n_days not in tick_days:
        tick_days.append(n_days)
    tick_pos = [d - 1 for d in tick_days]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([str(d) for d in tick_days])
    ax.set_xlim(-0.5, n_days - 0.5)
    ax.set_xlabel("")
    ax.set_title("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="y", left=False)


def _labels_from_irregular_representation(rep: Dict[str, Any]) -> np.ndarray:
    """
    Convert irregular segment representation (segment_typical + segment_lengths in hours)
    into a day-level label vector so segments appear as merged day blocks.
    """
    seg_typ = rep.get("segment_typical")
    seg_len = rep.get("segment_lengths")
    if seg_typ is None or seg_len is None:
        raise ValueError("pipeline.representation missing segment_typical/segment_lengths for irregular mode.")

    seg_typical = np.asarray(seg_typ, dtype=int).ravel()
    seg_lengths_h = np.asarray(seg_len, dtype=int).ravel()
    if seg_typical.size != seg_lengths_h.size:
        raise ValueError(
            f"segment_typical length ({seg_typical.size}) != segment_lengths length ({seg_lengths_h.size})."
        )
    total_h = int(np.sum(seg_lengths_h))
    if total_h <= 0:
        raise ValueError("Irregular representation has non-positive total hours.")

    # Expand to hourly labels (contiguous segments), then downsample to day labels (24h blocks).
    hourly = np.repeat(seg_typical, seg_lengths_h)
    n_days = int(total_h // 24)
    if n_days <= 0:
        raise ValueError(f"Irregular representation has <24h total ({total_h}h).")
    hourly = hourly[: n_days * 24]
    day_labels = hourly.reshape(n_days, 24)[:, 0]
    return day_labels.astype(int)


def _load_representation_plot_data(run_record_path: str) -> Tuple[Dict[str, Any], Dict[str, Any], np.ndarray, int, int, List[Any]]:
    """
    Returns (ctx, rep, labels, n_days, k, typical_period_ids).
    """
    rec = _load_run_record(run_record_path)
    ctx, rep = _get_representation(rec)
    mode = str(rep.get("mode", "")).strip().lower()
    if mode not in ("regular", "regular_with_fixed_neighbours", "full_horizon", "irregular"):
        raise ValueError(
            f"visualize_representation.py supports regular-style + irregular representation; got mode={mode!r}."
        )
    typical_period_ids = list(rep.get("typical_period_ids") or [])
    if mode == "irregular":
        labels = _labels_from_irregular_representation(rep)
    else:
        cluster_order = rep.get("cluster_order")
        if cluster_order is None:
            raise ValueError("pipeline.representation.cluster_order is missing.")
        labels = np.asarray(cluster_order, dtype=int).ravel()
    n_days = int(labels.size)
    if n_days <= 0:
        raise ValueError("cluster_order is empty.")
    k = int(np.max(labels)) + 1 if labels.size else max(1, len(typical_period_ids))
    k = max(k, int(len(typical_period_ids) or 1))
    return ctx, rep, labels, n_days, k, typical_period_ids


def _typical_day_bar_matrix(typical_period_ids: List[Any], n_days: int) -> np.ndarray:
    typ_ids = [int(x) for x in typical_period_ids]
    typ_pos_to_k = {pid: ki for ki, pid in enumerate(typ_ids)}
    typ_bar = np.full((1, n_days), -1, dtype=int)
    for d in range(n_days):
        ki = typ_pos_to_k.get(int(d))
        if ki is not None:
            typ_bar[0, d] = int(ki)
    return typ_bar


def plot_typical_days_bar(
    run_record_path: str,
    *,
    out_path: Optional[str] = None,
    dpi: int = 150,
) -> plt.Figure:
    """
    Single horizontal bar: calendar days that are selected medoids/typical periods colored by
    typical index (same cmap as representation plots); other days gray.
    Not available for irregular runs or mean-based typical periods.
    """
    ctx, rep, labels, n_days, k, typical_period_ids = _load_representation_plot_data(run_record_path)
    represent_by_actual = bool(ctx.get("represent_by_actual_typical_periods", True))
    mode = str(rep.get("mode", "")).strip().lower()
    if not represent_by_actual:
        raise ValueError(
            "Typical-days bar unavailable: mean-based typical periods (represent_by_actual_typical_periods=False)."
        )
    if mode == "irregular":
        raise ValueError("Typical-days bar unavailable: irregular representation mode.")
    if not typical_period_ids:
        raise ValueError("Typical-days bar unavailable: typical_period_ids is empty.")

    cmap = _label_colormap(mode, typical_period_ids, labels, k)
    bar_typ = _typical_day_bar_matrix(typical_period_ids, n_days)

    fig, ax = plt.subplots(figsize=(12, 1.2))
    masked = np.ma.masked_where(bar_typ < 0, bar_typ)
    ax.imshow(masked, aspect="auto", interpolation="nearest", cmap=cmap)
    ax.imshow(
        np.where(bar_typ < 0, 0, np.nan),
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap(["#D9D9D9"]),
    )
    ax.set_yticks([0])
    ax.set_yticklabels([""])
    _style_representation_x_axis(ax, n_days)
    plt.tight_layout()

    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        fig.savefig(out_path, dpi=int(dpi), bbox_inches="tight")

    return fig


def plot_representation_bars(
    run_record_path: str,
    *,
    show_typ_days: bool = False,
    out_path: Optional[str] = None,
    dpi: int = 150,
) -> plt.Figure:
    ctx, rep, labels, n_days, k, typical_period_ids = _load_representation_plot_data(run_record_path)

    represent_by_actual = bool(ctx.get("represent_by_actual_typical_periods", True))
    if not represent_by_actual:
        show_typ_days = False

    mode = str(rep.get("mode", "")).strip().lower()
    if mode == "irregular":
        show_typ_days = False

    cmap = _label_colormap(mode, typical_period_ids, labels, k)

    # Bar 2: mapping labels (0..K-1)
    bar_map = labels[None, :]  # shape (1, N)

    # Bar 1: show typical-day positions (colored by which typical they are), else gray.
    bar_typ = None
    if show_typ_days and typical_period_ids:
        bar_typ = _typical_day_bar_matrix(typical_period_ids, n_days)

    # Build plot
    n_rows = 2 if bar_typ is not None else 1
    fig_h = 1.2 if n_rows == 1 else 1.9
    fig, ax = plt.subplots(figsize=(12, fig_h))

    # Compose a single image with rows stacked.
    if bar_typ is not None:
        img = np.vstack([bar_typ, bar_map])
        # Gray for -1 in the first row.
        # We render with a masked array to get "uncolored" days.
        masked = np.ma.masked_where(img < 0, img)
        ax.imshow(masked, aspect="auto", interpolation="nearest", cmap=cmap)
        ax.imshow(np.where(img < 0, 0, np.nan), aspect="auto", interpolation="nearest", cmap=ListedColormap(["#D9D9D9"]))
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["", ""])
        # Visual separator between "typical days" and "representation" bars.
        ax.axhline(0.5, color="white", linewidth=6, zorder=5)
    else:
        ax.imshow(bar_map, aspect="auto", interpolation="nearest", cmap=cmap)
        ax.set_yticks([0])
        ax.set_yticklabels([""])

    _style_representation_x_axis(ax, n_days)

    plt.tight_layout()

    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        fig.savefig(out_path, dpi=int(dpi), bbox_inches="tight")

    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description="Plot typical-day representation bars from run_record.json.")
    ap.add_argument("--run-record", required=True, help="Path to run_record.json")
    ap.add_argument("--out", default=None, help="Output image path (e.g. representation.png). If omitted: show.")
    ap.add_argument(
        "--typical-days-only",
        action="store_true",
        help="Plot only the typical-day highlight bar (same file naming as batch: typical_days.png).",
    )
    ap.add_argument(
        "--show-typ-days",
        action="store_true",
        help="Show bar 1 (typical days highlighted). Disabled automatically for mean-based runs. Ignored if --typical-days-only.",
    )
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    if args.typical_days_only:
        fig = plot_typical_days_bar(
            args.run_record,
            out_path=args.out,
            dpi=int(args.dpi),
        )
    else:
        fig = plot_representation_bars(
            args.run_record,
            show_typ_days=bool(args.show_typ_days),
            out_path=args.out,
            dpi=int(args.dpi),
        )
    if args.out is None:
        plt.show()
    else:
        plt.close(fig)
    return 0


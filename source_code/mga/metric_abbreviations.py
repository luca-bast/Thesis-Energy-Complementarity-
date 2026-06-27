"""
Metric abbreviation list — legend / axis labels for thesis figures.

Maps internal metric keys (from ``plot_tac_helpers._metric_display_key``) to
short display names. Re-use via ``metric_legend_label()`` in other plot scripts.
"""

from __future__ import annotations

from typing import Any, Dict, List

KMEDOID_K30_METRIC_KEY = "__kmedoids_k30_bench__"
KMEDOID_K30_LEGEND_LABEL = "k-medoids, k=30"
KMEDOID_K30_BLOCK_LABEL = "k30_kmedoid"
KMEDOID_K30_LINE_COLOR = "#2ca02c"

# Internal metric_key -> legend label (matplotlib mathtext where noted).
METRIC_ABBREVIATIONS: Dict[str, str] = {
    "borba_brito_kappa_original": "Borba & Brito",
    "cantor_tvci_one_minus_index": "Cantor TVCI",
    "darklull": "darklull",
    "efficiency_metric": "efficiency",
    "extremevalue_longest_darklull": "longest DL",
    "extremevalue_perc_days_under_x (30%)": "extreme value, 30%",
    "extremevalue_perc_days_under_x (50%)": "extreme value, 50%",
    "kendall_one_minus_tau": "Kendall",
    "load_tracking_index_nr": "load tracking",
    "lolp": "LOLP",
    "lp_error (p=1)": r"$\mathcal{L}^p$-error, $p=1$",
    "lp_error (p=3)": r"$\mathcal{L}^p$-error, $p=3$",
    "max_storage": "max-storage",
    "pearson_one_minus_r": "Pearson",
    "spearman_one_minus_rho": "Spearman",
    "storage_under_axis": "Storage under-axis",
}

# Preferred legend order (subset of keys; extras appended alphabetically by abbreviation).
METRIC_LEGEND_ORDER: List[str] = [
    "borba_brito_kappa_original",
    "cantor_tvci_one_minus_index",
    "darklull",
    "efficiency_metric",
    "extremevalue_longest_darklull",
    "extremevalue_perc_days_under_x (30%)",
    "extremevalue_perc_days_under_x (50%)",
    "kendall_one_minus_tau",
    "load_tracking_index_nr",
    "lolp",
    "lp_error (p=1)",
    "lp_error (p=3)",
    "max_storage",
    "pearson_one_minus_r",
    "spearman_one_minus_rho",
    "storage_under_axis",
]

# Fixed face colors matching the thesis TAC-vs-LOLP legend (tab20, one color per metric).
TAC_LOLP_METRIC_COLORS: Dict[str, str] = {
    "lp_error (p=1)": "#1f77b4",
    "lp_error (p=3)": "#aec7e8",
    "efficiency_metric": "#ff7f0e",
    "pearson_one_minus_r": "#2ca02c",
    "spearman_one_minus_rho": "#98df8a",
    "kendall_one_minus_tau": "#d62728",
    "cantor_tvci_one_minus_index": "#9467bd",
    "borba_brito_kappa_original": "#c5b0d5",
    "load_tracking_index_nr": "#8c564b",
    "lolp": "#e377c2",
    "storage_under_axis": "#f7b6d2",
    "max_storage": "#7f7f7f",
    "extremevalue_longest_darklull": "#bcbd22",
    "extremevalue_perc_days_under_x (30%)": "#dbdb8d",
    "extremevalue_perc_days_under_x (50%)": "#17becf",
    "darklull": "#9edae5",
}

# Shared scatter / legend styling for thesis figures (LOLP + MGA instance overlays).
THESIS_INSTANCE_MARKER = "^"
STUDY_MARKER_FIXED_NEIGHBOURS = "o"
STUDY_MARKER_IRREGULAR = "^"
THESIS_METRIC_LEGEND_MARKERSIZE = 8
THESIS_METRIC_LEGEND_EDGECOLOR = "black"


def metric_legend_label(metric_key: str) -> str:
    """Return thesis abbreviation for a metric key, or the key itself if unknown."""
    key = str(metric_key).strip()
    if key == KMEDOID_K30_METRIC_KEY:
        return KMEDOID_K30_LEGEND_LABEL
    return METRIC_ABBREVIATIONS.get(key, key)


def sort_metric_keys_for_legend(metric_keys: List[str]) -> List[str]:
    """Order metric keys for a stable legend (METRIC_LEGEND_ORDER, then extras)."""
    order_index = {k: i for i, k in enumerate(METRIC_LEGEND_ORDER)}
    keys = {str(k).strip() for k in metric_keys if k}
    extra = [k for k in sorted(keys) if k not in order_index]
    extra.sort(key=lambda k: metric_legend_label(k).lower())
    in_order = [k for k in METRIC_LEGEND_ORDER if k in keys]
    return in_order + extra


def _metric_palette_rgba(cmap_name: str, n: int) -> List[Any]:
    """``n`` evenly spaced RGBA colors from a named matplotlib colormap."""
    n = max(int(n), 1)
    import matplotlib as mpl
    import matplotlib.cm as cm_module

    if hasattr(mpl, "colormaps"):
        base = mpl.colormaps[cmap_name]
        cmap = base.resampled(n) if hasattr(base, "resampled") else cm_module.get_cmap(cmap_name, n)
    else:
        cmap = cm_module.get_cmap(cmap_name, n)
    return [cmap(i) for i in range(n)]


def metric_color_map(metric_keys: List[str]) -> Dict[str, Any]:
    """
    Stable metric_key -> face color for thesis figures.

    Colors are fixed in ``TAC_LOLP_METRIC_COLORS`` so MGA instance triangles match
    the TAC-vs-LOLP plot legend exactly.
    """
    import matplotlib.colors as mcolors

    keys = sort_metric_keys_for_legend([str(k).strip() for k in metric_keys if k])
    fallback = (0.5, 0.5, 0.5, 1.0)
    out: Dict[str, Any] = {}
    for k in keys:
        hex_color = TAC_LOLP_METRIC_COLORS.get(k)
        if hex_color is not None:
            out[k] = mcolors.to_rgba(hex_color)
        else:
            out[k] = fallback
    return out


def build_metric_legend_handles(
    metric_keys: List[str],
    *,
    marker: str = THESIS_INSTANCE_MARKER,
    markersize: float = THESIS_METRIC_LEGEND_MARKERSIZE,
    markeredgecolor: str = THESIS_METRIC_LEGEND_EDGECOLOR,
) -> List[Any]:
    """
    Matplotlib legend handles for metric-colored instance markers.

    Used on the TAC-vs-LOLP plot; MGA objective panels use the same colors/markers
    but omit this legend (read triangle colors from the LOLP figure legend).
    """
    from matplotlib.lines import Line2D

    metrics = sort_metric_keys_for_legend([str(k).strip() for k in metric_keys if k])
    colors = metric_color_map(metrics)
    return [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="none",
            markerfacecolor=colors[m],
            markeredgecolor=markeredgecolor,
            markersize=markersize,
            label=metric_legend_label(m),
        )
        for m in metrics
    ]


def build_study_type_legend_handles(
    study_marker_legend: Dict[str, str],
    *,
    markersize: float = THESIS_METRIC_LEGEND_MARKERSIZE,
    markeredgecolor: str = THESIS_METRIC_LEGEND_EDGECOLOR,
) -> List[Any]:
    """Legend entries for study type (e.g. fixed neighbours ○ vs irregular △)."""
    from matplotlib.lines import Line2D

    order = [STUDY_MARKER_FIXED_NEIGHBOURS, STUDY_MARKER_IRREGULAR]
    handles: List[Any] = []
    for marker in order:
        label = study_marker_legend.get(marker)
        if not label:
            continue
        handles.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                color="none",
                markerfacecolor="#DDDDDD",
                markeredgecolor=markeredgecolor,
                markersize=markersize,
                label=label,
            )
        )
    for marker, label in study_marker_legend.items():
        if marker in order:
            continue
        handles.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                color="none",
                markerfacecolor="#DDDDDD",
                markeredgecolor=markeredgecolor,
                markersize=markersize,
                label=label,
            )
        )
    return handles


def metric_legend_sort_key(metric_key: str) -> int:
    """Sort key aligning instance markers with ``METRIC_LEGEND_ORDER``."""
    key = str(metric_key).strip()
    if key in TAC_LOLP_METRIC_COLORS:
        return list(TAC_LOLP_METRIC_COLORS.keys()).index(key)
    try:
        return METRIC_LEGEND_ORDER.index(key)
    except ValueError:
        return len(METRIC_LEGEND_ORDER) + hash(key) % 1000

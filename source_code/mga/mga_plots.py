from __future__ import annotations

import argparse
import os
import re
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OBJECTIVE_LABELS: Dict[str, str] = {
    "total_vres_capacity_installed": "Total VRES capacity installed",
    "total_pv_installed": "Total PV installed",
    "total_onshore_wind_installed": "Total onshore wind installed",
    "total_offshore_wind_installed": "Total offshore wind installed",
    "total_liion_capacity_installed": "Total Li-ion capacity installed",
    "total_salt_cavern_storage_installed": "Total salt cavern storage installed",
    "total_link_capacity_installed": "Total link capacity installed",
}

# Near-zero eps=0 optimum makes % deviation axis unreadable (e.g. offshore wind).
OBJECTIVES_WITHOUT_PCT_DEVIATION_AXIS = frozenset({"total_offshore_wind_installed"})

OBJECTIVE_YLABELS: Dict[str, str] = {
    "total_vres_capacity_installed": "VRES capacity [GW]",
    "total_pv_installed": "PV capacity [GW]",
    "total_onshore_wind_installed": "Onshore wind capacity [GW]",
    "total_offshore_wind_installed": "Offshore wind capacity [GW]",
    "total_liion_capacity_installed": "Li-ion capacity [GWh]",
    "total_salt_cavern_storage_installed": "Salt cavern capacity [GWh]",
    "total_link_capacity_installed": "Link capacity [GW]",
}


def _safe_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]+", "_", name).strip("_")


def _epsilon_label(eps: float) -> str:
    pct = eps * 100.0
    return f"{pct:g}%"


def _eps0_midpoint_optimal(d_min: pd.DataFrame, d_max: pd.DataFrame) -> Optional[float]:
    """Midpoint of MGA min/max objective values at epsilon = 0 (reference optimum)."""
    at_zero_min = d_min[np.isclose(d_min["epsilon"], 0.0)]
    at_zero_max = d_max[np.isclose(d_max["epsilon"], 0.0)]
    if at_zero_min.empty or at_zero_max.empty:
        return None
    return float(
        (at_zero_min["mga_objective_value"].iloc[0] + at_zero_max["mga_objective_value"].iloc[0]) / 2.0
    )


def _attach_deviation_from_optimal_axis(ax, optimal: float):
    """
    Right-hand % deviation axis; does not alter primary axis limits or data.

    0 % on the right axis corresponds to ``optimal`` on the left axis.
    """
    if not np.isfinite(optimal) or abs(float(optimal)) < 1e-15:
        return None
    opt = float(optimal)

    def value_to_pct(value: float) -> float:
        return 100.0 * (value - opt) / opt

    def pct_to_value(pct: float) -> float:
        return opt * (1.0 + pct / 100.0)

    secax = ax.secondary_yaxis("right", functions=(value_to_pct, pct_to_value))
    secax.set_ylabel("Deviation from optimal [%]")
    return secax


def plot_mga_objectives(
    csv_path: str,
    out_dir: str,
    dpi: int = 300,
    save_pdf: bool = True,
    save_png: bool = True,
) -> None:
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Input CSV is empty: {csv_path}")

    required_cols = {"objective", "direction", "epsilon", "mga_objective_value", "status"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    df = df[df["status"] == 2].copy()
    if df.empty:
        raise ValueError("No successful runs found (status == 2).")

    df["epsilon"] = pd.to_numeric(df["epsilon"], errors="coerce")
    df["mga_objective_value"] = pd.to_numeric(df["mga_objective_value"], errors="coerce")
    df["direction"] = df["direction"].astype(str).str.strip().str.lower()
    df = df.dropna(subset=["objective", "direction", "epsilon", "mga_objective_value"])

    # Average duplicates per (objective, direction, epsilon) if present.
    agg = (
        df.groupby(["objective", "direction", "epsilon"], as_index=False)["mga_objective_value"]
        .mean()
    )

    os.makedirs(out_dir, exist_ok=True)

    for objective in sorted(agg["objective"].unique()):
        d_obj = agg[agg["objective"] == objective].copy()
        d_min = d_obj[d_obj["direction"] == "min"].copy()
        d_max = d_obj[d_obj["direction"] == "max"].copy()

        if d_min.empty or d_max.empty:
            print(f"Skipping {objective}: missing min or max direction.")
            continue

        # Equidistant x-axis: category index for each available epsilon.
        eps_values = sorted(d_obj["epsilon"].unique())
        eps_to_idx = {eps: idx for idx, eps in enumerate(eps_values)}
        tick_positions = list(range(len(eps_values)))
        tick_labels = [_epsilon_label(eps) for eps in eps_values]

        d_min = d_min.sort_values("epsilon")
        d_max = d_max.sort_values("epsilon")
        x_min = [eps_to_idx[eps] for eps in d_min["epsilon"]]
        x_max = [eps_to_idx[eps] for eps in d_max["epsilon"]]

        fig, ax = plt.subplots(figsize=(6.0, 4.2))
        ax.plot(
            x_min,
            d_min["mga_objective_value"],
            linestyle=":",
            marker="o",
            linewidth=1.5,
            markersize=5,
            color="#1f77b4",
            label="min",
        )
        ax.plot(
            x_max,
            d_max["mga_objective_value"],
            linestyle=":",
            marker="s",
            linewidth=1.5,
            markersize=5,
            color="#ff7f0e",
            label="max",
        )

        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels)
        ax.set_xlabel("Epsilon")
        ax.set_ylabel(OBJECTIVE_YLABELS.get(objective, "Objective value"))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False)

        optimal = _eps0_midpoint_optimal(d_min, d_max)
        secax = None
        if objective not in OBJECTIVES_WITHOUT_PCT_DEVIATION_AXIS and optimal is not None:
            secax = _attach_deviation_from_optimal_axis(ax, optimal)
        save_extra = [secax] if secax is not None else []

        fname = _safe_filename(objective)
        if save_pdf:
            fig.savefig(
                os.path.join(out_dir, f"{fname}.pdf"),
                bbox_inches="tight",
                bbox_extra_artists=save_extra,
                pad_inches=0.12,
            )
        if save_png:
            fig.savefig(
                os.path.join(out_dir, f"{fname}.png"),
                dpi=dpi,
                bbox_inches="tight",
                bbox_extra_artists=save_extra,
                pad_inches=0.12,
            )
        plt.close(fig)

    print(f"Saved objective plots to: {out_dir}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create per-objective MGA plots with equidistant epsilon positions."
    )
    parser.add_argument(
        "--csv",
        default="Results/mga/mga_runtime_summary.csv",
        help="Path to MGA summary CSV.",
    )
    parser.add_argument(
        "--out-dir",
        default="Results/mga/plots_objectives",
        help="Output directory for plot files.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="DPI for PNG output.")
    parser.add_argument("--no-pdf", action="store_true", help="Disable PDF output.")
    parser.add_argument("--no-png", action="store_true", help="Disable PNG output.")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    plot_mga_objectives(
        csv_path=args.csv,
        out_dir=args.out_dir,
        dpi=int(args.dpi),
        save_pdf=(not args.no_pdf),
        save_png=(not args.no_png),
    )

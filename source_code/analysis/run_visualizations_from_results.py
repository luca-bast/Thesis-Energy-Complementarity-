"""
Batch visualization runner for run_record-based result folders.

Usage: `python main.py visualize --results-root Results`

Scans `results-root` recursively for `run_record.json` files and executes
registered visualization functions for each run instance.

Also writes a flat copy for easy LaTeX/upload:
  <results-root>/figures/<prefix>_<plot_name>.png
(e.g. .../figures/reg_K3_..._task0_representation.png). When the representation
plot is generated, a sidecar ..._<prefix>_typical_days.png is also written when
applicable (same folder as representation). Per-run copies remain under each
instance's aux/figures/ as before.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from source_code.paths import ensure_project_on_path

ensure_project_on_path()

from source_code.analysis.visualize_representation import plot_representation_bars, plot_typical_days_bar


PlotFn = Callable[[str, str, bool], None]


@dataclass
class PlotResult:
    run_record: str
    run_dir: str
    prefix: str
    plot_name: str
    status: str
    output_path: str
    flat_output_path: str
    error: str


def _discover_run_records(results_root: Path) -> List[Path]:
    return sorted(p for p in results_root.rglob("run_record.json") if p.is_file())


def _resolve_run_dir_and_figures_dir(run_record_path: Path) -> Tuple[Path, Path]:
    """
    Resolve instance run dir and figures output dir from run_record.json location.

    Supports ``<run_dir>/aux/run_record.json`` and Slurm-style ``<run_dir>/aux%00/run_record.json``.
    Figures are written next to the record: ``<aux*>/figures/``.
    """
    parent = run_record_path.parent
    if parent.name == "aux" or parent.name.startswith("aux"):
        run_dir = parent.parent
        fig_dir = parent / "figures"
    else:
        run_dir = parent
        fig_dir = run_dir / "figures"
    return run_dir, fig_dir


def _load_prefix(run_record_path: Path) -> str:
    try:
        with run_record_path.open("r", encoding="utf-8") as f:
            rec = json.load(f)
        ctx = rec.get("run_context") if isinstance(rec.get("run_context"), dict) else {}
        return str(ctx.get("prefix") or "")
    except (OSError, json.JSONDecodeError):
        return ""


def _safe_flat_filename_stem(prefix: str, fallback: str) -> str:
    """Filesystem-safe stem for flat figures folder (prefix or run folder name)."""
    s = (prefix or "").strip() or (fallback or "").strip()
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", s)
    s = s.strip(" .")
    return s or "run"


def _flat_figure_path(results_root: Path, prefix: str, run_dir_name: str, plot_name: str) -> Path:
    stem = _safe_flat_filename_stem(prefix, run_dir_name)
    return results_root / "figures" / f"{stem}_{plot_name}.png"


def _copy_to_flat(
    *,
    source_png: Path,
    flat_png: Path,
    overwrite: bool,
) -> bool:
    """Copy per-instance PNG into results-root/figures/. Returns True if written."""
    flat_png.parent.mkdir(parents=True, exist_ok=True)
    if flat_png.exists() and not overwrite:
        return False
    shutil.copy2(source_png, flat_png)
    return True


def _plot_representation(run_record_path: str, out_path: str, show_typ_days: bool) -> None:
    plot_representation_bars(
        run_record_path=run_record_path,
        show_typ_days=show_typ_days,
        out_path=out_path,
    )
    typ_path = Path(out_path).with_name("typical_days.png")
    if not show_typ_days:
        if typ_path.is_file():
            typ_path.unlink()
        return
    try:
        plot_typical_days_bar(run_record_path=run_record_path, out_path=str(typ_path))
    except ValueError as e:
        if "Typical-days bar unavailable:" not in str(e):
            raise
        if typ_path.is_file():
            typ_path.unlink()


def _plot_registry() -> Dict[str, PlotFn]:
    # Extend here as new visualizations are added.
    return {
        "representation": _plot_representation,
    }


def _resolve_selected_plots(requested: str) -> List[str]:
    reg = _plot_registry()
    if requested.strip().lower() == "all":
        return sorted(reg.keys())
    selected = [x.strip().lower() for x in requested.split(",") if x.strip()]
    invalid = [x for x in selected if x not in reg]
    if invalid:
        raise ValueError(f"Unknown plot(s): {invalid}. Available: {sorted(reg.keys())} or 'all'.")
    return selected


def run_batch(
    *,
    results_root: Path,
    selected_plots: List[str],
    overwrite: bool,
    show_typ_days: bool,
    summary_csv: Optional[Path],
) -> List[PlotResult]:
    reg = _plot_registry()
    run_records = _discover_run_records(results_root)
    out_rows: List[PlotResult] = []

    for rr in run_records:
        run_dir, fig_dir = _resolve_run_dir_and_figures_dir(rr)
        run_dir_name = run_dir.name
        prefix = _load_prefix(rr)
        fig_dir.mkdir(parents=True, exist_ok=True)

        for plot_name in selected_plots:
            out_file = fig_dir / f"{plot_name}.png"
            flat_file = _flat_figure_path(results_root, prefix, run_dir_name, plot_name)

            if out_file.exists() and not overwrite:
                copied = _copy_to_flat(source_png=out_file, flat_png=flat_file, overwrite=overwrite)
                out_rows.append(
                    PlotResult(
                        run_record=str(rr),
                        run_dir=str(run_dir),
                        prefix=prefix,
                        plot_name=plot_name,
                        status="skipped_exists",
                        output_path=str(out_file),
                        flat_output_path=str(flat_file) if (copied or flat_file.exists()) else "",
                        error="",
                    )
                )
                continue

            try:
                reg[plot_name](str(rr), str(out_file), show_typ_days)
                _copy_to_flat(source_png=out_file, flat_png=flat_file, overwrite=True)
                out_rows.append(
                    PlotResult(
                        run_record=str(rr),
                        run_dir=str(run_dir),
                        prefix=prefix,
                        plot_name=plot_name,
                        status="ok",
                        output_path=str(out_file),
                        flat_output_path=str(flat_file),
                        error="",
                    )
                )
                if plot_name == "representation":
                    typ_file = fig_dir / "typical_days.png"
                    typ_flat = _flat_figure_path(results_root, prefix, run_dir_name, "typical_days")
                    if typ_file.is_file():
                        _copy_to_flat(source_png=typ_file, flat_png=typ_flat, overwrite=True)
                        out_rows.append(
                            PlotResult(
                                run_record=str(rr),
                                run_dir=str(run_dir),
                                prefix=prefix,
                                plot_name="typical_days",
                                status="ok",
                                output_path=str(typ_file),
                                flat_output_path=str(typ_flat),
                                error="",
                            )
                        )
                    else:
                        out_rows.append(
                            PlotResult(
                                run_record=str(rr),
                                run_dir=str(run_dir),
                                prefix=prefix,
                                plot_name="typical_days",
                                status="skipped_missing_data",
                                output_path=str(typ_file),
                                flat_output_path="",
                                error="",
                            )
                        )
            except Exception as e:  # keep batch robust
                msg = str(e)
                status = "failed"
                if "missing pipeline.representation" in msg:
                    status = "skipped_missing_data"
                out_rows.append(
                    PlotResult(
                        run_record=str(rr),
                        run_dir=str(run_dir),
                        prefix=prefix,
                        plot_name=plot_name,
                        status=status,
                        output_path=str(out_file),
                        flat_output_path="",
                        error=repr(e),
                    )
                )

    if summary_csv is not None:
        summary_csv.parent.mkdir(parents=True, exist_ok=True)
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "run_record",
                    "run_dir",
                    "prefix",
                    "plot_name",
                    "status",
                    "output_path",
                    "flat_output_path",
                    "error",
                ]
            )
            for r in out_rows:
                w.writerow(
                    [
                        r.run_record,
                        r.run_dir,
                        r.prefix,
                        r.plot_name,
                        r.status,
                        r.output_path,
                        r.flat_output_path,
                        r.error,
                    ]
                )

    return out_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch-run visualizations for all run_records under a results folder.")
    ap.add_argument(
        "--results-root",
        required=True,
        help="Root folder containing run result directories (e.g. Results).",
    )
    ap.add_argument(
        "--plots",
        default="all",
        help="Comma-separated plot names or 'all'. Currently: representation (also writes typical_days.png when applicable).",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing figure files. Default: skip if output exists.",
    )
    ap.add_argument(
        "--show-typ-days",
        action="store_true",
        help="Forwarded to representation plot. Ignored/disabled automatically for mean-based and irregular runs.",
    )
    ap.add_argument(
        "--summary-csv",
        default=None,
        help="Optional summary CSV path. Default: <results-root>/visualization_summary.csv",
    )
    args = ap.parse_args()

    results_root = Path(args.results_root).resolve()
    if not results_root.exists() or not results_root.is_dir():
        raise FileNotFoundError(f"results-root does not exist or is not a directory: {results_root}")

    selected = _resolve_selected_plots(args.plots)
    summary_csv = (
        Path(args.summary_csv).resolve()
        if args.summary_csv
        else (results_root / "visualization_summary.csv")
    )
    rows = run_batch(
        results_root=results_root,
        selected_plots=selected,
        overwrite=bool(args.overwrite),
        show_typ_days=bool(args.show_typ_days),
        summary_csv=summary_csv,
    )

    n_ok = sum(1 for r in rows if r.status == "ok")
    n_skip = sum(1 for r in rows if r.status == "skipped_exists")
    n_skip_missing = sum(1 for r in rows if r.status == "skipped_missing_data")
    n_fail = sum(1 for r in rows if r.status == "failed")
    print(
        "Batch finished: "
        f"ok={n_ok}, skipped_exists={n_skip}, skipped_missing_data={n_skip_missing}, failed={n_fail}"
    )
    print(f"Summary: {summary_csv}")
    print(f"Flat figures (by prefix): {results_root / 'figures'}")
    return 0 if n_fail == 0 else 1


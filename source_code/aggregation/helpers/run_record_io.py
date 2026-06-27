"""Write run_record.json and related artifacts after a run."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

import numpy as np

RUN_RECORD_SCHEMA_VERSION = 1
RUN_RECORD_FILENAME = "run_record.json"

_TASK_SUFFIX = re.compile(r"_task(\d+)$")

_EXCLUDED_RUN_CONTEXT_KEYS = {
    "tsam_segmentation",
    "tsam_segmentation_segments",
}


def serialize_for_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return float(obj) if isinstance(obj, (float, np.floating)) else int(obj)
    if isinstance(obj, dict):
        return {str(k): serialize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serialize_for_json(v) for v in obj]
    return str(obj)


def build_run_record(flat: Dict[str, Any]) -> Dict[str, Any]:
    """Group a flat run_info-style dict into the nested run_record schema."""
    timing: Dict[str, Any] = {}
    memory: Dict[str, Any] = {}
    gurobi: Dict[str, Any] = {}
    rest_out: Dict[str, Any] = {}

    for k, v in flat.items():
        if k == "run_context":
            continue
        if k.startswith("timing_"):
            timing[f"{k[len('timing_'):]}"] = v
        elif k.startswith("memory_"):
            memory[f"{k[len('memory_'):]}"] = v
        elif k.startswith("gurobi_38regions_") or k in (
            "gurobi_success",
            "lolp_original",
            "lolp_aggregated",
            "lolp_diff",
        ):
            if k.startswith("gurobi_38regions_"):
                gurobi[f"{k[len('gurobi_38regions_'):]}"] = v
            else:
                gurobi[k] = v
        elif k in (
            "lp_input_summary",
            "lp_solve_time_s",
            "lp_key_decisions",
            "representation",
            "typical_period_selection",
            "representation_mapping",
            "lp_memory_rss_before_bytes",
            "lp_memory_rss_after_bytes",
            "aggregated_supply_trivial_error",
            "aggregated_supply_demand_error",
            "original_supply_trivial_error",
            "original_supply_demand_error",
            "gurobi_capacities_log_error",
            "local_search_info",
            "irregular_refine_local_search_info",
            "lolp_compute_error",
        ):
            rest_out[k] = v
        elif k in (
            # Explicitly excluded from persisted run_record by request.
            "seed",
            "tsam_segmentation",
            "checkpoint_stage",
            "checkpoint_utc",
        ):
            continue
        elif k in (
            "array_output_dir",
            "export_paths",
            "run_end_utc",
        ):
            rest_out[k] = v

    rc = flat.get("run_context")
    if isinstance(rc, dict):
        rc = {k: v for k, v in rc.items() if k not in _EXCLUDED_RUN_CONTEXT_KEYS}
    mode = str((rc or {}).get("mode") or "")

    # Backward-compatible enrichment: keep legacy top-level pipeline keys,
    # and also expose a normalized common + mode-specific layout.
    common_pipeline: Dict[str, Any] = {
        "mode": mode or None,
        "representation": rest_out.get("representation"),
        "typical_period_selection": rest_out.get("typical_period_selection"),
        "representation_mapping": rest_out.get("representation_mapping"),
        "lp_input_summary": rest_out.get("lp_input_summary"),
        "lp_key_decisions": rest_out.get("lp_key_decisions"),
        "lp_solve_time_s": rest_out.get("lp_solve_time_s"),
        "export_paths": rest_out.get("export_paths"),
        "run_end_utc": rest_out.get("run_end_utc"),
    }

    mode_specific: Dict[str, Any] = {}
    if mode == "irregular":
        rep = rest_out.get("representation") if isinstance(rest_out.get("representation"), dict) else {}
        mapping = rest_out.get("representation_mapping") if isinstance(rest_out.get("representation_mapping"), dict) else {}
        mode_specific["irregular"] = {
            "segment_lengths": rep.get("segment_lengths", mapping.get("segment_lengths")),
            "segment_typical": rep.get("segment_typical"),
            "n_segments": mapping.get("n_segments"),
        }
    if rest_out.get("local_search_info") is not None:
        mode_specific["local_search"] = {
            "local_search_info": rest_out.get("local_search_info"),
            "irregular_refine_local_search_info": rest_out.get("irregular_refine_local_search_info"),
        }
    lip = rest_out.get("lp_input_summary") if isinstance(rest_out.get("lp_input_summary"), dict) else {}
    if str(lip.get("solver_variant") or "") == "full_gurobi_model_direct":
        mode_specific["full_horizon_direct"] = {
            "solver_variant": lip.get("solver_variant"),
            "used_tsa_formulation": lip.get("used_tsa_formulation"),
            "full_hydrogen_original_period_hours": lip.get("full_hydrogen_original_period_hours"),
        }

    diagnostics: Dict[str, Any] = {}
    for k in (
        "aggregated_supply_trivial_error",
        "aggregated_supply_demand_error",
        "original_supply_trivial_error",
        "original_supply_demand_error",
        "gurobi_capacities_log_error",
        "lolp_compute_error",
    ):
        if rest_out.get(k) is not None:
            diagnostics[k] = rest_out.get(k)
    if diagnostics:
        mode_specific["diagnostics"] = diagnostics

    # Remove empty placeholders.
    common_pipeline = {k: v for k, v in common_pipeline.items() if v is not None}
    if common_pipeline:
        rest_out["common"] = common_pipeline
    if mode_specific:
        rest_out["mode_specific"] = mode_specific

    record: Dict[str, Any] = {
        "schema_version": RUN_RECORD_SCHEMA_VERSION,
        "run_context": serialize_for_json(rc) if isinstance(rc, dict) else rc,
        "timing_s": serialize_for_json(timing),
        "memory_bytes": serialize_for_json(memory),
        "gurobi": serialize_for_json(gurobi),
        "pipeline": serialize_for_json(rest_out),
    }
    return record


def write_run_artifacts(flat_run_info: Dict[str, Any], output_dir: Optional[str]) -> None:
    """Write run_record.json under output_dir."""
    if not flat_run_info or not output_dir or not os.path.isdir(output_dir):
        return
    record = build_run_record(flat_run_info)
    ser_record = serialize_for_json(record)
    try:
        with open(os.path.join(output_dir, RUN_RECORD_FILENAME), "w", encoding="utf-8") as f:
            json.dump(ser_record, f, indent=2)
    except OSError as e:
        import sys

        print(f"Warning: could not write run record: {e}", file=sys.stderr)


def load_run_record(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def task_id_from_run_record(rec: Dict[str, Any]) -> Optional[int]:
    ctx = rec.get("run_context") if isinstance(rec.get("run_context"), dict) else {}
    prefix = ctx.get("prefix") or ""
    s = str(prefix).strip()
    m = _TASK_SUFFIX.search(s)
    if m:
        return int(m.group(1))
    return None


def _normalize_flat_record_for_plot(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize nested run_record into flat fields needed by plot parsers."""
    if rec.get("schema_version") is None or "timing_s" not in rec:
        raise ValueError("Expected nested run_record with schema_version and timing_s.")
    ctx = rec.get("run_context") or {}
    gurobi = rec.get("gurobi") or {}
    pipe = rec.get("pipeline") or {}
    pipe_common = pipe.get("common") if isinstance(pipe.get("common"), dict) else {}

    def _st(key: str, default: Any = None) -> Any:
        v = gurobi.get(key)
        return default if v is None else v

    tac = _st("TAC")
    try:
        tac_s = float(tac) if tac is not None else None
    except (TypeError, ValueError):
        tac_s = None

    status_raw = _st("status", -1)
    try:
        status_i = int(status_raw)
    except (TypeError, ValueError):
        status_i = -1

    lolp = gurobi.get("lolp_diff")
    if lolp is None:
        lolp = gurobi.get("lolp_diff_abs")

    exp = pipe.get("export_paths") if isinstance(pipe.get("export_paths"), dict) else {}
    if not exp and isinstance(pipe_common.get("export_paths"), dict):
        exp = pipe_common.get("export_paths")
    out_dir = pipe.get("array_output_dir") or exp.get("main_output_dir")
    return {
        "_flat": {
            "run_context": ctx,
            "gurobi_38regions_TAC": tac_s,
            "gurobi_38regions_status": status_i,
            "lolp_diff": lolp,
            "array_output_dir": out_dir,
        }
    }


def parse_run_record_path(path: os.PathLike) -> Optional[tuple]:
    """
    Load one run_record.json file.

    Returns (task_id, status, tac, lolp_diff, array_output_dir), or None if unreadable.
    lolp_diff is signed (aggregated - original) as a fraction when available.
    """
    p = os.fspath(path)
    try:
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    try:
        norm = _normalize_flat_record_for_plot(raw)
    except ValueError:
        return None
    flat = norm["_flat"]
    ctx = flat.get("run_context") or {}
    tid = None
    if isinstance(ctx, dict) and ctx.get("prefix"):
        m = _TASK_SUFFIX.search(str(ctx["prefix"]))
        if m:
            tid = int(m.group(1))
    if tid is None:
        parent = os.path.basename(os.path.dirname(p))
        m2 = _TASK_SUFFIX.search(parent)
        if m2:
            tid = int(m2.group(1))

    status = flat.get("gurobi_38regions_status", -1)
    try:
        status_i = int(status)
    except (TypeError, ValueError):
        status_i = -1

    tac = flat.get("gurobi_38regions_TAC")
    try:
        tac_f = float(tac) if tac is not None else None
    except (TypeError, ValueError):
        tac_f = None

    lolp = flat.get("lolp_diff")
    if lolp is None:
        lolp = flat.get("lolp_diff_abs")
    try:
        lolp_f = float(lolp) if lolp is not None else None
    except (TypeError, ValueError):
        lolp_f = None

    out_dir = flat.get("array_output_dir")
    return (tid, status_i, tac_f, lolp_f, out_dir)


def parse_run_records_tree(root: os.PathLike) -> Dict[int, tuple]:
    """
    Scan directory tree for run_record.json.

    Returns task_id -> (status, tac, lolp_diff, prefix_str).
    Later task_ids overwrite earlier files (last wins).
    """
    root_p = os.fspath(root)
    out: Dict[int, tuple] = {}

    for dirpath, _dirnames, filenames in os.walk(root_p):
        if RUN_RECORD_FILENAME not in filenames:
            continue
        parsed = parse_run_record_path(os.path.join(dirpath, RUN_RECORD_FILENAME))
        if not parsed:
            continue
        tid, status_i, tac_f, lolp_f, array_out = parsed
        if tid is None:
            continue
        prefix_str = array_out or dirpath
        out[tid] = (status_i, tac_f, lolp_f, prefix_str)
    return out


def format_dashboard_timing_suffix(run_record: Optional[Dict[str, Any]]) -> str:
    """Short timing line from nested run_record for figure suptitle."""
    if not run_record:
        return ""

    if run_record.get("schema_version") is None or "timing_s" not in run_record:
        return ""
    t = run_record.get("timing_s") or {}
    lp_inner = run_record.get("pipeline") or {}
    lp_common = lp_inner.get("common") if isinstance(lp_inner.get("common"), dict) else {}
    lp_solve = lp_inner.get("lp_solve_time_s")
    if lp_solve is None:
        lp_solve = lp_common.get("lp_solve_time_s")

    parts: List[str] = []
    for label, key in (
        ("data", "data_loading_s"),
        ("agg", "period_building_s"),
        ("export", "export_s"),
        ("lp", "lp_total_s"),
    ):
        v = t.get(key)
        if v is not None:
            try:
                parts.append(f"{label}={float(v):.2f}s")
            except (TypeError, ValueError):
                pass
    if lp_solve is not None:
        try:
            parts.append(f"lp_core={float(lp_solve):.2f}s")
        except (TypeError, ValueError):
            pass
    if not parts:
        return ""
    return " | Timings (wall): " + ", ".join(parts)

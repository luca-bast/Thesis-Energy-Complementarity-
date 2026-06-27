"""Plot TAC boards from run_record.json files under Results/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from source_code.paths import default_run_configs_csv, project_root as repo_root
from source_code.solver.gurobi_tsa_38regions import (
    CCGT_CAP_MAX_ARTIFICIAL_GW,
    ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW,
    H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH,
    LI_CAP_MAX_ARTIFICIAL_GWH,
    VRES_NAMES,
    get_locations,
    load_vres_capacity_max_caps,
)
from source_code.analysis.plot_tac_helpers import (
    STATUS_OPTIMAL,
    _FULL_MODEL_K_PATTERN,
    _FULL_MODEL_TYPICAL_PERIODS,
    build_metrics_order_from_config_and_prefixes,
    build_method_metric_tac,
    collect_points_tac_vs_lolp_diff,
    parse_prefix_to_run_info,
    load_config,
    merge_board_metrics_order,
    plot_board,
    plot_tac_vs_lolp_diff,
)
from source_code.aggregation.helpers.run_record_io import parse_run_records_tree
from source_code.mga.metric_abbreviations import metric_color_map, metric_legend_label, sort_metric_keys_for_legend

# Optional k-medoids benchmark overlay (pass --kmedoid-benchmark-dir to enable).
DEFAULT_KMEDOID_K30_BENCHMARK_LABEL = "k-medoids K=30 (bench)"

def _run_context_matches_unaggregated_reference(ctx: Dict[str, Any]) -> bool:
    """True if ``run_context`` describes an unaggregated (full-horizon) reference LP."""
    try:
        n = int(ctx.get("no_typical_periods"))
    except (TypeError, ValueError):
        n = -1
    h_raw = ctx.get("hours_per_period")
    try:
        hp = int(h_raw) if h_raw is not None else 0
    except (TypeError, ValueError):
        hp = 0
    mode = str(ctx.get("mode", "")).strip().lower()
    return bool(
        n == _FULL_MODEL_TYPICAL_PERIODS
        or (mode == "full_horizon" and hp >= 8760)
        or (n == 1 and hp >= 8760)
    )


def _extract_lp_key_decisions(rec: Dict[str, Any]) -> Dict[str, Any]:
    pipe = rec.get("pipeline") if isinstance(rec.get("pipeline"), dict) else {}
    lkd = pipe.get("lp_key_decisions")
    if isinstance(lkd, dict):
        return lkd
    common = pipe.get("common") if isinstance(pipe.get("common"), dict) else {}
    lkd = common.get("lp_key_decisions")
    return lkd if isinstance(lkd, dict) else {}


def _sum_to_float_map(d: Any) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not isinstance(d, dict):
        return out
    for k, v in d.items():
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def _region_aggregated_investment_vector(lp_key_decisions: Dict[str, Any]) -> Dict[str, float]:
    vec: Dict[str, float] = {}
    cvres = _sum_to_float_map(lp_key_decisions.get("capacities_vres"))
    for key, val in cvres.items():
        parts = key.split("|")
        tech = parts[-1].strip() if parts else "unknown_tech"
        comp = f"vres::{tech}"
        vec[comp] = vec.get(comp, 0.0) + float(val)

    for family, source_key in (
        ("liion", "capacities_li"),
        ("electrolyzer", "capacities_ely"),
        ("ccgt", "capacities_ccgt"),
    ):
        d = _sum_to_float_map(lp_key_decisions.get(source_key))
        vec[family] = sum(d.values()) if d else 0.0

    trans = _sum_to_float_map(lp_key_decisions.get("capacities_transmission"))
    if trans:
        vec["transmission_total"] = sum(trans.values())
    h2pipe = _sum_to_float_map(lp_key_decisions.get("capacities_h2pipe"))
    if h2pipe:
        vec["h2pipe_total"] = sum(h2pipe.values())
    return vec


def _region_detailed_investment_vector(lp_key_decisions: Dict[str, Any]) -> Dict[str, float]:
    vec: Dict[str, float] = {}
    for source_key, prefix in (
        ("capacities_vres", "vres"),
        ("capacities_li", "liion"),
        ("capacities_ely", "electrolyzer"),
        ("capacities_ccgt", "ccgt"),
        ("capacities_transmission", "transmission"),
        ("capacities_h2pipe", "h2pipe"),
    ):
        d = _sum_to_float_map(lp_key_decisions.get(source_key))
        for k, v in d.items():
            vec[f"{prefix}::{k}"] = float(v)
    return vec


def _region_aggregated_investment_vector_incl_h2(lp_key_decisions: Dict[str, Any]) -> Dict[str, float]:
    """Like `_region_aggregated_investment_vector` but adds total salt-cavern (capacities_h2) capacity."""
    vec = _region_aggregated_investment_vector(lp_key_decisions)
    d = _sum_to_float_map(lp_key_decisions.get("capacities_h2"))
    vec["h2_storage"] = float(sum(d.values())) if d else 0.0
    return vec


def _region_detailed_investment_vector_incl_h2(lp_key_decisions: Dict[str, Any]) -> Dict[str, float]:
    """Like `_region_detailed_investment_vector` but includes per-key salt cavern (capacities_h2)."""
    vec = _region_detailed_investment_vector(lp_key_decisions)
    d = _sum_to_float_map(lp_key_decisions.get("capacities_h2"))
    for k, v in d.items():
        vec[f"h2_storage::{k}"] = float(v)
    return vec


def _region_detailed_h2_storage_vector(lp_key_decisions: Dict[str, Any]) -> Dict[str, float]:
    """Per-key salt-cavern (capacities_h2) capacities only, same keys as the h2 part of the incl_h2 detailed vector."""
    vec: Dict[str, float] = {}
    d = _sum_to_float_map(lp_key_decisions.get("capacities_h2"))
    for k, v in d.items():
        vec[f"h2_storage::{k}"] = float(v)
    return vec


# Floor for denominators when comparing capacity *shares* (full/max vs agg/max).
_MIN_MAX_CAP_DENOM = 1e-12
# Default flat UBs when USE_ARTIFICIAL_CAPACITY_BOUNDS (matches gurobi_tsa_38regions build).
_DC_TRANSMISSION_CAP_UB_DEFAULT_GW = 100.0
_H2PIPE_TRANSMISSION_CAP_UB_DEFAULT_GW = 100.0


def _absolute_share_difference_vector(
    full: Dict[str, float],
    agg: Dict[str, float],
    denom: Dict[str, float],
) -> Dict[str, float]:
    """
    Per-coordinate absolute difference of **capacity shares** vs technology maxima:
    ``|full[k]/denom[k] - agg[k]/denom[k]|`` over the union of keys.
    If ``denom[k]`` is missing or non-positive, falls back to ``max(|full|, |agg|, ε)``.
    """
    keys = set(full.keys()).union(set(agg.keys()))
    out: Dict[str, float] = {}
    for k in keys:
        fk = float(full.get(k, 0.0))
        ak = float(agg.get(k, 0.0))
        d = float(denom.get(k, 0.0))
        if not np.isfinite(d) or d < _MIN_MAX_CAP_DENOM:
            d = max(abs(fk), abs(ak), _MIN_MAX_CAP_DENOM)
        out[k] = abs(fk / d - ak / d)
    return out


def _max_denoms_detailed_incl_h2(
    project_root: Path,
    full_lkd: Dict[str, Any],
    agg_lkd: Dict[str, Any],
) -> Dict[str, float]:
    """Per-key capacity upper bounds aligned with ``_region_detailed_investment_vector_incl_h2`` keys."""
    full_vec = _region_detailed_investment_vector_incl_h2(full_lkd)
    agg_vec = _region_detailed_investment_vector_incl_h2(agg_lkd)
    keys_needed = set(full_vec.keys()).union(agg_vec.keys())
    try:
        locs = get_locations()
        vcm = load_vres_capacity_max_caps(str(project_root))
        loc_index = {loc: i for i, loc in enumerate(locs)}
    except Exception:
        vcm = None
        loc_index = {}
    out: Dict[str, float] = {}
    for key in keys_needed:
        fk = float(full_vec.get(key, 0.0))
        ak = float(agg_vec.get(key, 0.0))
        if key.startswith("vres::"):
            raw = key.split("::", 1)[1]
            li = raw.rfind("|")
            loc = raw[:li] if li != -1 else ""
            tech = raw[li + 1 :].strip() if li != -1 else raw.strip()
            d_raw = 0.0
            if vcm is not None and loc in loc_index and tech in VRES_NAMES:
                j = VRES_NAMES.index(tech)
                d_raw = float(vcm[loc_index[loc], j])
            if d_raw >= _MIN_MAX_CAP_DENOM:
                out[key] = d_raw
            else:
                out[key] = max(abs(fk), abs(ak), _MIN_MAX_CAP_DENOM)
        elif key.startswith("liion::"):
            out[key] = max(float(LI_CAP_MAX_ARTIFICIAL_GWH), _MIN_MAX_CAP_DENOM)
        elif key.startswith("electrolyzer::"):
            out[key] = max(float(ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW), _MIN_MAX_CAP_DENOM)
        elif key.startswith("ccgt::"):
            out[key] = max(float(CCGT_CAP_MAX_ARTIFICIAL_GW), _MIN_MAX_CAP_DENOM)
        elif key.startswith("transmission::"):
            out[key] = max(_DC_TRANSMISSION_CAP_UB_DEFAULT_GW, _MIN_MAX_CAP_DENOM)
        elif key.startswith("h2pipe::"):
            out[key] = max(_H2PIPE_TRANSMISSION_CAP_UB_DEFAULT_GW, _MIN_MAX_CAP_DENOM)
        elif key.startswith("h2_storage::"):
            out[key] = max(float(H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH), _MIN_MAX_CAP_DENOM)
        else:
            out[key] = max(abs(fk), abs(ak), 1.0)
    return out


def _max_denoms_agg_incl_h2(
    project_root: Path,
    full_lkd: Dict[str, Any],
    agg_lkd: Dict[str, Any],
) -> Dict[str, float]:
    """Per-component maxima aligned with ``_region_aggregated_investment_vector_incl_h2`` keys."""
    full_vec = _region_aggregated_investment_vector_incl_h2(full_lkd)
    agg_vec = _region_aggregated_investment_vector_incl_h2(agg_lkd)
    keys_needed = set(full_vec.keys()).union(agg_vec.keys())
    try:
        locs = get_locations()
        vcm = load_vres_capacity_max_caps(str(project_root))
        n_loc = len(locs)
    except Exception:
        vcm = None
        n_loc = 38
    out: Dict[str, float] = {}
    tf = _sum_to_float_map(full_lkd.get("capacities_transmission"))
    ta = _sum_to_float_map(agg_lkd.get("capacities_transmission"))
    n_trans = max(1, len(set(tf.keys()).union(ta.keys())))
    hf = _sum_to_float_map(full_lkd.get("capacities_h2"))
    ha = _sum_to_float_map(agg_lkd.get("capacities_h2"))
    n_h2 = max(1, len(set(hf.keys()).union(ha.keys())))
    pf = _sum_to_float_map(full_lkd.get("capacities_h2pipe"))
    pa = _sum_to_float_map(agg_lkd.get("capacities_h2pipe"))
    n_hp = max(1, len(set(pf.keys()).union(pa.keys())))
    for key in keys_needed:
        fk = float(full_vec.get(key, 0.0))
        ak = float(agg_vec.get(key, 0.0))
        if key.startswith("vres::"):
            tech = key.split("::", 1)[1].strip()
            d_raw = 0.0
            if vcm is not None and tech in VRES_NAMES:
                j = VRES_NAMES.index(tech)
                d_raw = float(np.sum(vcm[:, j]))
            if d_raw >= _MIN_MAX_CAP_DENOM:
                out[key] = d_raw
            else:
                out[key] = max(abs(fk), abs(ak), _MIN_MAX_CAP_DENOM)
        elif key == "liion":
            d_raw = float(n_loc) * float(LI_CAP_MAX_ARTIFICIAL_GWH)
            out[key] = max(d_raw, _MIN_MAX_CAP_DENOM)
        elif key == "electrolyzer":
            d_raw = float(n_loc) * float(ELECTROLYZER_CAP_MAX_ARTIFICIAL_GW)
            out[key] = max(d_raw, _MIN_MAX_CAP_DENOM)
        elif key == "ccgt":
            d_raw = float(n_loc) * float(CCGT_CAP_MAX_ARTIFICIAL_GW)
            out[key] = max(d_raw, _MIN_MAX_CAP_DENOM)
        elif key == "transmission_total":
            out[key] = max(float(n_trans) * _DC_TRANSMISSION_CAP_UB_DEFAULT_GW, _MIN_MAX_CAP_DENOM)
        elif key == "h2pipe_total":
            out[key] = max(float(n_hp) * _H2PIPE_TRANSMISSION_CAP_UB_DEFAULT_GW, _MIN_MAX_CAP_DENOM)
        elif key == "h2_storage":
            out[key] = max(float(n_h2) * float(H2_CAVERN_CAP_MAX_ARTIFICIAL_GWH), _MIN_MAX_CAP_DENOM)
        else:
            out[key] = max(abs(fk), abs(ak), 1.0)
    return out


def _l1_norm_vector_values(d: Dict[str, float]) -> float:
    return float(sum(abs(float(v)) for v in d.values())) if d else 0.0


def _l2_norm_vector_values(d: Dict[str, float]) -> float:
    if not d:
        return 0.0
    s = sum(float(v) * float(v) for v in d.values())
    return float(s ** 0.5)


def _l2_diff(a: Dict[str, float], b: Dict[str, float]) -> float:
    keys = set(a.keys()).union(set(b.keys()))
    if not keys:
        return 0.0
    s = 0.0
    for k in keys:
        da = float(a.get(k, 0.0))
        db = float(b.get(k, 0.0))
        d = da - db
        s += d * d
    return float(s ** 0.5)


def _l1_diff(a: Dict[str, float], b: Dict[str, float]) -> float:
    """Manhattan norm of the per-coordinate difference (same key union as L2)."""
    keys = set(a.keys()).union(set(b.keys()))
    if not keys:
        return 0.0
    return float(sum(abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) for k in keys))


def _vector_diff_summand_count(a: Dict[str, float], b: Dict[str, float]) -> int:
    """Number of coordinates in the L1/L2 investment-vector difference (key union)."""
    return len(set(a.keys()).union(set(b.keys())))


def _load_run_records_by_task(results_root: Path) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for rr in sorted(results_root.rglob("run_record.json")):
        try:
            rec = json.loads(rr.read_text(encoding="utf-8"))
        except Exception:
            continue
        ctx = rec.get("run_context") if isinstance(rec.get("run_context"), dict) else {}
        prefix = str(ctx.get("prefix") or "").strip()
        tid = None
        if prefix:
            import re

            m = re.search(r"_task(\d+)$", prefix)
            if m:
                try:
                    tid = int(m.group(1))
                except (TypeError, ValueError):
                    tid = None
        if tid is None:
            continue
        out[tid] = rec
    return out


def _find_first_run_record_under(dir_path: Path) -> Optional[Path]:
    if not dir_path.is_dir():
        return None
    matches = sorted(dir_path.rglob("run_record.json"))
    return matches[0] if matches else None


def _extract_tac_from_run_record(rec: Dict[str, Any]) -> Optional[float]:
    gurobi = rec.get("gurobi")
    if isinstance(gurobi, dict) and gurobi.get("TAC") is not None:
        try:
            return float(gurobi["TAC"])
        except (TypeError, ValueError):
            pass
    performance = rec.get("performance")
    if isinstance(performance, dict) and performance.get("TAC") is not None:
        try:
            return float(performance["TAC"])
        except (TypeError, ValueError):
            pass
    if rec.get("TAC") is not None:
        try:
            return float(rec["TAC"])
        except (TypeError, ValueError):
            pass
    return None


def _extract_lolp_diff_pct_from_run_record(rec: Dict[str, Any]) -> Optional[float]:
    gurobi = rec.get("gurobi")
    if isinstance(gurobi, dict):
        if gurobi.get("lolp_diff") is not None:
            try:
                return float(gurobi["lolp_diff"]) * 100.0
            except (TypeError, ValueError):
                pass
        if gurobi.get("lolp_original") is not None and gurobi.get("lolp_aggregated") is not None:
            try:
                return (float(gurobi["lolp_aggregated"]) - float(gurobi["lolp_original"])) * 100.0
            except (TypeError, ValueError):
                pass
    return None


# Optional k-medoids benchmark overlay (pass --kmedoid-benchmark-dir to enable).
DEFAULT_KMEDOID_K30_BENCHMARK_LABEL = "k-medoids K=30 (bench)"

# Symmetric vertical window around optimal TAC on TAC-vs-cost / relcost scatter plots.
TAC_VS_COST_Y_DEVIATION_FRACTION = 0.10

# Share deviations are stored as fractions; multiply for axis values when labeling [%].
REL_SHARE_DISPLAY_SCALE = 100.0


def xlabel_abs_capacity_l1(norm_by_n: bool) -> str:
    if norm_by_n:
        return r"$\frac{1}{n}\,\mathcal{L}^1$-norm of absolute deviations [GW or GWh]"
    return r"$\mathcal{L}^1$-norm of absolute deviations [GW or GWh]"


def xlabel_abs_capacity_l1_salt_cavern(norm_by_n: bool) -> str:
    if norm_by_n:
        return r"$\frac{1}{n}\,\mathcal{L}^1$-norm of absolute deviations [GWh]"
    return r"$\mathcal{L}^1$-norm of absolute deviations [GWh]"


def xlabel_abs_capacity_l2(norm_by_n: bool) -> str:
    if norm_by_n:
        return r"$\frac{1}{n}\,\mathcal{L}^2$-norm of absolute deviations [GW or GWh]"
    return r"$\mathcal{L}^2$-norm of absolute deviations [GW or GWh]"


def xlabel_rel_share_l1(norm_by_n: bool) -> str:
    if norm_by_n:
        return r"$\frac{1}{n}\,\mathcal{L}^1$-norm of relative deviations [%]"
    return r"$\mathcal{L}^1$-norm of relative deviations [%]"


def xlabel_rel_share_l2(norm_by_n: bool) -> str:
    if norm_by_n:
        return r"$\frac{1}{n}\,\mathcal{L}^2$-norm of relative deviations [%]"
    return r"$\mathcal{L}^2$-norm of relative deviations [%]"


def _investment_norms_against_full(
    full_lkd: Dict[str, Any],
    agg_lkd: Dict[str, Any],
    project_root: Path,
) -> Dict[str, Any]:
    """Same L1/L2 absolute norms; rel. = L1/L2 of |full/max - agg/max| share deviations, plus summand counts."""
    full_vec_agg = _region_aggregated_investment_vector(full_lkd)
    full_vec_region = _region_detailed_investment_vector(full_lkd)
    full_vec_agg_h2 = _region_aggregated_investment_vector_incl_h2(full_lkd)
    full_vec_region_h2 = _region_detailed_investment_vector_incl_h2(full_lkd)
    vec_a = _region_aggregated_investment_vector(agg_lkd)
    vec_r = _region_detailed_investment_vector(agg_lkd)
    vec_a_h2 = _region_aggregated_investment_vector_incl_h2(agg_lkd)
    vec_r_h2 = _region_detailed_investment_vector_incl_h2(agg_lkd)
    full_h2_reg = _region_detailed_h2_storage_vector(full_lkd)
    agg_h2_reg = _region_detailed_h2_storage_vector(agg_lkd)
    denom_a = _max_denoms_agg_incl_h2(project_root, full_lkd, agg_lkd)
    denom_r = _max_denoms_detailed_incl_h2(project_root, full_lkd, agg_lkd)
    rel_a = _absolute_share_difference_vector(full_vec_agg_h2, vec_a_h2, denom_a)
    rel_r = _absolute_share_difference_vector(full_vec_region_h2, vec_r_h2, denom_r)
    return {
        "cost_l1_agg": _l1_diff(full_vec_agg, vec_a),
        "cost_l1_region": _l1_diff(full_vec_region, vec_r),
        "cost_l1_region_incl_h2": _l1_diff(full_vec_region_h2, vec_r_h2),
        "cost_l1_region_h2_only": _l1_diff(full_h2_reg, agg_h2_reg),
        "cost_l2_agg": _l2_diff(full_vec_agg, vec_a),
        "cost_l2_region": _l2_diff(full_vec_region, vec_r),
        "cost_reldiff_l1_agg": _l1_norm_vector_values(rel_a),
        "cost_reldiff_l1_region": _l1_norm_vector_values(rel_r),
        "cost_reldiff_l2_agg": _l2_norm_vector_values(rel_a),
        "cost_reldiff_l2_region": _l2_norm_vector_values(rel_r),
        "n_abs_agg": _vector_diff_summand_count(full_vec_agg, vec_a),
        "n_abs_region": _vector_diff_summand_count(full_vec_region, vec_r),
        "n_abs_region_incl_h2": _vector_diff_summand_count(full_vec_region_h2, vec_r_h2),
        "n_abs_region_h2_only": _vector_diff_summand_count(full_h2_reg, agg_h2_reg),
        "n_rel_agg": len(rel_a),
        "n_rel_region": len(rel_r),
    }


def load_kmedoid_k30_file_benchmark(
    full_model_rec: Optional[Dict[str, Any]] = None,
    *,
    benchmark_dir: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """
    Load TAC, LOLP diff (%), and investment-vector norms vs full model from the fixed k-medoids
    K=30 benchmark tree (or ``benchmark_dir`` if given). Cost norms require ``full_model_rec`` with
    ``lp_key_decisions``.
    """
    if benchmark_dir is None:
        return None
    proj_root = project_root if project_root is not None else repo_root()
    root_dir = benchmark_dir.resolve()
    rr = _find_first_run_record_under(root_dir)
    if rr is None:
        print(f"k-medoids K=30 benchmark: no run_record.json under {root_dir}")
        return None
    try:
        bench_rec = json.loads(rr.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"k-medoids K=30 benchmark: could not read {rr}: {e}")
        return None
    if not isinstance(bench_rec, dict):
        return None
    tac = _extract_tac_from_run_record(bench_rec)
    lolp = _extract_lolp_diff_pct_from_run_record(bench_rec)
    out: Dict[str, Any] = {"run_record_path": str(rr.resolve())}
    if tac is not None:
        out["tac"] = float(tac)
    if lolp is not None:
        out["lolp_diff_pct"] = float(lolp)
    if full_model_rec:
        full_lkd = _extract_lp_key_decisions(full_model_rec)
        b_lkd = _extract_lp_key_decisions(bench_rec)
        if full_lkd and b_lkd:
            out.update(_investment_norms_against_full(full_lkd, b_lkd, proj_root))
        elif not full_lkd:
            print("k-medoids K=30 benchmark: full model record has no lp_key_decisions; skip cost norms.")
        elif not b_lkd:
            print("k-medoids K=30 benchmark: benchmark run_record has no lp_key_decisions; skip cost norms.")
    if len(out) <= 1:
        print(f"k-medoids K=30 benchmark: no TAC/LOLP in {rr}")
        return None
    return out


def resolve_full_model_record_dict(
    *,
    results_root: Path,
    task_tac: Dict[int, Tuple[int, Optional[float], Optional[float], Optional[str]]],
    full_model_task_ids: set[int],
    full_model_run_record: Optional[Path],
) -> Optional[Dict[str, Any]]:
    if full_model_run_record is not None and full_model_run_record.is_file():
        try:
            rec = json.loads(full_model_run_record.read_text(encoding="utf-8"))
            return rec if isinstance(rec, dict) else None
        except (OSError, json.JSONDecodeError):
            return None
    records_by_task = _load_run_records_by_task(results_root)
    full_candidates = sorted(tid for tid in full_model_task_ids if tid in records_by_task)
    if not full_candidates:
        return None
    return records_by_task.get(full_candidates[0])


def find_full_model_run_record_path(*search_roots: Path) -> Optional[Path]:
    """
    Locate a run_record.json for an unaggregated (full-horizon) reference LP with
    ``lp_key_decisions``, searched under each existing root (deterministic order).

    Used when ``results_root`` has no suitable indexed full-model task. Roots are scanned
    in order; the first match wins (may be any calendar year depending on path sort).
    """
    seen_dirs: set[Path] = set()
    for root in search_roots:
        r = root.resolve()
        if not r.is_dir() or r in seen_dirs:
            continue
        seen_dirs.add(r)
        for p in sorted(r.rglob("run_record.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(rec, dict):
                continue
            ctx = rec.get("run_context")
            if not isinstance(ctx, dict):
                continue
            if not _run_context_matches_unaggregated_reference(ctx):
                continue
            if _extract_lp_key_decisions(rec):
                return p
    return None


def resolve_investment_reference_record(
    *,
    results_root: Path,
    task_tac: Dict[int, Tuple[int, Optional[float], Optional[float], Optional[str]]],
    full_model_task_ids: set[int],
    explicit_full_model_run_record: Optional[Path],
) -> tuple[Optional[Dict[str, Any]], Optional[Path]]:
    """
    Full-model JSON dict and optional path for ``collect_points_*`` (path required when the
    full model is not indexed under ``results_root``).
    """
    investment_ref_path: Optional[Path] = None
    if explicit_full_model_run_record is not None:
        investment_ref_path = explicit_full_model_run_record.resolve()
        if investment_ref_path.is_file():
            try:
                rec = json.loads(investment_ref_path.read_text(encoding="utf-8"))
                if isinstance(rec, dict) and _extract_lp_key_decisions(rec):
                    return rec, investment_ref_path
            except (OSError, json.JSONDecodeError):
                pass
        investment_ref_path = None

    rec_tree = resolve_full_model_record_dict(
        results_root=results_root,
        task_tac=task_tac,
        full_model_task_ids=full_model_task_ids,
        full_model_run_record=None,
    )
    if rec_tree is not None and _extract_lp_key_decisions(rec_tree):
        return rec_tree, None

    alt = find_full_model_run_record_path(results_root)
    if alt is not None:
        try:
            rec = json.loads(alt.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            rec = None
        if isinstance(rec, dict) and _extract_lp_key_decisions(rec):
            print(f"Investment reference (auto-discovered full-horizon): {alt}")
            return rec, alt
    return None, None


def normalize_full_model_run_record_arg(path: Optional[Path]) -> Optional[Path]:
    """
    Accept either a path to ``run_record.json`` or a parent folder (e.g. ARRAY output dir)
    containing ``run_record.json`` somewhere beneath it.
    """
    if path is None:
        return None
    p = path.resolve()
    if p.is_file():
        return p
    if p.is_dir():
        found = sorted(p.rglob("run_record.json"))
        return found[0] if found else None
    return None


def _run_info_for_task(
    *,
    task_id: int,
    prefix_str: Optional[str],
    config: Optional[pd.DataFrame],
) -> Optional[Tuple[str, str, str]]:
    run_info = None
    run_info_from_prefix = False
    if prefix_str:
        run_info = parse_prefix_to_run_info(prefix_str)
        run_info_from_prefix = run_info is not None

    row = None
    if config is not None and task_id < len(config):
        row = config.iloc[task_id]

    if not run_info and row is not None:
        origin = row.get("which_typical_periods.algorithm", row.get("origin_typical_periods"))
        if str(origin).strip().lower() == "none_partition_mean":
            origin = "partition_mean"
        metric_raw = row.get("metric_name", row.get("metric"))
        metric_param = row.get("metric_param")
        mode_raw = row.get("mode")
        if pd.notna(origin) and pd.notna(metric_raw):
            from source_code.analysis.plot_tac_helpers import _metric_display_key

            metric = _metric_display_key(str(metric_raw).strip(), metric_param)
            mode = (
                "regular"
                if str(mode_raw).strip().lower() in ("regular", "reg")
                else (
                    "irregular"
                    if str(mode_raw).strip().lower() in ("irregular", "irr")
                    else (
                        "regular_with_fixed_neighbours"
                        if (
                            str(mode_raw).strip().lower() == "regular_with_fixed_neighbours"
                            or (
                                "fixed" in str(mode_raw).strip().lower()
                                and "neigh" in str(mode_raw).strip().lower()
                            )
                            or str(mode_raw).strip().lower() == "fixed_irr"
                        )
                        else None
                    )
                )
            )
            if mode is not None:
                run_info = (str(origin), metric, mode)
    if not run_info:
        return None

    origin, metric, mode = run_info
    if (not run_info_from_prefix) and row is not None:
        mode_override = str(row.get("mode", "")).strip().lower()
        if mode_override in ("regular", "reg"):
            mode = "regular"
        elif mode_override in ("irregular", "irr"):
            mode = "irregular"
        elif mode_override == "regular_with_fixed_neighbours" or (
            "fixed" in mode_override and "neigh" in mode_override
        ):
            mode = "regular_with_fixed_neighbours"
    return (origin, metric, mode)


def collect_points_tac_vs_cost_vector_l2(
    *,
    task_tac: Dict[int, Tuple[int, Optional[float], Optional[float], Optional[str]]],
    results_root: Path,
    config: Optional[pd.DataFrame],
    full_model_task_ids: set[int],
    aggregate_regions: bool,
    full_model_run_record: Optional[Path] = None,
) -> List[Dict[str, object]]:
    records_by_task = _load_run_records_by_task(results_root)
    full_rec: Optional[Dict[str, Any]] = None
    if full_model_run_record is not None:
        try:
            full_rec = json.loads(full_model_run_record.read_text(encoding="utf-8"))
        except Exception:
            full_rec = None
        if not isinstance(full_rec, dict):
            print(f"Could not load --full_model_run_record: {full_model_run_record}")
            return []
    else:
        full_candidates = sorted(tid for tid in full_model_task_ids if tid in records_by_task)
        if not full_candidates:
            print("No full-model run_record found in results_root; skip TAC vs cost-vector L2 plot.")
            return []
        full_tid = full_candidates[0]
        full_rec = records_by_task[full_tid]

    full_lkd = _extract_lp_key_decisions(full_rec)
    if not full_lkd:
        print("Full-model reference has no lp_key_decisions; skip TAC vs cost-vector L2 plot.")
        return []
    full_vec = (
        _region_aggregated_investment_vector(full_lkd)
        if aggregate_regions
        else _region_detailed_investment_vector(full_lkd)
    )

    points: List[Dict[str, object]] = []
    for task_id, triple in task_tac.items():
        status, tac, _lolp_diff, prefix_str = triple
        if task_id in full_model_task_ids:
            continue
        if status != STATUS_OPTIMAL or tac is None:
            continue
        rec = records_by_task.get(task_id)
        if not isinstance(rec, dict):
            continue
        lkd = _extract_lp_key_decisions(rec)
        if not lkd:
            continue
        run_info = _run_info_for_task(task_id=task_id, prefix_str=prefix_str, config=config)
        if not run_info:
            continue
        origin, metric, mode = run_info
        vec = (
            _region_aggregated_investment_vector(lkd)
            if aggregate_regions
            else _region_detailed_investment_vector(lkd)
        )
        l2 = _l2_diff(full_vec, vec)
        n_sum = _vector_diff_summand_count(full_vec, vec)
        points.append(
            {
                "task_id": task_id,
                "origin": origin,
                "metric": metric,
                "mode": mode,
                "tac": float(tac),
                "cost_l2": float(l2),
                "n_summands": int(n_sum),
            }
        )
    return points


def collect_points_tac_vs_cost_vector_l1_region(
    *,
    task_tac: Dict[int, Tuple[int, Optional[float], Optional[float], Optional[str]]],
    results_root: Path,
    config: Optional[pd.DataFrame],
    full_model_task_ids: set[int],
    full_model_run_record: Optional[Path] = None,
    region_scope: str = "excl_h2",
) -> List[Dict[str, object]]:
    """
    Region-detailed L1 norm of absolute capacity differences vs full model.

    ``region_scope``: ``"incl_h2"`` (all detailed components incl. salt cavern),
    ``"excl_h2"`` (all except salt cavern), ``"h2_only"`` (salt cavern keys only).
    """
    records_by_task = _load_run_records_by_task(results_root)
    full_rec: Optional[Dict[str, Any]] = None
    if full_model_run_record is not None:
        try:
            full_rec = json.loads(full_model_run_record.read_text(encoding="utf-8"))
        except Exception:
            full_rec = None
        if not isinstance(full_rec, dict):
            print(f"Could not load --full_model_run_record: {full_model_run_record}")
            return []
    else:
        full_candidates = sorted(tid for tid in full_model_task_ids if tid in records_by_task)
        if not full_candidates:
            print("No full-model run_record found in results_root; skip TAC vs cost-vector L1 region plot.")
            return []
        full_tid = full_candidates[0]
        full_rec = records_by_task[full_tid]

    full_lkd = _extract_lp_key_decisions(full_rec)
    if not full_lkd:
        print("Full-model reference has no lp_key_decisions; skip TAC vs cost-vector L1 region plot.")
        return []
    scope = str(region_scope).strip().lower()
    if scope == "h2_only":
        full_vec = _region_detailed_h2_storage_vector(full_lkd)
        vec_fn = _region_detailed_h2_storage_vector
    elif scope == "incl_h2":
        full_vec = _region_detailed_investment_vector_incl_h2(full_lkd)
        vec_fn = _region_detailed_investment_vector_incl_h2
    elif scope == "excl_h2":
        full_vec = _region_detailed_investment_vector(full_lkd)
        vec_fn = _region_detailed_investment_vector
    else:
        raise ValueError("region_scope must be 'incl_h2', 'excl_h2', or 'h2_only'")

    points: List[Dict[str, object]] = []
    for task_id, triple in task_tac.items():
        status, tac, _lolp_diff, prefix_str = triple
        if task_id in full_model_task_ids:
            continue
        if status != STATUS_OPTIMAL or tac is None:
            continue
        rec = records_by_task.get(task_id)
        if not isinstance(rec, dict):
            continue
        lkd = _extract_lp_key_decisions(rec)
        if not lkd:
            continue
        run_info = _run_info_for_task(task_id=task_id, prefix_str=prefix_str, config=config)
        if not run_info:
            continue
        origin, metric, mode = run_info
        vec = vec_fn(lkd)
        l1 = _l1_diff(full_vec, vec)
        n_sum = _vector_diff_summand_count(full_vec, vec)
        points.append(
            {
                "task_id": task_id,
                "origin": origin,
                "metric": metric,
                "mode": mode,
                "tac": float(tac),
                "cost_l1": float(l1),
                "n_summands": int(n_sum),
            }
        )
    return points


def collect_points_tac_vs_relative_investment_norm(
    *,
    task_tac: Dict[int, Tuple[int, Optional[float], Optional[float], Optional[str]]],
    results_root: Path,
    config: Optional[pd.DataFrame],
    full_model_task_ids: set[int],
    aggregate_regions: bool,
    norm: str,
    full_model_run_record: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> List[Dict[str, object]]:
    """
    TAC vs norm of **share deviations**: per component
    ``|full_cap/max_cap - agg_cap/max_cap|`` (max from VRES MaxCap CSVs + model UBs for other techs).
    Vectors include salt cavern (h2_storage). norm is 'l1' (sum |·|) or 'l2' (sqrt(sum ·²)).
    """
    norm_l = str(norm).strip().lower()
    if norm_l not in ("l1", "l2"):
        raise ValueError("norm must be 'l1' or 'l2'")

    proj_root = project_root if project_root is not None else repo_root()

    records_by_task = _load_run_records_by_task(results_root)
    full_rec: Optional[Dict[str, Any]] = None
    if full_model_run_record is not None:
        try:
            full_rec = json.loads(full_model_run_record.read_text(encoding="utf-8"))
        except Exception:
            full_rec = None
        if not isinstance(full_rec, dict):
            print(f"Could not load --full_model_run_record: {full_model_run_record}")
            return []
    else:
        full_candidates = sorted(tid for tid in full_model_task_ids if tid in records_by_task)
        if not full_candidates:
            print("No full-model run_record found in results_root; skip TAC vs relative investment norm plot.")
            return []
        full_tid = full_candidates[0]
        full_rec = records_by_task[full_tid]

    full_lkd = _extract_lp_key_decisions(full_rec)
    if not full_lkd:
        print("Full-model reference has no lp_key_decisions; skip TAC vs relative investment norm plot.")
        return []
    if aggregate_regions:
        full_vec = _region_aggregated_investment_vector_incl_h2(full_lkd)
        vec_fn = _region_aggregated_investment_vector_incl_h2
    else:
        full_vec = _region_detailed_investment_vector_incl_h2(full_lkd)
        vec_fn = _region_detailed_investment_vector_incl_h2

    points: List[Dict[str, object]] = []
    for task_id, triple in task_tac.items():
        status, tac, _lolp_diff, prefix_str = triple
        if task_id in full_model_task_ids:
            continue
        if status != STATUS_OPTIMAL or tac is None:
            continue
        rec = records_by_task.get(task_id)
        if not isinstance(rec, dict):
            continue
        lkd = _extract_lp_key_decisions(rec)
        if not lkd:
            continue
        run_info = _run_info_for_task(task_id=task_id, prefix_str=prefix_str, config=config)
        if not run_info:
            continue
        origin, metric, mode = run_info
        vec = vec_fn(lkd)
        if aggregate_regions:
            denom = _max_denoms_agg_incl_h2(proj_root, full_lkd, lkd)
        else:
            denom = _max_denoms_detailed_incl_h2(proj_root, full_lkd, lkd)
        rel = _absolute_share_difference_vector(full_vec, vec, denom)
        if norm_l == "l1":
            dist = _l1_norm_vector_values(rel)
        else:
            dist = _l2_norm_vector_values(rel)
        points.append(
            {
                "task_id": task_id,
                "origin": origin,
                "metric": metric,
                "mode": mode,
                "tac": float(tac),
                "cost_norm": float(dist),
                "n_summands": int(len(rel)),
            }
        )
    return points


def plot_tac_vs_cost_vector_l2(
    points: List[Dict[str, object]],
    *,
    optimal_tac: Optional[float] = None,
    save_path: Path,
    x_label: str,
    board_metrics_order: Optional[List[str]] = None,
    x_field: str = "cost_l2",
    benchmark_xy: Optional[Tuple[float, float]] = None,
    benchmark_label: str = DEFAULT_KMEDOID_K30_BENCHMARK_LABEL,
    normalize_x_by_summands: bool = True,
    benchmark_n_summands: Optional[int] = None,
    x_display_scale: float = 1.0,
    y_label: Optional[str] = None,
    y_axis_tac_pct_deviation: bool = False,
) -> None:
    if not points and benchmark_xy is None:
        print(f"No points collected for {save_path.name}.")
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if points:
        present_metrics = sorted({str(p["metric"]) for p in points if p.get("metric") is not None})
        metrics = sort_metric_keys_for_legend(present_metrics)
        metric_color = metric_color_map(metrics)
    else:
        metrics = []
        metric_color = {}

    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    x_max = 0.0
    for p in points:
        x = float(p[x_field])
        tac_raw = float(p["tac"])
        n_i = max(1, int(p.get("n_summands") or 1))
        x_base = x / n_i if normalize_x_by_summands else x
        x_plot = x_base * x_display_scale
        metric = str(p["metric"])
        x_max = max(x_max, x_plot)
        fc = metric_color.get(metric, (0.5, 0.5, 0.5, 1.0))
        ax.scatter(
            [x_plot], [tac_raw], marker="o", s=54, c=[fc], edgecolors="black", linewidths=0.7, alpha=0.9, zorder=3
        )

    bench_handle: Optional[Line2D] = None
    if benchmark_xy is not None:
        bx, by_raw = float(benchmark_xy[0]), float(benchmark_xy[1])
        bn = max(1, int(benchmark_n_summands or 1))
        bx_base = (bx / bn) if normalize_x_by_summands else bx
        bx_plot = bx_base * x_display_scale
        ax.scatter(
            [bx_plot],
            [by_raw],
            marker="*",
            s=280,
            c="gold",
            edgecolors="darkred",
            linewidths=1.2,
            zorder=5,
        )
        x_max = max(x_max, bx_plot)
        bench_handle = Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="gold",
            markeredgecolor="darkred",
            markersize=12,
            markeredgewidth=1.0,
            linestyle="None",
            label=str(benchmark_label),
        )

    ax.set_xlabel(x_label)
    ax.set_title("")
    if optimal_tac is not None and optimal_tac > 0:
        ax.set_ylabel(y_label if y_label is not None else "TAC [bn €]")
        ax.axhline(optimal_tac, color="green", linestyle="--", linewidth=1.5, zorder=2.5)
        frac = TAC_VS_COST_Y_DEVIATION_FRACTION
        ax.set_ylim(optimal_tac * (1.0 - frac), optimal_tac * (1.0 + frac))

        def tac_to_pct(tac: float) -> float:
            return (tac - optimal_tac) / optimal_tac * 100.0

        def pct_to_tac(pct: float) -> float:
            return optimal_tac * (1.0 + pct / 100.0)

        secax = ax.secondary_yaxis("right", functions=(tac_to_pct, pct_to_tac))
        secax.set_ylabel("Deviation from optimal TAC [%]")
        pct_lim = int(round(frac * 100))
        secax.set_ylim(-pct_lim, pct_lim)
        if pct_lim >= 10:
            half = pct_lim // 2
            secax.set_yticks([-pct_lim, -half, 0, half, pct_lim])
            secax.set_yticklabels([f"{t:+d}" if t != 0 else "0" for t in (-pct_lim, -half, 0, half, pct_lim)])
        else:
            secax.set_yticks([-pct_lim, 0, pct_lim])
            secax.set_yticklabels([f"{t:+d}" if t != 0 else "0" for t in (-pct_lim, 0, pct_lim)])
    elif y_axis_tac_pct_deviation:
        ax.set_ylabel(
            y_label
            if y_label is not None
            else "TAC deviation vs year-matched full model [%]"
        )
        ax.axhline(0.0, color="green", linestyle="--", linewidth=1.5, zorder=2.5)
        tacs_pct: List[float] = [float(p["tac"]) for p in points]
        if benchmark_xy is not None:
            tacs_pct.append(float(benchmark_xy[1]))
        if tacs_pct:
            lo_y, hi_y = min(tacs_pct), max(tacs_pct)
            pad = max(0.25, (hi_y - lo_y) * 0.12, 0.05 * max(abs(lo_y), abs(hi_y), 1.0))
            ax.set_ylim(lo_y - pad, hi_y + pad)
        else:
            ax.set_ylim(-15.0, 15.0)
    else:
        ax.set_ylabel(y_label if y_label is not None else "TAC [bn €]")
        tacs: List[float] = [float(p["tac"]) for p in points]
        if benchmark_xy is not None:
            tacs.append(float(benchmark_xy[1]))
        if tacs:
            lo, hi = min(tacs), max(tacs)
            span = max(hi - lo, 1e-6)
            pad = max(span * 0.08, 0.5)
            ax.set_ylim(lo - pad, hi + pad)

    x_hi = max(1e-12, x_max * 1.05)
    ax.set_xlim(0.0, x_hi)
    ax.grid(alpha=0.3)

    metric_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=metric_color[m], markeredgecolor="black", markersize=8, label=metric_legend_label(m))
        for m in metrics
    ]
    legend_handles = metric_handles + ([bench_handle] if bench_handle is not None else [])
    fig.subplots_adjust(bottom=0.12, top=0.80, left=0.10, right=0.90)
    ncol = 4 if len(legend_handles) > 1 else 1
    legend = ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=ncol,
        fontsize=8,
        frameon=True,
        title=("Metric" if metric_handles else None),
        title_fontsize=9,
        borderaxespad=0.0,
    )
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight", bbox_extra_artists=[legend])
    plt.close()
    print(f"Saved: {save_path}")


def _extract_gurobi_status_from_run_record(rec: Dict[str, Any]) -> int:
    gurobi = rec.get("gurobi")
    if isinstance(gurobi, dict):
        try:
            return int(gurobi.get("status", -1))
        except (TypeError, ValueError):
            pass
    return -1


def _infer_optimal_tac_from_records(
    results_root: Path,
    task_tac: Dict[int, Tuple[int, Optional[float], Optional[float], Optional[str]]],
    full_model_task_ids: set[int],
) -> Optional[float]:
    """
    Infer optimal TAC when --optimal_TAC is omitted.

  Uses a successful K365 / full-horizon run_record under results_root (by task index or
    run_context), never a heuristic aggregate over unrelated runs.
    """
    for tid in sorted(full_model_task_ids):
        triple = task_tac.get(tid)
        if not triple:
            continue
        status, tac, _lolp, _prefix = triple
        if status == STATUS_OPTIMAL and tac is not None:
            return float(tac)

    for rr in sorted(results_root.rglob("run_record.json")):
        try:
            rec = json.loads(rr.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(rec, dict):
            continue
        ctx = rec.get("run_context")
        if not isinstance(ctx, dict):
            continue
        if not _run_context_matches_unaggregated_reference(ctx):
            continue
        if _extract_gurobi_status_from_run_record(rec) != STATUS_OPTIMAL:
            continue
        tac = _extract_tac_from_run_record(rec)
        if tac is not None:
            return float(tac)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot TAC boards from run_record.json under Results/."
    )
    parser.add_argument(
        "results_root",
        type=Path,
        help="Root directory to scan recursively for run_record.json (e.g. Results)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to run_configs.csv (default: configs/run_configs.csv)",
    )
    parser.add_argument(
        "--optimal_TAC",
        type=float,
        required=False,
        default=None,
        metavar="FLOAT",
        help=(
            "Optimal TAC of the unaggregated model (reference line), bn EUR. "
            "If omitted, inferred from a full-horizon (K365) run_record under results_root."
        ),
    )
    parser.add_argument(
        "--deviation",
        type=float,
        default=0.5,
        help="Deviation threshold for outlier (fraction, default 0.5 = 50%%)",
    )
    parser.add_argument(
        "--tac-pct-dev-half-range",
        type=float,
        default=50.0,
        metavar="PCT",
        help=(
            "TAC vs LOLP plot: symmetric half-range around optimal TAC on the right axis in %% "
            "(default 50 → ±50%%, left axis optimal×[0.5, 1.5]). Example: 10 for ±10%%."
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output figure path (default: <results_root>/tac_board.png)",
    )
    parser.add_argument(
        "--output_lolp",
        type=Path,
        default=None,
        help="Second output figure path for TAC vs LOLP_diff (default: <output>_tac_vs_lolp.png).",
    )
    parser.add_argument(
        "--no-show-correlation",
        action="store_true",
        help="Disable OLS regression line and R² annotation on the TAC vs LOLP plot.",
    )
    parser.add_argument(
        "--output_costvec_agg",
        type=Path,
        default=None,
        help="Output path for TAC vs L2(cost-vector diff), region-aggregated version.",
    )
    parser.add_argument(
        "--output_costvec_region",
        type=Path,
        default=None,
        help="Output path for TAC vs L2(cost-vector diff), region-detailed version.",
    )
    parser.add_argument(
        "--full_model_run_record",
        type=Path,
        default=None,
        help=(
            "Full-model run_record.json, or a folder that contains it (e.g. ARRAY output dir). "
            "If omitted: use an indexed K365/full-horizon task under results_root when present; "
            "otherwise scan results_root for a suitable full-horizon run_record.json."
        ),
    )
    parser.add_argument(
        "--kmedoid-benchmark-dir",
        type=Path,
        default=None,
        help=(
            "Directory tree containing a k-medoids benchmark run_record.json (optional overlay)."
        ),
    )
    parser.add_argument(
        "--no-normalize-cost-by-n",
        action="store_true",
        help=(
            "Use raw cost / relcost norm on the x-axis (default: x = norm / n_summands per point; "
            "benchmark star uses the same n as in the benchmark run_record)."
        ),
    )
    args = parser.parse_args()

    results_root = args.results_root.resolve()
    if not results_root.is_dir():
        raise SystemExit(f"Not a directory: {results_root}")

    config_path = args.config or default_run_configs_csv()
    if not config_path.is_file():
        raise SystemExit(f"Config not found: {config_path}")

    task_tac: Dict[int, Tuple[int, Optional[float], Optional[float], Optional[str]]] = (
        parse_run_records_tree(results_root)
    )
    if not task_tac:
        raise SystemExit(f"No run_record.json entries found under: {results_root}")

    config = load_config(config_path)

    # Detect full-model (unaggregated) run tasks from ARRAY_OUTPUT_DIR/prefix in run_record.
    full_model_task_ids: set[int] = set()
    for task_id, triple in task_tac.items():
        _status, _tac, _lolp_diff, prefix_str = triple
        if not prefix_str:
            continue
        m = _FULL_MODEL_K_PATTERN.search(prefix_str)
        if not m:
            continue
        try:
            if int(m.group("k")) == _FULL_MODEL_TYPICAL_PERIODS:
                full_model_task_ids.add(task_id)
        except (TypeError, ValueError):
            pass

    # If prefix detection missed it, use config: K365 or full_horizon mode.
    if not full_model_task_ids and config is not None:
        for task_id in task_tac.keys():
            if task_id >= len(config):
                continue
            row = config.iloc[task_id]
            mode_raw = row.get("which_original_periods.mode", row.get("mode"))
            mode = str(mode_raw).strip().lower() if pd.notna(mode_raw) else ""
            if mode == "full_horizon":
                full_model_task_ids.add(task_id)
                continue
            try:
                tp = int(row.get("typical_periods"))
            except (TypeError, ValueError):
                continue
            if tp == _FULL_MODEL_TYPICAL_PERIODS:
                full_model_task_ids.add(task_id)

    # Report failures directly from JSON source, independent of plot grouping/parsing.
    failed_task_ids_raw = sorted(
        tid
        for tid, (status, tac, _lolp, _prefix) in task_tac.items()
        if status != 2 or tac is None
    )

    if args.optimal_TAC is not None:
        optimal_tac_ref = float(args.optimal_TAC)
        tac_ref_source = "--optimal_TAC"
    else:
        optimal_tac_ref = _infer_optimal_tac_from_records(
            results_root, task_tac, full_model_task_ids
        )
        tac_ref_source = "run records"
        if optimal_tac_ref is None:
            raise SystemExit(
                "Could not infer optimal TAC: no successful K365 / full-horizon run_record "
                f"under {results_root}. Pass --optimal_TAC or add a reference run."
            )
    print(f"Using TAC reference: {optimal_tac_ref:.6f} bn EUR (from {tac_ref_source})")

    (
        method_metric_tac,
        method_metric_flag,
        method_metric_outlier_pct,
        full_model_tac,
        benchmark_tac,
        benchmark_lolp_diff_pct,
        failed_task_ids,
    ) = build_method_metric_tac(
        task_tac,
        optimal_tac_ref,
        deviation_threshold=args.deviation,
        config=config,
        full_model_task_ids=full_model_task_ids,
    )

    # Metric columns: config + prefixes + any key from tac/flag/outlier dicts (shared with TAC vs LOLP).
    metrics_order = build_metrics_order_from_config_and_prefixes(config, task_tac)
    board_metrics = merge_board_metrics_order(
        metrics_order, method_metric_tac, method_metric_flag, method_metric_outlier_pct
    )

    full_model_rr_norm = normalize_full_model_run_record_arg(
        args.full_model_run_record.resolve() if args.full_model_run_record else None
    )
    if args.full_model_run_record is not None and full_model_rr_norm is None:
        print(
            "Warning: --full_model_run_record path is not a file and no run_record.json was found under it."
        )
    full_ref_rec, investment_ref_path = resolve_investment_reference_record(
        results_root=results_root,
        task_tac=task_tac,
        full_model_task_ids=full_model_task_ids,
        explicit_full_model_run_record=full_model_rr_norm,
    )
    kbench_dir = args.kmedoid_benchmark_dir.resolve() if args.kmedoid_benchmark_dir else None
    file_bench = load_kmedoid_k30_file_benchmark(
        full_ref_rec,
        benchmark_dir=kbench_dir,
        project_root=repo_root(),
    )
    norm_x = not bool(args.no_normalize_cost_by_n)

    failed_task_ids = sorted(set(failed_task_ids_raw).union(set(failed_task_ids)))
    if failed_task_ids:
        print("Task IDs that failed (status!=2 or TAC=None):", failed_task_ids)
    else:
        print("No failed task IDs.")

    out_path = args.output or results_root / "tac_board.png"
    plot_board(
        method_metric_tac,
        method_metric_flag,
        method_metric_outlier_pct,
        optimal_tac_ref,
        full_model_tac,
        board_metrics,
        save_path=out_path,
        benchmark_tac=benchmark_tac if benchmark_tac else None,
        file_benchmark_tac=(float(file_bench["tac"]) if file_bench and "tac" in file_bench else None),
        file_benchmark_label=DEFAULT_KMEDOID_K30_BENCHMARK_LABEL,
    )

    points = collect_points_tac_vs_lolp_diff(
        task_tac,
        optimal_tac=optimal_tac_ref,
        deviation_threshold=args.deviation,
        config=config,
        full_model_task_ids=full_model_task_ids,
    )
    if args.output_lolp is not None:
        out_path2 = args.output_lolp
    else:
        out_path2 = out_path.with_name(out_path.stem + "_tac_vs_lolp.png")
    plot_tac_vs_lolp_diff(
        points,
        optimal_tac=optimal_tac_ref,
        deviation_threshold=args.deviation,
        save_path=out_path2,
        benchmark_tac=benchmark_tac if benchmark_tac else None,
        benchmark_lolp_diff_pct=benchmark_lolp_diff_pct if benchmark_lolp_diff_pct else None,
        board_metrics_order=board_metrics,
        file_benchmark_tac=(float(file_bench["tac"]) if file_bench and "tac" in file_bench else None),
        file_benchmark_lolp_diff_pct=(
            float(file_bench["lolp_diff_pct"]) if file_bench and "lolp_diff_pct" in file_bench else None
        ),
        file_benchmark_label=DEFAULT_KMEDOID_K30_BENCHMARK_LABEL,
        show_correlation=not bool(args.no_show_correlation),
        tac_deviation_pct_half_range=float(args.tac_pct_dev_half_range),
    )

    points_cost_agg = collect_points_tac_vs_cost_vector_l2(
        task_tac=task_tac,
        results_root=results_root,
        config=config,
        full_model_task_ids=full_model_task_ids,
        aggregate_regions=True,
        full_model_run_record=investment_ref_path,
    )
    out_path3 = args.output_costvec_agg or out_path.with_name(out_path.stem + "_tac_vs_costvec_l2_agg.png")
    plot_tac_vs_cost_vector_l2(
        points_cost_agg,
        optimal_tac=optimal_tac_ref,
        save_path=out_path3,
        x_label=xlabel_abs_capacity_l2(norm_x),
        board_metrics_order=board_metrics,
        benchmark_xy=(
            (float(file_bench["cost_l2_agg"]), float(file_bench["tac"]))
            if file_bench and "cost_l2_agg" in file_bench and "tac" in file_bench
            else None
        ),
        benchmark_label=DEFAULT_KMEDOID_K30_BENCHMARK_LABEL,
        normalize_x_by_summands=norm_x,
        benchmark_n_summands=(
            int(file_bench["n_abs_agg"]) if file_bench and "n_abs_agg" in file_bench else None
        ),
    )

    points_cost_region = collect_points_tac_vs_cost_vector_l2(
        task_tac=task_tac,
        results_root=results_root,
        config=config,
        full_model_task_ids=full_model_task_ids,
        aggregate_regions=False,
        full_model_run_record=investment_ref_path,
    )
    out_path4 = args.output_costvec_region or out_path.with_name(out_path.stem + "_tac_vs_costvec_l2_region.png")
    plot_tac_vs_cost_vector_l2(
        points_cost_region,
        optimal_tac=optimal_tac_ref,
        save_path=out_path4,
        x_label=xlabel_abs_capacity_l2(norm_x),
        board_metrics_order=board_metrics,
        benchmark_xy=(
            (float(file_bench["cost_l2_region"]), float(file_bench["tac"]))
            if file_bench and "cost_l2_region" in file_bench and "tac" in file_bench
            else None
        ),
        benchmark_label=DEFAULT_KMEDOID_K30_BENCHMARK_LABEL,
        normalize_x_by_summands=norm_x,
        benchmark_n_summands=(
            int(file_bench["n_abs_region"]) if file_bench and "n_abs_region" in file_bench else None
        ),
    )

    points_l1_region_full = collect_points_tac_vs_cost_vector_l1_region(
        task_tac=task_tac,
        results_root=results_root,
        config=config,
        full_model_task_ids=full_model_task_ids,
        full_model_run_record=investment_ref_path,
        region_scope="incl_h2",
    )
    out_l1_region = out_path.with_name(out_path.stem + "_tac_vs_costvec_l1_region.png")
    plot_tac_vs_cost_vector_l2(
        points_l1_region_full,
        optimal_tac=optimal_tac_ref,
        save_path=out_l1_region,
        x_label=xlabel_abs_capacity_l1(norm_x),
        board_metrics_order=board_metrics,
        x_field="cost_l1",
        benchmark_xy=(
            (float(file_bench["cost_l1_region_incl_h2"]), float(file_bench["tac"]))
            if file_bench and "cost_l1_region_incl_h2" in file_bench and "tac" in file_bench
            else None
        ),
        benchmark_label=DEFAULT_KMEDOID_K30_BENCHMARK_LABEL,
        normalize_x_by_summands=norm_x,
        benchmark_n_summands=(
            int(file_bench["n_abs_region_incl_h2"])
            if file_bench and "n_abs_region_incl_h2" in file_bench
            else None
        ),
    )

    points_l1_excl_h2 = collect_points_tac_vs_cost_vector_l1_region(
        task_tac=task_tac,
        results_root=results_root,
        config=config,
        full_model_task_ids=full_model_task_ids,
        full_model_run_record=investment_ref_path,
        region_scope="excl_h2",
    )
    out_l1_excl = out_path.with_name(out_path.stem + "_tac_vs_costvec_l1_region_excl_h2.png")
    plot_tac_vs_cost_vector_l2(
        points_l1_excl_h2,
        optimal_tac=optimal_tac_ref,
        save_path=out_l1_excl,
        x_label=xlabel_abs_capacity_l1(norm_x),
        board_metrics_order=board_metrics,
        x_field="cost_l1",
        benchmark_xy=(
            (float(file_bench["cost_l1_region"]), float(file_bench["tac"]))
            if file_bench and "cost_l1_region" in file_bench and "tac" in file_bench
            else None
        ),
        benchmark_label=DEFAULT_KMEDOID_K30_BENCHMARK_LABEL,
        normalize_x_by_summands=norm_x,
        benchmark_n_summands=(
            int(file_bench["n_abs_region"]) if file_bench and "n_abs_region" in file_bench else None
        ),
    )

    points_l1_h2 = collect_points_tac_vs_cost_vector_l1_region(
        task_tac=task_tac,
        results_root=results_root,
        config=config,
        full_model_task_ids=full_model_task_ids,
        full_model_run_record=investment_ref_path,
        region_scope="h2_only",
    )
    out_l1_h2 = out_path.with_name(out_path.stem + "_tac_vs_costvec_l1_region_h2_only.png")
    plot_tac_vs_cost_vector_l2(
        points_l1_h2,
        optimal_tac=optimal_tac_ref,
        save_path=out_l1_h2,
        x_label=xlabel_abs_capacity_l1_salt_cavern(norm_x),
        board_metrics_order=board_metrics,
        x_field="cost_l1",
        benchmark_xy=(
            (float(file_bench["cost_l1_region_h2_only"]), float(file_bench["tac"]))
            if file_bench and "cost_l1_region_h2_only" in file_bench and "tac" in file_bench
            else None
        ),
        benchmark_label=DEFAULT_KMEDOID_K30_BENCHMARK_LABEL,
        normalize_x_by_summands=norm_x,
        benchmark_n_summands=(
            int(file_bench["n_abs_region_h2_only"])
            if file_bench and "n_abs_region_h2_only" in file_bench
            else None
        ),
    )

    rel_ref = investment_ref_path
    for agg_flag, stem_suffix, norm in (
        (True, "_tac_vs_relcost_l2_agg.png", "l2"),
        (False, "_tac_vs_relcost_l2_region.png", "l2"),
        (True, "_tac_vs_relcost_l1_agg.png", "l1"),
        (False, "_tac_vs_relcost_l1_region.png", "l1"),
    ):
        pts = collect_points_tac_vs_relative_investment_norm(
            task_tac=task_tac,
            results_root=results_root,
            config=config,
            full_model_task_ids=full_model_task_ids,
            aggregate_regions=agg_flag,
            norm=norm,
            full_model_run_record=rel_ref,
            project_root=repo_root(),
        )
        outp = out_path.with_name(out_path.stem + stem_suffix)
        rel_x_key = (
            "cost_reldiff_l2_agg"
            if agg_flag and norm == "l2"
            else "cost_reldiff_l2_region"
            if not agg_flag and norm == "l2"
            else "cost_reldiff_l1_agg"
            if agg_flag
            else "cost_reldiff_l1_region"
        )
        n_bench_key = "n_rel_agg" if agg_flag else "n_rel_region"
        rel_x_label = (
            xlabel_rel_share_l2(norm_x) if norm == "l2" else xlabel_rel_share_l1(norm_x)
        )
        plot_tac_vs_cost_vector_l2(
            pts,
            optimal_tac=optimal_tac_ref,
            save_path=outp,
            x_label=rel_x_label,
            board_metrics_order=board_metrics,
            x_field="cost_norm",
            benchmark_xy=(
                (float(file_bench[rel_x_key]), float(file_bench["tac"]))
                if file_bench and rel_x_key in file_bench and "tac" in file_bench
                else None
            ),
            benchmark_label=DEFAULT_KMEDOID_K30_BENCHMARK_LABEL,
            normalize_x_by_summands=norm_x,
            benchmark_n_summands=(
                int(file_bench[n_bench_key]) if file_bench and n_bench_key in file_bench else None
            ),
            x_display_scale=REL_SHARE_DISPLAY_SCALE,
        )


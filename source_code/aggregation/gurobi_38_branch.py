"""
38-region Gurobi branch: load regional data, build typical periods from TSA output, solve, post-process.

Called only from `standalone_tsa_pipeline.main` when `solve_38regions=True`.
Uses lazy imports for helpers still defined on `standalone_tsa_pipeline` to avoid import cycles.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from source_code.aggregation.helpers.helpers_runtime import safe_rss_bytes
from source_code.aggregation.helpers.period_build_common import AggregationResultBase
from source_code.aggregation.helpers.solver_input_adapter import to_gurobi_inputs


def run_gurobi_38regions_branch(
    *,
    solve_38regions: bool,
    mode: str,
    year: int,
    hours_per_period: int,
    clustering_algorithm: str,
    prefix: str,
    export_prefix: str,
    project_root: str,
    use_all_regions: bool,
    use_full_neighbours: bool = False,
    use_h2_cavern_max: bool,
    represent_by_actual_typical_periods: bool,
    simple_formulation: bool,
    gurobi_mip_gap: Optional[float] = None,
    gurobi_method: Optional[int] = None,
    gurobi_crossover: Optional[int] = None,
    gurobi_numeric_focus: Optional[int] = None,
    gurobi_scale_flag: Optional[int] = None,
    gurobi_aggregate: Optional[int] = None,
    verbose: bool,
    output_dir: str,
    output_aux_dir: Optional[str],
    export_result: Any,
    irregular_extra: Optional[Tuple[np.ndarray, List[int], np.ndarray]],
    agg_result: Optional[AggregationResultBase],
    written: Dict[str, Any],
    run_info: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    If `solve_38regions` is False, returns None.

    Otherwise loads regional data, builds typical-period inputs from `export_result` (and
    `irregular_extra` for irregular mode), runs `build_and_solve_gurobi_tsa_38regions`,
    fills `run_info` / `written`, and returns the Gurobi solution dict for the dashboard.
    """
    if not solve_38regions:
        return None

    gurobi_for_dashboard: Optional[Dict[str, Any]] = None

    try:
        if verbose:
            print("[38-region] Loading regional data and distances...")
        from source_code.solver.gurobi_tsa_38regions import (
            load_regional_tsa_data,
            load_h2_cavern_max_cap,
            load_vres_capacity_max_caps,
            load_transmission_eligible_loc_pairs,
            build_and_solve_gurobi_tsa_38regions,
        )
        from source_code.solver.gurobi_tsa_38regions import LOCATIONS_38, LOCATIONS_SUBSET

        # Helpers live on standalone module (defined before main); import lazily.
        from source_code.aggregation.standalone_tsa_pipeline import (
            compute_aggregated_demand_supply_38regions,
            compute_original_demand_supply_38regions,
            visualize_gurobi_solution,
            _capacities_to_jsonable,
        )

        locs = list(LOCATIONS_38) if use_all_regions else list(LOCATIONS_SUBSET)
        if verbose and not use_all_regions:
            print(f"[38-region] Using subset of {len(locs)} regions: {locs}")
        hourly_data, column_names_38 = load_regional_tsa_data(
            project_root, year=year, locations=locs
        )
        distances_path = os.path.join(project_root, "_01InputData", "Distances", "Distances_NUTS2_DE.csv")
        distances_km = pd.read_csv(distances_path, index_col=0)
        distances_km = distances_km.reindex(index=locs, columns=locs)
        n_loc = len(locs)
        missing_pairs = [
            (locs[i], locs[j])
            for i in range(n_loc)
            for j in range(n_loc)
            if i != j and pd.isna(distances_km.iloc[i, j])
        ]
        if missing_pairs:
            raise ValueError(
                f"Distance matrix has missing or invalid values. Missing/NaN for (row,col): {missing_pairs[:20]}{'...' if len(missing_pairs) > 20 else ''}. "
                f"Fix or provide distances for all location pairs in {distances_path}; do not use dummy data."
            )
        bad_pairs = [
            (locs[i], locs[j], float(distances_km.iloc[i, j]))
            for i in range(n_loc)
            for j in range(n_loc)
            if i != j and distances_km.iloc[i, j] <= 0
        ]
        if bad_pairs:
            raise ValueError(
                f"Distance matrix has non-positive values (must be > 0). Examples: {bad_pairs[:10]}. "
                f"Fix {distances_path}; do not use dummy data."
            )
        h2_cavern_max = (
            load_h2_cavern_max_cap(project_root, input_folder="_01InputData", locations=locs)
            if use_h2_cavern_max
            else None
        )
        if not use_h2_cavern_max and verbose:
            print("[38-region] H2 cavern max cap disabled (use_h2_cavern_max=False); cavern capacity unconstrained.")
        vres_cap_max = load_vres_capacity_max_caps(project_root, input_folder="_01InputData", locations=locs)
        if not np.all(np.isfinite(vres_cap_max)) or np.any(vres_cap_max < 0):
            raise ValueError(
                "VRES capacity max data incomplete or invalid: need finite, non-negative GW caps for every "
                "region and technology (onshore, offshore, PV) in _01InputData MaxCap CSVs. "
                "The38-region solver treats these as mandatory upper bounds on cap_vres."
            )
        if mode not in ("regular", "regular_with_fixed_neighbours", "full_horizon") and irregular_extra is None:
            if verbose:
                print("38-region skipped (irregular without segment labels).")
            return None
        solver_inputs = to_gurobi_inputs(
            mode=mode,
            export_result=export_result,
            irregular_extra=irregular_extra,
            hourly_data=hourly_data,
            column_names_38=column_names_38,
            hours_per_period=hours_per_period,
            represent_by_actual_typical_periods=represent_by_actual_typical_periods,
            verbose=verbose,
            agg_result=agg_result,
            typical_period_nominal_hours=(
                None if agg_result is None else agg_result.typical_period_nominal_hours
            ),
            canonical_typical_profiles=(
                None
            ),
            canonical_cluster_order=(
                None
            ),
        )
        use_38_irregular = solver_inputs.irregular_mode
        segment_lengths = solver_inputs.segment_lengths
        cluster_order = solver_inputs.cluster_order
        typical_profiles = solver_inputs.typical_profiles
        simple_formulation_requested = bool(simple_formulation)
        simple_formulation_effective = True if use_38_irregular else bool(simple_formulation)

        sol38: Dict[str, Any]
        if mode in ("regular", "regular_with_fixed_neighbours", "full_horizon") or use_38_irregular:
            transmission_loc_pairs: Optional[List[Tuple[int, int]]] = None
            effective_full_neighbours = (not use_all_regions) or use_full_neighbours
            if not effective_full_neighbours:
                transmission_loc_pairs = load_transmission_eligible_loc_pairs(project_root, locs)
                if verbose:
                    print(
                        f"[38-region] Transmission restricted to EligibilityNUTS2 neighbours "
                        f"({len(transmission_loc_pairs)} undirected edges; use_full_neighbours=False, 38 regions)."
                    )
            run_info["gurobi_use_full_neighbours"] = bool(use_full_neighbours)
            run_info["gurobi_transmission_effective_full_neighbours"] = bool(effective_full_neighbours)
            run_info["gurobi_n_transmission_pairs"] = int(
                len(locs) * (len(locs) - 1) // 2
                if transmission_loc_pairs is None
                else len(transmission_loc_pairs)
            )
            if verbose:
                K = len(typical_profiles)
                N = len(cluster_order)
                print(
                    f"[38-region] Solving (K×T={K * hours_per_period} timesteps, N={N} inter-period slots, Gurobi progress below)..."
                )
                if use_38_irregular and not simple_formulation_requested:
                    print(
                        "[38-region] Irregular run detected: forcing simple storage-capacity formulation "
                        "(intra min/max envelope)."
                    )
            run_info["lp_input_summary"] = {
                "mode": mode,
                "regular_flag": bool(mode in ("regular", "regular_with_fixed_neighbours", "full_horizon")),
                "seasonal_storage": bool(mode != "full_horizon"),
                "n_typical_periods": int(len(typical_profiles)),
                "hours_per_period": int(hours_per_period),
                "simple_formulation_requested": bool(simple_formulation_requested),
                "simple_formulation_effective": bool(simple_formulation_effective),
                "simple_formulation": bool(simple_formulation_effective),
                "storage_capacity_formulation": (
                    "simple_intra_minmax_envelope" if simple_formulation_effective else "precise_all_t"
                ),
                "n_inter_period_slots": int(len(cluster_order)),
                "n_locations": int(len(locs)),
                "n_transmission_pairs": int(
                    len(locs) * (len(locs) - 1) // 2
                    if transmission_loc_pairs is None
                    else len(transmission_loc_pairs)
                ),
                "transmission_eligibility_only": bool(transmission_loc_pairs is not None),
            }
            lp_t0 = time.perf_counter()
            lp_mem0 = safe_rss_bytes()
            _, sol38 = build_and_solve_gurobi_tsa_38regions(
                typical_periods=typical_profiles,
                column_names=column_names_38,
                hours_per_period=hours_per_period,
                typical_period_nominal_hours=solver_inputs.typical_period_nominal_hours,
                distances_km=distances_km,
                locations=locs,
                cluster_order=cluster_order,
                segment_lengths=segment_lengths if use_38_irregular else None,
                regular=(mode in ("regular", "regular_with_fixed_neighbours", "full_horizon")),
                h2_cavern_max_cap=h2_cavern_max,
                vres_capacity_max=vres_cap_max,
                verbose=verbose,
                mip_gap=gurobi_mip_gap,
                method=gurobi_method,
                crossover=gurobi_crossover,
                numeric_focus=gurobi_numeric_focus,
                scale_flag=gurobi_scale_flag,
                aggregate=gurobi_aggregate,
                # full_horizon: non-seasonal textbook cyclic per period. All aggregated TSA modes: Kotzur inter+intra
                # with total SoC = inter + w*intra bounded by capacity (no soc_min/soc_max intra envelopes).
                use_seasonal_storage_override=None,
                simple_formulation=bool(simple_formulation_effective),
                loc_pairs=transmission_loc_pairs,
            )
            run_info["lp_solve_time_s"] = float(time.perf_counter() - lp_t0)
            run_info["lp_memory_rss_before_bytes"] = lp_mem0
            run_info["lp_memory_rss_after_bytes"] = safe_rss_bytes()
            run_info["simple_formulation_requested"] = bool(simple_formulation_requested)
            run_info["simple_formulation_effective"] = bool(simple_formulation_effective)
            run_info["simple_formulation"] = bool(simple_formulation_effective)
            run_info["storage_capacity_envelope"] = (
                "simple_intra_minmax_envelope" if simple_formulation_effective else "precise_all_t"
            )
            if use_38_irregular and not simple_formulation_requested:
                run_info["simple_formulation_override_reason"] = (
                    "Irregular TSA forces simple storage-capacity formulation."
                )
            lip = run_info.get("lp_input_summary")
            if isinstance(lip, dict) and isinstance(sol38, dict) and "use_seasonal_storage" in sol38:
                lip["seasonal_storage"] = bool(sol38["use_seasonal_storage"])
        else:
            return None

        if mode in ("regular", "regular_with_fixed_neighbours", "full_horizon") or use_38_irregular:
            written["gurobi_38regions_solution"] = "see console"
            gurobi_for_dashboard = sol38
            run_info["gurobi_38regions_TAC"] = sol38.get("TAC")
            run_info["gurobi_38regions_status"] = sol38.get("status")
            st_g = sol38.get("status")
            run_info["gurobi_38regions_success"] = st_g == 2
            if st_g == 13:
                run_info["gurobi_38regions_failure_reason"] = (
                    sol38.get("message")
                    or "Gurobi status 13 (SUBOPTIMAL): treated as failed for study accounting"
                )
            elif st_g != 2:
                run_info["gurobi_38regions_failure_reason"] = (
                    sol38.get("message")
                    or f"Gurobi returned non-success status {st_g}"
                )
            if sol38.get("obj_bound") is not None:
                run_info["gurobi_38regions_obj_bound"] = sol38.get("obj_bound")
            if sol38.get("message"):
                run_info["gurobi_38regions_message"] = sol38.get("message")
            for k in (
                "num_vars",
                "num_constrs",
                "num_nz",
                "runtime_s",
                "iter_count",
                "bar_iter_count",
                "node_count",
                "sol_count",
                "model_build_time_s",
                "optimize_wall_time_s",
            ):
                if k in sol38:
                    run_info[f"gurobi_38regions_{k}"] = sol38.get(k)
            try:
                from source_code.solver.gurobi_tsa_38regions import (
                    VRES_NAMES,
                    compute_typical_timestep_weights,
                )

                n_loc = len(locs)
                n_vres = len(VRES_NAMES)
                capacities_vres_trivial: Dict[Tuple[str, str], float] = {}
                if isinstance(vres_cap_max, np.ndarray) and vres_cap_max.shape == (n_loc, n_vres):
                    for i_loc, loc in enumerate(locs):
                        for j_v, vname in enumerate(VRES_NAMES):
                            cap_max = float(vres_cap_max[i_loc, j_v])
                            if cap_max <= 0 or np.isnan(cap_max):
                                continue
                            col_v = i_loc * n_vres + j_v
                            series = np.asarray(hourly_data[:, col_v], dtype=float)
                            if float(np.sum(np.abs(series))) > 0.0:
                                capacities_vres_trivial[(loc, vname)] = 1.0

                K = len(typical_profiles)
                timestep_weights = compute_typical_timestep_weights(
                    cluster_order,
                    K,
                    hours_per_period,
                    segment_lengths=segment_lengths if use_38_irregular else None,
                )
                total_d, total_s = compute_aggregated_demand_supply_38regions(
                    typical_profiles,
                    timestep_weight_per_period=timestep_weights,
                    capacities_vres=sol38.get("capacities_vres"),
                    regular=(mode in ("regular", "regular_with_fixed_neighbours", "full_horizon")),
                    locations=locs,
                )
                sol38["total_demand"] = total_d
                sol38["total_supply"] = total_s

                try:
                    if capacities_vres_trivial:
                        _, total_s_trivial = compute_aggregated_demand_supply_38regions(
                            typical_profiles,
                            timestep_weight_per_period=timestep_weights,
                            capacities_vres=capacities_vres_trivial,
                            regular=(mode in ("regular", "regular_with_fixed_neighbours", "full_horizon")),
                            locations=locs,
                        )
                        sol38["total_supply_trivial"] = total_s_trivial
                except Exception as e:
                    run_info["aggregated_supply_trivial_error"] = str(e)
            except Exception as e:
                run_info["aggregated_supply_demand_error"] = str(e)
            try:
                orig_d, orig_s = compute_original_demand_supply_38regions(
                    hourly_data,
                    capacities_vres=sol38.get("capacities_vres"),
                    locations=locs,
                )
                sol38["original_demand"] = orig_d
                sol38["original_supply"] = orig_s

                try:
                    if "capacities_vres_trivial" in locals() and capacities_vres_trivial:
                        _, orig_s_trivial = compute_original_demand_supply_38regions(
                            hourly_data,
                            capacities_vres=capacities_vres_trivial,
                            locations=locs,
                        )
                        sol38["original_supply_trivial"] = orig_s_trivial
                except Exception as e:
                    run_info["original_supply_trivial_error"] = str(e)
            except Exception as e:
                run_info["original_supply_demand_error"] = str(e)

            lolp_d: Optional[float] = None
            try:
                from source_code.analysis.lolp import lolp_diff

                K_lolp = len(typical_profiles)
                timestep_weights_lolp = compute_typical_timestep_weights(
                    cluster_order,
                    K_lolp,
                    hours_per_period,
                    segment_lengths=segment_lengths if use_38_irregular else None,
                )
                lolp_orig, lolp_agg, lolp_d = lolp_diff(
                    hourly_data,
                    typical_profiles,
                    timestep_weights_lolp,
                    capacities_vres=sol38.get("capacities_vres"),
                    locations=locs,
                )
                run_info["lolp_original"] = float(lolp_orig)
                run_info["lolp_aggregated"] = float(lolp_agg)
                # Signed delta (aggregated - original); negative values are meaningful.
                run_info["lolp_diff"] = float(lolp_d)
            except Exception as e:
                run_info["lolp_compute_error"] = str(e)

            if verbose:
                ok = bool(run_info.get("gurobi_38regions_success"))
                print(
                    f"[38-region] Gurobi finished: status={sol38.get('status')} "
                    f"TAC={sol38.get('TAC')} success={ok}"
                )
                if lolp_d is not None:
                    lo = run_info.get("lolp_original")
                    la = run_info.get("lolp_aggregated")
                    lds = run_info.get("lolp_diff")
                    print(
                        f"[38-region] LOLP: orig={lo:.4g} agg={la:.4g} diff={lds:.4g}"
                    )
                elif run_info.get("lolp_compute_error"):
                    print(f"[38-region] LOLP computation failed ({run_info['lolp_compute_error']})")
            cap_jsonable = _capacities_to_jsonable(sol38)
            # Keep compact, study-relevant fields; omit per-region SoC matrices to avoid large artifacts.
            run_info["lp_key_decisions"] = {
                "capacities_vres": cap_jsonable.get("capacities_vres"),
                "capacities_li": cap_jsonable.get("capacities_li"),
                "capacities_transmission": cap_jsonable.get("capacities_dc"),
            }
            for _cap_key in ("capacities_h2", "capacities_ely", "capacities_ccgt"):
                _cj = cap_jsonable.get(_cap_key)
                if _cj:
                    run_info["lp_key_decisions"][_cap_key] = _cj
            for _k in (
                "tight_investments",
                "tight_investments_summary",
                "tight_investments_tolerance",
                "use_seasonal_storage",
                "simple_formulation",
                "storage_capacity_envelope",
                "liion_storage_capacity_envelope",
                "hydrogen_storage_formulation",
                "soc_storage_subsample_24h",
                "li_intra_min_max",
            ):
                if sol38.get(_k) is not None:
                    run_info["lp_key_decisions"][_k] = sol38[_k]
            # Add region-summed totals for quick study consumption
            try:
                totals: Dict[str, float] = {}
                li = sol38.get("capacities_li") or {}
                dc = sol38.get("capacities_dc") or {}
                h2 = sol38.get("capacities_h2") or {}
                totals["storage_li_total"] = float(sum(v for v in li.values() if v is not None))
                totals["transmission_total"] = float(sum(v for v in dc.values() if v is not None))
                if h2:
                    totals["storage_h2_total"] = float(sum(v for v in h2.values() if v is not None))
                # Inter-period SoC vectors (sum across regions for each boundary)
                soc_li = sol38.get("soc_inter_li")
                soc_h2 = sol38.get("soc_inter_h2")
                if soc_li is not None:
                    import numpy as _np  # local import to avoid top-level dependency if not used
                    totals["soc_li_interperiod_sum"] = [float(x) for x in _np.sum(_np.asarray(soc_li), axis=0).tolist()]
                if soc_h2 is not None:
                    import numpy as _np
                    totals["soc_h2_interperiod_sum"] = [float(x) for x in _np.sum(_np.asarray(soc_h2), axis=0).tolist()]
                run_info["gurobi_38regions_totals"] = totals
            except Exception:
                # Non-fatal; keep detailed dicts above
                pass
            # Standalone Gurobi visualization intentionally disabled (dashboard remains)

        return gurobi_for_dashboard

    except Exception as e:
        run_info["gurobi_38regions_status"] = "FAILED"
        run_info["gurobi_38regions_failure_reason"] = str(e)
        if verbose:
            print(f"38-region solve skipped: {e}")
        return None

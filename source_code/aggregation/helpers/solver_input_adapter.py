"""

Adapter from aggregation outputs (regular/irregular) to Gurobi-ready inputs.

"""



from __future__ import annotations



from dataclasses import dataclass

from typing import Any, Dict, List, Optional, Tuple



import numpy as np

from source_code.aggregation.helpers.runtime_validation import validate_gurobi_adapter_inputs





@dataclass

class GurobiAggregationInputs:

    typical_profiles: List[np.ndarray]

    cluster_order: np.ndarray

    segment_lengths: Optional[List[int]]

    irregular_mode: bool

    typical_period_nominal_hours: Optional[float] = None





def to_gurobi_inputs(

    *,

    mode: str,

    export_result: Any,

    irregular_extra: Optional[Tuple[np.ndarray, List[int], np.ndarray]],

    hourly_data: np.ndarray,

    column_names_38: List[str],

    hours_per_period: int,

    represent_by_actual_typical_periods: bool,

    verbose: bool,

    typical_period_nominal_hours: Optional[float] = None,

    canonical_typical_profiles: Optional[List[np.ndarray]] = None,

    canonical_cluster_order: Optional[np.ndarray] = None,

    agg_result: Optional[Any] = None,

) -> GurobiAggregationInputs:

    """

    Convert aggregation outputs into the exact input arrays expected by

    `build_and_solve_gurobi_tsa_38regions`.



    When ``canonical_typical_profiles`` are set (from ``AggregationResultBase`` after TSA),
    those profiles are used **as-is** for the solver. This avoids rebuilding from
    ``hourly_data`` with a mismatched ``hours_per_period`` vs year-length ``cluster_order``.



    Inputs

    ------

    mode:

        One of "regular", "regular_with_fixed_neighbours", "irregular", "full_horizon".

    export_result:

        Aggregation output object from period builders.

    irregular_extra:

        For irregular mode: (segment_typical, segment_lengths, hourly_labels).

    hourly_data:

        Regional hourly matrix with VRES and demand columns for all locations.

    column_names_38:

        Names of columns in `hourly_data` as expected by `gurobi_tsa_38regions`.

    canonical_cluster_order:

        Required for irregular canonical path when ``export_result`` has no

        ``cluster_order``; use ``agg_result.cluster_order`` (segment order).



    Returns

    -------

    GurobiAggregationInputs:

        `typical_profiles`, `cluster_order`, and optional `segment_lengths`.

    """

    if mode not in ("regular", "regular_with_fixed_neighbours", "irregular", "full_horizon"):

        raise ValueError(f"to_gurobi_inputs: invalid mode={mode!r}.")

    if hours_per_period <= 0:

        raise ValueError(f"to_gurobi_inputs: hours_per_period must be > 0 (got {hours_per_period}).")

    if hourly_data.ndim != 2:

        raise ValueError(f"to_gurobi_inputs: hourly_data must be 2D (got {hourly_data.ndim}D).")

    from source_code.solver.gurobi_tsa_38regions import (

        build_typical_periods_regional,

        build_typical_periods_regional_from_calendar_days,

        prepare_irregular_solver_mapping,

    )



    def _validate_canonical(

        typical_profiles: List[np.ndarray],

        cluster_order: np.ndarray,

        segment_lengths: Optional[List[int]],

        irregular_mode: bool,

    ) -> GurobiAggregationInputs:

        out = GurobiAggregationInputs(

            typical_profiles=typical_profiles,

            cluster_order=np.asarray(cluster_order, dtype=int),

            segment_lengths=segment_lengths,

            irregular_mode=irregular_mode,

            typical_period_nominal_hours=typical_period_nominal_hours,

        )

        validate_gurobi_adapter_inputs(

            typical_profiles=out.typical_profiles,

            cluster_order=out.cluster_order,

            segment_lengths=out.segment_lengths,

            hours_per_period=hours_per_period,

            irregular_mode=out.irregular_mode,

        )

        return out



    # --- Canonical path: unified aggregation metadata (and profiles when schema matches regional solver) ---
    if canonical_typical_profiles is not None:

        canonical_profiles = [np.asarray(p, dtype=float) for p in canonical_typical_profiles]

        _expected_cols = int(len(column_names_38))
        _canonical_cols = int(canonical_profiles[0].shape[1]) if len(canonical_profiles) > 0 else 0
        _canonical_rows = int(canonical_profiles[0].shape[0]) if len(canonical_profiles) > 0 else 0



        if mode == "full_horizon":

            if len(canonical_profiles) != 1:

                raise ValueError("to_gurobi_inputs: full_horizon canonical expects exactly one profile.")
            if _canonical_cols != _expected_cols:
                raise ValueError(
                    "to_gurobi_inputs: full_horizon canonical profile columns do not match 38-region schema: "
                    f"canonical cols={_canonical_cols}, expected regional cols={_expected_cols}."
                )
            if _canonical_rows != int(hours_per_period):
                raise ValueError(
                    "to_gurobi_inputs: full_horizon canonical profile rows do not match hours_per_period: "
                    f"canonical rows={_canonical_rows}, expected={hours_per_period}."
                )

            if verbose:

                print("[38-region] Using unified full-horizon profile (canonical).")

            return _validate_canonical(

                canonical_profiles,

                np.array([0], dtype=int),

                None,

                False,

            )



        if mode in ("regular", "regular_with_fixed_neighbours"):

            cluster_order = np.asarray(export_result.cluster_order, dtype=int)

            nominal_h = int(typical_period_nominal_hours) if typical_period_nominal_hours is not None else int(

                hours_per_period

            )

            n_calendar_slots = hourly_data.shape[0] // max(nominal_h, 1)

            if len(cluster_order) != n_calendar_slots:

                raise ValueError(

                    "to_gurobi_inputs: cluster_order length mismatch for canonical regular build: "

                    f"len(cluster_order)={len(cluster_order)} but hourly_data rows "

                    f"{hourly_data.shape[0]} / nominal hours {nominal_h} = {n_calendar_slots}. "

                    "Do not resize cluster_order; fix inputs or disable canonical path."

                )

            # If canonical profiles are already in 38-region schema, use them directly.
            if _canonical_cols == _expected_cols:
                for i, p in enumerate(canonical_profiles):
                    if int(p.shape[0]) != int(hours_per_period):
                        raise ValueError(
                            f"to_gurobi_inputs: canonical profile[{i}] has {p.shape[0]} rows, "
                            f"expected hours_per_period={hours_per_period}."
                        )
                if verbose:
                    print(
                        "[38-region] Using unified typical-period profiles (canonical: TSA + optional TSAM); "
                        f"K={len(canonical_profiles)}, T={hours_per_period}, cluster slots={len(cluster_order)}."
                    )
                return _validate_canonical(canonical_profiles, cluster_order, None, False)

            raise ValueError(
                "to_gurobi_inputs: canonical regular profile columns do not match 38-region schema: "
                f"canonical cols={_canonical_cols}, expected regional cols={_expected_cols}. "
                "Canonical non-regional fallback/rebuild is disabled."
            )



        if mode == "irregular":
            if _canonical_cols != _expected_cols:
                raise ValueError(
                    "to_gurobi_inputs: irregular canonical profile columns do not match 38-region schema: "
                    f"canonical cols={_canonical_cols}, expected regional cols={_expected_cols}."
                )
            for i, p in enumerate(canonical_profiles):
                if int(p.shape[0]) != int(hours_per_period):
                    raise ValueError(
                        f"to_gurobi_inputs: canonical irregular profile[{i}] has {p.shape[0]} rows, "
                        f"expected hours_per_period={hours_per_period}."
                    )

            if irregular_extra is None:

                raise ValueError("Irregular mode requires irregular_extra=(segment_typical, segment_lengths, hourly_labels).")

            segment_typical, segment_lengths, _hourly_labels = irregular_extra

            if canonical_cluster_order is not None:

                cluster_order = np.asarray(canonical_cluster_order, dtype=int)

            elif hasattr(export_result, "cluster_order"):

                cluster_order = np.asarray(export_result.cluster_order, dtype=int)

            else:

                cluster_order = np.asarray(segment_typical, dtype=int)

            seg_lens = [int(x) for x in segment_lengths]

            if len(cluster_order) != len(seg_lens):

                raise ValueError(

                    f"to_gurobi_inputs: irregular canonical cluster_order length {len(cluster_order)} "

                    f"!= len(segment_lengths)={len(seg_lens)}."

                )

            if verbose:

                print(

                    "[38-region] Using unified irregular typical-period profiles (canonical: segments → typical, "

                    f"optional TSAM within each typical); K={len(canonical_profiles)}, T={hours_per_period}, "

                    f"N_seg={len(cluster_order)}."

                )

            return _validate_canonical(

                canonical_profiles,

                cluster_order,

                seg_lens,

                True,

            )



    if mode == "full_horizon":

        # True no-aggregation case: pass the complete horizon as one profile.

        profile = np.asarray(hourly_data, dtype=float)

        out = GurobiAggregationInputs(

            typical_profiles=[profile],

            cluster_order=np.array([0], dtype=int),

            segment_lengths=None,

            irregular_mode=False,

            typical_period_nominal_hours=typical_period_nominal_hours,

        )

        validate_gurobi_adapter_inputs(

            typical_profiles=out.typical_profiles,

            cluster_order=out.cluster_order,

            segment_lengths=out.segment_lengths,

            hours_per_period=hours_per_period,

            irregular_mode=out.irregular_mode,

        )

        return out



    if mode in ("regular", "regular_with_fixed_neighbours"):

        cluster_order = np.asarray(export_result.cluster_order, dtype=int)

        nominal_h = int(typical_period_nominal_hours) if typical_period_nominal_hours is not None else int(

            hours_per_period

        )

        n_periods = hourly_data.shape[0] // max(nominal_h, 1)

        if len(cluster_order) != n_periods:

            if len(cluster_order) < n_periods:

                raise ValueError(

                    f"to_gurobi_inputs: cluster_order length {len(cluster_order)} < "

                    f"expected calendar periods {n_periods} (hourly {hourly_data.shape[0]} / nominal_h {nominal_h})."

                )

            cluster_order = cluster_order[:n_periods]

        n_typical = len(export_result.period_occurrences)

        typical_period_ids = getattr(export_result, "typical_period_ids", None)

        if (

            represent_by_actual_typical_periods

            and typical_period_ids is not None

            and len(typical_period_ids) == n_typical

        ):

            if verbose:

                print("[38-region] Using actual typical periods (chosen day profiles)...")

            typical_profiles = [

                np.asarray(

                    hourly_data[pid * nominal_h : (pid + 1) * nominal_h],

                    dtype=float,

                )

                for pid in typical_period_ids

            ]

            period_occurrences = list(export_result.period_occurrences)

        else:

            if verbose:

                print("[38-region] Building fixed-length typical periods from cluster order (mean)...")

            typical_profiles, _ = build_typical_periods_regional(

                hourly_data,

                column_names_38,

                cluster_order,

                nominal_h,

            )

        if int(typical_profiles[0].shape[0]) != int(hours_per_period):

            raise ValueError(

                "to_gurobi_inputs: rebuilt typical profile row count "

                f"{typical_profiles[0].shape[0]} != hours_per_period={hours_per_period}. "

                "Use canonical_typical_profiles from the unified aggregation result when TSAM changes T."

            )

        out = GurobiAggregationInputs(

            typical_profiles=typical_profiles,

            cluster_order=cluster_order,

            segment_lengths=None,

            irregular_mode=False,

            typical_period_nominal_hours=typical_period_nominal_hours,

        )

        validate_gurobi_adapter_inputs(

            typical_profiles=out.typical_profiles,

            cluster_order=out.cluster_order,

            segment_lengths=out.segment_lengths,

            hours_per_period=hours_per_period,

            irregular_mode=out.irregular_mode,

        )

        return out



    if irregular_extra is None:

        raise ValueError("Irregular mode requires irregular_extra=(segment_typical, segment_lengths, hourly_labels).")



    segment_typical, segment_lengths, hourly_labels = irregular_extra

    n_typical = int(np.max(segment_typical)) + 1 if len(segment_typical) > 0 else 0

    nominal_h = int(typical_period_nominal_hours) if typical_period_nominal_hours is not None else int(

        hours_per_period

    )

    day_indices = list(getattr(export_result, "typical_calendar_day_indices", None) or [])

    if (not day_indices or len(day_indices) != n_typical) and agg_result is not None:

        day_indices = list(getattr(agg_result, "typical_calendar_day_indices", None) or [])

    if not day_indices or len(day_indices) != n_typical:

        raise ValueError(

            "Irregular Gurobi requires typical_calendar_day_indices on the aggregation result "

            f"(got {day_indices!r}, expected length {n_typical})."

        )

    if verbose:

        print(

            "[38-region] Irregular: using 38-region calendar-day medoid profiles "

            f"(K={n_typical}, days={list(day_indices)})."

        )

    typical_profiles = build_typical_periods_regional_from_calendar_days(

        hourly_data,

        [int(d) for d in day_indices],

        nominal_h,

    )

    typical_profiles, cluster_order = prepare_irregular_solver_mapping(

        typical_profiles,

        segment_typical,

    )



    if int(typical_profiles[0].shape[0]) != int(hours_per_period):

        raise ValueError(

            f"to_gurobi_inputs: irregular rebuilt profile rows {typical_profiles[0].shape[0]} != "

            f"hours_per_period={hours_per_period}. Use canonical_typical_profiles when TSAM changes T."

        )



    if verbose:

        K, n_slots = len(typical_profiles), len(cluster_order)

        print(

            f"[38-region] Irregular: {K} typical periods × {hours_per_period}h, "

            f"{n_slots} segment slots."

        )



    out = GurobiAggregationInputs(

        typical_profiles=typical_profiles,

        cluster_order=cluster_order,

        segment_lengths=segment_lengths,

        irregular_mode=True,

        typical_period_nominal_hours=typical_period_nominal_hours,

    )

    validate_gurobi_adapter_inputs(

        typical_profiles=out.typical_profiles,

        cluster_order=out.cluster_order,

        segment_lengths=out.segment_lengths,

        hours_per_period=hours_per_period,

        irregular_mode=out.irregular_mode,

    )

    return out



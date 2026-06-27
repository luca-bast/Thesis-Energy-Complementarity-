"""GRASP preselection + optional full-horizon ESM run."""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import multiprocessing
import os
import re
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np

from source_code.paths import project_root as repo_root
from source_code.solver.full_gurobi_model import run_full_horizon_from_inputs
from source_code.solver.gurobi_tsa_38regions import (
    LOCATIONS_38,
    LOCATIONS_SUBSET,
    VRES_NAMES,
    load_vres_capacity_max_caps,
)
from source_code.aggregation.helpers.run_config_csv_io import read_run_configs_csv
from source_code.aggregation.helpers.run_options_io import parse_bool
from source_code.grasp.grasp_algorithms import grasp_forward, grasp_reverse
from source_code.grasp.grasp_metrics import (
    build_grasp_metric_scorer,
    iter_metric_specs,
    load_metric_specs_from_csv,
    metric_spec_key,
    resolve_metric_spec,
)
from source_code.grasp.grasp_vres_pool import (
    GRASP_DATA_YEAR,
    build_vres_profiles_and_eligible,
    grasp_get_capacity_key,
    load_grasp_context,
    summarize_portfolio,
)

SolveMode = Literal["none", "full", "full_fixed_vres"]

GRASP_TECH_TO_MODEL_VRES: Dict[str, str] = {
    "Wind (onshore)": "Wind (onshore)",
    "Wind (offshore)": "Wind (offshore)",
    "PV": "PV",
    "Open field PV": "PV",
    "RoofTop PV": "PV",
}

_VRES_KEY_RE = re.compile(r"^(.+?)\s+(\d{4})([A-Z0-9]+)$")

DEFAULT_FULL_MODEL_YEAR = GRASP_DATA_YEAR

RESULTS_FILE = "GRASP_results_all.json"
PROGRESS_FILE = "GRASP_progress.txt"
LOG_FILE = "GRASP_run_log.txt"

GUROBI_STATUS_NAMES: Dict[int, str] = {
    1: "LOADED",
    2: "OPTIMAL",
    3: "INFEASIBLE",
    4: "INF_OR_UNBD",
    5: "UNBOUNDED",
    6: "CUTOFF",
    7: "ITERATION_LIMIT",
    8: "NODE_LIMIT",
    9: "TIME_LIMIT",
    10: "SOLUTION_LIMIT",
    11: "INTERRUPTED",
    12: "NUMERIC",
    13: "SUBOPTIMAL",
    14: "INPROGRESS",
    15: "USER_OBJ_LIMIT",
}


def gurobi_status_name(status: Optional[int]) -> Optional[str]:
    if status is None:
        return None
    return GUROBI_STATUS_NAMES.get(int(status), f"STATUS_{int(status)}")


@dataclass
class GraspExperimentResult:
    algorithm: str
    metric_name: str
    metric_param: Optional[float]
    metric_series_extension: str
    metric_key: str
    target_size: int
    selected_vres_keys: List[str]
    metric_score: float
    solve_mode: SolveMode
    removed_keys: Optional[List[str]] = None
    full_horizon_result: Optional[Dict[str, Any]] = None
    full_model_year: int = DEFAULT_FULL_MODEL_YEAR
    runtime_seconds: float = 0.0
    timestamp: str = field(
        default_factory=lambda: datetime.datetime.now().isoformat()
    )
    grasp_restarts: int = 10
    iterations: int = 50
    best_options_nr: int = 5
    use_all_regions: bool = True
    use_full_neighbours: bool = False
    grasp_runtime_s: float = 0.0
    solve_runtime_s: float = 0.0
    eligible_pool_size: int = 0
    n_assets: int = 0
    n_pv: int = 0
    n_onshore: int = 0
    n_offshore: int = 0
    n_regions_pv: int = 0
    n_regions_onshore: int = 0
    gw_pv: float = 0.0
    gw_onshore: float = 0.0
    gw_offshore: float = 0.0
    gw_total: float = 0.0
    fixed_vres_total_gw: Optional[float] = None
    gurobi_status: Optional[int] = None
    gurobi_status_name: Optional[str] = None
    TAC: Optional[float] = None
    objective_value: Optional[float] = None
    vres_installed_gw_total: Optional[float] = None
    model_build_time_s: Optional[float] = None
    gurobi_runtime_s: Optional[float] = None
    feasible: Optional[int] = None
    status: str = "ok"
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_csv_row(self) -> Dict[str, Any]:
        """Flat dict for HPC results CSV."""
        row = self.to_dict()
        row["grasp_metric_score"] = self.metric_score
        row.pop("selected_vres_keys", None)
        row.pop("removed_keys", None)
        row.pop("full_horizon_result", None)
        return row


def resolve_full_model_locations(*, use_all_regions: bool = True) -> List[str]:
    """Region list for full ESM (38 regions or 7-region subset)."""
    return list(LOCATIONS_38) if use_all_regions else list(LOCATIONS_SUBSET)


def load_full_model_connectivity_from_run_configs(
    config_csv: Optional[str] = None,
    *,
    project_root: Optional[str] = None,
) -> Tuple[bool, bool]:
    """
    Read ``use_all_regions`` and ``use_full_neighbours`` from the first data row
    of ``run_configs.csv`` (same columns as TSA batch runs).
    """
    root = project_root or os.path.dirname(os.path.abspath(__file__))
    path = config_csv or os.path.join(
        root, "configs", "run_configs.csv"
    )
    df = read_run_configs_csv(path)
    first_col = df.columns[0]
    for i in range(len(df)):
        val = df.iloc[i][first_col]
        if val is not None and str(val).strip().lower() == "stop":
            df = df.iloc[:i]
            break
    if len(df) < 1:
        return True, False
    row = df.iloc[0]
    use_all = parse_bool(row.get("use_all_regions", True))
    use_full_nb = parse_bool(row.get("use_full_neighbours", False))
    return bool(use_all), bool(use_full_nb)


def parse_grasp_vres_key(
    vres_key: str,
    get_capacity_key_func=grasp_get_capacity_key,
) -> Tuple[str, str]:
    """Parse ``"Wind (onshore) 2018DE11"`` -> (``DE11``, ``Wind (onshore)``)."""
    key = str(vres_key).strip()
    m = _VRES_KEY_RE.match(key)
    if m:
        return m.group(3).strip(), m.group(1).strip()
    if get_capacity_key_func is not None:
        cap_key = get_capacity_key_func(key)
        parts = cap_key.rsplit(" ", 1)
        if len(parts) == 2:
            return parts[1].strip(), parts[0].strip()
    raise ValueError(f"Cannot parse GRASP VRES key: {vres_key!r}")


def mask_vres_capacity_for_selection(
    vres_capacity_max: np.ndarray,
    locations: Sequence[str],
    selected_vres_keys: Sequence[str],
    get_capacity_key_func=grasp_get_capacity_key,
) -> np.ndarray:
    """Zero all VRES max caps, then restore CSV maxima for selected (region, tech) pairs."""
    vcm = np.asarray(vres_capacity_max, dtype=np.float64).copy()
    loc_index = {loc: i for i, loc in enumerate(locations)}
    tech_to_j = {name: j for j, name in enumerate(VRES_NAMES)}

    masked = np.zeros_like(vcm)
    for key in selected_vres_keys:
        region, grasp_tech = parse_grasp_vres_key(key, get_capacity_key_func)
        model_tech = GRASP_TECH_TO_MODEL_VRES.get(grasp_tech)
        if model_tech is None:
            raise ValueError(
                f"Unknown VRES technology {grasp_tech!r} in key {key!r}; "
                f"expected one of {list(GRASP_TECH_TO_MODEL_VRES)}"
            )
        if region not in loc_index:
            raise ValueError(f"Region {region!r} from key {key!r} not in locations list.")
        j = tech_to_j[model_tech]
        i = loc_index[region]
        masked[i, j] = vcm[i, j]
    return masked


def build_fixed_vres_investments_from_mask(
    masked_vres_capacity_max: np.ndarray,
    locations: Sequence[str],
    vres_names: Sequence[str] = VRES_NAMES,
) -> Dict[str, Dict[str, float]]:
    """``fixed_investments`` dict for ``capacities_vres`` at max GW (``REGION|Tech`` keys)."""
    vcm = np.asarray(masked_vres_capacity_max, dtype=np.float64)
    fixed: Dict[str, float] = {}
    for i, loc in enumerate(locations):
        for j, tech in enumerate(vres_names):
            val = float(vcm[i, j])
            if val > 0.0:
                fixed[f"{loc}|{tech}"] = val
    return {"capacities_vres": fixed}


def full_horizon_result_to_dict(sol: Any) -> Dict[str, Any]:
    if not isinstance(sol, dict):
        return {"status": None, "TAC": None, "error": "solution is not a dict"}

    def _f(key: str) -> Optional[float]:
        v = sol.get(key)
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    status = sol.get("status")
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None

    return {
        "status": status,
        "gurobi_status_name": gurobi_status_name(status),
        "TAC": _f("TAC"),
        "objective_value": _f("objective_value"),
        "runtime_s": _f("runtime_s"),
        "model_build_time_s": _f("model_build_time_s"),
        "feasible": 1 if status == 2 else 0,
        "total_vres_capacity_installed": _f("total_vres_capacity_installed"),
    }


def evaluate_selection_full_horizon(
    selected_vres_keys: Sequence[str],
    *,
    solve_mode: SolveMode = "full",
    project_root: Optional[str] = None,
    year: int = DEFAULT_FULL_MODEL_YEAR,
    input_folder: str = "_01InputData",
    use_all_regions: bool = True,
    use_full_neighbours: bool = False,
    precise_hydrogen_full: bool = False,
    hydrogen_original_period_hours: int = 24,
    get_capacity_key_func=grasp_get_capacity_key,
    dispose_model: bool = True,
    full_model_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Full-horizon TAC solve with VRES restricted to ``selected_vres_keys``.

    ``full``: invest VRES in [0, max] on allowed cells.
    ``full_fixed_vres``: fix allowed VRES at max GW (no VRES investment freedom).

    Connectivity defaults match ``run_configs.csv``: all 38 regions
    (``use_all_regions=True``) and DC/H2 links on EligibilityNUTS2 only
    (``use_full_neighbours=False``).
    """
    if solve_mode == "none":
        raise ValueError("evaluate_selection_full_horizon requires solve_mode 'full' or 'full_fixed_vres'")

    root = Path(project_root or repo_root()).resolve()
    locs = resolve_full_model_locations(use_all_regions=use_all_regions)
    vcm = load_vres_capacity_max_caps(str(root), input_folder=input_folder, locations=locs)
    masked = mask_vres_capacity_for_selection(
        vcm, locs, selected_vres_keys, get_capacity_key_func=get_capacity_key_func
    )

    fixed_investments = None
    if solve_mode == "full_fixed_vres":
        fixed_investments = build_fixed_vres_investments_from_mask(masked, locs)

    extra = dict(full_model_kwargs or {})
    model = None
    try:
        model, sol = run_full_horizon_from_inputs(
            project_root=str(root),
            year=int(year),
            input_folder=input_folder,
            locations=locs,
            use_full_neighbours=bool(use_full_neighbours),
            precise_hydrogen_full=bool(precise_hydrogen_full),
            hydrogen_original_period_hours=int(hydrogen_original_period_hours),
            vres_capacity_max=masked,
            fixed_investments=fixed_investments,
            **extra,
        )
        return full_horizon_result_to_dict(sol)
    finally:
        if dispose_model and model is not None:
            dispose = getattr(model, "dispose", None)
            if callable(dispose):
                try:
                    dispose()
                except Exception:
                    pass
        gc.collect()


def _normalize_solve_mode(solve_mode: Any) -> SolveMode:
    if solve_mode is False or solve_mode is None:
        return "none"
    if solve_mode is True:
        return "full"
    s = str(solve_mode).strip().lower()
    aliases = {
        "none": "none",
        "false": "none",
        "0": "none",
        "full": "full",
        "true": "full",
        "1": "full",
        "solve_full": "full",
        "full_fixed_vres": "full_fixed_vres",
        "fixed_vres": "full_fixed_vres",
        "solve_full_with_fixed_vres": "full_fixed_vres",
    }
    if s not in aliases:
        raise ValueError(
            f"Unknown solve_mode {solve_mode!r}; use none, full, or full_fixed_vres."
        )
    return aliases[s]  # type: ignore[return-value]


def run_grasp_experiment(
    *,
    algorithm: Literal["greedy", "reverse", "forward"],
    metric_name: str,
    metric_param: Optional[float] = None,
    metric_series_extension: Optional[str] = None,
    target_size: int = 64,
    grasp_restarts: int = 10,
    iterations: int = 50,
    best_options_nr: int = 5,
    phase_3: bool = True,
    solve_mode: Any = "none",
    project_root: Optional[str] = None,
    year: Optional[int] = None,
    ctx: Optional[Mapping[str, Any]] = None,
    verbose_logging: bool = False,
    use_all_regions: Optional[bool] = None,
    use_full_neighbours: Optional[bool] = None,
    run_config_csv: Optional[str] = None,
    full_model_kwargs: Optional[Dict[str, Any]] = None,
) -> GraspExperimentResult:
    """Run one GRASP experiment and optionally the full-horizon ESM."""
    start = time.time()
    root = project_root or os.path.dirname(os.path.abspath(__file__))
    context = dict(ctx or load_grasp_context(root, year=year or GRASP_DATA_YEAR))

    if use_all_regions is None or use_full_neighbours is None:
        csv_all, csv_full_nb = load_full_model_connectivity_from_run_configs(
            run_config_csv, project_root=root
        )
        if use_all_regions is None:
            use_all_regions = csv_all
        if use_full_neighbours is None:
            use_full_neighbours = csv_full_nb
    use_all_regions = bool(use_all_regions)
    use_full_neighbours = bool(use_full_neighbours)

    if verbose_logging:
        print(
            f"\n=== GRASP experiment: {algorithm} | {metric_name} | "
            f"target_size={target_size} | solve={_normalize_solve_mode(solve_mode)} ===",
            flush=True,
        )

    metric_name, metric_param, ext = resolve_metric_spec(
        metric_name,
        metric_param,
        metric_series_extension=metric_series_extension,
    )

    scorer = build_grasp_metric_scorer(
        metric_name,
        metric_param,
        metric_series_extension=ext,
        regions=context["regions"],
        total_demands=context["total_demands"],
        demands=context["demands"],
    )

    _, _, probe_keys, _ = context["make_lists"](
        context["VRES"],
        context["demands"],
        context["VRES_types"],
        context["regions"],
    )
    _, _, eligible_keys = build_vres_profiles_and_eligible(
        context["VRES"],
        context["capacities"],
        probe_keys,
        context["get_capacity_key"],
    )
    eligible_pool_size = len(eligible_keys)

    algo = algorithm.strip().lower()
    t_grasp_start = time.perf_counter()
    if algo in ("greedy", "forward"):
        log_name = "GRASP_greedy_log.txt"
        selected_keys, _profiles, metric_score = grasp_forward(
            metric_scorer=scorer,
            grasp_restarts=grasp_restarts,
            iterations=iterations,
            best_options_nr=best_options_nr,
            phase_3=phase_3,
            log_file=log_name,
            verbose_logging=verbose_logging,
            target_size=target_size,
            ctx=context,
        )
        removed_keys = None
        algorithm_out = "greedy"
    elif algo == "reverse":
        selected_keys, _remaining, metric_score, removed_keys = grasp_reverse(
            metric_scorer=scorer,
            grasp_restarts=grasp_restarts,
            iterations=iterations,
            best_options_nr=best_options_nr,
            phase_3=phase_3,
            log_file="GRASP_reverse_log.txt",
            verbose_logging=verbose_logging,
            target_size=target_size,
            ctx=context,
        )
        algorithm_out = "reverse"
    else:
        raise ValueError(f"Unknown algorithm: {algorithm!r}")

    grasp_runtime_s = time.perf_counter() - t_grasp_start
    portfolio = summarize_portfolio(
        selected_keys,
        context["capacities"],
        context["get_capacity_key"],
    )

    mode = _normalize_solve_mode(solve_mode)
    full_year = int(year or context.get("year", DEFAULT_FULL_MODEL_YEAR))
    fh_result = None
    solve_runtime_s = 0.0
    if mode != "none":
        t_solve_start = time.perf_counter()
        if verbose_logging:
            n_reg = len(resolve_full_model_locations(use_all_regions=use_all_regions))
            nb_mode = (
                "full transmission graph"
                if use_full_neighbours
                else "EligibilityNUTS2 links only"
            )
            print(
                f"\n--- Full horizon ESM ({mode}) | {n_reg} regions | "
                f"{nb_mode} | {len(selected_keys)} selected VRES ---",
                flush=True,
            )
        fh_result = evaluate_selection_full_horizon(
            selected_keys,
            solve_mode=mode,
            project_root=root,
            year=full_year,
            use_all_regions=use_all_regions,
            use_full_neighbours=use_full_neighbours,
            get_capacity_key_func=context["get_capacity_key"],
            full_model_kwargs=full_model_kwargs,
        )
        solve_runtime_s = time.perf_counter() - t_solve_start

    fixed_gw = (
        float(portfolio["gw_total"])
        if mode == "full_fixed_vres"
        else None
    )

    gurobi_status = None
    gurobi_status_name_val = None
    tac = None
    objective_value = None
    vres_installed = None
    model_build_time_s = None
    gurobi_runtime_s = None
    feasible = None
    if fh_result:
        gurobi_status = fh_result.get("status")
        gurobi_status_name_val = fh_result.get("gurobi_status_name") or gurobi_status_name(
            gurobi_status
        )
        tac = fh_result.get("TAC")
        objective_value = fh_result.get("objective_value")
        vres_installed = fh_result.get("total_vres_capacity_installed")
        model_build_time_s = fh_result.get("model_build_time_s")
        gurobi_runtime_s = fh_result.get("runtime_s")
        feasible = fh_result.get("feasible")

    return GraspExperimentResult(
        algorithm=algorithm_out,
        metric_name=metric_name,
        metric_param=metric_param,
        metric_series_extension=scorer.metric_series_extension,
        metric_key=scorer.metric_key,
        target_size=int(target_size),
        selected_vres_keys=list(selected_keys),
        metric_score=float(metric_score),
        solve_mode=mode,
        removed_keys=removed_keys,
        full_horizon_result=fh_result,
        full_model_year=full_year,
        runtime_seconds=time.time() - start,
        grasp_restarts=grasp_restarts,
        iterations=iterations,
        best_options_nr=best_options_nr,
        use_all_regions=use_all_regions,
        use_full_neighbours=use_full_neighbours,
        grasp_runtime_s=grasp_runtime_s,
        solve_runtime_s=solve_runtime_s,
        eligible_pool_size=eligible_pool_size,
        n_assets=int(portfolio["n_assets"]),
        n_pv=int(portfolio["n_pv"]),
        n_onshore=int(portfolio["n_onshore"]),
        n_offshore=int(portfolio["n_offshore"]),
        n_regions_pv=int(portfolio["n_regions_pv"]),
        n_regions_onshore=int(portfolio["n_regions_onshore"]),
        gw_pv=float(portfolio["gw_pv"]),
        gw_onshore=float(portfolio["gw_onshore"]),
        gw_offshore=float(portfolio["gw_offshore"]),
        gw_total=float(portfolio["gw_total"]),
        fixed_vres_total_gw=fixed_gw,
        gurobi_status=gurobi_status,
        gurobi_status_name=gurobi_status_name_val,
        TAC=tac,
        objective_value=objective_value,
        vres_installed_gw_total=vres_installed,
        model_build_time_s=model_build_time_s,
        gurobi_runtime_s=gurobi_runtime_s,
        feasible=feasible,
        status="ok",
    )


def _script_dir() -> str:
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:
        return os.getcwd()


def _log_batch(filename: str, text: str) -> None:
    path = os.path.join(_script_dir(), filename)
    try:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(path, "a", buffering=1, encoding="utf-8") as f:
            f.write(f"[{ts}] {text}\n")
    except Exception:
        print(text)


def _get_result_key(
    algorithm: str,
    metric_name: str,
    metric_param: Optional[float],
    stopping_size: int,
) -> str:
    mkey = metric_spec_key(metric_name, metric_param)
    return f"{algorithm}_{mkey}_size{stopping_size}"


def _load_batch_results(valid_metric_keys: set) -> Dict[str, Any]:
    path = os.path.join(_script_dir(), RESULTS_FILE)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            all_results = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        _log_batch(LOG_FILE, f"Could not load {RESULTS_FILE}: {e}")
        return {}

    filtered: Dict[str, Any] = {}
    for key, value in all_results.items():
        mkey = value.get("metric_key") or metric_spec_key(
            value.get("metric_name", ""),
            value.get("metric_param"),
        )
        if mkey in valid_metric_keys:
            filtered[key] = value
    return filtered


def _save_batch_results(results: Dict[str, Any]) -> bool:
    path = os.path.join(_script_dir(), RESULTS_FILE)
    temp = path + ".tmp"
    try:
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        if os.name == "nt" and os.path.exists(path):
            os.remove(path)
        os.replace(temp, path)
        return True
    except Exception as e:
        _log_batch(LOG_FILE, f"Error saving results: {e}")
        if os.path.exists(temp):
            os.remove(temp)
        return False


def _update_batch_progress(completed: int, total: int) -> None:
    path = os.path.join(_script_dir(), PROGRESS_FILE)
    try:
        with open(path, "w", encoding="utf-8") as f:
            if total > 0:
                f.write(f"Progress: {completed}/{total} ({100 * completed / total:.1f}%)\n")
            else:
                f.write("Progress: Initializing...\n")
            f.write(f"Last update: {datetime.datetime.now().isoformat()}\n")
            f.write(f"Output directory: {_script_dir()}\n")
    except Exception:
        pass


def _run_single_batch_experiment(args: Tuple) -> Tuple[str, Dict[str, Any]]:
    (
        algorithm,
        metric_name,
        metric_param,
        metric_series_extension,
        stopping_size,
        solve_mode,
        grasp_restarts,
        iterations,
        best_options_nr,
        use_all_regions,
        use_full_neighbours,
    ) = args
    result_key = _get_result_key(algorithm, metric_name, metric_param, stopping_size)
    _log_batch(LOG_FILE, f"Starting: {result_key}")
    try:
        result = run_grasp_experiment(
            algorithm=algorithm,
            metric_name=metric_name,
            metric_param=metric_param,
            metric_series_extension=metric_series_extension,
            target_size=stopping_size,
            grasp_restarts=grasp_restarts,
            iterations=iterations,
            best_options_nr=best_options_nr,
            solve_mode=solve_mode,
            verbose_logging=False,
            use_all_regions=use_all_regions,
            use_full_neighbours=use_full_neighbours,
        )
        out = result.to_dict()
        out["num_vres_selected"] = len(result.selected_vres_keys)
        out["vres_keys"] = result.selected_vres_keys
        out["stopping_size"] = stopping_size
        _log_batch(
            LOG_FILE,
            f"Completed: {result_key} TAC="
            f"{(result.full_horizon_result or {}).get('TAC')}",
        )
        return result_key, out
    except Exception as e:
        err = f"Error in {result_key}: {e}\n{traceback.format_exc()}"
        _log_batch(LOG_FILE, err)
        return result_key, {
            "algorithm": algorithm,
            "metric_name": metric_name,
            "metric_param": metric_param,
            "metric_key": metric_spec_key(metric_name, metric_param),
            "stopping_size": stopping_size,
            "error": str(e),
            "traceback": traceback.format_exc(),
            "timestamp": datetime.datetime.now().isoformat(),
        }


def run_grasp_batch(
    *,
    algorithms: Sequence[str] = ("reverse", "greedy"),
    stopping_sizes: Sequence[int] = (64, 76),
    metrics: Optional[Sequence[Any]] = None,
    solve_mode: SolveMode = "full",
    grasp_restarts: int = 20,
    iterations: int = 50,
    best_options_nr: int = 5,
    config_csv: Optional[str] = None,
    project_root: Optional[str] = None,
    use_all_regions: Optional[bool] = None,
    use_full_neighbours: Optional[bool] = None,
    run_config_csv: Optional[str] = None,
) -> Dict[str, Any]:
    """Multiprocessing batch over metrics x sizes x algorithms (resume-safe JSON)."""
    root = project_root or _script_dir()
    tsa_csv = run_config_csv or os.path.join(
        root, "configs", "run_configs.csv"
    )
    if use_all_regions is None or use_full_neighbours is None:
        csv_all, csv_full_nb = load_full_model_connectivity_from_run_configs(
            tsa_csv, project_root=root
        )
        if use_all_regions is None:
            use_all_regions = csv_all
        if use_full_neighbours is None:
            use_full_neighbours = csv_full_nb
    use_all_regions = bool(use_all_regions)
    use_full_neighbours = bool(use_full_neighbours)

    metric_rows = iter_metric_specs(metrics, config_csv=config_csv, project_root=root)
    valid_keys = {metric_spec_key(n, p) for n, p, _ in metric_rows}

    results = _load_batch_results(valid_keys)
    pending = []
    for algorithm in algorithms:
        for metric_name, metric_param, ext in metric_rows:
            for stopping_size in stopping_sizes:
                result_key = _get_result_key(
                    algorithm, metric_name, metric_param, stopping_size
                )
                if result_key in results and "error" not in results[result_key]:
                    continue
                pending.append(
                    (
                        algorithm,
                        metric_name,
                        metric_param,
                        ext,
                        stopping_size,
                        solve_mode,
                        grasp_restarts,
                        iterations,
                        best_options_nr,
                        use_all_regions,
                        use_full_neighbours,
                    )
                )

    total = len(pending)
    _log_batch(
        LOG_FILE,
        f"Batch: {total} experiments, solve_mode={solve_mode}, "
        f"use_all_regions={use_all_regions}, use_full_neighbours={use_full_neighbours}",
    )
    _update_batch_progress(len(results), len(results) + total)

    if total == 0:
        return results

    num_cores = multiprocessing.cpu_count()
    completed = len(results)
    for batch_start in range(0, total, num_cores):
        batch = pending[batch_start : batch_start + num_cores]
        with multiprocessing.Pool(processes=num_cores) as pool:
            batch_out = pool.map(_run_single_batch_experiment, batch)
        for result_key, result_data in batch_out:
            if result_key:
                results[result_key] = result_data
                completed += 1
        _save_batch_results(results)
        _update_batch_progress(completed, len(results))

    _save_batch_results(results)
    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GRASP pre-selection + optional full ESM")
    p.add_argument(
        "--batch",
        action="store_true",
        help="Run full batch (metrics from run_configs.csv x stopping sizes x algorithms)",
    )
    p.add_argument(
        "--algorithm",
        choices=["greedy", "forward", "reverse"],
        default="reverse",
    )
    p.add_argument("--metric", default="darklull", help="metric_name")
    p.add_argument("--metric-param", type=float, default=None)
    p.add_argument("--target-size", type=int, default=64)
    p.add_argument("--grasp-restarts", type=int, default=1)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--best-options-nr", type=int, default=5)
    p.add_argument(
        "--solve",
        default="none",
        help="none | full | full_fixed_vres",
    )
    p.add_argument(
        "--stopping-sizes",
        default="64,76",
        help="Comma-separated portfolio sizes for --batch",
    )
    p.add_argument(
        "--batch-solve",
        default="full",
        help="Solve mode for --batch",
    )
    p.add_argument(
        "--no-use-all-regions",
        action="store_true",
        help="Full ESM on 7-region subset (default: all 38, as run_configs.csv)",
    )
    p.add_argument(
        "--use-full-neighbours",
        action="store_true",
        help="Full DC+H2 graph (default: EligibilityNUTS2 only, as run_configs.csv)",
    )
    p.add_argument("--list-metrics", action="store_true")
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()
    root = _script_dir()

    if args.list_metrics:
        for spec in load_metric_specs_from_csv(project_root=root):
            print(
                f"{spec['metric_name']}\t{spec.get('metric_param')}\t"
                f"{spec.get('metric_series_extension')}"
            )
        return

    if args.batch:
        sizes = [int(x.strip()) for x in args.stopping_sizes.split(",") if x.strip()]
        run_grasp_batch(
            stopping_sizes=sizes,
            solve_mode=_normalize_solve_mode(args.batch_solve),
            grasp_restarts=args.grasp_restarts,
            iterations=args.iterations,
            best_options_nr=args.best_options_nr,
            project_root=root,
            use_all_regions=not args.no_use_all_regions,
            use_full_neighbours=args.use_full_neighbours,
        )
        print(f"Batch done. Results: {os.path.join(root, RESULTS_FILE)}")
        return

    result = run_grasp_experiment(
        algorithm=args.algorithm,
        metric_name=args.metric,
        metric_param=args.metric_param,
        target_size=args.target_size,
        grasp_restarts=args.grasp_restarts,
        iterations=args.iterations,
        best_options_nr=args.best_options_nr,
        solve_mode=args.solve,
        verbose_logging=True,
        project_root=root,
        use_all_regions=not args.no_use_all_regions,
        use_full_neighbours=args.use_full_neighbours,
    )
    print(
        f"GRASP {result.algorithm} metric={result.metric_key} "
        f"n={len(result.selected_vres_keys)} score={result.metric_score:.6f}"
    )
    if result.full_horizon_result:
        print(f"Full horizon TAC={result.full_horizon_result.get('TAC')} "
              f"status={result.full_horizon_result.get('status')}")

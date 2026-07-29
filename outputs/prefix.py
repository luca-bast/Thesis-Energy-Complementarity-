"""Run folder prefix from config row and task id."""

from __future__ import annotations

import re

from config.parse_config import RunConfig

_METRIC_SAFE = re.compile(r"[^a-z0-9_]+")


def _metric_token(metric_name: str, metric_param: float | None) -> str | None:
    name = str(metric_name or "").strip().lower()
    if not name:
        return None
    safe = _METRIC_SAFE.sub("_", name.replace("-", "_")).strip("_")
    if not safe:
        return None
    if metric_param is None:
        return safe
    p = float(metric_param)
    if p == int(p):
        return f"{safe}_{int(p)}"
    return f"{safe}_{p:g}"


def typical_method_prefix_token(cfg: RunConfig) -> str:
    """Token for how typical days were selected (pipeline-aware)."""
    if not cfg.tsa:
        return "none"
    rep = cfg.representation_method
    if rep == "k_means":
        return "none_mean"
    if rep == "k_medoids":
        return "kmeds"
    if rep == "greedy":
        if cfg.typical_method == "greedy":
            return "greedy"
        if cfg.typical_method == "k_medoids":
            return "kmeds"
    if rep == "local_search":
        if cfg.typical_method == "greedy":
            return "greedy"
        if cfg.typical_method == "k_medoids":
            return "kmeds"
    if cfg.typical_method == "none":
        return "none_mean"
    return cfg.typical_method.replace("-", "_")


def representation_method_prefix_token(cfg: RunConfig) -> str:
    mapping = {
        "local_search": "LS",
        "greedy": "greedy",
        "k_medoids": "kmed",
        "k_means": "kmean",
    }
    token = mapping.get(cfg.representation_method)
    if token is None:
        raise ValueError(f"Unknown representation_method {cfg.representation_method!r}.")
    return token


def mode_prefix_token(cfg: RunConfig) -> str:
    return "reg" if cfg.tsa else "full"


def make_run_prefix(cfg: RunConfig, task_id: int) -> str:
    """
    ``mode_K{K}_year{Y}_{typ_method}_{rep_method}_{metric?}_task{id}``

    Examples
    --------
    reg_K10_year2018_kmeds_greedy_efficiency_metric_task0
    reg_K3_year2018_greedy_greedy_lp_error_1_task0
    full_year2018_task3
    """
    parts: list[str] = [mode_prefix_token(cfg)]
    if cfg.tsa:
        parts.append(f"K{int(cfg.typical_periods)}")
    parts.append(f"year{int(cfg.year)}")
    if cfg.tsa:
        parts.append(typical_method_prefix_token(cfg))
        parts.append(representation_method_prefix_token(cfg))
        metric = _metric_token(cfg.metric_name, cfg.metric_param)
        if metric:
            parts.append(metric)
    parts.append(f"task{int(task_id)}")
    return "_".join(parts)

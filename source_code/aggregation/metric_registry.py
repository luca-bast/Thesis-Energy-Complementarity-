"""
Metric registry for metric_score_based temporal aggregation.

Maps metric names (and optional params) to callables (vres_list, demands) -> float
with lower = better complementarity. Used when algorithm="metric_score_based";
metric and metric_param can be set in CSV/options.

Multi-region / multi-technology aggregation before calling these primitives is
handled by ``metric_series_extension`` (see ``metric_series_extension.py``):
``legacy`` passes columns through (single demand column), ``global_sum`` sums all
VRES and all demand rows, ``regional_sum`` sums per region then sums regional scores.

All metrics use "best" = minimum value (clustering selects by argmin).

Policy B (uniform time normalization):
- Each metric has an internal normalization count (how often it already scales by horizon T).
- Registry wrappers enforce a target normalization count uniformly across all metrics
  by applying an external factor based on demand horizon length.
- Current target is exactly one normalization by T.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, List, Optional, Tuple
import numpy as np

# -----------------------------------------------------------------------------
# Metrik 2 (Metric 2) implementation (previously in metrics_for_algos.py)
# -----------------------------------------------------------------------------


def Metrik2_fast(VRES: Any, demands: Any) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Complementarity metric (Metric 2): mean absolute error between normalized demand
    and average normalized VRES supply over time. Lower = better.

    Returns (metric, av_efficiency, perc_vres) to match legacy calling patterns.
    """
    VRES = np.asarray(VRES)
    if VRES.ndim == 1:
        VRES = VRES.reshape(1, -1)
    demands = np.asarray(demands).ravel()
    n_vres, T = VRES.shape
    if T == 0:
        return 0.0, np.array([]), np.array([])

    cutoff = max(1, int(0.1 * T))
    max_demand = float(np.mean(np.sort(demands)[-cutoff:]))
    if max_demand <= 0:
        max_demand = 1.0

    max_vres = np.mean(np.sort(VRES, axis=1)[:, -cutoff:], axis=1)
    max_vres = np.where(max_vres <= 0, 1.0, max_vres)

    perc_demands = demands / max_demand
    perc_vres = VRES / max_vres[:, np.newaxis]
    av_efficiency = np.mean(perc_vres, axis=0)

    metric = float(np.mean(np.abs(av_efficiency - perc_demands)))
    return metric, av_efficiency, perc_vres


def Metrik2_metric_only(VRES: Any, demands: Any) -> float:
    """Same as `Metrik2_fast` but returns only the scalar metric (lower = better)."""
    m, _, _ = Metrik2_fast(VRES, demands)
    return float(m)


def _as_vres_array(vres_list: List[Any], demands: np.ndarray) -> np.ndarray:
    """
    Stack VRES list into a 2D array (n_VRES, T).

    Parameters
    ----------
    vres_list : list of array-like
        One array per VRES technology, each length T.
    demands : np.ndarray
        Demand time series (length T); used only for type consistency.

    Returns
    -------
    np.ndarray
        Shape (n_VRES, T); if a single array is given, shape (1, T).
    """
    VRES = np.asarray(vres_list)
    if VRES.ndim == 1:
        VRES = VRES.reshape(1, -1)
    return VRES


def _total_supply_and_demand_1d(
    vres_list: List[Any], demands: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Align total renewable supply S_t and total demand D_t on the same time index.

    Raises
    ------
    ValueError
        Empty horizon, fewer than two timesteps, or length mismatch between aggregated
        supply and demand (data layout bug or inconsistent ``metric_series_extension``).
    """
    VRES = _as_vres_array(vres_list, demands)
    d = np.asarray(demands, dtype=np.float64)
    if d.ndim == 2:
        d_tot = np.sum(d, axis=0).astype(np.float64, copy=False).ravel()
    else:
        d_tot = d.ravel()
    supply = np.sum(VRES, axis=0).astype(np.float64, copy=False).ravel()
    T_d = int(d_tot.shape[0])
    T_s = int(supply.shape[0])
    if T_d == 0:
        raise ValueError(
            "correlation metrics: demand horizon is empty (T=0) after aggregation."
        )
    if T_s != T_d:
        raise ValueError(
            "correlation metrics: length mismatch between total supply and total demand "
            f"(supply T={T_s}, demand T={T_d})."
        )
    if T_d < 2:
        raise ValueError(
            f"correlation metrics: need at least T=2 timesteps for correlation, got T={T_d}."
        )
    return supply, d_tot


def _lp_error(vres_list: List[Any], demands: np.ndarray, p: float = 1.0) -> float:
    """
    L^p-style error on the supply/demand ratio time series.

    With g_t = sum_i f_i(t), d_t total demand, r_t = g_t / d_t, and r = (1/T) sum_t r_t:

        delta_p = (1/T) * sum_t |r - r_t|^(1/p)

    We do not apply the outer (sum_t |...|^p)^(1/p) from a full L^p norm: that outer root is
    monotone in the aggregated sum and does not change the ordering of candidates when only
    metric scores are compared, so it is dropped here.

    Lower is better. Requires p != 0.
    """
    p_f = float(p)
    if p_f == 0.0 or not np.isfinite(p_f):
        raise ValueError(f"lp_error: p must be non-zero and finite, got {p!r}.")

    if not vres_list:
        raise ValueError("lp_error: empty vres_list")

    VRES = _as_vres_array(vres_list, demands)
    d = np.asarray(demands, dtype=np.float64)
    if d.ndim == 2:
        d_tot = np.sum(d, axis=0).astype(np.float64, copy=False).ravel()
    else:
        d_tot = d.ravel()

    g_tot = np.sum(VRES, axis=0).astype(np.float64, copy=False).ravel()
    T = int(d_tot.shape[0])
    if T <= 0:
        raise ValueError("lp_error: empty demand horizon (T<=0).")
    if g_tot.shape[0] != T:
        raise ValueError(
            f"lp_error: length mismatch supply T={int(g_tot.shape[0])} vs demand T={T}."
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        r_t = np.where(d_tot > 0.0, g_tot / d_tot, 0.0)
    r_bar = float(np.mean(r_t))
    diff = np.abs(r_bar - r_t)
    return float(np.mean(np.power(diff, 1.0 / p_f)))


def _metrik2(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Efficiency metric (Metric 2) as in the thesis screenshot:

        delta(g, d) = (1/T) * sum_{t=1..T} | g_t / m(g) - d_t / m(d) |

    where m(x) is computed as an average over the top fraction of values in x
    (historically implemented as mean of the top 10% values; at least 1 value).

    - Type-A aggregation: first aggregate all VRES entries in `vres_list` into a single
      supply time series `g_t = sum_i g_i(t)`, then apply the single-VRES formula.
    - Lower = better.
    """
    if not vres_list:
        raise ValueError("efficiency_metric: empty vres_list")

    VRES = _as_vres_array(vres_list, demands).astype(np.float64, copy=False)
    if VRES.ndim != 2:
        raise ValueError(f"efficiency_metric: expected VRES shape (n_VRES,T), got {VRES.shape}.")

    d = np.asarray(demands, dtype=np.float64)
    if d.ndim == 2:
        d_tot = np.sum(d, axis=0).ravel()
    else:
        d_tot = d.ravel()

    T = int(VRES.shape[1])
    if d_tot.shape[0] != T:
        raise ValueError(
            f"efficiency_metric: length mismatch between VRES T={T} and demands T={int(d_tot.shape[0])}."
        )
    if T <= 0:
        raise ValueError("efficiency_metric: empty horizon (T<=0).")

    cutoff = max(1, int(0.1 * T))  # matches the existing "average of top values" convention

    def m_top_mean(x_1d: np.ndarray) -> float:
        x = np.asarray(x_1d, dtype=np.float64).ravel()
        if x.shape[0] != T:
            raise ValueError(
                f"efficiency_metric: internal length mismatch in m(x): got {x.shape[0]} expected {T}."
            )
        # The intended metric assumes nonnegative quantities (generation and demand).
        if float(np.min(x)) < -1e-8:
            raise ValueError(f"efficiency_metric: negative values detected in series (min={float(np.min(x))}).")
        top_mean = float(np.mean(np.sort(x)[-cutoff:]))
        if top_mean <= 0.0:
            raise ValueError(f"efficiency_metric: m(x) must be > 0, got {top_mean}.")
        return top_mean

    m_d = m_top_mean(d_tot)
    d_norm = d_tot / m_d

    # Type-A: collapse all VRES series into one aggregated supply time series.
    g_tot = np.sum(VRES, axis=0).astype(np.float64, copy=False)  # shape: (T,)
    m_g = m_top_mean(g_tot)
    g_norm = g_tot / m_g
    return float(np.mean(np.abs(g_norm - d_norm)))


def _pearson_one_minus_r(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Pearson product-moment correlation r between total supply S_t and total demand D_t;
    loss = (1 - r). Linear association; sensitive to magnitude and outliers.

    Lower is better; range [0, 2] when r in [-1, 1].

    Raises
    ------
    ValueError
        If supply or demand is (near) constant so r is undefined, or r is non-finite.
    """
    supply, d_tot = _total_supply_and_demand_1d(vres_list, demands)
    if np.std(supply) < 1e-15 or np.std(d_tot) < 1e-15:
        raise ValueError(
            "pearson_one_minus_r: supply or demand is (near) constant; Pearson correlation is undefined."
        )
    r = float(np.corrcoef(supply, d_tot)[0, 1])
    if not np.isfinite(r):
        raise ValueError(
            f"pearson_one_minus_r: correlation coefficient is non-finite (r={r!r})."
        )
    return float(1.0 - r)


def _scipy_statistic_value(result: Any) -> float:
    """SciPy >=1.10 returns objects with .statistic; older versions return (stat, pvalue)."""
    if hasattr(result, "statistic"):
        return float(result.statistic)
    return float(result[0])


def _spearman_one_minus_rho(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Spearman rank correlation rho between S_t and D_t; loss = (1 - rho).

    Monotone association (rank-based); robust to monotone transforms of scales.
    rho in [-1, 1]; loss in [0, 2]. Uses ``scipy.stats.spearmanr``.

    Raises
    ------
    ValueError
        If rho is non-finite (e.g. degenerate inputs after ranking).
    """
    try:
        from scipy import stats
    except ImportError as e:
        raise ImportError(
            "Metric 'spearman_one_minus_rho' requires scipy (see requirements.txt)."
        ) from e
    supply, d_tot = _total_supply_and_demand_1d(vres_list, demands)
    rho = _scipy_statistic_value(stats.spearmanr(supply, d_tot))
    if not np.isfinite(rho):
        raise ValueError(
            f"spearman_one_minus_rho: Spearman rho is non-finite (rho={rho!r})."
        )
    return float(1.0 - rho)


def _kendall_one_minus_tau(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Kendall rank correlation tau between S_t and D_t; loss = (1 - tau).

    Concordance of pairwise orderings; interpretable as (concordant - discordant) pairs
    normalized. tau in [-1, 1]; loss in [0, 2]. Uses ``scipy.stats.kendalltau``.

    Raises
    ------
    ValueError
        If tau is non-finite.
    """
    try:
        from scipy import stats
    except ImportError as e:
        raise ImportError(
            "Metric 'kendall_one_minus_tau' requires scipy (see requirements.txt)."
        ) from e
    supply, d_tot = _total_supply_and_demand_1d(vres_list, demands)
    tau = _scipy_statistic_value(stats.kendalltau(supply, d_tot))
    if not np.isfinite(tau):
        raise ValueError(
            f"kendall_one_minus_tau: Kendall tau is non-finite (tau={tau!r})."
        )
    return float(1.0 - tau)


def _battery_storage_trajectory(
    vres_list: List[Any], demands: np.ndarray, initial_storage_filling: float = 0.0
) -> np.ndarray:
    """State-of-charge trajectory SoC_t = initial - cumsum(demand_t - sum_v vres_v_t)."""
    vres_array = np.vstack(vres_list)
    d = np.asarray(demands, dtype=float).ravel()
    differences = d - np.sum(vres_array, axis=0)
    return initial_storage_filling - np.cumsum(differences)


def _battery_needed_energy_cap_fast(
    vres_list: List[Any], demands: np.ndarray, initial_storage_filling: float = 0.0
) -> float:
    """Needed energy capacity = max(SoC) + |min(SoC)| over the storage trajectory."""
    storage = _battery_storage_trajectory(vres_list, demands, initial_storage_filling)
    return float(np.max(storage) + abs(np.min(storage)))


def _battery_under_axis_fast(
    vres_list: List[Any], demands: np.ndarray, initial_storage_filling: float = 0.0
) -> float:
    """Sum of negative storage values (storage deficit, <= 0) over the trajectory."""
    storage = _battery_storage_trajectory(vres_list, demands, initial_storage_filling)
    return float(np.sum(storage[storage < 0]))


def _extremevalue_longest_darklull_fast(vres_list: List[Any], demands: np.ndarray) -> int:
    """Longest consecutive streak (timesteps) where production < demand (0 if none)."""
    d = np.asarray(demands, dtype=float)
    if d.size == 0:
        return 0
    production = np.sum(np.vstack(vres_list), axis=0)
    gap_mask = production < d
    if not np.any(gap_mask):
        return 0
    changes = np.diff(gap_mask.astype(np.int8))
    starts = np.where(changes == 1)[0] + 1
    ends = np.where(changes == -1)[0] + 1
    if gap_mask[0]:
        starts = np.r_[0, starts]
    if gap_mask[-1]:
        ends = np.r_[ends, len(gap_mask)]
    streak_lengths = ends - starts
    return int(np.max(streak_lengths)) if streak_lengths.size else 0


def _storage_under_axis(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Battery metric: mean (per timestep) of *storage deficit magnitude*.

    `_battery_under_axis_fast()` returns the sum of negative storage values (<= 0).
    We negate it so that deficits increase the metric, aligning with "lower = better".
    """
    T = max(1, len(np.asarray(demands).ravel()))
    under = _battery_under_axis_fast(vres_list, demands)
    return float(-under) / T


def _max_storage(vres_list: List[Any], demands: np.ndarray) -> float:
    """Battery metric: needed energy cap (max over time), normalized by T. Lower = better.
    Normalized so horizons of different length are comparable."""
    T = max(1, len(np.asarray(demands).ravel()))
    cap = _battery_needed_energy_cap_fast(vres_list, demands)
    return float(cap) / T



def _extremevalue_longest_darklull(vres_list: List[Any], demands: np.ndarray) -> float:
    """Extremevalue: longest streak (timesteps) where production < demand, normalized by T.
    Lower = better. Normalized so horizons of different length are comparable."""
    T = max(1, len(np.asarray(demands).ravel()))
    max_len = _extremevalue_longest_darklull_fast(vres_list, demands)
    return float(max_len) / T


def _extremevalue_perc_days_under_x(
    vres_list: List[Any], demands: np.ndarray, x: float = 0.5
) -> float:
    """
    Fraction of timesteps where supply is below the demand threshold (strict).

        {t : g_t < x d_t}   (implemented directly; no division by d_t)

    Equivalently, for nonnegative g_t, d_t: not {t : x d_t >= g_t} at timesteps where
    g_t < x d_t (strict). Uses strict inequality on the under-x side; legacy counters in
    extremevalue_metric used production <= x * demand (non-strict).

    g_t = sum of VRES; d_t = total demand. Lower is better. x in [0, 1].
    """
    VRES = _as_vres_array(vres_list, demands)
    d = np.asarray(demands, dtype=np.float64)
    if d.ndim == 2:
        d_tot = np.sum(d, axis=0).astype(np.float64, copy=False).ravel()
    else:
        d_tot = d.ravel()
    g_tot = np.sum(VRES, axis=0).astype(np.float64, copy=False).ravel()
    if g_tot.shape[0] != d_tot.shape[0]:
        raise ValueError(
            "extremevalue_perc_days_under_x: length mismatch between supply and demand "
            f"(supply T={int(g_tot.shape[0])}, demand T={int(d_tot.shape[0])})."
        )
    x_f = float(x)
    return float(np.mean(g_tot < x_f * d_tot))


def _darklull(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Darklull metric: negative average number of timesteps of demand that can be covered
    from storage starting at each timestep, given analytical proxy SoC_tilde.

    SoC_tilde is built from VRES generation g_n and demand d_n via

        SoC_tilde_t = sum_{n=1}^t (
            eta_ch * max(g_n - d_n, 0) - (1 / eta_dis) * max(d_n - g_n, 0)
        ),

    with eta_dis = 0.6 and eta_ch = 0.7. For each t, m_t is the (possibly fractional)
    number of future timesteps that can be covered assuming zero generation from t+1 on.
    The scalar metric is - (1/T) * sum_t m_t so that lower values correspond to *better*
    coverage (more timesteps coverable).
    """
    eta_dis = 0.6
    eta_ch = 0.7

    VRES = _as_vres_array(vres_list, demands)
    d = np.asarray(demands, dtype=float).ravel()
    if VRES.shape[1] != len(d):
        raise ValueError(
            f"darklull: VRES length {VRES.shape[1]} and demands length {len(d)} must match."
        )
    T = len(d)
    if T == 0:
        raise ValueError("darklull: demands must have at least one timestep.")

    # Generation and SoC_tilde from the analytical formula
    g = np.sum(VRES, axis=0)
    diff = d - g
    delta_dis = np.maximum(diff, 0.0)
    delta_ch = np.maximum(-diff, 0.0)
    soc = np.cumsum(eta_ch * delta_ch - (1.0 / eta_dis) * delta_dis)

    # Cumulative demand (length T+1): demands_cumsum[i] = sum(d[0:i])
    demands_cumsum = np.concatenate(([0.0], np.cumsum(d)))
    t_ar = np.arange(T, dtype=np.intp)
    targets = soc + demands_cumsum[:T]

    # First index where demands_cumsum > target; vectorized over all t
    idx = np.searchsorted(demands_cumsum, targets, side="right")
    idx = np.maximum(idx, t_ar + 1)
    idx = np.minimum(idx, T)

    used_energy = demands_cumsum[idx] - demands_cumsum[t_ar]
    full_days = (idx - t_ar).astype(np.float64)  # full coverable timesteps (legacy name)
    remaining = np.maximum(soc - used_energy, 0.0)
    # Safe index for d (length T): idx can be T, so clamp to T-1 when reading d
    idx_safe = np.minimum(idx, T - 1)
    d_at_idx = np.where(idx < T, d[idx_safe], 1.0)
    fractional = np.where(
        (idx < T) & (d[idx_safe] > 0),
        remaining / np.maximum(d_at_idx, 1e-20),
        0.0,
    )
    days_possible = full_days + fractional
    days_possible = np.where(soc > 0, days_possible, 0.0)  # coverable timesteps per start t

    avg_days = float(np.mean(days_possible))  # legacy name: mean coverable timesteps
    # Metric: negative average coverable timesteps so that "better" coverage -> smaller value.
    return -avg_days


def _as_total_supply_p(vres_list: List[Any], demands: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Total supply time series p_j = sum_i f_i(j).

    Paper assumption: nonnegative power profiles. We hard-fail if negative values appear.
    """
    VRES = _as_vres_array(vres_list, demands)
    p = np.sum(VRES, axis=0).astype(np.float64, copy=False).ravel()
    T = int(p.shape[0])
    if T <= 0:
        raise ValueError("borba_brito_kappa: empty horizon (T<=0).")
    if float(np.min(p)) < -1e-8:
        raise ValueError(f"borba_brito_kappa: negative supply detected (min p_j={float(np.min(p))}).")
    return p, T


def _as_total_demand_d(demands: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Total demand time series D_j.

    If demands is stacked as (R,T), we sum over regions to obtain the total D_j.
    """
    d = np.asarray(demands, dtype=np.float64)
    if d.ndim == 2:
        d_tot = np.sum(d, axis=0).astype(np.float64, copy=False).ravel()
    else:
        d_tot = d.ravel()
    T = int(d_tot.shape[0])
    if T <= 0:
        raise ValueError("borba_brito_kappa: empty demand horizon (T<=0).")
    return d_tot, T


def _cantor_tv_complementarity_one_minus_index(
    vres_list: List[Any], demands: np.ndarray
) -> float:
    """
    Cantor et al. (2023) total-variation complementarity index, returned as (1 - index).

    With f_i the VRES production profiles and total variation for a discrete series
    V(f) = sum_k |f(t_{k+1}) - f(t_k)|, define:

        index = V(sum_i f_i) / sum_i V(f_i)

    This function returns:

        1 - index

    Notes
    -----
    - Requires T>=2 so that total variation is well-defined on at least one interval.
    - Hard-fails if sum_i V(f_i) == 0 (division by zero / undefined 0/0 case).
    - Ignores `demands` values, but validates horizon length consistency via the
      shared time index in the surrounding pipeline.
    - **Does not work with ``metric_series_extension=global_sum``:** pre-summing all
      VRES into one series leaves a single profile, so index=1 and this metric returns 0
      always. When ``global_sum`` is configured for this metric, the pipeline resolves
      ``regional_sum`` instead (see :func:`resolve_metric_series_extension_for_metric`).
    """
    VRES = _as_vres_array(vres_list, demands).astype(np.float64, copy=False)
    if VRES.ndim != 2:
        VRES = np.asarray(VRES, dtype=np.float64).reshape(1, -1)
    n_vres, T = VRES.shape
    if n_vres <= 0:
        raise ValueError("cantor_tvci: empty vres_list")
    if T < 2:
        raise ValueError(f"cantor_tvci: need at least T=2 timesteps, got T={T}.")

    # Total variation per series: sum_k |x_{k+1} - x_k|
    tv_each = np.sum(np.abs(np.diff(VRES, axis=1)), axis=1)
    denom = float(np.sum(tv_each))
    if denom <= 0.0:
        raise ValueError(
            "cantor_tvci: sum of individual total variations is 0; index is undefined (division by zero)."
        )

    total = np.sum(VRES, axis=0)
    numer = float(np.sum(np.abs(np.diff(total))))
    idx = numer / denom
    # Clamp to [0,1] defensively against tiny numerical overshoots.
    idx = max(0.0, min(1.0, float(idx)))
    return float(1.0 - idx)


def _borba_brito_kappa_original(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Borba & Brito energetic complementarity index (paper Eq. (7)/(8)), resources-only.

    With p_j = sum_i f_i(j) and p_bar = mean_j(p_j):
        kappa = (1/p_bar) * mean_j( min(p_bar, p_j) )

    Pipeline expects lower = better, so we return loss = 1 - kappa.
    """
    p, T_p = _as_total_supply_p(vres_list, demands)
    # Hard-fail on horizon mismatch to detect layout bugs early (even though this variant
    # does not use demand values in the index computation).
    _, T_d = _as_total_demand_d(demands)
    if T_p != T_d:
        raise ValueError(
            f"borba_brito_kappa_original: length mismatch supply T={T_p} vs demand T={T_d}."
        )
    p_bar = float(np.mean(p))
    if p_bar <= 0.0:
        raise ValueError(f"borba_brito_kappa_original: p_bar must be > 0, got {p_bar}.")
    kappa = float(np.mean(np.minimum(p_bar, p)) / p_bar)
    kappa = max(0.0, min(1.0, kappa))
    return float(1.0 - kappa)


def _load_tracking_index_nr(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Zhu et al. (2018a) load tracking index N_r.

    This primitive follows the paper definitions exactly over:
      - ONE VP total supply time series P_{v,t} where the paper uses the total VP output.
        In our inputs, VP total supply corresponds to the sum across all VRES entries:
            P_{v,t} = sum_i f_i(t).
      - ONE demand/load time series P_{L,t} (so demands must be 1D after extension)

    Multi-region / multi-technology extension is handled outside this primitive by
    ``metric_series_extension`` (e.g., it selects which technologies/regions belong to the
    single evaluated horizon). This function then computes P_{v,t} as the sum across VRES
    entries passed in `vres_list`.
    """
    if not vres_list:
        raise ValueError("load_tracking_index_nr: empty vres_list")

    VRES = _as_vres_array(vres_list, demands)
    P_v = np.sum(VRES, axis=0).astype(np.float64, copy=False).ravel()
    P_L = np.asarray(demands, dtype=np.float64).ravel()
    T = int(P_L.shape[0])
    if T <= 0:
        raise ValueError("load_tracking_index_nr: empty demand/load horizon (T<=0).")
    if P_v.shape[0] != T:
        raise ValueError(
            f"load_tracking_index_nr: length mismatch supply T={int(P_v.shape[0])} vs demand T={T}."
        )
    if T < 2:
        raise ValueError("load_tracking_index_nr: need T>=2 because D_s uses (T-1).")

    P_L_bar = float(np.mean(P_L))
    if abs(P_L_bar) <= 1e-15:
        raise ValueError("load_tracking_index_nr: mean load P_L_bar is 0, cannot normalize D_t by it.")

    # Residual load: P_r,t = P_L,t - P_v,t
    P_r = P_L - P_v
    P_r_bar = float(np.mean(P_r))

    # (2) D_t = (1/P̄_L) * sqrt( (1/T) * sum_t (P_{v,t} - P_{L,t})^2 )
    diff = P_v - P_L
    D_t = (1.0 / P_L_bar) * float(np.sqrt((1.0 / T) * np.sum(diff * diff)))

    # (4) D_s = sqrt( (1/(T-1)) * sum_t (P_{r,t} - P̄_r)^2 )
    D_s = float(np.sqrt((1.0 / (T - 1)) * np.sum((P_r - P_r_bar) * (P_r - P_r_bar))))

    # (6) D_c = (P_{r,max} - P_{r,min}) / T
    P_r_max = float(np.max(P_r))
    P_r_min = float(np.min(P_r))
    D_c = (P_r_max - P_r_min) / float(T)

    # (1) N_r = D_t + D_s + D_c
    return float(D_t + D_s + D_c)


def _lolp(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Loss of Load Probability (LOLP) as an energy-based ratio (unweighted).

    Definition (weights omitted):
      LOLP = (Σ_t max(d_t - s_t, 0)) / (Σ_t d_t)

    where d_t is demand and s_t is total supply. We form total supply by summing
    all entries of `vres_list` at each timestep.

    Hard-fails if Σ d_t <= 0 (divide-by-zero / invalid demand horizon).
    """
    if not vres_list:
        raise ValueError("lolp: empty vres_list")
    VRES = _as_vres_array(vres_list, demands)
    supply = np.sum(VRES, axis=0).astype(np.float64, copy=False).ravel()

    d = np.asarray(demands, dtype=np.float64)
    demand = (np.sum(d, axis=0) if d.ndim == 2 else d).astype(np.float64, copy=False).ravel()

    if demand.shape != supply.shape:
        raise ValueError(
            f"lolp: demand and supply must have the same length (demand T={int(demand.shape[0])}, "
            f"supply T={int(supply.shape[0])})."
        )
    denom = float(np.sum(demand))
    if denom <= 0.0:
        raise ValueError(f"lolp: total demand Σ d_t must be > 0 (got {denom}).")
    numer = float(np.sum(np.maximum(demand - supply, 0.0)))
    return float(numer / denom)


# Registry: (name, (callable_factory, needs_param))
# callable_factory is either (vres_list, demands) -> float or (param) -> ((vres_list, demands) -> float)
_METRIC_REGISTRY: List[Tuple[str, Any]] = [
    ("lp_error", ("param", _lp_error)),  # param = p (float)
    ("efficiency_metric", ("none", _metrik2)),
    ("pearson_one_minus_r", ("none", _pearson_one_minus_r)),
    ("spearman_one_minus_rho", ("none", _spearman_one_minus_rho)),
    ("kendall_one_minus_tau", ("none", _kendall_one_minus_tau)),
    # TVCI needs multiple VRES series; global_sum is redirected to regional_sum (see below).
    ("cantor_tvci_one_minus_index", ("none", _cantor_tv_complementarity_one_minus_index)),
    ("borba_brito_kappa_original", ("none", _borba_brito_kappa_original)),
    ("load_tracking_index_nr", ("none", _load_tracking_index_nr)),
    ("lolp", ("none", _lolp)),
    ("storage_under_axis", ("none", _storage_under_axis)),
    ("max_storage", ("none", _max_storage)),
    ("extremevalue_longest_darklull", ("none", _extremevalue_longest_darklull)),
    ("extremevalue_perc_days_under_x", ("param", _extremevalue_perc_days_under_x)),  # param = x in [0,1]
    ("darklull", ("none", _darklull)),
]

# Metrics for which metric_series_extension=global_sum is invalid and must use regional_sum.
# Only cantor_tvci: global_sum collapses all VRES to one series, making the TVCI index trivial.
_METRICS_GLOBAL_SUM_USES_REGIONAL_SUM = frozenset({"cantor_tvci_one_minus_index"})

_TYPE_A_TOTAL_SUPPLY_METRICS = frozenset(
    {
        "lp_error",
        "efficiency_metric",
        "pearson_one_minus_r",
        "spearman_one_minus_rho",
        "kendall_one_minus_tau",
        "borba_brito_kappa_original",
        "load_tracking_index_nr",
        "lolp",
        "storage_under_axis",
        "max_storage",
        "extremevalue_longest_darklull",
        "extremevalue_perc_days_under_x",
        "darklull",
    }
)

# Policy B: target "how many times normalized by horizon length T" for all metrics.
_TARGET_TIME_NORM_COUNT = 1

# Estimated internal count per metric primitive before registry wrapping.
# 0 => no explicit time normalization; 1 => already normalized once by T/mean-equivalent.
_INTERNAL_TIME_NORM_COUNT = {
    "lp_error": 1,
    "efficiency_metric": 1,
    "pearson_one_minus_r": 0,
    "spearman_one_minus_rho": 0,
    "kendall_one_minus_tau": 0,
    "cantor_tvci_one_minus_index": 0,
    "borba_brito_kappa_original": 0,
    "load_tracking_index_nr": 1,
    "lolp": 0,
    "storage_under_axis": 1,
    "max_storage": 1,
    "extremevalue_longest_darklull": 1,
    "extremevalue_perc_days_under_x": 1,
    "darklull": 1,
}


def _horizon_time_length_from_demands(demands: np.ndarray) -> int:
    a = np.asarray(demands)
    if a.ndim == 0:
        return 0
    return int(a.shape[-1])


def _apply_policy_b_time_normalization(
    value: float,
    demands: np.ndarray,
    *,
    internal_count: int,
    target_count: int = _TARGET_TIME_NORM_COUNT,
) -> float:
    """
    Enforce uniform time-normalization count across metrics.

    If internal_count < target_count, divide by T^(target-internal).
    If internal_count > target_count, multiply by T^(internal-target).
    """
    T = _horizon_time_length_from_demands(demands)
    if T <= 0:
        return float(value)
    delta = int(target_count) - int(internal_count)
    if delta > 0:
        return float(value) / (float(T) ** float(delta))
    if delta < 0:
        return float(value) * (float(T) ** float(-delta))
    return float(value)


def _wrap_with_policy_b_time_normalization(
    fn: Callable[[List[Any], np.ndarray], float],
    metric_name: str,
) -> Callable[[List[Any], np.ndarray], float]:
    name = str(metric_name).strip().lower()
    internal_count = int(_INTERNAL_TIME_NORM_COUNT.get(name, 0))

    def wrapped(vres_list: List[Any], demands: np.ndarray) -> float:
        raw = float(fn(vres_list, demands))
        return _apply_policy_b_time_normalization(
            raw,
            demands,
            internal_count=internal_count,
            target_count=_TARGET_TIME_NORM_COUNT,
        )

    setattr(wrapped, "_time_normalized", True)
    setattr(wrapped, "_time_norm_count_target", int(_TARGET_TIME_NORM_COUNT))
    setattr(wrapped, "_time_norm_count_internal", int(internal_count))
    setattr(wrapped, "_type_a_total_supply", name in _TYPE_A_TOTAL_SUPPLY_METRICS)
    return wrapped


def resolve_metric_series_extension_for_metric(
    metric_name: Optional[str],
    metric_series_extension: Optional[str],
) -> Optional[str]:
    """
    Return the effective ``metric_series_extension`` after metric-specific overrides.

    For ``cantor_tvci_one_minus_index`` only: ``global_sum`` is replaced by
    ``regional_sum`` because TVCI requires multiple VRES series and global pre-summing
    would always yield a score of 0.
    """
    if metric_name is None or metric_series_extension is None:
        return metric_series_extension
    if isinstance(metric_series_extension, str) and not str(metric_series_extension).strip():
        return metric_series_extension
    name = str(metric_name).strip().lower()
    ext = str(metric_series_extension).strip().lower()
    if ext == "global_sum" and name in _METRICS_GLOBAL_SUM_USES_REGIONAL_SUM:
        return "regional_sum"
    return metric_series_extension


def metric_is_time_normalized(metric_name: str) -> bool:
    """
    Return whether metric values from this registry are already time-length normalized.

    Registry outputs are policy-normalized to the configured target count.
    """
    return True


def get_metric_function(
    metric_name: str,
    metric_param: Optional[float] = None,
) -> Callable[[List[Any], np.ndarray], float]:
    """
    Return a metric callable (vres_list, demands) -> float for the given metric name.
    All metrics use lower = better complementarity.

    Parameters
    ----------
    metric_name : str
        One of:
        `lp_error`, `efficiency_metric`, `pearson_one_minus_r`, `spearman_one_minus_rho`,
        `kendall_one_minus_tau`, `cantor_tvci_one_minus_index` (TVCI; do not use
        ``metric_series_extension=global_sum`` — resolved to ``regional_sum`` in pipeline),
        `borba_brito_kappa_original`,
        `load_tracking_index_nr`, `lolp`,
        `storage_under_axis`, `max_storage`,
        `extremevalue_longest_darklull`, `extremevalue_perc_days_under_x`, `darklull`.
    metric_param : float, optional
        For lp_error: p != 0 (default 1 if omitted); delta_p = (1/T) sum_t |r-r_t|^(1/p).
        For extremevalue_perc_days_under_x: x in [0, 1]
        (default 0.5); if passed as percent (e.g. 50), converted to 0.5.
        Invalid or non-numeric values raise ``ValueError``.

    Returns
    -------
    callable
        (vres_list, demands) -> float. vres_list: list of arrays (one per VRES);
        demands: 1D array of length T. Returns a scalar; lower = better.
    """
    if metric_name is None or (isinstance(metric_name, str) and not metric_name.strip()):
        raise ValueError("get_metric_function: metric_name is required (no silent defaults).")
    name = str(metric_name).strip().lower()
    param = metric_param
    if param is not None and not isinstance(param, (int, float)):
        try:
            param = float(param)
        except (ValueError, TypeError) as e:
            raise ValueError(
                f"Invalid metric_param {metric_param!r} for metric {name!r}; expected a number."
            ) from e

    for key, (kind, impl) in _METRIC_REGISTRY:
        if key != name:
            continue
        if kind == "none":
            return _wrap_with_policy_b_time_normalization(impl, name)
        if kind == "param":
            # For extremevalue_perc_days_under_x: param might be 50 (percent) -> 0.5
            if name == "extremevalue_perc_days_under_x":
                x = param if param is not None else 0.5
                if x > 1:
                    x = x / 100.0
                x = max(0.0, min(1.0, x))
                fn = lambda vres_list, demands, _x=x: _extremevalue_perc_days_under_x(
                    vres_list, demands, _x
                )
                return _wrap_with_policy_b_time_normalization(fn, name)
            # lp_error: p (non-zero)
            p = param if param is not None else 1.0
            p = float(p)
            if p == 0.0 or not np.isfinite(p):
                raise ValueError(f"lp_error: metric_param p must be non-zero and finite, got {param!r}.")
            fn = lambda vres_list, demands, _p=p: _lp_error(vres_list, demands, _p)
            return _wrap_with_policy_b_time_normalization(fn, name)

    raise ValueError(f"Unknown metric {metric_name!r}; allowed: {list_metric_names()}")


def list_metric_names() -> List[str]:
    """
    Return the list of registered metric names (for validation or help).

    Returns
    -------
    list of str
        Names that can be passed to get_metric_function as metric_name.
    """
    return [key for key, _ in _METRIC_REGISTRY]

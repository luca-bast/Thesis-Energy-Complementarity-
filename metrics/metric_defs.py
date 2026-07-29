"""Complementarity metrics: ``(vres_list, demands) -> float`` (lower is better).

All metrics except Cantor use a combined VRES time series and a combined demands time series. Cantor requires
data for all individual VRES time series. Hence input always same and reshaping inside each function. 
Also contains legacy shaping, e.g., when VRES and demands of regions are of interest etc. 

Note that all metric are normalized by T exactly once, for LS objective term purposes. In all other
applications we compare metric to metric, so the /T cancels out.
"""

from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np


def _as_vres_array(vres_list: List[Any]) -> np.ndarray:
    """Ensure VRES is 2D ``(n_series, T)``; a single 1D series becomes ``(1, T)``."""
    vres = np.asarray(vres_list)
    if vres.ndim == 1:
        vres = vres.reshape(1, -1)
    return vres


def _total_demand_1d(demands: np.ndarray) -> np.ndarray:
    """Sums demands to one 1D total-demand series over time."""
    d = np.asarray(demands, dtype=np.float64)
    if d.ndim == 2:
        return np.sum(d, axis=0).astype(np.float64, copy=False).ravel()
    return d.ravel()


def _total_supply_1d(vres_list: List[Any], *, label: str = "metric") -> np.ndarray:
    """Sum all VRES series into one 1D total-supply series over time."""
    if not vres_list:
        raise ValueError(f"{label}: empty vres_list")
    vres = _as_vres_array(vres_list)
    return np.sum(vres, axis=0).astype(np.float64, copy=False).ravel()


def _total_supply_and_demand_1d(
    vres_list: List[Any],
    demands: np.ndarray,
    *,
    label: str = "metric",
    min_T: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return total supply and total demand as aligned 1D arrays."""
    supply = _total_supply_1d(vres_list, label=label)
    d_tot = _total_demand_1d(demands)
    T = int(d_tot.shape[0])
    if T < int(min_T):
        if T == 0:
            raise ValueError(f"{label}: demand horizon is empty (T=0).")
        raise ValueError(f"{label}: need T>={int(min_T)}, got T={T}.")
    if int(supply.shape[0]) != T:
        raise ValueError(
            f"{label}: length mismatch supply T={int(supply.shape[0])} vs demand T={T}."
        )
    return supply, d_tot


def _horizon_T_from_demands(demands: np.ndarray) -> int:
    ''' Helper to determine length of T for demands of pot. different shape '''
    a = np.asarray(demands)
    return 0 if a.ndim == 0 else int(a.shape[-1])


# -----------------------------------------------------------------------------
# L^p error metric
# -----------------------------------------------------------------------------


def _lp_error(vres_list: List[Any], demands: np.ndarray, p: float = 1.0) -> float:
    """
    L^p-error on the supply/demand ratio time series.

    With g_t = sum_i f_i(t), d_t total demand, r_t = g_t / d_t, and r = (1/T) sum_t r_t:

        delta_p = (1/T) * sum_t |r - r_t|^p

    Lower is better. Requires p != 0.
    """
    p_f = float(p)
    if p_f == 0.0 or not np.isfinite(p_f):
        raise ValueError(f"lp_error: p must be non-zero and finite, got {p!r}.")

    g_tot, d_tot = _total_supply_and_demand_1d(vres_list, demands, label="lp_error")

    with np.errstate(divide="ignore", invalid="ignore"):
        r_t = np.where(d_tot > 0.0, g_tot / d_tot, 0.0) # dont divide by 0 or neg values
    r_bar = float(np.mean(r_t))
    diff = np.abs(r_bar - r_t)
    return float(np.mean(np.power(diff, p_f)))


# -----------------------------------------------------------------------------
# Efficiency metric 
# -----------------------------------------------------------------------------


def _top_fraction_mean(x: np.ndarray, *, T: int, cutoff: int, label: str) -> float:
    """Mean of the largest ``cutoff`` values in a length-``T`` nonnegative series.
    In thesis function m() for efficiency metric
    """
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.shape[0] != T:
        raise ValueError(
            f"{label}: internal length mismatch in m(x): got {arr.shape[0]} expected {T}."
        )
    if float(np.min(arr)) < -1e-8:
        raise ValueError(f"{label}: negative values detected (min={float(np.min(arr))}).")
    top_mean = float(np.mean(np.sort(arr)[-cutoff:]))
    if top_mean <= 0.0:
        raise ValueError(f"{label}: m(x) must be > 0, got {top_mean}.")
    return top_mean


def _efficiency_metric(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    m(x) = mean of the largest 10% of values in series x

     delta(g, d) = (1/T) * sum_t | g_t / m(g) - d_t / m(d) |.

    """
    g_tot, d_tot = _total_supply_and_demand_1d(vres_list, demands, label="efficiency_metric")
    T = int(d_tot.shape[0])

    cutoff = max(1, int(0.1 * T))
    m_d = _top_fraction_mean(d_tot, T=T, cutoff=cutoff, label="efficiency_metric")
    d_norm = d_tot / m_d

    m_g = _top_fraction_mean(g_tot, T=T, cutoff=cutoff, label="efficiency_metric")
    g_norm = g_tot / m_g
    return float(np.mean(np.abs(g_norm - d_norm)))


# -----------------------------------------------------------------------------
# Correlation-based metrics (total supply vs total demand)
# -----------------------------------------------------------------------------


def _pearson_one_minus_r(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Pearson correlation r between total supply and total demand;
    metric = (1 - r) / T

    Lower is better

    Raises
    ------
    ValueError
        If supply or demand is (near) constant so r is undefined, or r is non-finite.
    """
    supply, d_tot = _total_supply_and_demand_1d(
        vres_list, demands, label="correlation metrics", min_T=2
    )
    if np.std(supply) < 1e-15 or np.std(d_tot) < 1e-15:
        raise ValueError(
            "pearson_one_minus_r: supply or demand is (near) constant; Pearson correlation is undefined."
        )
    r = float(np.corrcoef(supply, d_tot)[0, 1]) # numpy pearson 
    if not np.isfinite(r):
        raise ValueError(
            f"pearson_one_minus_r: correlation coefficient is non-finite (r={r!r})."
        )
    T = _horizon_T_from_demands(demands)
    return float(1.0 - r) / T  


def _scipy_statistic_value(result: Any) -> float:
    """SciPy >=1.10 returns objects with .statistic; older versions return (stat, pvalue)."""
    if hasattr(result, "statistic"):
        return float(result.statistic)
    return float(result[0])


def _spearman_one_minus_rho(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Spearman rank correlation

    metric = (1 - rho) / T.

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
    supply, d_tot = _total_supply_and_demand_1d(
        vres_list, demands, label="correlation metrics", min_T=2
    )
    rho = _scipy_statistic_value(stats.spearmanr(supply, d_tot))
    if not np.isfinite(rho):
        raise ValueError(
            f"spearman_one_minus_rho: Spearman rho is non-finite (rho={rho!r})."
        )
    T = _horizon_T_from_demands(demands)
    return float(1.0 - rho) / T  


def _kendall_one_minus_tau(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Kendall rank correlation tau between 
    metric = (1 - tau) /T.

    """
    try:
        from scipy import stats
    except ImportError as e:
        raise ImportError(
            "Metric 'kendall_one_minus_tau' requires scipy (see requirements.txt)."
        ) from e
    supply, d_tot = _total_supply_and_demand_1d(
        vres_list, demands, label="correlation metrics", min_T=2
    )
    tau = _scipy_statistic_value(stats.kendalltau(supply, d_tot))
    if not np.isfinite(tau):
        raise ValueError(
            f"kendall_one_minus_tau: Kendall tau is non-finite (tau={tau!r})."
        )
    T = _horizon_T_from_demands(demands)
    return float(1.0 - tau) / T  


# -----------------------------------------------------------------------------
# Storage metrics
# -----------------------------------------------------------------------------

# no transmission losses; for max storage and under axis metric
def _battery_storage_trajectory(
    vres_list: List[Any], demands: np.ndarray, initial_storage_filling: float = 0.0
) -> np.ndarray:
    """State-of-charge trajectory SoC_t = initial - cumsum(demand_t - sum_v vres_v_t).
    
    initial is legacy - always 0
    """
    supply, d_tot = _total_supply_and_demand_1d(
        vres_list, demands, label="battery_storage_trajectory"
    )
    return 0.0 - np.cumsum(d_tot - supply)


def _storage_under_axis(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Battery proxy: mean per-timestep storage deficit magnitude.

    Negative integral below SOC axis. Lower score is better.
    """
    storage = _battery_storage_trajectory(vres_list, demands)
    under = float(np.sum(storage[storage < 0]))
    T = max(1, _horizon_T_from_demands(demands))
    return float(-under) / T


def _max_storage(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Required storage capacity from the SOC trajectory.

        cap = max(max_t SOC_t, 0) - min(min_t SOC_t, 0)

    Lower is better. Normalized by horizon length T.
    """
    storage = _battery_storage_trajectory(vres_list, demands)
    cap = float(max(float(np.max(storage)), 0.0) - min(float(np.min(storage)), 0.0))
    T = max(1, _horizon_T_from_demands(demands))
    return cap / T


# -----------------------------------------------------------------------------
# Extreme-value metrics
# -----------------------------------------------------------------------------


def _extremevalue_longest_darklull(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Longest consecutive number of timesteps with supply below demand for eevery t, normalized by ``T``.

    Lower is better.
    """
    supply, d_tot = _total_supply_and_demand_1d(
        vres_list, demands, label="extremevalue_longest_darklull"
    )
    T = max(1, int(d_tot.shape[0]))
    if d_tot.size == 0:
        return 0.0
    gap_mask = supply < d_tot # indicator time series
    if not np.any(gap_mask):
        return 0.0
    changes = np.diff(gap_mask.astype(np.int8))
    starts = np.where(changes == 1)[0] + 1
    ends = np.where(changes == -1)[0] + 1
    if gap_mask[0]:
        starts = np.r_[0, starts]
    if gap_mask[-1]:
        ends = np.r_[ends, len(gap_mask)]
    streak_lengths = ends - starts
    max_len = int(np.max(streak_lengths)) if streak_lengths.size else 0
    return float(max_len) / T


def _extremevalue_perc_days_under_x(
    vres_list: List[Any], demands: np.ndarray, x: float = 0.5
) -> float:
    """
    Number of timesteps where supply is below the demand threshold (strict), normalized by T

    Naming is legacy, time steps are counted, not days
    """
    g_tot, d_tot = _total_supply_and_demand_1d(
        vres_list, demands, label="extremevalue_perc_days_under_x"
    )
    x_f = float(x)
    return float(np.mean(g_tot < x_f * d_tot))


# -----------------------------------------------------------------------------
# Dark-lull 
# -----------------------------------------------------------------------------


def _darklull(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Darklull metric (lower is better via sign flip).

    Build efficiency-adjusted storage

        SoC_tilde_t = sum_{n<=t} (
            eta_ch * max(g_n - d_n, 0) - (1 / eta_dis) * max(d_n - g_n, 0)
        )

    with eta_dis = 0.6, eta_ch = 0.7. Demand at t is already reflected in SoC_tilde_t.

    From each t, cover only future demand (raw d_k, no further discharge efficiency):

        m_t = max{ n >= t | SoC_tilde_t >= sum_{k=t+1}^{n} d_k } - t

        m'_t = m_t + (SoC_tilde_t - sum_{k=t+1}^{t+m_t} d_k) / d_{t+m_t+1}

    (fractional term only if a next timestep exists). Return -mean_t(m'_t).
    """
    eta_dis = 0.6
    eta_ch = 0.7

    g, d = _total_supply_and_demand_1d(vres_list, demands, label="darklull")
    T = int(d.shape[0])

    # SoC_tilde already accounts for demand through t (with conversion efficiencies).
    diff = d - g
    delta_dis = np.maximum(diff, 0.0)
    delta_ch = np.maximum(-diff, 0.0)
    soc = np.cumsum(eta_ch * delta_ch - (1.0 / eta_dis) * delta_dis)

    # prefix[i] = sum(d[0:i]); future sum_{k=t+1..j-1} d_k = prefix[j] - prefix[t+1]
    prefix = np.concatenate(([0.0], np.cumsum(d)))
    t_ar = np.arange(T, dtype=np.intp)
    # Target for search: largest j with prefix[j] <= soc[t] + prefix[t+1]
    targets = soc + prefix[t_ar + 1]
    idx = np.searchsorted(prefix, targets, side="right")  # first j with prefix[j] > target
    j_end = idx - 1
    j_end_safe = np.maximum(j_end, t_ar + 1)

    # Full future steps covered: indices t+1 .. j_end-1  => count = j_end - (t+1)
    m_full = np.maximum(0, j_end - t_ar - 1).astype(np.float64)
    used = prefix[j_end_safe] - prefix[t_ar + 1]
    remaining = np.maximum(soc - used, 0.0)

    # Fractional cover of the next timestep after the last fully covered one.
    next_i = j_end_safe
    next_i_safe = np.minimum(next_i, T - 1)
    fractional = np.where(
        (soc > 0.0) & (next_i < T) & (d[next_i_safe] > 0.0),
        remaining / np.maximum(d[next_i_safe], 1e-20),
        0.0,
    )
    m_prime = m_full + fractional
    m_prime = np.where(soc > 0.0, m_prime, 0.0)

    return -float(np.mean(m_prime)) # return negative so lower is better


# -----------------------------------------------------------------------------
# Literature indices (Cantor TVCI, Borba & Brito, Zhu load tracking, LOLP)
# -----------------------------------------------------------------------------


def _cantor_tv_complementarity_one_minus_index(
    vres_list: List[Any], demands: np.ndarray
) -> float:
    """
    Cantor total-variation complementarity index, returned as index / T (lower is better).

    With f_i the VRES production profiles and total variation for a discrete series
    V(f) = sum_k |f(t_{k+1}) - f(t_k)|, define:

        index = V(sum_i f_i) / sum_i V(f_i)

    Strong complementarity -> smooth aggregate -> small index. Requires T >= 2 and
    a positive denominator sum_i V(f_i). Demands passed but not used.
    Returns index/T (lower is better), not 1 - index.

    Config/dispatch name ``cantor_tvci_one_minus_index`` is legacy (name kept for
    configs; behaviour is index/T, not one-minus-index).
    """
    VRES = _as_vres_array(vres_list).astype(np.float64, copy=False)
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

    total = _total_supply_1d(vres_list, label="cantor_tvci")
    numer = float(np.sum(np.abs(np.diff(total))))
    idx = numer / denom

    return float(idx) / T


def _borba_brito_kappa_original(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Borba & Brito energetic complementarity index

    With p_j = sum_i f_i(j) and p_bar = mean_j(p_j):
        kappa = (1/p_bar) * mean_j( min(p_bar, p_j) )

    metric = 1 - kappa for lower=better. Demands are unused.

    Normalization over T is internal (``np.mean`` in kappa); no extra ``/ T`` on return.
    """
    _ = demands
    p = _total_supply_1d(vres_list, label="borba_brito_kappa_original")
    if float(np.min(p)) < -1e-8:
        raise ValueError(
            f"borba_brito_kappa_original: negative supply detected (min p_j={float(np.min(p))})."
        )

    p_bar = float(np.mean(p))
    if p_bar <= 0.0:
        raise ValueError(f"borba_brito_kappa_original: p_bar must be > 0, got {p_bar}.")
    kappa = float(np.mean(np.minimum(p_bar, p)) / p_bar)
    return float(1.0 - kappa)


def _load_tracking_index_nr(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Zhu load tracking index N_r on total supply and demand.

    Normalization over T is internal in D_t, D_s, and D_c; no extra ``/ T`` on return.
    """
    P_v, P_L = _total_supply_and_demand_1d(
        vres_list, demands, label="load_tracking_index_nr", min_T=2
    )
    T = int(P_L.shape[0])

    P_L_bar = float(np.mean(P_L))
    if abs(P_L_bar) <= 1e-15:
        raise ValueError("load_tracking_index_nr: mean load P_L_bar is 0, cannot normalize D_t by it.")

    # Residual load: P_r,t = P_L,t - P_v,t
    P_r = P_L - P_v
    P_r_bar = float(np.mean(P_r))

    # D_t = (1/P̄_L) * sqrt( (1/T) * sum_t (P_{v,t} - P_{L,t})^2 )
    diff = P_L - P_v
    D_t = (1.0 / P_L_bar) * float(np.sqrt((1.0 / T) * np.sum(diff * diff)))

    # D_s = sqrt( (1/(T-1)) * sum_t (P_{r,t} - P̄_r)^2 )
    D_s = float(np.sqrt((1.0 / (T - 1)) * np.sum((P_r - P_r_bar) * (P_r - P_r_bar))))

    # D_c = (P_{r,max} - P_{r,min}) / T
    P_r_max = float(np.max(P_r))
    P_r_min = float(np.min(P_r))
    D_c = (P_r_max - P_r_min) / float(T)

    # N_r = D_t + D_s + D_c
    return float(D_t + D_s + D_c)


def _lolp(vres_list: List[Any], demands: np.ndarray) -> float:
    """
    Loss of Load Probability (LOLP) as an energy-based ratio (unweighted).

    Definition:
      LOLP = (Σ_t max(d_t - s_t, 0)) / (Σ_t d_t)

    where d_t is demand and s_t is total supply.

    Hard-fails if Σ d_t <= 0 (divide-by-zero / invalid demand horizon).
    This is metric only, not error measure, as error measure should not divide by T.
    """
    supply, demand = _total_supply_and_demand_1d(vres_list, demands, label="lolp")
    denom = float(np.sum(demand))
    if denom <= 0.0:
        raise ValueError(f"lolp: total demand Σ d_t must be > 0 (got {denom}).")
    numer = float(np.sum(np.maximum(demand - supply, 0.0)))
    T = _horizon_T_from_demands(demands)
    return float(numer / denom) / T  # LOLP as metric normalized by T, LOLP as error measure not, this is a separate function


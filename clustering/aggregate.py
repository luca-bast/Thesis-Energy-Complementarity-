"""
Stack/unstack hourly supply/demand tables and apply original -> typical mapping.

Hourly tables use one row per timestep and one column per series (VRES, demand).
Unstacked tables use MultiIndex (period_id, step).
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import pandas as pd

MappingPair = Tuple[int, int]  # (original_period, typical_period)
SyntheticalMeanTypicalDays = pd.DataFrame  # MultiIndex (typical_id, step), same columns as hourly input. Alias to distinguish between mean and medoid aggregated dfs

def _prepare_hourly(hourly_df: pd.DataFrame, hours_per_period: int) -> pd.DataFrame:
    """
    Drop any trailing hours that do not complete a full period so unstacking works.

    If the row count is not divisible by ``hours_per_period`` (e.g. the file ends
    mid-day), the incomplete tail is removed. Returns a copy of length
    ``num_periods * hours_per_period``.
    """
    out = hourly_df.copy()
    h = int(hours_per_period)
    t_orig = len(out)
    if t_orig < h:
        raise ValueError(f"hourly_df has {t_orig} rows; need at least {h}.")
    return out.iloc[: (t_orig // h) * h]


def unstack_df(hourly_df: pd.DataFrame, hours_per_period: int) -> pd.DataFrame:
    """
    Hourly table -> period blocks with MultiIndex (period_id, step).
    """
    working = _prepare_hourly(hourly_df, hours_per_period)
    h = int(hours_per_period)
    t, c = len(working), working.shape[1]
    n = t // h
    arr = working.to_numpy(dtype=np.float64).reshape(n, h, c)
    index = pd.MultiIndex.from_arrays(
        [np.repeat(np.arange(n), h), np.tile(np.arange(h), n)],
        names=["period_id", "step"],
    )
    return pd.DataFrame(arr.reshape(t, c), index=index, columns=working.columns)


def stack_df(unstacked: pd.DataFrame) -> pd.DataFrame:
    """Period blocks -> flat hourly table (rows in calendar period order)."""
    return pd.DataFrame(
        unstacked.to_numpy(dtype=np.float64),
        columns=unstacked.columns,
    )


def aggregate_df(
    hourly_df: pd.DataFrame,
    hours_per_period: int,
    mapping: Sequence[MappingPair],
) -> pd.DataFrame:
    """
    Aggregate an hourly table using (original, typical) pairs.

    **Post-processing only** (dashboards, local search, validation) — rebuilds a
    full-length hourly series by swapping each period for its mapped typical day.
    Not used by the Gurobi LP.

    Each hour keeps its calendar position; values are replaced by the same
    within-period hour of the mapped typical day.

    Tiny example (hours_per_period=2, one column ``value``):

        hourly_df:
            hour  value
               0      0    } original period 0
               1      1
               2     10    } original period 1
               3     11
               4    100    } original period 2  (typical)
               5    101

        typical periods = [0,2]
        mapping = [(0, 0), (1, 0), (2, 2)]

        result:
            hour  value
               0    0    <- period 0, step 0  from typical 0
               1    1    <- period 0, step 1  from typical 0
               2    0    <- period 1 replaced by typical 0
               3    1
               4    100    <- period 2 represents itself
               5    101

    Parameters
    ----------
    hourly_df
        Original series, shape total_timesteps x num_series (e.g. Wind, PV, demand).
    hours_per_period
        Timesteps per period, usually 24.
    mapping
        ``(original_period, typical_period)`` with calendar period ids as row
        indices after unstacking. Every original period exactly once.

    Returns
    -------
    pd.DataFrame
        Aggregated hourly table, same columns and index as the prepared hourly input.
    """
    working = _prepare_hourly(hourly_df, hours_per_period)
    unstacked = unstack_df(working, hours_per_period)
    num_periods = unstacked.index.get_level_values("period_id").nunique()

    src_rows = np.empty(num_periods, dtype=int)
    src_rows.fill(-1)
    for original, typical in mapping:
        o, t = int(original), int(typical)
        if o < 0 or o >= num_periods:
            raise ValueError(f"original_period {o} out of range [0, {num_periods}).")
        if t < 0 or t >= num_periods:
            raise ValueError(f"typical_period {t} out of range [0, {num_periods}).")
        if src_rows[o] != -1:
            raise ValueError(f"original_period {o} assigned more than once in mapping.")
        src_rows[o] = t

    if np.any(src_rows == -1):
        missing = np.where(src_rows == -1)[0].tolist()
        raise ValueError(f"mapping missing original periods: {missing}")

    blocks: list[pd.DataFrame] = []
    for o in range(num_periods):
        typical = int(src_rows[o])
        block = unstacked.loc[typical].copy()
        block.index = unstacked.loc[o].index
        blocks.append(block)

    flat = stack_df(pd.concat(blocks))
    flat.index = working.index
    return flat


def aggregate_df_mean(
    hourly_df: pd.DataFrame,
    hours_per_period: int,
    labels: Sequence[int],
    synthetical_mean_typical_days: SyntheticalMeanTypicalDays,
) -> pd.DataFrame:
    """
    Aggregate using k-means labels and synthetic mean typical days.

    **Post-processing only** (same role as ``aggregate_df``). Not used by the LP, as LP uses
    typicals, mapping by Kotzur formulation, not by manipulating underlying data.

    Each original period ``o`` is replaced by
    ``synthetical_mean_typical_days.loc[labels[o]]`` (cluster mean profile,
    not a calendar day).

    Parameters
    ----------
    hourly_df
        Original hourly table.
    hours_per_period
        Timesteps per period, usually 24.
    labels
        Cluster index per original period, length ``num_periods``.
    synthetical_mean_typical_days
        K mean profiles with MultiIndex ``(typical_id, step)`` and the same
        columns as ``hourly_df``.
    """
    working = _prepare_hourly(hourly_df, hours_per_period)
    unstacked = unstack_df(working, hours_per_period)
    num_periods = unstacked.index.get_level_values("period_id").nunique()
    labels_arr = np.asarray(labels, dtype=int)
    if labels_arr.shape[0] != num_periods:
        raise ValueError(
            f"labels length {labels_arr.shape[0]} != num_periods {num_periods}."
        )

    blocks: list[pd.DataFrame] = []
    for o in range(num_periods):
        k = int(labels_arr[o])
        if k not in synthetical_mean_typical_days.index.get_level_values("typical_id"):
            raise ValueError(f"typical_id {k} missing from synthetical_mean_typical_days.")
        block = synthetical_mean_typical_days.loc[k].copy()
        block.index = unstacked.loc[o].index
        blocks.append(block)

    flat = stack_df(pd.concat(blocks))
    flat.index = working.index
    return flat

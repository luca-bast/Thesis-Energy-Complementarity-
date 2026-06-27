"""Load run_configs.csv; trailing commas can shift columns so we trim to header width."""

from __future__ import annotations

import csv

import numpy as np
import pandas as pd


def read_run_configs_csv(csv_path: str) -> pd.DataFrame:
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            raw_header = next(reader)
        except StopIteration:
            return pd.DataFrame()
        header = [str(c).strip().lstrip("\ufeff") for c in raw_header]
        n = len(header)
        if n == 0:
            return pd.DataFrame()
        rows: list[list[str]] = []
        for line_no, row in enumerate(reader, start=2):
            if not row:
                continue
            if str(row[0]).strip().lower() == "stop":
                break
            if len(row) > n:
                tail = row[n:]
                nonempty = [c for c in tail if str(c).strip() != ""]
                if nonempty:
                    raise ValueError(
                        f"run_configs.csv line {line_no}: row has {len(row)} fields but header has {n}. "
                        f"Trailing non-empty values {nonempty!r} are invalid; remove extra columns/commas."
                    )
                row = row[:n]
            elif len(row) < n:
                row = row + [""] * (n - len(row))
            rows.append(row)
    df = pd.DataFrame(rows, columns=header)
    return df.replace("", np.nan)


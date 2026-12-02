"""Symmetric pair split variables built from corrforecast's per-stock Z columns.

The panel stores both sides (`<c>_i`, `<c>_j`, ordered by i < j); corrlib
builds symmetric pair functions itself (features_spec §3.2): |a_i − a_j| and
a_i · a_j for every characteristic, plus `same_sector`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SKIP = ("sector", "cap")       # sector codes are categorical (same_sector covers them); raw caps -> cap_rank


def pair_bases(columns) -> list[str]:
    cols = set(columns)
    out = []
    for c in columns:
        if c.endswith("_i") and c[:-2] + "_j" in cols and c[:-2] not in SKIP:
            out.append(c[:-2])
    return out


def split_var_names(columns) -> list[str]:
    names = ["same_sector"] if "same_sector" in set(columns) else []
    for b in pair_bases(columns):
        names += [f"{b}_absdiff", f"{b}_prod"]
    return names


def build_split_vars(Z: pd.DataFrame, names: list[str] | None = None) -> np.ndarray:
    """(n, q) matrix of split variables in the order of `split_var_names` (or `names`)."""
    names = names or split_var_names(list(Z.columns))
    cols = []
    for n in names:
        if n in Z.columns:
            cols.append(Z[n].to_numpy(np.float64))
        elif n.endswith("_absdiff"):
            b = n[: -len("_absdiff")]
            cols.append(np.abs(Z[f"{b}_i"].to_numpy(np.float64) - Z[f"{b}_j"].to_numpy(np.float64)))
        elif n.endswith("_prod"):
            b = n[: -len("_prod")]
            cols.append(Z[f"{b}_i"].to_numpy(np.float64) * Z[f"{b}_j"].to_numpy(np.float64))
        else:
            raise KeyError(f"unknown split variable {n!r}")
    return np.column_stack(cols) if cols else np.zeros((len(Z), 0))

"""Losses and metrics, always on the correlation scale and after assembly."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _aligned(pred: pd.Series, y: pd.Series, *others: pd.Series):
    keep = y.notna() & pred.notna()
    for o in others:
        keep &= o.notna()
    return keep


def frobenius_loss(pred: pd.Series, y: pd.Series) -> float:
    """Mean over days of ||Y_hat_t - Y_t||_F^2 over off-diagonal entries.

    Each pair appears twice in a symmetric matrix, hence the factor 2.
    """
    keep = _aligned(pred, y)
    err = 2.0 * (pred[keep] - y[keep]) ** 2
    return float(err.groupby(level="t").sum().mean())


def sse(pred: pd.Series, y: pd.Series, keep=None) -> float:
    if keep is None:
        keep = _aligned(pred, y)
    return float(2.0 * ((pred[keep] - y[keep]) ** 2).sum())


def relative_r2(pred: pd.Series, har: pd.Series, y: pd.Series) -> float:
    """1 - SSE_model / SSE_HAR on identical rows. > 0 means the model beats HAR."""
    keep = _aligned(pred, y, har)
    denom = sse(har, y, keep)
    return float(1.0 - sse(pred, y, keep) / denom) if denom > 0 else float("nan")


def report(pred: pd.Series, har: pd.Series, y: pd.Series, groups: dict[str, pd.Series | np.ndarray]) -> pd.DataFrame:
    """Relative R^2 broken down by each grouping (e.g. regime, pool, sector pair, fold)."""
    keep = _aligned(pred, y, har)
    rows = []
    for name, g in groups.items():
        g = pd.Series(np.asarray(g), index=pred.index)
        for val, idx in g[keep].groupby(g[keep]).groups.items():
            sm, sh = sse(pred[idx], y[idx], None), sse(har[idx], y[idx], None)
            rows.append({"grouping": name, "value": val, "n_rows": len(idx),
                         "sse_model": sm, "sse_har": sh,
                         "r2_rel": 1 - sm / sh if sh > 0 else np.nan})
    return pd.DataFrame(rows)

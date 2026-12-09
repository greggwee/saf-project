"""Losses and metrics, on the correlation scale and after PSD projection.

`value_weights`, `r2_oos` and `cross_stock_dm` reproduce
`corrforecast.evaluation.metrics` (value_weights, r2_oos, dm_test) so corrlib
needs no corrforecast import; tests check they agree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _keep(*series: pd.Series) -> pd.Series:
    keep = pd.Series(True, index=series[0].index)
    for s in series:
        keep &= np.isfinite(s.reindex(keep.index).to_numpy(float))
    return keep


def monthly_loss(pred: pd.Series, y: pd.Series, weights: pd.Series | None = None) -> pd.Series:
    """||Y_hat_t - Y_t||_F^2 over off-diagonal entries, per month t.

    Each pair appears twice in the symmetric matrix, hence the factor 2.
    With `weights`, each squared error is multiplied by the row's weight.
    """
    keep = _keep(pred, y)
    e = 2.0 * (pred[keep] - y[keep]) ** 2
    if weights is not None:
        e = e * weights[keep]
    return e.groupby(level="t").sum()


def frobenius_loss(pred: pd.Series, y: pd.Series) -> float:
    """Mean over target months of the squared off-diagonal Frobenius error."""
    return float(monthly_loss(pred, y).mean())


def relative_r2(pred: pd.Series, har: pd.Series, y: pd.Series, weights: pd.Series | None = None) -> float:
    """1 - SSE_model / SSE_HAR on identical rows (> 0: the model beats HAR)."""
    keep = _keep(pred, har, y)
    w = 1.0 if weights is None else weights[keep]
    sm = float((w * (pred[keep] - y[keep]) ** 2).sum())
    sh = float((w * (har[keep] - y[keep]) ** 2).sum())
    return 1.0 - sm / sh if sh > 0 else float("nan")


def value_weights(caps: pd.DataFrame, winsor_q: float = 0.90) -> pd.Series:
    """BLT eq. (5) weights from cap_i, cap_j (index (t, i, j)), normalised within each month.

    Caps are winsorised at the month's `winsor_q` quantile of the stocks' caps;
    a missing cap gets the month's median.
    """
    t = caps.index.get_level_values("t")
    i = caps.index.get_level_values("i")
    j = caps.index.get_level_values("j")
    long = pd.DataFrame({"month": np.concatenate([t, t]), "a": np.concatenate([i, j]),
                         "cap": np.concatenate([caps["cap_i"].to_numpy(float), caps["cap_j"].to_numpy(float)])})
    long = long.drop_duplicates(["month", "a"])
    cap_q = long.groupby("month")["cap"].quantile(winsor_q)
    cap_med = long.groupby("month")["cap"].median()
    tm = pd.Series(t)
    med, q = tm.map(cap_med).to_numpy(), tm.map(cap_q).to_numpy()
    ci = np.minimum(np.where(np.isnan(caps["cap_i"]), med, caps["cap_i"]), q)
    cj = np.minimum(np.where(np.isnan(caps["cap_j"]), med, caps["cap_j"]), q)
    w = pd.Series(ci * cj, index=caps.index)
    return w / w.groupby(level="t").transform("sum")


def r2_oos(y: np.ndarray, pred: np.ndarray, bench: np.ndarray, weights: np.ndarray | None = None) -> float:
    """BLT eqs. (4)-(5) on raw arrays (corrforecast's `r2_oos`)."""
    w = np.ones_like(y) if weights is None else weights
    return float(1.0 - np.sum(w * (y - pred) ** 2) / np.sum(w * (y - bench) ** 2))


def cross_stock_dm(pred_a: pd.Series, pred_b: pd.Series, y: pd.Series,
                   weights: pd.Series | None = None) -> float:
    """BLT eq. (6) cross-stock DM statistic (corrforecast's `dm_test`); > 0: a beats b.

    Per-stock averages of pair loss differentials, then a t-statistic across stocks.
    """
    keep = _keep(pred_a, pred_b, y)
    pred_a, pred_b, y = pred_a[keep], pred_b[keep], y[keep]
    if y.empty:
        return float("nan")
    weights = weights[keep] if weights is not None else None
    d = ((y - pred_b) ** 2 - (y - pred_a) ** 2).to_numpy(float)
    if weights is not None:
        n_t = pd.Series(1, index=y.index).groupby(level="t").transform("size").to_numpy()
        d = d * weights.to_numpy() * n_t
    i = y.index.get_level_values("i").to_numpy()
    j = y.index.get_level_values("j").to_numpy()
    long = pd.DataFrame({"k": np.concatenate([i, j]), "d": np.concatenate([d, d])})
    dk = long.groupby("k")["d"].mean().to_numpy()
    se = dk.std(ddof=1) / np.sqrt(len(dk))
    return float(dk.mean() / se) if se > 0 else float("nan")


def subperiod_labels(index: pd.MultiIndex, subperiods: list[tuple[int, int]]) -> pd.Series:
    """Label each row by the BLT sub-period (in target years) containing it."""
    ty = (pd.PeriodIndex(index.get_level_values("t"), freq="M") + 1).year
    out = pd.Series("other", index=index)
    for a, b in subperiods:
        out[(ty >= a) & (ty <= b)] = f"{a}-{b}"
    return out


def report(pred: pd.Series, har: pd.Series, y: pd.Series, groups: dict) -> pd.DataFrame:
    """Relative R² broken down by each grouping (regime, leaf, sector pair, window, sub-period)."""
    keep = _keep(pred, har, y)
    rows = []
    for name, g in groups.items():
        g = pd.Series(np.asarray(g), index=pred.index)[keep]
        for val, idx in g.groupby(g).groups.items():
            sm = float(2 * ((pred[idx] - y[idx]) ** 2).sum())
            sh = float(2 * ((har[idx] - y[idx]) ** 2).sum())
            rows.append({"grouping": name, "value": val, "n_rows": len(idx), "sse_model": sm,
                         "sse_har": sh, "r2_rel": 1 - sm / sh if sh > 0 else np.nan})
    return pd.DataFrame(rows)

"""Offline diagnostics of HMM regimes and input sets, per rolling window (no model search).

For each window and regime ("hmmK" or "hmmK:<set>", see `inputs.py`) the HMM is fitted on the
window's fitting days exactly as in the pipeline (`RegimeModel`, `fit_period`) and filtered
causally through the end of the test block. The rows describe how well the states are identified
and whether they survive the 12-month rule, before any expensive search is run:

- ``separation``: smallest gap between adjacent state means of the ordering column, in pooled
  state standard deviations, |μ_{s+1} − μ_s| / sqrt((σ_s² + σ_{s+1}²)/2) (model scale);
- ``uncertain_share``: share of fitting days whose largest filtered probability is below
  `confidence` (K = 2: p_stress in (1 − c, c));
- ``durations``: expected state durations 1/(1 − P_ss) in trading days, calm to stress;
- ``train_months``: train origin months per state (month-end state), ``min_train_months`` and
  ``falls_back`` (a state has fewer than `MIN_CLUSTER_MONTHS`, so the pipeline would drop a state);
- ``bic``, ``n_params``, ``n_obs`` and ``bic_per_obs`` (comparable across sets only for the same
  days; columns with missing values drop days);
- with an ``indicator`` (date-indexed 0/1 stress series): ``agreement`` = share of filtered days
  where "most stressed state" equals the indicator, and ``corr_indicator`` = correlation of the
  top-state probability with it, over the fitting and test days.
All timestamps are trading days (America/New_York dates). Nothing after a window's test block is read.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..inputs.windows import Window
from .clusters import MIN_CLUSTER_MONTHS
from .hmm import RegimeModel, fit_period, n_states_of


def separation(means: np.ndarray, sds: np.ndarray) -> float:
    """Smallest adjacent-state gap of sorted means, in pooled standard deviations (inf for one state)."""
    means, sds = np.asarray(means, float), np.asarray(sds, float)
    if len(means) < 2:
        return float("inf")
    gaps = np.diff(means) / np.sqrt((sds[:-1] ** 2 + sds[1:] ** 2) / 2.0)
    return float(np.min(np.abs(gaps)))


def window_diagnostics(M: pd.DataFrame, window: Window, regime: str, indicator: pd.Series | None = None,
                       confidence: float = 0.8) -> dict:
    """One row of diagnostics (module doc) for `regime` fitted in `window`."""
    K = n_states_of(regime)
    if K < 2:
        raise ValueError("diagnostics need an HMM regime (K >= 2)")
    start, end = fit_period(window)
    m = RegimeModel(regime).fit(M, start, end)
    last = (window.test[1] - 1).end_time
    pi = m.filter(M, end=last)
    fit_pi = pi[pi.index <= end]
    tab = m.month_table(M, window)
    train = tab[tab["block"] == "train"]
    counts = [int((train["state"] == s).sum()) for s in range(K)]
    test = tab[tab["block"] == "test"]
    row = {"window": window.window, "regime": regime, "K": K, "inputs": "+".join(m.columns),
           "separation": separation(m.means_, m.sds_),
           "uncertain_share": float((fit_pi.max(axis=1) < confidence).mean()),
           "durations": "/".join(f"{d:.1f}" for d in m.durations_),
           "min_duration": float(np.min(m.durations_)),
           "train_months": "/".join(map(str, counts)), "min_train_months": min(counts),
           "falls_back": min(counts) < MIN_CLUSTER_MONTHS,
           "test_share_top": float((test["state"] == K - 1).mean()) if len(test) else np.nan,
           "mu_first": "/".join(f"{v:.3g}" for v in m.means_),
           "bic": m.bic_, "n_params": m.n_params_, "n_obs": m.n_obs_, "bic_per_obs": m.bic_ / m.n_obs_,
           "agreement": np.nan, "corr_indicator": np.nan}
    if indicator is not None:
        ind = indicator.reindex(pi.index)
        ok = ind.notna().to_numpy()
        if ok.any():
            top = (np.argmax(pi.to_numpy(), axis=1) == K - 1)[ok]
            iv = ind.to_numpy(float)[ok]
            row["agreement"] = float((top == (iv > 0.5)).mean())
            p = pi.iloc[:, -1].to_numpy()[ok]
            if iv.std() > 0 and p.std() > 0:
                row["corr_indicator"] = float(np.corrcoef(p, iv)[0, 1])
    return row


def regime_diagnostics(M: pd.DataFrame, windows, regimes, indicator: pd.Series | None = None,
                       confidence: float = 0.8) -> pd.DataFrame:
    """`window_diagnostics` for every window x HMM regime ("off" is skipped). A regime whose input
    columns are not in `M` gets one row with ``error`` set instead of raising."""
    rows = []
    for w in windows:
        for r in regimes:
            if n_states_of(r) < 2:
                continue
            try:
                rows.append(window_diagnostics(M, w, r, indicator, confidence))
            except KeyError as e:
                rows.append({"window": w.window, "regime": r, "error": str(e)})
    return pd.DataFrame(rows)


def summarise_diagnostics(diag: pd.DataFrame) -> pd.DataFrame:
    """Per regime: windows, mean separation, mean uncertain share, median shortest duration,
    windows that fall back, mean BIC per observation, mean agreement with the indicator."""
    d = diag[diag["error"].isna()] if "error" in diag.columns else diag
    if d.empty:
        return pd.DataFrame()
    g = d.groupby("regime", sort=False)
    return pd.DataFrame({"windows": g["window"].count(), "separation": g["separation"].mean(),
                         "uncertain_share": g["uncertain_share"].mean(),
                         "median_min_duration": g["min_duration"].median(),
                         "windows_falling_back": g["falls_back"].sum().astype(int),
                         "bic_per_obs": g["bic_per_obs"].mean(), "agreement": g["agreement"].mean(),
                         "corr_indicator": g["corr_indicator"].mean()}).reset_index()


def quantile_indicator(M: pd.DataFrame, column: str, q: float = 0.9, start=None, end=None) -> pd.Series:
    """0/1 stress indicator: `column` above its q-quantile over the days in [start, end] (the
    threshold uses those days only; pass a window's fitting period to keep it causal)."""
    x = M[column]
    ref = x.loc[(x.index >= (start or x.index[0])) & (x.index <= (end or x.index[-1]))].dropna()
    return (x > ref.quantile(q)).astype(float).where(x.notna())

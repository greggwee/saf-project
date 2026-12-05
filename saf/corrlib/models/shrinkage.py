"""Benchmark: Ledoit–Wolf-style shrinkage of a rolling k-day sample correlation, tuned on validation.

    Ŷ_ij,t = (1 − δ) · ρ̂^(k)_ij,t + δ · ρ̄^(k)_t

ρ̂^(k) is the pair's realized correlation over the last k trading days up to month t's end and
ρ̄^(k)_t its cross-sectional mean over the month's pairs (the constant-correlation target of Ledoit
and Wolf, 2004). Unlike LW, δ is not the analytic optimum: (k, δ) are chosen on the validation
months by the same loss as every model, Σ_t ‖Ŷ_t − Y_t‖²_F, and then frozen for the test block.

Candidate windows: RC_d (k = 1), RC_w (k = 5) and RC_m (the month's sessions, about 21) from the
features, plus every SC_<k> column of the panel's benchmark inputs (`saf.sample_corr`, k = 10 … 252)
when present. Tuning scores unprojected forecasts (a convex mix of a correlation matrix and a
constant-correlation matrix is already a correlation matrix, so the projection hardly moves them);
the forecasts used for R² are projected like every other model's. A missing ρ̂ falls back to the
month's mean ρ̄. Never reads y when predicting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation.metrics import monthly_loss
from ..names import CLIP

#: k (trading days) of the RC features used as sample correlations.
RC_WINDOWS = {"RC_d": 1, "RC_w": 5, "RC_m": 21}
DELTAS = tuple(round(0.05 * i, 2) for i in range(21))


def candidates(X: pd.DataFrame, bench: pd.DataFrame | None = None) -> dict[int, pd.Series]:
    """k -> sample-correlation Series (index (t, i, j)) available for these rows, by increasing k.
    An SC_<k> column replaces an RC feature with the same k."""
    out = {k: X[c] for c, k in RC_WINDOWS.items() if c in X.columns}
    if bench is not None:
        for c in bench.columns:
            if c.startswith("SC_") and c[3:].isdigit() and bench[c].notna().any():
                out[int(c[3:])] = bench[c]
    return dict(sorted(out.items()))


def shrink(s: pd.Series, delta: float) -> pd.Series:
    """(1 − δ)·s + δ·(month mean of s); a missing value takes the month mean (0 if the month has none)."""
    s = s.astype(np.float64)
    target = s.groupby(level="t").transform("mean").fillna(0.0)
    s = s.fillna(target)
    return ((1.0 - delta) * s + delta * target).clip(-CLIP, CLIP).rename("pred")


class LWShrinkage:
    """`tune(X_val, y_val, bench_val)` picks (k, δ); `predict(X, bench)` forecasts any rows."""

    def __init__(self, deltas=DELTAS):
        self.deltas = tuple(deltas)

    def tune(self, X: pd.DataFrame, y: pd.Series, bench: pd.DataFrame | None = None) -> "LWShrinkage":
        rows = []
        for k, s in candidates(X, bench).items():
            for d in self.deltas:
                rows.append({"k": k, "delta": d, "loss": float(monthly_loss(shrink(s, d), y).sum())})
        if not rows:
            raise ValueError("no sample-correlation column (RC_d/RC_w/RC_m or SC_<k>) in the inputs")
        self.grid_ = pd.DataFrame(rows)
        best = self.grid_.loc[self.grid_["loss"].idxmin()]
        self.k_, self.delta_ = int(best["k"]), float(best["delta"])
        return self

    def predict(self, X: pd.DataFrame, bench: pd.DataFrame | None = None) -> pd.Series:
        s = candidates(X, bench).get(self.k_)
        if s is None:
            raise KeyError(f"the sample correlation with k = {self.k_} is not in these inputs")
        return shrink(s, self.delta_)

    def label(self) -> str:
        return f"LW(k={self.k_}, delta={self.delta_:g})"

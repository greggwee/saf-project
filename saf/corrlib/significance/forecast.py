"""Predictive-accuracy tests on monthly Frobenius losses (SPEC significance/).

Every test collapses each target month to one number (all pairs of a month
enter as one observation), uses a Newey–West variance with the bandwidth rule
and the Harvey–Leybourne–Newbold small-sample factor, and Student-t critical
values with T − 1 degrees of freedom.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .hac import long_run_variance, nw_bandwidth


@dataclass
class TestResult:
    stat: float
    p_value: float
    mean: float
    se: float
    T: int
    bandwidth: int

    def as_dict(self) -> dict:
        return asdict(self)


def _align(*series) -> list[np.ndarray]:
    if all(isinstance(s, pd.Series) for s in series):
        idx = series[0].index
        for s in series[1:]:
            idx = idx.intersection(s.index)
        return [s.loc[idx].to_numpy(float) for s in series]
    return [np.asarray(s, float) for s in series]


def _hac_t(x: np.ndarray) -> tuple[float, float, float, int]:
    """(stat, mean, se, L) for H0: E x = 0, with HAC se and the HLN factor (h = 1)."""
    T = len(x)
    L = nw_bandwidth(T)
    m = float(x.mean())
    v = long_run_variance(x, L)
    se = float(np.sqrt(max(v, 0.0) / T))
    if se == 0.0:
        return (0.0 if m == 0 else np.sign(m) * np.inf), m, se, L
    hln = np.sqrt((T - 1.0) / T)          # (T + 1 - 2h + h(h-1)/T) / T with h = 1
    return m / se * hln, m, se, L


def diebold_mariano(loss_model, loss_har) -> TestResult:
    """d_t = loss_model_t − loss_har_t; one-sided p-value for "model beats HAR" (E d < 0).

    Identical losses (d ≡ 0) give p = 1 (no rejection).
    """
    a, b = _align(loss_model, loss_har)
    d = a - b
    T = len(d)
    if np.all(d == 0):
        return TestResult(0.0, 1.0, 0.0, 0.0, T, nw_bandwidth(T))
    stat, m, se, L = _hac_t(d)
    return TestResult(float(stat), float(stats.t.cdf(stat, T - 1)), m, se, T, L)


def frobenius_gap(pred_small: pd.Series, pred_big: pd.Series) -> pd.Series:
    """‖Ŷ_small,t − Ŷ_big,t‖²_F per month (both triangles)."""
    return (2.0 * (pred_small - pred_big) ** 2).groupby(level="t").sum()


def clark_west(loss_small, loss_big, pred_small: pd.Series | None = None,
               pred_big: pd.Series | None = None, adj=None) -> TestResult:
    """Clark–West (2007) for nested pairs: f_t = loss_small − (loss_big − ‖Ŷ_small − Ŷ_big‖²_F).

    One-sided p-value for "the big model (component on) is better" (E f > 0).
    With identical forecasts (adj = 0) it equals Diebold–Mariano of big against small.
    """
    if adj is None:
        adj = frobenius_gap(pred_small, pred_big) if pred_small is not None else 0.0 * loss_small
    a, b, c = _align(loss_small, loss_big, adj)
    f = a - b + c
    T = len(f)
    if np.all(f == 0):
        return TestResult(0.0, 1.0, 0.0, 0.0, T, nw_bandwidth(T))
    stat, m, se, L = _hac_t(f)
    return TestResult(float(stat), float(stats.t.sf(stat, T - 1)), m, se, T, L)


def loss_se(loss_c, loss_best) -> float:
    """HAC standard error of the mean monthly loss differential (selection's 1-SE rule)."""
    a, b = _align(loss_c, loss_best)
    d = a - b
    if np.all(d == 0):
        return 0.0
    return float(np.sqrt(max(long_run_variance(d), 0.0) / len(d)))

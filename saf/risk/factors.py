"""Factor model of the universe and the simulator's true alpha (writeup eq. 1, 4; SPEC §1).

All returns are daily simple excess returns in decimal, as numpy arrays with one row per
trading day and one column per asset (or factor).
"""
from __future__ import annotations

import numpy as np


def estimate_loadings(returns: np.ndarray, factors: np.ndarray,
                      intercept: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Per-asset OLS of eq. 1, R_i = a_i + beta_i' f + e_i, on the rows given.

    returns: (T, N) asset excess returns; factors: (T, K) factor returns, same rows.
    The caller passes only rows known at the forecast origin (trailing window ending at t).
    Returns (loadings B (N, K), intercepts a (N,)); a is zeros when intercept=False.
    """
    r = np.asarray(returns, float)
    f = np.asarray(factors, float)
    if r.ndim != 2 or f.ndim != 2 or len(r) != len(f):
        raise ValueError("returns and factors need the same rows, shapes (T, N) and (T, K)")
    n_par = f.shape[1] + int(intercept)
    if len(r) <= n_par:
        raise ValueError(f"need more than {n_par} rows to estimate loadings, got {len(r)}")
    if not (np.isfinite(r).all() and np.isfinite(f).all()):
        raise ValueError("returns and factors must be finite")
    x = np.column_stack([np.ones(len(f)), f]) if intercept else f
    coef, *_ = np.linalg.lstsq(x, r, rcond=None)
    if intercept:
        return coef[1:].T.copy(), coef[0].copy()
    return coef.T.copy(), np.zeros(r.shape[1])


def estimate_loadings_panel(returns: np.ndarray, factors: np.ndarray,
                            intercept: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """estimate_loadings for a panel with gaps: assets with any NaN in the window get NaN loadings.

    returns: (T, N) with NaN where an asset has no return (not listed yet, delisted); factors:
    (T, K), finite. Returns (B (N, K), intercepts (N,)), NaN rows for incomplete assets. For a panel
    without gaps the result equals estimate_loadings.
    """
    r = np.asarray(returns, float)
    f = np.asarray(factors, float)
    out = np.full((r.shape[1], f.shape[1]), np.nan)
    icpt = np.full(r.shape[1], np.nan)
    full = np.isfinite(r).all(axis=0)
    if full.any():
        out[full], icpt[full] = estimate_loadings(r[:, full], f, intercept)
    return out, icpt


def residual_returns(returns: np.ndarray, factors: np.ndarray, loadings: np.ndarray) -> np.ndarray:
    """Factor-neutral returns R - f B' (rows as in `returns`), same shape as `returns`."""
    r = np.asarray(returns, float)
    f = np.asarray(factors, float)
    return r - f @ np.asarray(loadings, float).T


def true_alpha(next_returns: np.ndarray, next_factors: np.ndarray, loadings: np.ndarray) -> np.ndarray:
    """Eq. 4: alpha_true_{t,i} = R_{i,t+1} - beta_i' f_{t+1}, the next day's residual return.

    next_returns: (N,) returns over t -> t+1; next_factors: (K,) factor returns, same day.
    Only the simulator may call this: it reads data from after the forecast origin.
    """
    return np.asarray(next_returns, float) - np.asarray(loadings, float) @ np.asarray(next_factors, float)

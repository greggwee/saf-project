"""HAC building blocks: Newey–West bandwidth rule, Bartlett long-run variance, Driscoll–Kraay."""
from __future__ import annotations

import numpy as np


def nw_bandwidth(T: int) -> int:
    """⌊4 (T/100)^{2/9}⌋, at least 1."""
    return max(1, int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0))))


def bartlett_weights(L: int) -> np.ndarray:
    return 1.0 - np.arange(L + 1) / (L + 1.0)


def long_run_variance(x: np.ndarray, L: int | None = None) -> float:
    """Bartlett-kernel long-run variance of a (demeaned) scalar series."""
    x = np.asarray(x, float)
    T = len(x)
    L = nw_bandwidth(T) if L is None else L
    e = x - x.mean()
    w = bartlett_weights(min(L, T - 1))
    s = e @ e / T
    for l in range(1, len(w)):
        s += 2 * w[l] * (e[l:] @ e[:-l]) / T
    return float(s)


def hac_meat(h: np.ndarray, L: int) -> np.ndarray:
    """Σ_{|l|<=L} w_l Γ_l with Γ_l = Σ_t h_t h_{t-l}ᵀ (no 1/T), as statsmodels' S_hac_simple."""
    h = np.atleast_2d(np.asarray(h, float))
    w = bartlett_weights(L)
    S = w[0] * h.T @ h
    for l in range(1, min(L, len(h) - 1) + 1):
        G = h[l:].T @ h[:-l]
        S += w[l] * (G + G.T)
    return S


def driscoll_kraay(J: np.ndarray, e: np.ndarray, month: np.ndarray, L: int | None = None,
                   bread: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Driscoll–Kraay covariance of (N)LS coefficients: B⁻¹ S B⁻¹.

    J: (n, k) Jacobian of the fitted values (the regressors for OLS); e: residuals;
    month: time code per row. Scores J·e are summed over all rows of each month,
    then Newey–West (Bartlett, bandwidth rule) is applied over months. No
    small-sample correction (matches statsmodels `hac-groupsum`, use_correction=False).
    Returns (covariance, T).
    """
    codes, inv = np.unique(month, return_inverse=True)
    T = len(codes)
    k = J.shape[1]
    H = np.zeros((T, k))
    np.add.at(H, inv, J * e[:, None])
    L = nw_bandwidth(T) if L is None else L
    S = hac_meat(H, L)
    B = J.T @ J if bread is None else bread
    Bi = np.linalg.pinv(B)
    return Bi @ S @ Bi, T

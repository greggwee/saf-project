"""Pre-averaging estimators, building blocks of BMN (2019) (docs/denoising_spec.md §4.2).

* PRV — pre-averaged realized variance (Jacod, Li, Mykland, Podolskij & Vetter 2009)
* MRC — modulated realized covariance (Christensen, Kinnebrock & Podolskij 2010)

With weight function g(x) = min(x, 1-x), window k_n = max(3, ceil(theta sqrt(n))),
theta_eff = k_n / sqrt(n) and pre-averaged returns ``Ybar_i = sum_{j=1}^{k_n-1} g(j/k_n) r_{i+j}``:

    MRC = n/(n-k_n+2) * 1/(psi2 k_n) * sum_i Ybar_i Ybar_i' - psi1/(theta_eff^2 psi2) * Omega_hat
    Omega_hat = -1/(2(n-1)) * sum_t (r_t r_{t+1}' + r_{t+1} r_t')         (noise covariance)

PRV is the diagonal of MRC.  ``psi1, psi2`` are the finite-k_n versions
``psi1 = k_n sum_{i=1}^{k_n} (g(i/k_n) - g((i-1)/k_n))^2``,
``psi2 = (1/k_n) sum_{i=1}^{k_n-1} g(i/k_n)^2``.  Omega_hat uses first-order
autocovariances, which contain no efficient-price variance; the textbook correction
``sum r r' / (2n)`` does, and cancels the whole estimate when k_n is small.
"""

from __future__ import annotations

import numpy as np


def g_triangle(x: np.ndarray) -> np.ndarray:
    return np.minimum(x, 1.0 - x)


def preaverage_weights(k_n: int) -> tuple[np.ndarray, float, float]:
    j = np.arange(1, k_n) / k_n
    w = g_triangle(j)
    grid = g_triangle(np.arange(0, k_n + 1) / k_n)
    psi1 = k_n * float(np.sum(np.diff(grid) ** 2))
    psi2 = float(np.sum(w**2)) / k_n
    return w, psi1, psi2


def window_length(n: int, theta: float) -> int:
    """Pre-averaging window ``k_n = max(3, ceil(theta sqrt(n)))``."""
    return max(3, int(np.ceil(theta * np.sqrt(n))))


def noise_cov(x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    """``Omega_hat = -1/(2(n-1)) sum_t (x_t y_{t+1}' + x_{t+1} y_t')`` (columns of x by columns of y)."""
    y = x if y is None else y
    n = x.shape[0]
    return -(x[:-1].T @ y[1:] + x[1:].T @ y[:-1]) / (2.0 * (n - 1))


def preaveraged_returns(r: np.ndarray, k_n: int) -> np.ndarray:
    """``Ybar_i = sum_{j=1}^{k_n-1} g(j/k_n) r_{i+j-1}`` for ``i = 0..n-k_n+1`` (rows)."""
    w, _, _ = preaverage_weights(k_n)
    n = r.shape[0]
    m = n - k_n + 2
    if m <= 0:
        raise ValueError(f"too few returns ({n}) for pre-averaging window {k_n}")
    # sliding-window weighted sum via cumulative sums of shifted copies (k_n is small, O(n k_n))
    out = np.zeros((m, r.shape[1]))
    for j, wj in enumerate(w):
        out += wj * r[j : j + m]
    return out


def _bias_factor(n: int, theta: float) -> tuple[int, float, float]:
    """``(k_n, scale of sum Ybar Ybar', factor of Omega_hat)``."""
    k_n = window_length(n, theta)
    _, psi1, psi2 = preaverage_weights(k_n)
    theta_eff = k_n / np.sqrt(n)
    return k_n, (n / (n - k_n + 2)) / (psi2 * k_n), psi1 / (theta_eff**2 * psi2)


def mrc(r: np.ndarray, theta: float = 1.0 / 3.0, bias_correct: bool = True) -> np.ndarray:
    """Modulated realized covariance of synchronised returns ``r`` (n x p)."""
    k_n, c, b = _bias_factor(r.shape[0], theta)
    yb = preaveraged_returns(r, k_n)
    est = c * (yb.T @ yb)
    if bias_correct:
        est -= b * noise_cov(r)
    return est


def mrc_cross(
    r: np.ndarray, f: np.ndarray, theta: float = 1.0 / 3.0, bias_correct: bool = True
) -> np.ndarray:
    """Cross block ``MRC(r_i, f_k)`` (p x K) without forming the full (p+K)^2 matrix."""
    k_n, c, b = _bias_factor(r.shape[0], theta)
    est = c * (preaveraged_returns(r, k_n).T @ preaveraged_returns(f, k_n))
    if bias_correct:
        est -= b * noise_cov(r, f)
    return est


def prv(r: np.ndarray, theta: float = 1.0 / 3.0, bias_correct: bool = True) -> np.ndarray:
    """Pre-averaged realized variance of each column of ``r`` (vector of length p)."""
    k_n, c, b = _bias_factor(r.shape[0], theta)
    est = c * np.sum(preaveraged_returns(r, k_n) ** 2, axis=0)
    if bias_correct:
        n = r.shape[0]
        est -= b * (-np.sum(r[:-1] * r[1:], axis=0) / (n - 1))
    return est

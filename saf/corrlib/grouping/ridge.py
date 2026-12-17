"""Ridge from sufficient statistics (XᵀWX, XᵀWy, yᵀWy): the split-search workhorse."""
from __future__ import annotations

import numpy as np


def suff_stats(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None):
    """(A, b, yy, n) = (XᵀWX, XᵀWy, yᵀWy, Σw)."""
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    Xw = X * w[:, None]
    return X.T @ Xw, Xw.T @ y, float(np.dot(w * y, y)), float(w.sum())


def ridge_solve(A: np.ndarray, b: np.ndarray, alpha: float, penalize_intercept: bool = True) -> np.ndarray:
    """argmin_θ θᵀAθ − 2bᵀθ + alpha ||θ||² (column 0 unpenalized if penalize_intercept=False)."""
    reg = alpha * np.eye(A.shape[0])
    if not penalize_intercept:
        reg[0, 0] = 0.0
    return np.linalg.solve(A + reg, b)


def ridge_loss(A: np.ndarray, b: np.ndarray, yy: float, alpha: float) -> tuple[float, np.ndarray]:
    """Penalized SSE at the ridge solution (intercept unpenalized): yy − bᵀθ*."""
    reg = alpha * np.eye(A.shape[0]); reg[0, 0] = 1e-10 * max(A[0, 0], 1.0)
    th = np.linalg.solve(A + reg, b)
    return float(yy - b @ th), th


def sse(theta: np.ndarray, A: np.ndarray, b: np.ndarray, yy: float) -> float:
    """Σ w (y − Xθ)² from sufficient statistics."""
    return float(yy - 2.0 * theta @ b + theta @ A @ theta)


def soft_threshold(x: float, t: float) -> float:
    """S(x, t) = sign(x) · max(|x| − t, 0)."""
    return float(np.sign(x) * max(abs(x) - t, 0.0))


def penalized_value(theta, A, b, yy, N, center, mu_var, lam, rho) -> float:
    """SSE + 2N·P of one leaf from its sufficient statistics (A, b, yy) = (FᵀWF, FᵀWy, yᵀWy):

        yy − 2bᵀθ + θᵀAθ + μ‖θ − c‖² + N·λ(1−ρ)‖θ[1:]‖² + 2N·λρ‖θ[1:]‖₁

    with μ = `mu_var` (= 2N·λ_var / L′ in the tree) and c = `center`. This is 2N times the leaf's share
    of the state objective (1/2N) Σ w (y − Fθ)² + P(λ; θ) (nls.py), the other leaves held fixed.
    The intercept (column 0) is in the variance term and not in the elastic net.
    """
    theta = np.asarray(theta, float)
    beta = theta[1:]
    out = yy - 2.0 * theta @ b + theta @ A @ theta
    if mu_var:
        d = theta - np.asarray(center, float)
        out += mu_var * float(d @ d)
    if lam:
        out += N * lam * ((1.0 - rho) * float(beta @ beta) + 2.0 * rho * float(np.abs(beta).sum()))
    return float(out)


def penalized_fit(A, b, yy, N, center=None, mu_var=0.0, lam=0.0, rho=0.0, theta0=None,
                  sweeps: int = 50, tol: float = 1e-8) -> tuple[float, np.ndarray]:
    """argmin and minimum of `penalized_value` over θ (p,): ridge-to-centre plus elastic net.

    ρ = 0 (or λ = 0): closed form θ = (A + μI + Nλ·J)⁻¹ (b + μc), J = I without the intercept.
    ρ > 0: coordinate descent on the Gram matrix, warm-started at `theta0`,
        θ_j = S(b_j − Σ_{k≠j} A_jk θ_k + μ c_j, Nλρ·[j>0]) / (A_jj + μ + Nλ(1−ρ)·[j>0]),
    until the largest coordinate change is below `tol` (relative to max |θ|) or `sweeps` passes.
    A tiny ridge (1e-10 · max(A_00, 1)) keeps the solve defined when μ = λ = 0 (as `ridge_loss`).
    Returns (value, θ).
    """
    A = np.asarray(A, float); b = np.asarray(b, float)
    p = len(b)
    c = np.zeros(p) if center is None else np.asarray(center, float)
    pen = np.full(p, N * lam); pen[0] = 0.0
    l1 = pen * rho
    l2 = pen * (1.0 - rho)
    eps = 1e-10 * max(A[0, 0], 1.0)
    if not lam or rho == 0:
        th = np.linalg.solve(A + np.diag(mu_var + l2 + eps), b + mu_var * c)
        return penalized_value(th, A, b, yy, N, c, mu_var, lam, rho), th
    th = np.zeros(p) if theta0 is None else np.array(theta0, float)
    den = np.diag(A) + mu_var + l2 + eps
    r = b + mu_var * c - A @ th + np.diag(A) * th          # b_j − Σ_{k≠j} A_jk θ_k + μc_j
    for _ in range(sweeps):
        delta = 0.0
        for j in range(p):
            new = soft_threshold(r[j], l1[j]) / den[j]
            step = new - th[j]
            if step:
                r -= A[:, j] * step
                r[j] += A[j, j] * step
                th[j] = new
                delta = max(delta, abs(step))
        if delta <= tol * max(np.abs(th).max(), 1.0):
            break
    return penalized_value(th, A, b, yy, N, c, mu_var, lam, rho), th

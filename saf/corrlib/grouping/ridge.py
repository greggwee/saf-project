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

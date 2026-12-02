"""P(λ; θ) over the leaf coefficients of one state (SPEC penalty/).

P = λ_var · (1/L) Σ_l ||θ_l − θ̄||²  +  Σ_l λ_l (ρ_l ||θ_l||₁ + (1 − ρ_l)/2 ||θ_l||²)

θ̄ = Σ_l w_l θ_l with w_l = n_l / Σ n_k (n_l = leaf l's training rows, or
weighted rows under soft clusters). The intercept (column 0) is excluded from
the elastic net and included in the variance term.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def size_weights(n_l) -> np.ndarray:
    n = np.asarray(n_l, dtype=float)
    return n / n.sum()


def theta_bar(theta: np.ndarray, n_l) -> np.ndarray:
    """Leaf-size-weighted centre of the leaf coefficients (L, p) -> (p,)."""
    return size_weights(n_l) @ np.asarray(theta)


def cross_leaf_variance(theta: np.ndarray, n_l) -> float:
    """(1/L) Σ_l ||θ_l − θ̄||² with the size-weighted θ̄ (unweighted average over leaves)."""
    theta = np.asarray(theta, float)
    d = theta - theta_bar(theta, n_l)
    return float((d ** 2).sum() / theta.shape[0])


def variance_matrix(n_l) -> np.ndarray:
    """Q (L×L) with Var̂(θ) = tr(θᵀ Q θ): Q = DᵀD / L, D = I − 1 wᵀ."""
    w = size_weights(n_l)
    L = len(w)
    D = np.eye(L) - np.outer(np.ones(L), w)
    return D.T @ D / L


@dataclass
class Penalty:
    """λ_var plus per-leaf (λ_l, ρ_l). Scalars are broadcast to every leaf."""

    lam_var: float = 0.0
    lam: float | np.ndarray = 0.0
    rho: float | np.ndarray = 0.5

    def per_leaf(self, L: int) -> tuple[np.ndarray, np.ndarray]:
        lam = np.broadcast_to(np.asarray(self.lam, float), (L,)).copy()
        rho = np.broadcast_to(np.asarray(self.rho, float), (L,)).copy()
        return lam, rho

    def value(self, theta: np.ndarray, n_l) -> float:
        theta = np.asarray(theta, float)
        L = theta.shape[0]
        lam, rho = self.per_leaf(L)
        b = theta[:, 1:]
        enet = lam * (rho * np.abs(b).sum(1) + (1 - rho) / 2 * (b ** 2).sum(1))
        var = self.lam_var * cross_leaf_variance(theta, n_l) if L > 1 and self.lam_var else 0.0
        return float(var + enet.sum())


__all__ = ["Penalty", "cross_leaf_variance", "size_weights", "theta_bar", "variance_matrix"]

"""Ways of sharing information across pools.

augmented     theta_l = theta_global + delta_state + delta_node + ... + delta_leaf,
              fitted in one penalized regression on a block design.
credibility   y_hat = a_l f_l + (1 - a_l) f_parent, a_l = n_days / (n_days + kappa).
residual_boost  tree models fitted level by level on the parent's predictions
              (implemented in models.GBTModel).
soft          states blended by pi-tilde (implemented in the regime-aware models).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

MODES = ("augmented", "credibility", "residual_boost", "soft")


def level_scale(level: str, path: list[str], multipliers: tuple[float, float, float]) -> float:
    """Column scale for a level's block. Dividing columns by m raises that
    level's penalty by m^2 relative to the global block."""
    m_state, m_node, m_leaf = multipliers
    if level == "global":
        return 1.0
    if "/" not in level:
        return 1.0 / m_state
    return 1.0 / (m_leaf if level == path[-1] else m_node)


def block_index(paths: dict[str, list[str]]) -> dict[str, int]:
    idx: dict[str, int] = {}
    for p in paths.values():
        for lvl in p:
            idx.setdefault(lvl, len(idx))
    return idx


def augmented_design(F: np.ndarray, labels: np.ndarray, paths: dict[str, list[str]],
                     blocks: dict[str, int], multipliers) -> sp.csr_matrix:
    """Sparse block design: each row carries its features in the block of every
    level on its path, scaled by that level's multiplier."""
    n, p = F.shape
    r_all, c_all, v_all = [], [], []
    for lab in np.unique(labels):
        r = np.flatnonzero(labels == lab)
        path = paths[lab]
        for lvl in path:
            s = level_scale(lvl, path, multipliers)
            b = blocks[lvl]
            r_all.append(np.repeat(r, p))
            c_all.append(np.tile(np.arange(b * p, (b + 1) * p), len(r)))
            v_all.append((F[r] * s).ravel())
    rows = np.concatenate(r_all); cols = np.concatenate(c_all); vals = np.concatenate(v_all)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, len(blocks) * p))


def group_lasso(D, y: np.ndarray, groups: list[np.ndarray], alpha: float, ridge: float = 1e-6,
                n_iter: int = 500, tol: float = 1e-7) -> np.ndarray:
    """min 1/(2n)||y - D b||^2 + alpha * sum_g ||b_g||_2 + ridge/2 ||b||^2 (FISTA).

    Columns not in any group are only ridge-penalized.
    """
    n, k = D.shape
    v = np.random.default_rng(0).normal(size=k)
    for _ in range(50):                       # power iteration for the Lipschitz constant
        v = D.T @ (D @ v) / n
        v /= np.linalg.norm(v) + 1e-300
    L = float(v @ (D.T @ (D @ v)) / n) + ridge
    beta = np.zeros(k); z = beta.copy(); tk = 1.0
    for _ in range(n_iter):
        grad = D.T @ (D @ z - y) / n + ridge * z
        b = z - grad / L
        for g in groups:
            nrm = np.linalg.norm(b[g])
            b[g] *= max(0.0, 1.0 - alpha / (L * nrm)) if nrm > 0 else 0.0
        tk1 = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
        z = b + (tk - 1) / tk1 * (b - beta)
        if np.linalg.norm(b - beta) <= tol * max(1.0, np.linalg.norm(beta)):
            beta = b
            break
        beta, tk = b, tk1
    return beta


def credibility_weight(n_days: float, kappa: float) -> float:
    return n_days / (n_days + kappa)

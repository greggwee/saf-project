"""Pair predictions -> valid n x n correlation matrices."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .inputs import CLIP


def to_matrix(pred_t: pd.Series, target_space: str = "raw"):
    """Build one day's matrix from pair predictions indexed by (i, j).

    If target_space == 'fisher_z' the values are mapped back with tanh. Values
    are clipped to [-0.999, 0.999], mirrored, and the diagonal is set to 1.
    Pairs absent on the day are filled with the mean prediction.
    Returns (assets, matrix).
    """
    v = pred_t.to_numpy(dtype=float)
    if target_space == "fisher_z":
        v = np.tanh(v)
    v = np.clip(v, -CLIP, CLIP)
    i = pred_t.index.get_level_values(-2).to_numpy()
    j = pred_t.index.get_level_values(-1).to_numpy()
    assets = np.unique(np.concatenate([i, j]))
    pos = {a: k for k, a in enumerate(assets)}
    n = len(assets)
    fill = float(v.mean()) if len(v) else 0.0
    A = np.full((n, n), fill)
    ii = np.fromiter((pos[a] for a in i), int, len(i))
    jj = np.fromiter((pos[a] for a in j), int, len(j))
    A[ii, jj] = v
    A[jj, ii] = v
    np.fill_diagonal(A, 1.0)
    return assets, A


def _proj_psd(A: np.ndarray, floor: float = 0.0) -> np.ndarray:
    w, V = np.linalg.eigh((A + A.T) / 2)
    return (V * np.maximum(w, floor)) @ V.T


def nearest_correlation(A: np.ndarray, eig_floor: float = 1e-6, max_iter: int = 20,
                        tol: float = 1e-6) -> np.ndarray:
    """Nearest correlation matrix (Higham 2002, alternating projections with
    Dykstra's correction), followed by an eigenvalue-floor repair that
    guarantees: symmetric, unit diagonal, min eigenvalue >= eig_floor."""
    A = (np.asarray(A, float) + np.asarray(A, float).T) / 2
    np.fill_diagonal(A, 1.0)
    if np.linalg.eigvalsh(A)[0] >= eig_floor:
        return A
    Y, dS = A.copy(), np.zeros_like(A)
    for _ in range(max_iter):
        R = Y - dS
        X = _proj_psd(R)
        dS = X - R
        Y_new = X.copy()
        np.fill_diagonal(Y_new, 1.0)
        done = np.linalg.norm(Y_new - Y) <= tol * max(1.0, np.linalg.norm(Y))
        Y = Y_new
        if done:
            break
    floor = eig_floor
    for _ in range(10):
        if np.linalg.eigvalsh(Y)[0] >= eig_floor:
            break
        floor *= 2 if floor > 0 else 1
        Y = _proj_psd(Y, floor * 2)
        d = np.sqrt(np.diag(Y))
        Y = Y / np.outer(d, d)
        Y = (Y + Y.T) / 2
        np.fill_diagonal(Y, 1.0)
    return Y


def project_predictions(pred: pd.Series, target_space: str = "raw", eig_floor: float = 1e-6,
                        chunk_days: int = 50) -> pd.Series:
    """Assemble and project every day's matrix, then read the pair values back.

    Returns a Series on the correlation scale with the same index as `pred`.
    Days are processed in chunks so memory stays bounded.
    """
    out = np.empty(len(pred))
    t = pred.index.get_level_values("t").to_numpy()
    days = np.unique(t)
    pos = np.arange(len(pred))
    for c in range(0, len(days), chunk_days):
        block = np.isin(t, days[c:c + chunk_days])
        sub = pred[block]
        sub_pos = pos[block]
        sub_t = t[block]
        for d in np.unique(sub_t):
            m = sub_t == d
            p = sub[m].droplevel("t")
            assets, A = to_matrix(p, target_space)
            C = nearest_correlation(A, eig_floor)
            k = {a: n for n, a in enumerate(assets)}
            ii = [k[a] for a in p.index.get_level_values("i")]
            jj = [k[a] for a in p.index.get_level_values("j")]
            out[sub_pos[m]] = C[ii, jj]
    return pd.Series(out, index=pred.index, name="pred")


def matrices(pred: pd.Series, target_space: str = "raw", eig_floor: float = 1e-6) -> dict:
    """dict[t] -> (assets, valid correlation matrix)."""
    res = {}
    for d, sub in pred.groupby(level="t", sort=True):
        assets, A = to_matrix(sub.droplevel("t"), target_space)
        res[d] = (assets, nearest_correlation(A, eig_floor))
    return res

"""Pair predictions -> valid n x n correlation matrices (SPEC assembly/)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..names import CLIP


def to_matrix(pred_t: pd.Series):
    """One month's matrix from pair predictions indexed by (..., i, j).

    Clips to [-0.999, 0.999], fills the upper triangle, mirrors it and sets the
    diagonal to 1. Pairs absent in the month (unbalanced panels) get the month's
    mean prediction. Returns (assets, matrix).
    """
    v = np.clip(pred_t.to_numpy(dtype=float), -CLIP, CLIP)
    i = pred_t.index.get_level_values(-2).to_numpy()
    j = pred_t.index.get_level_values(-1).to_numpy()
    assets = np.unique(np.concatenate([i, j]))
    ii, jj = np.searchsorted(assets, i), np.searchsorted(assets, j)
    n = len(assets)
    A = np.full((n, n), float(v.mean()) if len(v) else 0.0)
    A[ii, jj] = v
    A[jj, ii] = v
    np.fill_diagonal(A, 1.0)
    return assets, A


def _proj_psd(A: np.ndarray, floor: float = 0.0) -> np.ndarray:
    w, V = np.linalg.eigh((A + A.T) / 2)
    return (V * np.maximum(w, floor)) @ V.T


def nearest_correlation(A: np.ndarray, eig_floor: float = 1e-6, max_iter: int = 20,
                        tol: float = 1e-6) -> np.ndarray:
    """Nearest correlation matrix: Higham (2002) alternating projections with
    Dykstra's correction, then an eigenvalue-floor repair. The result is
    symmetric, has unit diagonal and minimum eigenvalue >= eig_floor."""
    A = (np.asarray(A, float) + np.asarray(A, float).T) / 2
    np.fill_diagonal(A, 1.0)
    if np.linalg.eigvalsh(A)[0] >= eig_floor:
        return A
    Y, dS = A.copy(), np.zeros_like(A)
    for _ in range(max_iter):
        R = Y - dS
        Xp = _proj_psd(R)
        dS = Xp - R
        Y_new = Xp.copy()
        np.fill_diagonal(Y_new, 1.0)
        done = np.linalg.norm(Y_new - Y) <= tol * max(1.0, np.linalg.norm(Y))
        Y = Y_new
        if done:
            break
    floor = eig_floor
    for _ in range(20):
        if np.linalg.eigvalsh(Y)[0] >= eig_floor:
            break
        Y = _proj_psd(Y, 2 * floor)
        d = np.sqrt(np.diag(Y))
        Y = Y / np.outer(d, d)
        Y = (Y + Y.T) / 2
        np.fill_diagonal(Y, 1.0)
        floor *= 2
    return Y


def project_predictions(pred: pd.Series, eig_floor: float = 1e-6, chunk_months: int = 12) -> pd.Series:
    """Assemble and project every month's matrix, then read the pair values back.

    Months are processed in chunks so memory stays bounded by one chunk.
    Returns a Series with the same index as `pred` (correlation scale).
    """
    out = np.empty(len(pred))
    t = pred.index.get_level_values("t")
    codes, months = pd.factorize(t, sort=True)
    for c in range(0, len(months), chunk_months):
        for m in range(c, min(c + chunk_months, len(months))):
            pos = np.flatnonzero(codes == m)
            p = pred.iloc[pos].droplevel("t")
            assets, A = to_matrix(p)
            C = nearest_correlation(A, eig_floor)
            ii = np.searchsorted(assets, p.index.get_level_values("i").to_numpy())
            jj = np.searchsorted(assets, p.index.get_level_values("j").to_numpy())
            out[pos] = C[ii, jj]
    return pd.Series(out, index=pred.index, name=pred.name or "pred")


def matrices(pred: pd.Series, eig_floor: float = 1e-6) -> dict:
    """dict[t] -> (assets, valid correlation matrix)."""
    return {t: (lambda a: (a[0], nearest_correlation(a[1], eig_floor)))(to_matrix(s.droplevel("t")))
            for t, s in pred.groupby(level="t", sort=True)}


__all__ = ["to_matrix", "nearest_correlation", "project_predictions", "matrices"]

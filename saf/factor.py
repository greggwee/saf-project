"""Factor-driven realized correlations FRC (Bollerslev, Li & Tang 2026, appendix A.2).

With L the N x K loading matrix of month t (Set 1 characteristics, rank-mapped except beta) and
P = L (L'L)^+ L' the projection on the column space of L, the factor-driven covariance of horizon
h has off-diagonal (P RCov^h P)_ij and diagonal RCov^h_ii; FRC^h is that matrix as a correlation.
"""
import numpy as np


def projection(L):
    """N x N projection matrix on the columns of ``L`` (N x K), via least squares (pinv-stable)."""
    L = np.asarray(L, dtype=np.float64)
    B = np.linalg.lstsq(L, np.eye(L.shape[0]), rcond=None)[0]      # (L'L)^+ L'
    return L @ B


def factor_correlation(cov, L, valid):
    """FRC for one horizon.

    ``cov``: N x N RCov^h (NaN where a pair has no common day); ``L``: N x K loadings;
    ``valid``: (N,) bool, stocks with a valid RCov^h row (positive own variance). Rows of invalid
    stocks are dropped from L; remaining NaN pair entries are set to 0 before the projection.
    Returns (FRC N x N with NaN rows/cols for invalid stocks, number of NaN entries filled).
    """
    N = cov.shape[0]
    out = np.full((N, N), np.nan)
    idx = np.flatnonzero(valid)
    if len(idx) < 2:
        return out, 0
    C = cov[np.ix_(idx, idx)]
    n_fill = int(np.isnan(C).sum())
    C = np.nan_to_num(C, nan=0.0)
    P = projection(np.asarray(L)[idx])
    F = P @ C @ P
    d = np.diag(C).copy()
    np.fill_diagonal(F, d)
    with np.errstate(invalid="ignore", divide="ignore"):
        R = F / np.sqrt(np.outer(d, d))
    out[np.ix_(idx, idx)] = np.clip(R, -1.0, 1.0)
    return out, n_fill

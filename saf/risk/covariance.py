"""Covariance from a monthly correlation forecast and monthly vols (writeup §5, eq. 18; SPEC §4).

Sigma_month = D C D with D = diag(sigma_month), Sigma_daily = Sigma_month / 21. Correlations do not
scale with the horizon; only vols scale with sqrt(time). C is a slow, forward-looking monthly
correlation forecast (e.g. corrlib's) supplied by a correlation provider.
"""
from __future__ import annotations

from typing import Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

from .constants import DAYS_PER_MONTH


def check_correlation(c: np.ndarray, tol: float = 1e-8, repair: bool = False) -> np.ndarray:
    """Return C as a float array after checking it is a valid correlation matrix.

    Valid: square, finite, symmetric (to tol), unit diagonal (to tol), min eigenvalue >= -tol.
    repair=True floors eigenvalues and rescales the diagonal (saf.evaluation.gmv) instead of
    raising on a non-PSD matrix; other defects always raise.
    """
    c = np.asarray(c, float)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or not np.isfinite(c).all():
        raise ValueError("correlation must be a finite square matrix")
    if np.abs(c - c.T).max() > tol:
        raise ValueError("correlation must be symmetric")
    if np.abs(np.diag(c) - 1).max() > tol:
        raise ValueError("correlation must have a unit diagonal")
    c = (c + c.T) / 2
    if np.linalg.eigvalsh(c)[0] < -tol:
        if not repair:
            raise ValueError("correlation is not positive semi-definite (pass repair=True to fix)")
        from saf.evaluation.gmv import repair_correlation
        c, _ = repair_correlation(c)
    return c


def floor_eigenvalues(corr: np.ndarray, min_eig: float) -> np.ndarray:
    """Clip the eigenvalues of a correlation matrix at `min_eig` and restore the unit diagonal.

    corrlib projects its raw forecasts onto valid correlation matrices with a tiny eigenvalue floor
    (~2e-6), which leaves a few near-zero-variance directions that an optimizer then loads (DECISIONS
    21). Raising the floor to a meaningful level (a healthy ~500-stock correlation matrix has a
    smallest eigenvalue of 0.1-0.5) removes them. Rescaling to unit diagonal lowers the smallest
    eigenvalue slightly below `min_eig`. A matrix already above the floor is returned unchanged.
    """
    c = np.asarray(corr, float)
    vals, vecs = np.linalg.eigh(c)
    if min_eig <= 0 or vals[0] >= min_eig:
        return c
    fixed = (vecs * np.maximum(vals, min_eig)) @ vecs.T
    sd = np.sqrt(np.diag(fixed))
    fixed = fixed / np.outer(sd, sd)
    fixed = (fixed + fixed.T) / 2
    np.fill_diagonal(fixed, 1.0)
    return fixed


def monthly_covariance(sigma_month: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """Sigma_month = D C D, D = diag(sigma_month) (monthly vols, decimal)."""
    s = np.asarray(sigma_month, float)
    if s.ndim != 1 or (s <= 0).any() or not np.isfinite(s).all():
        raise ValueError("monthly vols must be finite and positive")
    c = np.asarray(corr, float)
    if c.shape != (len(s), len(s)):
        raise ValueError("vols and correlation disagree on the number of assets")
    return c * np.outer(s, s)


def daily_covariance(sigma_month: np.ndarray, corr: np.ndarray, days: int = DAYS_PER_MONTH) -> np.ndarray:
    """Eq. 18: Sigma_daily = D_t C_t D_t with D_t = diag(sigma_month / sqrt(days)) = Sigma_month / days."""
    return monthly_covariance(sigma_month, corr) / days


def average_correlation(corr: np.ndarray) -> float:
    """Mean off-diagonal entry of a correlation matrix."""
    c = np.asarray(corr, float)
    n = len(c)
    return float((c.sum() - np.trace(c)) / (n * (n - 1)))


def sample_correlation(returns: np.ndarray) -> np.ndarray:
    """Pearson correlation of the (T, N) rows given; fails on a constant column."""
    r = np.asarray(returns, float)
    sd = r.std(axis=0)
    if (sd <= 0).any():
        raise ValueError("every asset needs positive sample variance")
    c = np.corrcoef(r, rowvar=False)
    c = (c + c.T) / 2
    np.fill_diagonal(c, 1.0)
    return c


def constant_correlation(n: int, rho: float) -> np.ndarray:
    """(n, n) matrix with unit diagonal and rho off the diagonal (PSD for -1/(n-1) <= rho <= 1)."""
    c = np.full((n, n), float(rho))
    np.fill_diagonal(c, 1.0)
    return c


def blend_correlation_spike(corr: np.ndarray, rho_short: float, threshold: float = 0.10,
                            weight: float = 0.5) -> np.ndarray:
    """Blend a short-window average correlation into a slow C when correlations spike.

    If rho_short exceeds the average off-diagonal of C by more than `threshold`, return
    (1 - weight) C + weight CC(rho_short) (a convex combination, so PSD for rho_short >= 0);
    otherwise C unchanged. Writeup §5, "fast vols, slow correlations".
    """
    if not 0 <= weight <= 1:
        raise ValueError("weight must be in [0, 1]")
    c = np.asarray(corr, float)
    if rho_short - average_correlation(c) <= threshold:
        return c
    return (1 - weight) * c + weight * constant_correlation(len(c), rho_short)


def pairs_to_correlation(pairs: pd.DataFrame, assets: Sequence, value: str,
                         i: str = "i", j: str = "j") -> np.ndarray:
    """Full correlation matrix from one month of pair rows (e.g. corrlib's predictions).

    pairs: one row per unordered pair with asset ids in columns i, j and the correlation in
    `value`. assets: the matrix order. Fails on missing, duplicated or unknown pairs.
    """
    loc = {a: k for k, a in enumerate(assets)}
    n = len(assets)
    try:
        a = pairs[i].map(loc).to_numpy()
        b = pairs[j].map(loc).to_numpy()
    except KeyError as exc:
        raise ValueError(f"pairs need columns {i}, {j}, {value}") from exc
    if pd.isna(a).any() or pd.isna(b).any():
        raise ValueError("pairs reference assets outside the requested universe")
    a, b = a.astype(int), b.astype(int)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    if (lo == hi).any():
        raise ValueError("pairs must not contain the diagonal")
    key = lo * n + hi
    if len(np.unique(key)) != len(key) or len(key) != n * (n - 1) // 2:
        raise ValueError(f"need each of the {n * (n - 1) // 2} pairs exactly once, got {len(key)} rows")
    c = np.eye(n)
    v = pairs[value].to_numpy(float)
    c[lo, hi] = v
    c[hi, lo] = v
    return c


# --------------------------------------------------------------------------- providers


class CorrelationProvider(Protocol):
    """Gives the monthly correlation forecast C_t known at the close of `date`.

    history: (t+1, M) returns of rows <= t for the M assets asked about. assets: the positions of
    those M assets in the run's full asset order; None for a fixed universe (M = N). Returns an
    (M, M) correlation matrix. Implementations must not use any information after `date`.
    """

    def __call__(self, date: pd.Timestamp, history: np.ndarray,
                 assets: np.ndarray | None = None) -> np.ndarray: ...


def shrunk_correlation(returns: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (scaled identity target) correlation of the (T, N) rows given.

    Reuses saf.evaluation.risk_estimators, so the risk module and the evaluation share one
    estimator. Shrinkage damps the sampling noise that an optimizer would otherwise exploit.
    """
    from saf.evaluation.risk_estimators import _correlation, _ledoit_wolf_covariance

    r = np.asarray(returns, float)
    shrunk, _ = _ledoit_wolf_covariance(r - r.mean(axis=0))
    return _correlation(shrunk)


def pca_factor_correlation(returns: np.ndarray, n_factors: int = 3) -> np.ndarray:
    """Statistical factor-model correlation: top-k principal components of the sample correlation
    plus a diagonal that restores the unit diagonal. PSD by construction; removes the noisy small
    eigen-directions an optimizer would otherwise load on."""
    c = sample_correlation(returns)
    vals, vecs = np.linalg.eigh(c)
    k = int(min(max(n_factors, 1), len(c) - 1))
    v, lam = vecs[:, -k:], np.maximum(vals[-k:], 0.0)
    common = (v * lam) @ v.T
    out = common + np.diag(np.maximum(1.0 - np.diag(common), 1e-6))
    sd = np.sqrt(np.diag(out))
    out = out / np.outer(sd, sd)
    np.fill_diagonal(out, 1.0)
    return out


class TrailingCorrelation:
    """Correlation of the last `window` daily returns, re-estimated every `refresh` days.

    estimator: "shrunk" (Ledoit-Wolf, default), "sample" (raw) or "pca" (k-factor structure,
    n_factors). shrink=False is the older spelling of estimator="sample".
    """

    def __init__(self, window: int = 252, refresh: int = DAYS_PER_MONTH, shrink: bool = True,
                 estimator: str | None = None, n_factors: int = 3):
        if window < 2 or refresh < 1:
            raise ValueError("need window >= 2 and refresh >= 1")
        estimator = estimator or ("shrunk" if shrink else "sample")
        if estimator not in {"shrunk", "sample", "pca"}:
            raise ValueError("estimator must be shrunk, sample or pca")
        self.window, self.refresh, self.estimator, self.n_factors = window, refresh, estimator, n_factors
        self._cached: np.ndarray | None = None
        self._cached_at = -1
        self._cached_assets: np.ndarray | None = None

    def __call__(self, date: pd.Timestamp, history: np.ndarray,
                 assets: np.ndarray | None = None) -> np.ndarray:
        t = len(history)
        if t < self.window:
            raise ValueError(f"TrailingCorrelation needs {self.window} rows, has {t}")
        same = (assets is None and self._cached_assets is None) or (
            assets is not None and self._cached_assets is not None
            and np.array_equal(assets, self._cached_assets))
        if (self._cached is None or not same or t - self._cached_at >= self.refresh
                or t < self._cached_at):
            self._cached_assets = None if assets is None else np.array(assets)
            h = history[-self.window:]
            if self.estimator == "pca":
                self._cached = pca_factor_correlation(h, self.n_factors)
            else:
                self._cached = (shrunk_correlation if self.estimator == "shrunk" else sample_correlation)(h)
            self._cached_at = t
        return self._cached


class MonthlyForecastCorrelation:
    """Correlation forecasts keyed by target month, e.g. corrlib's month-end forecasts.

    forecasts: mapping pd.Period('YYYY-MM') (the target month, forecast made at the previous
    month-end) -> (N, N) array or DataFrame indexed by asset. On any day d it returns the forecast
    whose target month contains d, and fails when that month is missing (no silent fallback).
    """

    def __init__(self, forecasts: Mapping[pd.Period, np.ndarray | pd.DataFrame], assets: Sequence,
                 repair: bool = False):
        self.assets = list(assets)
        self._f: dict[pd.Period, np.ndarray] = {}
        for month, c in forecasts.items():
            if isinstance(c, pd.DataFrame):
                c = c.loc[self.assets, self.assets].to_numpy(float)
            self._f[pd.Period(month, freq="M")] = check_correlation(c, repair=repair)

    def __call__(self, date: pd.Timestamp, history: np.ndarray,
                 assets: np.ndarray | None = None) -> np.ndarray:
        month = pd.Timestamp(date).to_period("M")
        if month not in self._f:
            raise KeyError(f"no correlation forecast for target month {month}")
        c = self._f[month]
        return c if assets is None else c[np.ix_(assets, assets)]


class PITForecastCorrelation:
    """Monthly correlation forecasts over a point-in-time (changing) universe.

    forecasts: mapping pd.Period (target month) -> (members, C): `members` are the sorted positions
    (in the run's full asset order) of the assets forecast that month and C their (k, k) correlation
    (stored as float32; forecast files hold float32). On day d it returns the sub-matrix of the
    forecast whose target month contains d for the requested `assets`, and raises KeyError when the
    month is missing or an asset is not in that month's forecast (no silent fallback). A month
    that is not positive semi-definite is repaired (`n_repaired` counts them). min_eig > 0 floors
    each month's eigenvalues first (`floor_eigenvalues`; `n_floored` counts the months changed).
    """

    def __init__(self, forecasts: Mapping[pd.Period, tuple[np.ndarray, np.ndarray]],
                 min_eig: float = 0.0):
        self._f: dict[pd.Period, tuple[np.ndarray, np.ndarray]] = {}
        self.n_repaired = 0
        self.n_floored = 0
        self.min_eig = min_eig
        for month, (members, c) in forecasts.items():
            members = np.asarray(members, np.int64)
            if members.ndim != 1 or (np.diff(members) <= 0).any():
                raise ValueError("members must be sorted, unique positions")
            try:
                checked = check_correlation(c)
            except ValueError as exc:
                if "semi-definite" not in str(exc):
                    raise
                checked = check_correlation(c, repair=True)
                self.n_repaired += 1
            if min_eig > 0:
                conditioned = floor_eigenvalues(checked, min_eig)
                self.n_floored += int(conditioned is not checked)
                checked = conditioned
            self._f[pd.Period(month, freq="M")] = (members, checked.astype(np.float32))

    def members(self, month: pd.Period) -> np.ndarray:
        """Sorted positions of the assets forecast for `month`."""
        return self._f[pd.Period(month, freq="M")][0]

    def __call__(self, date: pd.Timestamp, history: np.ndarray,
                 assets: np.ndarray | None = None) -> np.ndarray:
        month = pd.Timestamp(date).to_period("M")
        if month not in self._f:
            raise KeyError(f"no correlation forecast for target month {month}")
        members, c = self._f[month]
        if assets is None:
            return c.astype(float)
        assets = np.asarray(assets, np.int64)
        pos = np.searchsorted(members, assets)
        if (pos >= len(members)).any() or (members[np.minimum(pos, len(members) - 1)] != assets).any():
            raise KeyError(f"assets outside the {month} forecast universe were requested")
        return c[np.ix_(pos, pos)].astype(float)

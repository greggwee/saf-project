"""Denoised daily covariance matrices from the 15-min daily return blocks (the denoised feature leg).

Port of the 15-minute path of the denoising pipeline (branch ``feature/denoising-pit``,
``docs/denoising_spec.md`` sections 4.2 and 5; corrforecast's ``bmn_factor`` with ``sync: native,
n_factors: auto, k_max: 10, ic_sampling: native, preaverage: auto, pilot: auto, min_obs: 10``),
on the blocks of :mod:`saf.realized` (no TAQ files, no corrforecast dependency).

Day d of a :class:`saf.realized.DailyBlock`: row 0 of the day is the overnight return r_on, rows
1..n the n = 26 intraday 15-min returns r (n x p, missing returns 0); the stocks used are those
``kept`` that day (>= n - 2 returns, :data:`saf.realized.MAX_MISSING_RETURNS`).

BMN (Bollerslev, Meddahi & Nyawa 2019) with n < 100 ("factor RCov"): K by Bai-Ng IC_p1 on r,
K <= min(k_max, n - 1, p - 1); W = eigenvectors of the K largest eigenvalues of the pilot r'r;
factors f = r W / p; V_k = sum_t f_kt^2; b_ik = sum_t r_it f_kt / V_k; e = r - f b';
D_i = sum_t e_it^2; Sigma = b diag(V) b' + diag(D) (positive definite). ``estimator="rcov"``
gives Sigma = r'r, the plain realized covariance (the raw features' input), for checks.

Daily matrices (spec section 5): cov_d = 252 (Sigma + r_on r_on'); the semicovariance is never
denoised: semicov_d = 252 (R^-' R^-) over every row of the day, as in :mod:`saf.realized`.
Units: annualised log-return (co)variances; dates are NYSE sessions (America/New_York).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from saf.daily_store import MatrixWindow
from saf.realized import ANNUALIZATION, DailyBlock, _quiet, block_path

ESTIMATORS = ("bmn", "rcov")
K_MAX = 10
FLOOR = 1e-12


def bai_ng_n_factors(r, k_max=K_MAX):
    """Bai & Ng (2002) IC_p1 on returns ``r`` (T x p) from the eigenvalues of r'r (or r r')."""
    T, p = r.shape
    k_max = int(min(k_max, p - 1, T - 1))
    if k_max < 1:
        return 1
    with _quiet():
        G = r @ r.T if T < p else r.T @ r          # same nonzero eigenvalues, smaller matrix
    eig = np.sort(np.linalg.eigvalsh(G))[::-1]
    total = eig.sum()
    pen = (p + T) / (p * T) * np.log(p * T / (p + T))
    ics = [np.log(max((total - eig[:k].sum()) / (p * T), 1e-300)) + k * pen for k in range(1, k_max + 1)]
    return int(np.argmin(ics) + 1)


def bmn_covariance(r, n_factors, floor=FLOOR):
    """BMN factor RCov of intraday returns ``r`` (n x p) with ``n_factors`` factors.

    Returns (Sigma (p, p), K). Variances are floored at ``floor`` x the mean return variance.
    """
    n, p = r.shape
    K = int(max(1, min(n_factors, p)))
    with _quiet():
        pil = r.T @ r
    w, V = np.linalg.eigh(0.5 * (pil + pil.T))
    W = V[:, np.argsort(w)[::-1][:K]]
    with _quiet():
        f = r @ W / p
        pf, cross = np.sum(f ** 2, axis=0), r.T @ f
    scale = max(float(np.mean(np.sum(r ** 2, axis=0))), floor)
    pf = np.maximum(pf, floor * scale)
    b = cross / pf[None, :]
    with _quiet():
        e = r - f @ b.T
        sigma = (b * pf[None, :]) @ b.T + np.diag(np.maximum(np.sum(e ** 2, axis=0), floor * scale))
    return sigma, K


def denoise_day(R_day, kept_day, estimator="bmn", k_max=K_MAX):
    """Daily (cov, semicov, K) of one day of a block.

    ``R_day`` (1 + n, N): overnight row then the n intraday returns; ``kept_day`` (N,) bool.
    cov and semicov are (N, N) annualised with the overnight term, 0 outside the kept stocks;
    K is the number of factors (0 for rcov or when fewer than 2 stocks / 8 returns).
    """
    N = R_day.shape[1]
    idx = np.flatnonzero(kept_day)
    R = R_day.astype(np.float64)
    r_on, r = R[0], R[1:]
    cov = np.zeros((N, N))
    K = 0
    if len(idx) >= 2 and r.shape[0] >= 8:
        rk = r[:, idx]
        if estimator == "bmn":
            K = max(1, min(bai_ng_n_factors(rk), K_MAX if k_max is None else k_max, r.shape[0] - 1, len(idx) - 1))
            sig, K = bmn_covariance(rk, K)
        elif estimator == "rcov":
            with _quiet():
                sig = rk.T @ rk
        else:
            raise ValueError(f"estimator must be one of {ESTIMATORS}")
        cov[np.ix_(idx, idx)] = sig
    on = np.where(kept_day, r_on, 0.0)
    cov = ANNUALIZATION * (cov + np.outer(on, on))
    Rn = np.minimum(R, 0.0) * kept_day[None, :]
    with _quiet():
        semi = ANNUALIZATION * (Rn.T @ Rn)
    mask = kept_day[:, None] & kept_day[None, :]
    return np.where(mask, cov, 0.0), np.where(mask, semi, 0.0), K


@dataclass
class DenoisedBlock:
    """Daily denoised covariance matrices of one calendar month on the block's stocks.

    ``permnos`` (N,) sorted; ``dates`` (D,); ``cov`` (D, N, N) float32 annualised (0 where a stock is
    not kept); ``kept`` (D, N) bool; ``n_factors`` (D,) int (K per day, 0 for rcov).
    The semicovariance is not stored: it is the raw one (:func:`denoise_day`), rebuilt from the
    return block when a window is loaded.
    """
    permnos: np.ndarray
    dates: np.ndarray
    cov: np.ndarray
    kept: np.ndarray
    n_factors: np.ndarray

    def save(self, path):
        np.savez(path, permnos=self.permnos, dates=self.dates.astype("datetime64[D]"), cov=self.cov,
                 kept=self.kept, n_factors=self.n_factors)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["permnos"], z["dates"].astype("datetime64[ns]"), z["cov"], z["kept"], z["n_factors"])


def denoise_block(block: DailyBlock, estimator="bmn", k_max=K_MAX) -> DenoisedBlock:
    """Every day of a return block through :func:`denoise_day`."""
    D, N = len(block.dates), len(block.permnos)
    cov = np.zeros((D, N, N), np.float32)
    nf = np.zeros(D, np.int16)
    for d in range(D):
        c, _, nf[d] = denoise_day(block.R[block.ptr[d]:block.ptr[d + 1]], block.kept[d], estimator, k_max)
        cov[d] = c
    return DenoisedBlock(block.permnos, block.dates, cov, block.kept.copy(), nf)


def semicov_block(block: DailyBlock) -> np.ndarray:
    """(D, N, N) float32 raw daily semicovariances 252 R^-'R^- of a return block (0 if not kept)."""
    D, N = len(block.dates), len(block.permnos)
    out = np.zeros((D, N, N), np.float32)
    for d in range(D):
        Rn = np.minimum(block.R[block.ptr[d]:block.ptr[d + 1]].astype(np.float64), 0.0) * block.kept[d][None, :]
        with _quiet():
            out[d] = ANNUALIZATION * (Rn.T @ Rn)
    return out


def denoised_path(root, month):
    return Path(root) / f"{month}.npz"


class DenoisedSource:
    """Windows of denoised daily matrices on any permno list, from the monthly denoised blocks
    (``root/YYYY-MM.npz``) and the return blocks (``daily_dir``, for the semicovariances).

    Each month is loaded once and kept in a small cache (the feature build walks months forward)."""

    def __init__(self, root, daily_dir, cache_months=30):
        self.root, self.daily_dir, self.cache_months = Path(root), Path(daily_dir), cache_months
        self._cache: dict = {}

    def _month(self, month):
        if month not in self._cache:
            p = denoised_path(self.root, month)
            if not p.exists():
                self._cache[month] = None
            else:
                dn = DenoisedBlock.load(p)
                semi = semicov_block(DailyBlock.load(block_path(self.daily_dir, month)))
                self._cache[month] = (dn, semi)
            while len(self._cache) > self.cache_months:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[month]

    def window(self, permnos, months, end=None, n_days=None) -> MatrixWindow:
        """:class:`MatrixWindow` of the sessions of ``months`` (YYYY-MM, chronological) up to
        ``end``, the last ``n_days`` of them if given; rows / columns in the order of ``permnos``."""
        permnos = np.asarray(permnos, np.int64)
        P = len(permnos)
        parts = []
        for m in months:
            got = self._month(m)
            if got is None:
                continue
            dn, semi = got
            sel = np.ones(len(dn.dates), bool)
            if end is not None:
                sel &= dn.dates <= np.datetime64(pd.Timestamp(end))
            if not sel.any():
                continue
            src = np.searchsorted(dn.permnos, permnos)
            src = np.minimum(src, max(len(dn.permnos) - 1, 0))
            has = dn.permnos[src] == permnos if len(dn.permnos) else np.zeros(P, bool)
            cols, s = np.flatnonzero(has), src[has]
            d_sel = np.flatnonzero(sel)
            cov = np.zeros((len(d_sel), P, P), np.float32)
            sm = np.zeros((len(d_sel), P, P), np.float32)
            cov[:, cols[:, None], cols[None, :]] = dn.cov[d_sel][:, s][:, :, s]
            sm[:, cols[:, None], cols[None, :]] = semi[d_sel][:, s][:, :, s]
            kept = np.zeros((len(d_sel), P), bool)
            kept[:, cols] = dn.kept[d_sel][:, s]
            parts.append((dn.dates[d_sel], cov, sm, kept))
        if not parts:
            return MatrixWindow(permnos, np.array([], "datetime64[ns]"), np.zeros((0, P, P), np.float32),
                                np.zeros((0, P, P), np.float32), np.zeros((0, P), bool))
        w = MatrixWindow(permnos, *[np.concatenate(x) for x in zip(*parts)])
        return w.tail(n_days) if n_days is not None else w


HISTORY_MONTHS = 25                   # months of blocks before tau for the 500-session window


def history_months(month, n=HISTORY_MONTHS):
    """YYYY-MM strings of ``month`` and the ``n`` months before it, chronological."""
    m = pd.Period(month, freq="M")
    return [str(x) for x in pd.period_range(m - n, m, freq="M")]


def denoised_features(source: DenoisedSource, month, chars: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """The 25 pair features of ``month`` from denoised daily matrices, on the rows of ``pairs``.

    ``chars``: the month's ``chars_YYYY-MM.parquet`` (permno, sector and the characteristics of the
    FRC loadings); ``pairs``: the raw ``pairs_YYYY-MM.parquet`` (its permno_i / permno_j define the
    rows). Returns month, permno_i, permno_j and :data:`saf.pairs.FEATURES` (float32), one row per
    raw pair, so the raw and denoised panels align pair for pair. Same horizons, weights, sector
    means and FRC as the raw build (:mod:`saf.pairs`); only the daily covariance differs.
    """
    from saf.characteristics import loadings
    from saf.grid import nyse_sessions
    from saf.pairs import EXP, FEATURES, frc_features, realized_features, sector_features
    from saf.realized import EXP_WINDOW

    c = chars.drop_duplicates("permno").set_index("permno").sort_index()
    c.index = c.index.astype(np.int64)
    permnos = c.index.to_numpy(np.int64)
    s = nyse_sessions(str(month)).index
    tau, first = s[-1], s[0]
    win = source.window(permnos, history_months(month), end=tau, n_days=EXP_WINDOW)
    feats, covs, kept, _ = realized_features(win, first)
    frc, _ = frc_features(covs, kept, loadings(c).to_numpy())
    feats.update(frc)
    feats.update(sector_features({k: feats[k] for k in EXP}, c["sector"].to_numpy()))
    pi, pj = pairs["permno_i"].to_numpy(np.int64), pairs["permno_j"].to_numpy(np.int64)
    a, b = np.searchsorted(permnos, np.minimum(pi, pj)), np.searchsorted(permnos, np.maximum(pi, pj))
    a, b = np.minimum(a, len(permnos) - 1), np.minimum(b, len(permnos) - 1)
    ok = (permnos[a] == np.minimum(pi, pj)) & (permnos[b] == np.maximum(pi, pj))
    out = pd.DataFrame({"month": pairs["month"].to_numpy(), "permno_i": pi, "permno_j": pj})
    for name in FEATURES:
        v = np.full(len(pi), np.nan, np.float32)
        v[ok] = feats[name][a[ok], b[ok]]
        out[name] = v
    return out

"""Denoised daily covariance matrices as input of the pair-month features.

The denoising step (``corrforecast denoise``, ``docs/denoising_spec.md`` section 2.2 on the
denoising branch) writes one directory per run, ``artifacts/<run>/daily/``::

    assets.npy             (N,) asset ids (PERMNO), row/column order of every matrix
    dates/<year>.npy       (n_days,) datetime64[D] NYSE sessions; written last, marks a full year
    cov/<year>.npy         (n_days, N, N) float32 RCov_d = 252 * (intraday cov + r_on r_on')
    semicov/<year>.npy     (n_days, N, N) float32 RCov^-_d = 252 * (intraday semicov + r_on^- r_on^-')
    meta.json              estimator, parameters, provenance

A stock without usable data on a day has an all-NaN row and column that day. This module reads
that layout with numpy only (no dependency on the denoising package) and serves the daily matrices
through :class:`MatrixWindow`, which has the interface of :class:`saf.realized.Window`, so
:mod:`saf.pairs` builds the same 25 features and the same target from either input:

    S_ij = sum_k w_k Cov_k,ij           A_ij = sum_k w_k Cov_k,ii K_kj

with K the (days x N) kept mask (finite, positive daily variance). On the 15-min grid with the
``realized_cov`` estimator the two inputs give the same features up to float32 rounding and the
stock-day keep rule (here: whatever the estimator kept; :mod:`saf.realized`: >= n - 2 returns).
Units: annualised log-return (co)variances; dates are tz-naive NYSE session dates (America/New_York).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from saf.realized import WindowOps, _quiet

KINDS = ("cov", "semicov")
CHUNK_DAYS = 64               # days summed at once in MatrixWindow.measures (bounds float64 copies)


@dataclass
class MatrixWindow(WindowOps):
    """Daily (co)variance matrices of consecutive sessions on a fixed permno list.

    ``permnos`` (N,) int64; ``dates`` (D,) datetime64; ``cov`` and ``semicov`` (D, N, N) float32,
    annualised, 0 where a stock is not kept; ``kept`` (D, N) bool.
    """
    permnos: np.ndarray
    dates: np.ndarray
    cov: np.ndarray
    semicov: np.ndarray
    kept: np.ndarray

    def tail(self, n_days):
        """The last ``n_days`` sessions of the window."""
        first = max(len(self.dates) - n_days, 0)
        return MatrixWindow(self.permnos, self.dates[first:], self.cov[first:], self.semicov[first:],
                            self.kept[first:])

    def measures(self, weights, negative=False):
        """``S`` = sum_k w_k Cov_k and ``A_ij`` = sum_k w_k Cov_k,ii K_kj (see
        :meth:`saf.realized.Window.measures`); ``negative`` uses the semicovariances."""
        M = self.semicov if negative else self.cov
        N = len(self.permnos)
        w = np.asarray(weights, dtype=np.float64)
        S = np.zeros((N, N))
        for a in range(0, len(w), CHUNK_DAYS):
            wk = w[a:a + CHUNK_DAYS]
            if np.any(wk):
                S += np.tensordot(wk, M[a:a + CHUNK_DAYS], axes=1)
        rv = np.diagonal(M, axis1=1, axis2=2).astype(np.float64)
        X = w[:, None] * rv * self.kept
        with _quiet():
            A = X.T @ self.kept.astype(np.float64)
        return S, A


def _empty(permnos):
    n = len(permnos)
    return MatrixWindow(permnos, np.array([], "datetime64[ns]"), np.zeros((0, n, n), np.float32),
                        np.zeros((0, n, n), np.float32), np.zeros((0, n), bool))


class DailyStore:
    """Read-only access to a denoising run directory (``artifacts/<run>/daily``)."""

    def __init__(self, root):
        self.root = Path(root)
        if not (self.root / "assets.npy").exists():
            raise FileNotFoundError(f"no denoised daily store at {self.root} (assets.npy missing)")
        self.assets = np.load(self.root / "assets.npy", allow_pickle=False).astype(np.int64)
        self._dates = {}

    @property
    def meta(self):
        """Contents of ``meta.json`` (estimator and provenance), {} if absent."""
        p = self.root / "meta.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def years(self):
        """Years whose ``dates`` file exists (complete years)."""
        d = self.root / "dates"
        return sorted(int(p.stem) for p in d.glob("[0-9]*.npy")) if d.exists() else []

    def year_dates(self, year):
        if year not in self._dates:
            self._dates[year] = np.load(self.root / "dates" / f"{year}.npy").astype("datetime64[ns]")
        return self._dates[year]

    def dates(self):
        """(D,) datetime64[ns] of every stored session."""
        parts = [self.year_dates(y) for y in self.years()]
        return np.concatenate(parts) if parts else np.array([], "datetime64[ns]")

    def window(self, permnos, start=None, end=None, n_days=None):
        """:class:`MatrixWindow` of the sessions in [start, end] (the last ``n_days`` of them if
        given), rows and columns in the order of ``permnos``. Stocks absent from the store, or NaN
        on a day, are not kept that day and have zero rows and columns."""
        permnos = np.asarray(permnos, dtype=np.int64)
        lo = None if start is None else np.datetime64(pd.Timestamp(start))
        hi = None if end is None else np.datetime64(pd.Timestamp(end))
        sel = []                                   # (year, day positions) in chronological order
        for y in self.years():
            if (lo is not None and y < pd.Timestamp(lo).year) or (hi is not None and y > pd.Timestamp(hi).year):
                continue
            d = self.year_dates(y)
            m = np.ones(len(d), bool)
            if lo is not None:
                m &= d >= lo
            if hi is not None:
                m &= d <= hi
            if m.any():
                sel.append((y, np.flatnonzero(m)))
        if n_days is not None:
            sel, left = sel[::-1], n_days
            out = []
            for y, pos in sel:
                if left <= 0:
                    break
                out.append((y, pos[-left:]))
                left -= len(out[-1][1])
            sel = out[::-1]
        if not sel:
            return _empty(permnos)
        src = pd.Index(self.assets).get_indexer(permnos)
        has = src >= 0
        idx = src[has]
        dates, mats = [], {k: [] for k in KINDS}
        for y, pos in sel:
            dates.append(self.year_dates(y)[pos])
            for k in KINDS:
                a = np.load(self.root / k / f"{y}.npy", mmap_mode="r")
                full = np.zeros((len(pos), len(permnos), len(permnos)), np.float32)
                cols = np.flatnonzero(has)
                for c in range(0, len(pos), CHUNK_DAYS):          # read a few days at a time
                    p = pos[c:c + CHUNK_DAYS]
                    full[c:c + len(p)][:, cols[:, None], cols[None, :]] = np.asarray(a[p])[:, idx][:, :, idx]
                mats[k].append(full)
        cov, semi = np.concatenate(mats["cov"]), np.concatenate(mats["semicov"])
        diag = np.diagonal(cov, axis1=1, axis2=2)
        kept = np.isfinite(diag) & (diag > 0)
        drop = ~(kept[:, :, None] & kept[:, None, :])
        for M in (cov, semi):
            M[drop | ~np.isfinite(M)] = 0.0
        return MatrixWindow(permnos, np.concatenate(dates), cov, semi, kept)


def write_store(root, assets, dates, cov, semicov, meta=None):
    """Write a store in the layout above (one file per year); used by tests and small examples.

    ``dates`` (D,) session dates; ``cov``, ``semicov`` (D, N, N) annualised.
    """
    root = Path(root)
    for k in ("dates",) + KINDS:
        (root / k).mkdir(parents=True, exist_ok=True)
    np.save(root / "assets.npy", np.asarray(assets, dtype=np.int64))
    dates = pd.DatetimeIndex(dates)
    for y in sorted(set(dates.year)):
        m = dates.year == y
        np.save(root / "cov" / f"{y}.npy", np.asarray(cov)[m].astype(np.float32))
        np.save(root / "semicov" / f"{y}.npy", np.asarray(semicov)[m].astype(np.float32))
        np.save(root / "dates" / f"{y}.npy", dates[m].values.astype("datetime64[D]"))
    (root / "meta.json").write_text(json.dumps(meta or {}, indent=2, default=str))

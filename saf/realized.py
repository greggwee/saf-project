"""Daily realized measures and their horizon / exponentially weighted correlations.

Daily returns (Bollerslev, Li & Tang 2026, Section 2 and eq. A.1): on day d, stock i has
n = 27 returns (15 on half days): k = 0 is the overnight return ``ret_overnight_adj`` (stored on
the 09:30 row), k = 1..n-1 the 15-min returns ``ret_15m``. With R_d the n x N return matrix and
R_d^- = min(R_d, 0)::

    RCov_d  = 252 * R_d' R_d          RV_d  = diag(RCov_d)
    RCov_d^- = 252 * R_d^-' R_d^-     RV_d^- = diag(RCov_d^-)

Missing data: a stock-day is kept when it has at least n - MAX_MISSING_RETURNS returns; missing
returns of a kept day count as 0; a dropped stock-day has its column set to 0 and ``kept`` False.

Every horizon is a weighted average of daily matrices over the days where *both* stocks are kept,
which this module computes without storing any N x N daily matrix: with weights w_k over the
window days and K the (days x N) kept mask,

    S_ij = sum_k w_k RCov_k,ij = 252 * Rw' Rw,   Rw = rows of R_k scaled by sqrt(w_k)
    A_ij = sum_k w_k RV_k,i K_kj                (the variance of i over the days j is kept)

and the correlation is S_ij / sqrt(A_ij A_ji): the normalisation sum_k w_k K_ki K_kj cancels, so
dropping missing days and renormalising the weights is exact. Units: annualised (x 252) log-return
variances; all dates are NYSE sessions (America/New_York).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from saf.grid import GRID_FREQ, SESSION_OPEN, nyse_sessions, session_grid

ANNUALIZATION = 252
MAX_MISSING_RETURNS = 2       # stock-day kept with >= n - 2 of its n returns (25 of 27, 13 of 15)
MIN_DAYS = {"d": 1, "w": 3, "m": 15}   # common kept days for a pair value at horizon d / w / m
WEEK_DAYS = 5
EXP_WINDOW = 500              # trading days in the exponentially weighted window
EXP_COM = {"d": 1, "w": 5, "m": 21, "q": 63}   # centre of mass (trading days), paper eq. A.3
OVERNIGHT = "ret_overnight_adj"
INTRADAY = "ret_15m"


# ------------------------------------------------------------------------------ daily blocks
@dataclass
class DailyBlock:
    """Daily returns of one calendar month.

    ``permnos`` (N,) int64 sorted; ``dates`` (D,) datetime64 NYSE sessions of the month (including
    sessions with no data); ``ptr`` (D+1,) row offsets: rows ptr[d]:ptr[d+1] of ``R`` are the n_d
    returns of day d; ``R`` (rows, N) float32 log returns, 0 where missing or not kept;
    ``kept`` (D, N) bool.
    """
    permnos: np.ndarray
    dates: np.ndarray
    ptr: np.ndarray
    R: np.ndarray
    kept: np.ndarray

    def save(self, path):
        np.savez(path, permnos=self.permnos, dates=self.dates.astype("datetime64[D]"), ptr=self.ptr,
                 R=self.R, kept=self.kept)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["permnos"], z["dates"].astype("datetime64[ns]"), z["ptr"], z["R"], z["kept"])

    def rv(self, negative=False):
        """(D, N) daily RV (or RV^-) = 252 * sum of squared (negative) returns; NaN if not kept."""
        R = np.minimum(self.R, 0) if negative else self.R
        sq = np.add.reduceat(R.astype(np.float64) ** 2, self.ptr[:-1], axis=0) if len(R) else \
            np.zeros((0, len(self.permnos)))
        return np.where(self.kept, ANNUALIZATION * sq, np.nan)


def daily_block(month_df, month):
    """Build the :class:`DailyBlock` of ``month`` ("YYYY-MM") from adjusted grid rows.

    ``month_df``: rows of ``data/taq/wrds_15min/adjusted/YYYY-MM.parquet`` (permno, date,
    grid_time, ret_15m, ret_overnight_adj). Grid position p of a row = (grid_time - 09:30) / 15 min;
    p = 0 holds the overnight return, p >= 1 the 15-min return ending at that grid point.
    """
    sessions = nyse_sessions(month)
    n_day = np.array([len(session_grid(d, c)) for d, c in sessions["close"].items()], dtype=np.int64)
    ptr = np.r_[0, np.cumsum(n_day)]
    dates = sessions.index.to_numpy()
    df = month_df[["permno", "date", "grid_time", INTRADAY, OVERNIGHT]]
    df = df[df["permno"].notna()]
    permnos = np.sort(df["permno"].astype("int64").unique())
    R = np.full((ptr[-1], len(permnos)), np.nan)
    if len(df):
        day = pd.DatetimeIndex(pd.to_datetime(df["date"]).dt.normalize())
        d_idx = pd.Index(dates).get_indexer(day)
        open_ = (day + pd.Timedelta(SESSION_OPEN)).tz_localize(df["grid_time"].dt.tz)
        pos = ((df["grid_time"].to_numpy() - open_.to_numpy()) / pd.Timedelta(GRID_FREQ)).astype(np.int64)
        ok = (d_idx >= 0) & (pos >= 0) & (pos < n_day[np.maximum(d_idx, 0)])
        val = np.where(pos == 0, df[OVERNIGHT].to_numpy(dtype=float), df[INTRADAY].to_numpy(dtype=float))
        col = np.searchsorted(permnos, df["permno"].astype("int64").to_numpy())
        R[(ptr[d_idx] + pos)[ok], col[ok]] = val[ok]
    n_obs = np.add.reduceat(np.isfinite(R).astype(np.int64), ptr[:-1], axis=0) if len(R) else \
        np.zeros((len(dates), len(permnos)), dtype=np.int64)
    kept = n_obs >= (n_day - MAX_MISSING_RETURNS)[:, None]
    R = np.nan_to_num(R, nan=0.0)
    R[~np.repeat(kept, n_day, axis=0)] = 0.0
    return DailyBlock(permnos, dates, ptr, R.astype(np.float32), kept)


# ------------------------------------------------------------------------------ windows
class WindowOps:
    """Horizon measures shared by every window type.

    A subclass provides ``dates`` (D,), ``kept`` (D, N) bool and ``measures(weights, negative)``
    returning the weighted sums ``S`` and ``A`` of the module docstring; the correlation, covariance
    and day counts below then do not depend on where the daily (co)variances come from (15-min
    returns in :class:`Window`, denoised daily matrices in :class:`saf.daily_store.MatrixWindow`).
    """

    def common_days(self, weights=None):
        """(N, N) count (or weighted count) of days where both stocks are kept."""
        K = self.kept.astype(np.float64)
        with _quiet():
            return (K * (1.0 if weights is None else weights[:, None])).T @ K

    def correlation(self, weights, negative=False, min_days=1):
        """Pair correlation S_ij / sqrt(A_ij A_ji), clipped to [-1, 1]; NaN where the pair has fewer
        than ``min_days`` common kept days with positive weight or a zero variance."""
        S, A = self.measures(weights, negative)
        n = self.common_days(None if weights is None else (weights > 0).astype(np.float64))
        return corr_from(S, A, n >= min_days)

    def covariance(self, weights):
        """Pair-average RCov over common kept days (weights renormalised per pair); the diagonal is
        the stock's own weighted RV average. NaN where no common day."""
        S, _ = self.measures(weights)
        C = self.common_days(weights)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(C > 0, S / C, np.nan)

    def kept_days(self):
        """(N,) number of kept days of each stock in the window."""
        return self.kept.sum(axis=0)


@dataclass
class Window(WindowOps):
    """Daily returns of consecutive sessions aligned on a fixed permno list (the month universe).

    ``R`` (rows, N) float64, ``day`` (rows,) day index of each row, ``kept`` (D, N),
    ``dates`` (D,). Stocks absent from a day's block are not kept that day.
    """
    permnos: np.ndarray
    dates: np.ndarray
    day: np.ndarray
    R: np.ndarray
    kept: np.ndarray

    @classmethod
    def from_blocks(cls, blocks, permnos, start=None, end=None):
        """Stack ``blocks`` (chronological :class:`DailyBlock` list) for sessions in [start, end]."""
        permnos = np.asarray(permnos, dtype=np.int64)
        Rs, days, ks, ds = [], [], [], []
        n_prev = 0
        for b in blocks:
            sel = np.ones(len(b.dates), bool)
            if start is not None:
                sel &= b.dates >= np.datetime64(pd.Timestamp(start))
            if end is not None:
                sel &= b.dates <= np.datetime64(pd.Timestamp(end))
            if not sel.any():
                continue
            src = np.searchsorted(b.permnos, permnos)
            src = np.minimum(src, max(len(b.permnos) - 1, 0))
            has = (b.permnos[src] == permnos) if len(b.permnos) else np.zeros(len(permnos), bool)
            d_sel = np.flatnonzero(sel)
            rows = np.concatenate([np.arange(b.ptr[d], b.ptr[d + 1]) for d in d_sel])
            R = np.zeros((len(rows), len(permnos)))
            R[:, has] = b.R[np.ix_(rows, src[has])]
            k = np.zeros((len(d_sel), len(permnos)), bool)
            k[:, has] = b.kept[np.ix_(d_sel, src[has])]
            Rs.append(R)
            ks.append(k)
            ds.append(b.dates[d_sel])
            days.append(n_prev + np.repeat(np.arange(len(d_sel)), np.diff(b.ptr)[d_sel]))
            n_prev += len(d_sel)
        if not Rs:
            return cls(permnos, np.array([], "datetime64[ns]"), np.array([], np.int64),
                       np.zeros((0, len(permnos))), np.zeros((0, len(permnos)), bool))
        return cls(permnos, np.concatenate(ds), np.concatenate(days), np.vstack(Rs), np.vstack(ks))

    def tail(self, n_days):
        """The last ``n_days`` sessions of the window."""
        first = max(len(self.dates) - n_days, 0)
        rows = self.day >= first
        return Window(self.permnos, self.dates[first:], self.day[rows] - first, self.R[rows],
                      self.kept[first:])

    def measures(self, weights, negative=False):
        """Weighted (co)variance sums for day weights ``weights`` (D,), most recent day last.

        Returns ``S`` (N, N) = sum_k w_k RCov_k and ``A`` (N, N) with A_ij = sum_k w_k RV_k,i
        over the days where j is also kept (both annualised, zero-filled where not kept).
        """
        R = np.minimum(self.R, 0) if negative else self.R
        Rw = R * np.sqrt(weights)[self.day][:, None]
        with _quiet():
            S = ANNUALIZATION * (Rw.T @ Rw)
        starts = np.r_[0, np.flatnonzero(np.diff(self.day)) + 1]       # rows are grouped by day
        rv = np.add.reduceat(R ** 2, starts, axis=0)
        X = weights[:, None] * ANNUALIZATION * rv * self.kept
        with _quiet():
            A = X.T @ self.kept.astype(np.float64)
        return S, A


def _quiet():
    """Silence floating-point flags of matmul: Apple Accelerate (numpy >= 2 on macOS) raises
    spurious divide/overflow/invalid warnings on finite inputs."""
    return np.errstate(divide="ignore", over="ignore", invalid="ignore")


def corr_from(S, A, valid=None):
    """Correlation S_ij / sqrt(A_ij * A_ji), clipped to [-1, 1]; NaN where invalid or a variance is 0."""
    den = A * A.T
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.where(den > 0, S / np.sqrt(den), np.nan)
    if valid is not None:
        C = np.where(valid, C, np.nan)
    return np.clip(C, -1.0, 1.0)


def exp_weights(com, n_days, window=EXP_WINDOW):
    """Exponential weights of paper eq. A.3 over the last ``n_days`` (<= window) sessions.

    lambda = log(1 + 1/com); w_k = exp(-k lambda) / sum_{l=1..window} exp(-l lambda), k = 1 for the
    most recent day. Returned oldest first (aligned with :class:`Window` days). Renormalisation
    over missing days happens in the correlation, so the scale here does not matter.
    """
    lam = np.log1p(1.0 / com)
    k = np.arange(1, window + 1)
    w = np.exp(-k * lam) / np.exp(-k * lam).sum()
    return w[:n_days][::-1].copy()


def horizon_weights(window, horizon, month_start=None):
    """Equal day weights for horizon ``d`` (last day), ``w`` (last 5 days) or ``m`` (days on or
    after ``month_start``) over ``window.dates``; 0 elsewhere."""
    D = len(window.dates)
    w = np.zeros(D)
    if horizon == "d":
        w[-1:] = 1.0
    elif horizon == "w":
        w[-WEEK_DAYS:] = 1.0
    elif horizon == "m":
        w[window.dates >= np.datetime64(pd.Timestamp(month_start))] = 1.0
    else:
        raise ValueError(horizon)
    return w


# ------------------------------------------------------------------------------ block files
def block_path(daily_dir, month):
    return Path(daily_dir) / f"{month}.npz"


def build_blocks(adjusted_dir, daily_dir, months, overwrite=False):
    """Write ``daily_dir/YYYY-MM.npz`` for each month from ``adjusted_dir/YYYY-MM.parquet``.

    Months without an adjusted file are skipped. Returns the list of months written."""
    Path(daily_dir).mkdir(parents=True, exist_ok=True)
    done = []
    for m in months:
        out, src = block_path(daily_dir, m), Path(adjusted_dir) / f"{m}.parquet"
        if (out.exists() and not overwrite) or not src.exists():
            continue
        df = pd.read_parquet(src, columns=["permno", "date", "grid_time", INTRADAY, OVERNIGHT])
        daily_block(df, m).save(out)
        done.append(m)
    return done

"""Daily candidate inputs for the regime HMM beyond ρ̄ (``rc_ew``): PCA spectrum, FF factors, residual ρ̄.

``saf.model_inputs.market_daily`` gives the HMM one series, the mean daily pair correlation. This
module builds richer daily series, all causal (the value of day d uses data up to the close of d):

PCA of the correlation matrix over a trailing window of ``PCA_WINDOW`` sessions. The 27 returns of
one day give a rank-27 matrix, so the window stacks every intraday return of the last days. Each
stock is scaled to unit second moment (the same uncentred convention as ``market_day``), the
eigenvalues λ_1 ≥ λ_2 ≥ ... of the correlation matrix sum to the number of stocks N:

    pc1_share    λ_1 / N                        absorption ratio of the market factor
    pc2_5_share  (λ_2 + ... + λ_5) / N          structure beyond the market (sectors, styles)
    eff_rank     exp(-Σ p log p) / N, p = λ/N   concentration of the whole spectrum, in (0, 1]
    n_factors    number of λ above the Marchenko-Pastur edge (1 + sqrt(N / rows))²

Residual correlation over ``RESID_WINDOW`` sessions, from daily returns (overnight + 15-min summed):

    rho_63       mean off-diagonal correlation of the daily returns
    rho_res_63   the same after regressing every stock on the Fama-French factors (with intercept)

FF series from ``data/ff/factors_daily`` (decimal returns; any of mktrf, smb, hml, rmw, cma that the
table has; the pull currently has mktrf, smb, hml and umd, so RMW / CMA are used once pulled):

    mkt_vol_21        annualised std of mktrf over 21 sessions
    mkt_ret_21        cumulative mktrf over 21 sessions
    mkt_dd_252        drawdown of the compounded market from its 252-session high (<= 0)
    style_vol_21      annualised root-mean-square of the available style factors over 21 sessions
    fcorr_mkt_hml_63  correlation of mktrf and hml over 63 sessions

VIX changes from FRED ``VIXCLS`` (only changes, never the level), forward-filled over at most one
session (market holidays) and aligned to the FF calendar; ``v`` = log VIX:

    dvix_5       v_d - v_{d-5}            week-scale momentum (default delta)
    dvix_21      v_d - v_{d-21}           month-scale momentum

Dates are NYSE sessions (America/New_York, tz-naive). Missing values are NaN, never filled (VIX
holidays excepted, see above).
"""
from collections import deque
from typing import NamedTuple

import numpy as np
import pandas as pd

from saf.realized import ANNUALIZATION, DailyBlock

PCA_WINDOW = 21             # sessions of stacked intraday returns for the spectrum
PCA_TOP = 5                 # λ_2 .. λ_PCA_TOP are summed in pc2_5_share
RESID_WINDOW = 63           # sessions of daily returns for rho_63 / rho_res_63
MIN_STOCKS = 30             # fewer valid stocks -> NaN
FF_STYLE = ("smb", "hml", "rmw", "cma")
FF_FACTORS = ("mktrf", *FF_STYLE)
FF_COLS = ("mkt_vol_21", "mkt_ret_21", "mkt_dd_252", "style_vol_21", "fcorr_mkt_hml_63")
VIX_COLS = ("dvix_5", "dvix_21")
FRED_VIX = {"vix": "VIXCLS"}                              # key -> FRED series id
PCA_COLS = ("pc1_share", "pc2_5_share", "eff_rank", "n_factors")
RESID_COLS = ("rho_63", "rho_res_63")
REGIME_COLS = PCA_COLS + RESID_COLS + FF_COLS + VIX_COLS
NAN_PCA = dict.fromkeys(PCA_COLS, np.nan)
NAN_RESID = dict.fromkeys(RESID_COLS, np.nan)


# ------------------------------------------------------------------------------- pure maths
def pca_spectrum(X, top=PCA_TOP):
    """Spectrum summaries of the correlation matrix of the columns of ``X``.

    ``X`` (rows, N) finite returns. Each column is scaled to unit second moment, so the correlation
    matrix is C = X'X / rows with trace N. Its nonzero eigenvalues are those of the smaller Gram
    matrix XX' / rows when rows < N. Returns a dict with :data:`PCA_COLS`; NaN if N < 2 or rows < 2.
    """
    X = np.asarray(X, dtype=np.float64)
    rows, N = X.shape
    if N < 2 or rows < 2:
        return dict(NAN_PCA)
    Z = X / np.sqrt((X ** 2).mean(axis=0))
    G = Z @ Z.T / rows if rows < N else Z.T @ Z / rows
    lam = np.clip(np.linalg.eigvalsh(G)[::-1], 0.0, None)
    p = lam / lam.sum()
    pos = p[p > 0]
    edge = (1 + np.sqrt(N / rows)) ** 2
    return {"pc1_share": lam[0] / N, "pc2_5_share": lam[1:top].sum() / N,
            "eff_rank": float(np.exp(-(pos * np.log(pos)).sum()) / N), "n_factors": float((lam > edge).sum())}


def mean_offdiag_corr(E):
    """Mean off-diagonal correlation of the columns of ``E`` (T, N), after demeaning each column.

    With unit-norm columns u_i, Σ_{i≠j} u_i'u_j = ||Σ u_i||² - N, so no N x N matrix is formed.
    Columns with zero variance are dropped. NaN if fewer than two remain.
    """
    E = np.asarray(E, dtype=np.float64)
    E = E - E.mean(axis=0)
    nrm = np.sqrt((E ** 2).sum(axis=0))
    E = E[:, nrm > 1e-12] / nrm[nrm > 1e-12]
    N = E.shape[1]
    if N < 2:
        return np.nan
    return float(((E.sum(axis=1) ** 2).sum() - N) / (N * (N - 1)))


def factor_residuals(r, F):
    """Residuals of the OLS of every column of ``r`` (T, N) on ``F`` (T, K) and an intercept."""
    A = np.column_stack([np.ones(len(F)), np.asarray(F, dtype=np.float64)])
    beta, *_ = np.linalg.lstsq(A, np.asarray(r, dtype=np.float64), rcond=None)
    return r - A @ beta


def ff_features(ff):
    """Causal FF-based daily series from a factors table.

    ``ff``: DataFrame indexed by session date with decimal returns in ``mktrf`` and optionally
    smb, hml, rmw, cma. Returns a DataFrame on the same index with :data:`FF_COLS`; a column that
    needs a missing factor is NaN. Rolling windows need their full length.
    """
    ff = ff.sort_index()
    out = pd.DataFrame(index=ff.index, columns=list(FF_COLS), dtype=np.float64)
    if "mktrf" in ff:
        m = ff["mktrf"].astype(np.float64)
        out["mkt_vol_21"] = m.rolling(21).std() * np.sqrt(ANNUALIZATION)
        out["mkt_ret_21"] = m.rolling(21).sum()
        cum = (1 + m).cumprod()
        out["mkt_dd_252"] = cum / cum.rolling(252, min_periods=21).max() - 1
        if "hml" in ff:
            out["fcorr_mkt_hml_63"] = m.rolling(63).corr(ff["hml"].astype(np.float64))
    style = [c for c in FF_STYLE if c in ff]
    if style:
        ms = (ff[style].astype(np.float64) ** 2).mean(axis=1)
        out["style_vol_21"] = np.sqrt(ms.rolling(21).mean() * ANNUALIZATION)
    return out


def read_fred(path):
    """A FRED CSV (``observation_date``/``DATE``, value) as a float Series by date; "." is NaN."""
    d = pd.read_csv(path, na_values=["."])
    return pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").to_numpy(np.float64),
                     index=pd.DatetimeIndex(pd.to_datetime(d.iloc[:, 0])).normalize(), name=d.columns[1])


def vix_features(vix, calendar=None):
    """Log changes of the VIX over 5 and 21 sessions (:data:`VIX_COLS`).

    ``vix``: VIX close by date (index level); ``calendar``: sessions to report on (default: the
    dates where ``vix`` is not NaN). The series is put on the calendar with a forward fill of at
    most one session, then differenced; a change needs both ends present, else NaN. Only the changes
    are returned: the level of VIX is deliberately not an output.
    """
    vix = vix.sort_index()
    cal = vix.dropna().index if calendar is None else pd.DatetimeIndex(calendar).sort_values()
    v = vix.reindex(vix.index.union(cal)).ffill(limit=1).reindex(cal)
    lv = np.log(v.where(v > 0))
    return pd.DataFrame({"dvix_5": lv - lv.shift(5), "dvix_21": lv - lv.shift(21)}, index=cal)


# --------------------------------------------------------------------- daily stock windows
class Day(NamedTuple):
    """One session: ``permnos`` (N,) sorted, ``R`` (n, N) float32 returns, ``kept`` (N,) bool."""
    date: pd.Timestamp
    permnos: np.ndarray
    R: np.ndarray
    kept: np.ndarray


def block_days(block):
    """The sessions of a :class:`saf.realized.DailyBlock` as :class:`Day` tuples."""
    return [Day(pd.Timestamp(d), block.permnos, block.R[block.ptr[k]:block.ptr[k + 1]], block.kept[k])
            for k, d in enumerate(block.dates)]


def align(days, permnos):
    """Stack ``days`` on the stocks ``permnos``.

    Returns (X, r, ok): X (rows, P) the stacked intraday returns, r (T, P) the daily returns (sum
    of the day's rows), ok (P,) True for stocks present and kept on every day.
    """
    permnos = np.asarray(permnos, dtype=np.int64)
    blocks, daily, ok = [], [], np.ones(len(permnos), bool)
    for d in days:
        src = np.searchsorted(d.permnos, permnos).clip(max=max(len(d.permnos) - 1, 0))
        has = (d.permnos[src] == permnos) if len(d.permnos) else np.zeros(len(permnos), bool)
        R = np.where(has, d.R[:, src], 0.0).astype(np.float64)
        ok &= has & np.where(has, d.kept[src], False)
        blocks.append(R)
        daily.append(R.sum(axis=0))
    return np.vstack(blocks), np.vstack(daily), ok


def window_features(days, permnos, ff=None, pca_window=PCA_WINDOW, resid_window=RESID_WINDOW):
    """PCA and residual-correlation features at the last of ``days`` (a list of :class:`Day`).

    ``permnos``: stocks to use (the month's index members). ``ff``: factors table (see
    :func:`ff_features`) or None; without it ``rho_res_63`` is NaN. Windows are the trailing
    ``pca_window`` / ``resid_window`` sessions of ``days`` and need to be complete, else NaN.
    """
    out = {**NAN_PCA, **NAN_RESID}
    if len(days) >= pca_window:
        X, _, ok = align(days[-pca_window:], permnos)
        ok &= (X ** 2).sum(axis=0) > 0
        if ok.sum() >= MIN_STOCKS:
            out.update(pca_spectrum(X[:, ok]))
    if len(days) >= resid_window:
        win = days[-resid_window:]
        _, r, ok = align(win, permnos)
        if ok.sum() >= MIN_STOCKS:
            out["rho_63"] = mean_offdiag_corr(r[:, ok])
            if ff is not None:
                F = ff.reindex([d.date for d in win])[[c for c in FF_FACTORS if c in ff]]
                if len(F.columns) and F.notna().all().all():
                    out["rho_res_63"] = mean_offdiag_corr(factor_residuals(r[:, ok], F.to_numpy()))
    return out


def regime_daily(blocks, permnos_of, ff=None, pca_window=PCA_WINDOW, resid_window=RESID_WINDOW,
                 vix=None):
    """Daily regime features over consecutive monthly blocks.

    ``blocks``: iterable of (month "YYYY-MM", :class:`saf.realized.DailyBlock`) in time order;
    ``permnos_of``: function month -> the stocks used on that month's sessions (or None to skip the
    month); ``ff``: factors table indexed by date (optional); ``vix``: FRED VIXCLS close Series
    by date (optional, see :func:`vix_features`; its calendar is the FF dates if given). Returns a DataFrame with ``date`` and
    :data:`REGIME_COLS`. Sessions of the first months lack a full window and are NaN; the history
    carries over month boundaries, so give the blocks of a few warm-up months first.
    """
    keep = max(pca_window, resid_window)
    hist, rows = deque(maxlen=keep), []
    for month, block in blocks:
        perm = permnos_of(month)
        for day in block_days(block):
            hist.append(day)
            if perm is None:
                continue
            rows.append({"date": day.date.normalize(),
                         **window_features(list(hist), perm, ff, pca_window, resid_window)})
    out = pd.DataFrame(rows, columns=["date", *PCA_COLS, *RESID_COLS])
    if ff is not None and len(out):
        out = out.merge(ff_features(ff).reset_index(names="date"), on="date", how="left")
    else:
        for c in FF_COLS:
            out[c] = np.nan
    if vix is not None and len(out):
        cal = ff.index if ff is not None else None
        vf = vix_features(vix, cal)
        out = out.merge(vf.reset_index(names="date"), on="date", how="left")
    else:
        for c in VIX_COLS:
            out[c] = np.nan
    return out[["date", *REGIME_COLS]]

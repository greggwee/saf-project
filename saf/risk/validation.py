"""Validation: is the target variance reached? (writeup §6; SPEC §7).

* bias ratio: sd of block returns standardized by the ex-ante monthly vol, over non-overlapping
  21-day blocks, overall and per calm/stressed label;
* covariance horse race: out-of-sample realized vol of minimum-variance portfolios built from
  competing covariance estimates;
* fundamental law: realized IR against IC x sqrt(breadth) x TC.
"""
from __future__ import annotations

import math
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from .constants import DAYS_PER_MONTH, DAYS_PER_YEAR


def block_starts(n_days: int, block: int = DAYS_PER_MONTH) -> np.ndarray:
    """Start rows of the complete non-overlapping blocks of `block` days."""
    return np.arange(0, n_days - block + 1, block)


def bias_ratio(pnl: np.ndarray, forecast_vol: np.ndarray, labels: np.ndarray | None = None,
               block: int = DAYS_PER_MONTH, min_forecast: float = 1e-4) -> pd.DataFrame:
    """Bias statistic of a monthly risk forecast (DECISIONS 15).

    pnl: (T,) daily portfolio returns, row t = return over t -> t+1 of the book chosen at t.
    forecast_vol: (T,) ex-ante monthly vol of that book (decimal). labels: optional (T,) day labels
    (e.g. "calm"/"stressed"); a block takes its most frequent label. Blocks whose starting forecast
    is below `min_forecast` (a flat book, e.g. the first day) are dropped and counted in n_dropped.
    Returns one row per group ("all" and each label): n_blocks, bias = sd(R_block / vol_start),
    band_low/band_high = 1 -+ 1.96 / sqrt(2 n), mean realized and forecast monthly vol.
    Bias above the band means the risk model is too low.
    """
    pnl = np.asarray(pnl, float)
    vol = np.asarray(forecast_vol, float)
    if pnl.shape != vol.shape:
        raise ValueError("pnl and forecast_vol must align")
    starts = block_starts(len(pnl), block)
    if len(starts) < 2:
        raise ValueError("need at least two complete blocks")
    realized = np.array([pnl[s:s + block].sum() for s in starts])
    fc = vol[starts]
    keep = fc >= min_forecast
    std = np.where(keep, realized / np.where(keep, fc, 1.0), np.nan)
    groups = {"all": np.ones(len(starts), bool)}
    if labels is not None:
        lab = pd.Series(np.asarray(labels))
        block_lab = np.array([lab.iloc[s:s + block].mode().iloc[0] for s in starts])
        for g in pd.unique(block_lab):
            groups[str(g)] = block_lab == g
    out = []
    for name, grp in groups.items():
        m = grp & keep
        k = int(m.sum())
        half = 1.96 / math.sqrt(2 * k) if k else np.nan
        out.append(dict(group=name, n_blocks=k, n_dropped=int((grp & ~keep).sum()),
                        bias=float(np.std(std[m], ddof=1)) if k > 1 else np.nan,
                        band_low=1 - half, band_high=1 + half,
                        realized_vol=float(np.sqrt(np.mean(realized[m] ** 2))) if k else np.nan,
                        forecast_vol=float(np.sqrt(np.mean(fc[m] ** 2))) if k else np.nan))
    return pd.DataFrame(out).set_index("group")


def stress_labels(market_returns: np.ndarray, quantile: float = 0.8,
                  block: int = DAYS_PER_MONTH) -> np.ndarray:
    """(T,) labels "stressed"/"calm": a block is stressed when its realized market vol is in the top
    (1 - quantile) of blocks. Days after the last complete block are labelled like that block."""
    m = np.asarray(market_returns, float)
    starts = block_starts(len(m), block)
    rv = np.array([m[s:s + block].std() for s in starts])
    cut = np.quantile(rv, quantile)
    lab = np.empty(len(m), dtype=object)
    for s, v in zip(starts, rv):
        lab[s:] = "stressed" if v >= cut else "calm"
    return lab


# ------------------------------------------------------------------------ covariance horse race

CovBuilder = Callable[..., np.ndarray]  # (date, history, assets=None) -> monthly covariance


def min_variance_weights(cov: np.ndarray, ridge: float = 1e-10) -> np.ndarray:
    """Fully invested minimum-variance weights Sigma^-1 1 / 1' Sigma^-1 1 (DECISIONS 16).

    A tiny ridge (relative to the mean variance) keeps singular sample covariances solvable.
    """
    c = np.asarray(cov, float)
    c = c + ridge * np.trace(c) / len(c) * np.eye(len(c))
    x = np.linalg.solve(c, np.ones(len(c)))
    return x / x.sum()


def covariance_horse_race(dates: pd.DatetimeIndex, returns: np.ndarray, builders: Mapping[str, CovBuilder],
                          start: int, refresh: int = DAYS_PER_MONTH,
                          tradable: np.ndarray | None = None) -> pd.DataFrame:
    """Out-of-sample realized vol of minimum-variance portfolios, one per covariance builder.

    At each t = start, start + refresh, ...: w = minvar(builder(dates[t], returns[:t+1])), held over
    rows t+1 .. t+refresh. tradable: (T, N) bool (saf.risk.universe.eligibility_matrix) for a
    changing universe; each builder then sees only the tradable columns (assets=their positions),
    and a held asset with no return earns 0. Returns one row per builder: realized annualized vol,
    mean gross leverage, rank (1 = lowest vol, the winner).
    """
    r = np.asarray(returns, float)
    out = []
    for name, build in builders.items():
        pnl, gross = [], []
        for t in range(start, len(r) - 1, refresh):
            if tradable is None:
                idx = np.arange(r.shape[1])
                cov = build(dates[t], r[:t + 1])
            else:
                idx = np.flatnonzero(tradable[t])
                cov = build(dates[t], r[:t + 1][:, idx], assets=idx)
            w = min_variance_weights(cov)
            pnl.append(np.nan_to_num(r[t + 1:t + 1 + refresh][:, idx]) @ w)
            gross.append(np.abs(w).sum())
        p = np.concatenate(pnl)
        out.append(dict(builder=name, realized_vol_annual=float(p.std(ddof=1) * math.sqrt(DAYS_PER_YEAR)),
                        mean_gross=float(np.mean(gross)), n_days=len(p)))
    df = pd.DataFrame(out).set_index("builder")
    df["rank"] = df["realized_vol_annual"].rank().astype(int)
    return df.sort_values("rank")


def raw_daily_builder(window: int = DAYS_PER_YEAR) -> CovBuilder:
    """Sample covariance of the last `window` daily returns x 21 (the raw daily estimate)."""
    def build(date, history, assets=None):
        return np.cov(history[-window:], rowvar=False) * DAYS_PER_MONTH
    return build


def smoothed_monthly_builder(correlation, half_life: float = 15.0, max_lag: int = 3,
                             spike_blend: tuple[float, float] | None = None) -> CovBuilder:
    """D C D with lag-adjusted EWMA monthly vols and the provider's monthly correlation; optionally
    blended with the 21-day realized average correlation when it spikes."""
    from .covariance import (average_correlation, blend_correlation_spike, monthly_covariance,
                             sample_correlation)
    from .vol import lag_ewma_monthly_vol

    def build(date, history, assets=None):
        c = correlation(date, history) if assets is None else correlation(date, history, assets=assets)
        if spike_blend is not None:
            c = blend_correlation_spike(c, average_correlation(sample_correlation(history[-21:])), *spike_blend)
        past = np.nan_to_num(history[-4 * DAYS_PER_YEAR:])  # rows before a listing count as 0 (DECISIONS 20)
        return monthly_covariance(lag_ewma_monthly_vol(past, half_life, max_lag), c)
    return build


# ---------------------------------------------------------------------------- fundamental law


def transfer_coefficient(alpha: np.ndarray, weights: np.ndarray, sigma: np.ndarray) -> float:
    """Cross-sectional corr(alpha_i / sigma_i, w_i sigma_i) (Clarke, de Silva, Thorley)."""
    a = np.asarray(alpha, float) / np.asarray(sigma, float)
    b = np.asarray(weights, float) * np.asarray(sigma, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def information_ratio(pnl: np.ndarray, periods: int = DAYS_PER_YEAR) -> float:
    """Annualized mean / sd of a daily return series."""
    p = np.asarray(pnl, float)
    sd = p.std(ddof=1)
    return float(p.mean() / sd * math.sqrt(periods)) if sd > 0 else float("nan")


def fundamental_law_check(daily: pd.DataFrame, n_assets: int) -> dict:
    """Expected IR = mean IC x sqrt(N x 252) x mean TC against the realized IR (gross and net).

    daily: BacktestResult.daily (columns ic_target, ic_realized, transfer_coef, gross, net).
    Breadth assumes independent daily bets in every asset, an upper bound when errors share factors.
    """
    ic = float(daily["ic_target"].mean())
    tc = float(daily["transfer_coef"].mean())
    expected = ic * math.sqrt(n_assets * DAYS_PER_YEAR) * tc
    realized_gross = information_ratio(daily["gross"])
    return dict(mean_ic_target=ic, mean_ic_realized=float(daily["ic_realized"].mean()),
                mean_transfer_coef=tc, breadth=n_assets * DAYS_PER_YEAR, expected_ir=expected,
                realized_ir_gross=realized_gross, realized_ir_net=information_ratio(daily["net"]),
                realized_over_expected=realized_gross / expected if expected else float("nan"))


def summarize(daily: pd.DataFrame, n_assets: int, vol_target_monthly: float) -> dict:
    """Headline numbers of a backtest: returns, vol against target, IC, turnover, leverage, binding rates."""
    ann = math.sqrt(DAYS_PER_YEAR)
    out = dict(
        n_days=len(daily), start=str(daily.index[0].date()), end=str(daily.index[-1].date()),
        annual_return_net=float(daily["net"].mean() * DAYS_PER_YEAR),
        annual_vol_realized=float(daily["net"].std(ddof=1) * ann),
        annual_vol_target=vol_target_monthly * math.sqrt(12),
        sharpe_net=information_ratio(daily["net"]), sharpe_gross=information_ratio(daily["gross"]),
        mean_daily_turnover=float(daily["turnover"].mean()),
        annual_cost=float(daily["cost"].mean() * DAYS_PER_YEAR),
        mean_gross_leverage=float(daily["gross_leverage"].mean()),
        max_abs_net_exposure=float(daily["net_exposure"].abs().max()),
        max_factor_exposure=float(daily["max_factor_exposure"].max()),
        vol_binding_rate=float(daily["vol_binding"].mean()),
        leverage_binding_rate=float(daily["leverage_binding"].mean()),
        solver_converged_rate=float(daily["converged"].mean()),
    )
    out["fundamental_law"] = fundamental_law_check(daily, n_assets)
    return out

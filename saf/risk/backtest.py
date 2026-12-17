"""Daily backtest of the simulated-alpha, risk-managed market-neutral book (SPEC §6).

At the close of day t: update the vol model with R_t, refresh B_hat, forecast residual dispersion,
simulate the score z_t from alpha_true_t (simulator only), build alpha_hat_t (eq. 9) and Sigma_t =
D C D (eq. 18), solve the book (eq. 13-17), then book the P&L over t -> t+1. Everything except
alpha_true and the P&L uses rows <= t only.

Fixed universe: every column trades every day. Point-in-time universe (`universe` mask): the book
is solved each day over the tradable subset (saf.risk.universe: member and a complete trailing
return window); positions in assets that leave are closed at that day's rebalance and the cost is
charged; a held asset with no return on t+1 (delisting, halt) earns 0 for that day.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .alpha import (ErrorProcess, ICProcess, dispersion_forecast, expected_residual_return,
                    realized_ic, simulate_scores)
from .covariance import (CorrelationProvider, blend_correlation_spike, daily_covariance,
                         sample_correlation, average_correlation)
from .factors import estimate_loadings_panel, residual_returns
from .optimizer import RiskConfig, optimize_book
from .universe import eligibility_matrix
from .validation import transfer_coefficient
from .vol import GarchVol, LagEwmaVol
from .constants import DAYS_PER_MONTH, DAYS_PER_YEAR


@dataclass(frozen=True)
class BacktestConfig:
    """Backtest settings (DECISIONS 9-14). vol_model: "ewma" or "garch". alpha_ic: "target" uses
    IC_t in alpha_hat (eq. 9), "mean" the long-run IC. spike_blend: (threshold, weight) to blend a
    21-day realized average correlation into C when it spikes, or None."""

    risk: RiskConfig = RiskConfig()
    loading_window: int = DAYS_PER_YEAR
    loading_refresh: int = DAYS_PER_MONTH
    dispersion_half_life: float = 21.0
    vol_model: str = "ewma"
    vol_half_life: float = 15.0
    vol_max_lag: int = 3
    alpha_ic: str = "target"
    orthogonalize: bool = False
    spike_blend: tuple[float, float] | None = None
    warmup: int | None = None
    store_weights: bool = False

    def __post_init__(self):
        if self.vol_model not in {"ewma", "garch"} or self.alpha_ic not in {"target", "mean"}:
            raise ValueError("vol_model must be ewma|garch and alpha_ic target|mean")

    def start(self) -> int:
        """First trading day index (DECISIONS 14)."""
        return self.warmup if self.warmup is not None else max(self.loading_window, 63)


@dataclass
class BacktestResult:
    """daily: one row per decision day t (P&L realized over t -> t+1). weights: (days, N) or None."""

    daily: pd.DataFrame
    weights: np.ndarray | None
    config: BacktestConfig
    n_assets: int
    meta: dict = field(default_factory=dict)


def _vol_model(config: BacktestConfig, n: int):
    if config.vol_model == "garch":
        return GarchVol(n)
    return LagEwmaVol(n, half_life=config.vol_half_life, max_lag=config.vol_max_lag)


def run_backtest(dates: pd.DatetimeIndex, returns: np.ndarray, factors: np.ndarray,
                 correlation: CorrelationProvider, ic_process: ICProcess, error: ErrorProcess,
                 rng: np.random.Generator, config: BacktestConfig = BacktestConfig(),
                 on_day: Callable[[int, dict], None] | None = None,
                 universe: np.ndarray | None = None) -> BacktestResult:
    """Run the book over days start .. T-2.

    dates (T,), returns (T, N) daily excess returns (NaN where an asset has no return), factors
    (T, K) factor returns (decimal). correlation: provider of the monthly correlation forecast
    known at each date. ic_process, error, rng: the alpha simulator (the IC path is drawn from rng
    up front). on_day: optional callback(t, record) for progress reporting.
    universe: (T, N) bool point-in-time membership (known at the close of each decision day), or
    None for a fixed universe, which must then have no NaN returns.
    """
    r = np.asarray(returns, float)
    f = np.asarray(factors, float)
    t_total, n = r.shape
    if len(dates) != t_total or len(f) != t_total:
        raise ValueError("dates, returns and factors need the same rows")
    if error.n_assets != n:
        raise ValueError("error process and returns disagree on N")
    pit = universe is not None
    if not pit and not np.isfinite(r).all():
        raise ValueError("returns with NaN need a point-in-time `universe` mask")
    if not np.isfinite(f).all():
        raise ValueError("factors must be finite")
    start = config.start()
    window = config.loading_window
    if start < window or start >= t_total - 1:
        raise ValueError(f"start {start} must be >= loading_window and < T - 1")
    tradable = eligibility_matrix(r, universe, window)
    if not tradable[start:t_total - 1].sum(axis=1).min() >= 10:
        raise ValueError("fewer than 10 tradable assets on some day")
    ic_path = ic_process.simulate(t_total - 1 - start, rng)
    r0 = np.nan_to_num(r)  # vol state: a missing return counts as 0 (DECISIONS 20)
    vol = _vol_model(config, n)
    for t in range(start):
        vol.update(r0[t])

    w_prev = np.zeros(n)
    loadings = np.full((n, f.shape[1]), np.nan)
    rows, weights = [], []
    for k, t in enumerate(range(start, t_total - 1)):
        vol.update(r0[t])
        lo = t + 1 - window
        elig = tradable[t]
        idx = np.flatnonzero(elig)
        if (t - start) % config.loading_refresh == 0:
            loadings[:] = np.nan
            have = tradable[t] if not pit else np.isfinite(r[lo:t + 1]).all(axis=0)
            loadings[have], _ = estimate_loadings_panel(r[lo:t + 1][:, have], f[lo:t + 1])
        elif np.isnan(loadings[idx, 0]).any():  # entrants between refreshes
            new = idx[np.isnan(loadings[idx, 0])]
            loadings[new], _ = estimate_loadings_panel(r[lo:t + 1][:, new], f[lo:t + 1])
        be = loadings[idx]
        resid = residual_returns(r[lo:t + 1][:, idx], f[lo:t + 1], be)
        sigma_hat = dispersion_forecast(resid, config.dispersion_half_life)

        ic_t = float(ic_path[k])
        eta = error.step(elig if pit else None)[idx]
        nxt = r[t + 1, idx]
        seen = np.isfinite(nxt)  # False: no return on t+1 (delisted / halted); uninformative signal
        a_true = np.full(len(idx), np.nan)  # simulator only: reads t+1
        a_true[seen] = nxt[seen] - be[seen] @ f[t + 1]
        a_true[~seen] = a_true[seen].mean()
        z = simulate_scores(a_true, ic_t, eta, orthogonalize=config.orthogonalize)
        ic_used = ic_t if config.alpha_ic == "target" else ic_process.mu
        alpha_hat = expected_residual_return(z, ic_used, sigma_hat)

        if pit:
            corr = correlation(dates[t], r[:t + 1][:, idx], assets=idx)
        else:
            corr = correlation(dates[t], r[:t + 1])
        if config.spike_blend is not None:
            corr = blend_correlation_spike(
                corr, average_correlation(sample_correlation(r[t - 20:t + 1][:, idx])), *config.spike_blend)
        sigma_month = vol.monthly_vol()[idx]
        cov_d = daily_covariance(sigma_month, corr, config.risk.days)
        res = optimize_book(alpha_hat, cov_d, w_prev[idx], be, config.risk)
        w = np.zeros(n)
        w[idx] = res.weights

        gross_pnl = float(w @ r0[t + 1])
        expected = float(alpha_hat @ res.weights)
        turnover = float(np.abs(w - w_prev).sum())
        cost = config.risk.tc * turnover
        rec = dict(date=dates[t], n_tradable=len(idx), ic_target=ic_t,
                   ic_realized=realized_ic(z[seen], a_true[seen]),
                   sigma_hat=sigma_hat, gross=gross_pnl, expected=expected, surprise=gross_pnl - expected,
                   cost=cost, net=gross_pnl - cost,
                   turnover=turnover, forced_turnover=float(np.abs(w_prev[~elig]).sum()),
                   n_no_return_next=int((~seen).sum()), gross_leverage=res.gross,
                   net_exposure=float(res.weights.sum()),
                   max_factor_exposure=float(np.abs(be.T @ res.weights).max()),
                   ex_ante_vol_month=res.vol_month, vol_binding=res.vol_binding,
                   leverage_binding=res.leverage_binding, objective=res.objective,
                   transfer_coef=transfer_coefficient(alpha_hat, res.weights, np.sqrt(np.diag(cov_d))),
                   solver_iterations=res.iterations, converged=res.converged)
        rows.append(rec)
        if config.store_weights:
            weights.append(w.copy())
        if on_day is not None:
            on_day(t, rec)
        w_prev = w

    daily = pd.DataFrame(rows).set_index("date")
    return BacktestResult(daily=daily, weights=np.array(weights) if config.store_weights else None,
                          config=config, n_assets=n,
                          meta={"start": start, "ic_mu": ic_process.mu, "point_in_time": pit,
                                "tradable": tradable[start:t_total - 1]})

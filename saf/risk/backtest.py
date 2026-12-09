"""Daily backtest of the simulated-alpha, risk-managed market-neutral book (SPEC §6).

At the close of day t: update the vol model with R_t, refresh B_hat, forecast residual dispersion,
simulate the score z_t from alpha_true_t (simulator only), build alpha_hat_t (eq. 9) and Sigma_t =
D C D (eq. 18), solve the book (eq. 13-17), then book the P&L over t -> t+1. Everything except
alpha_true and the P&L uses rows <= t only.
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
from .factors import estimate_loadings, residual_returns, true_alpha
from .optimizer import RiskConfig, optimize_book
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
                 on_day: Callable[[int, dict], None] | None = None) -> BacktestResult:
    """Run the book over days start .. T-2.

    dates (T,), returns (T, N) daily excess returns, factors (T, K) factor returns (decimal).
    correlation: provider of the monthly correlation forecast known at each date.
    ic_process, error, rng: the alpha simulator (the IC path is drawn from rng up front).
    on_day: optional callback(t, record) for progress reporting.
    """
    r = np.asarray(returns, float)
    f = np.asarray(factors, float)
    t_total, n = r.shape
    if len(dates) != t_total or len(f) != t_total:
        raise ValueError("dates, returns and factors need the same rows")
    if error.n_assets != n:
        raise ValueError("error process and returns disagree on N")
    start = config.start()
    if start < config.loading_window or start >= t_total - 1:
        raise ValueError(f"start {start} must be >= loading_window and < T - 1")
    ic_path = ic_process.simulate(t_total - 1 - start, rng)
    vol = _vol_model(config, n)
    for t in range(start):
        vol.update(r[t])

    w_prev = np.zeros(n)
    loadings = None
    rows, weights = [], []
    for k, t in enumerate(range(start, t_total - 1)):
        vol.update(r[t])
        lo = t + 1 - config.loading_window
        if loadings is None or (t - start) % config.loading_refresh == 0:
            loadings, _ = estimate_loadings(r[lo:t + 1], f[lo:t + 1])
        resid = residual_returns(r[lo:t + 1], f[lo:t + 1], loadings)
        sigma_hat = dispersion_forecast(resid, config.dispersion_half_life)

        ic_t = float(ic_path[k])
        eta = error.step()
        a_true = true_alpha(r[t + 1], f[t + 1], loadings)  # simulator only: reads t+1
        z = simulate_scores(a_true, ic_t, eta, orthogonalize=config.orthogonalize)
        ic_used = ic_t if config.alpha_ic == "target" else ic_process.mu
        alpha_hat = expected_residual_return(z, ic_used, sigma_hat)

        corr = correlation(dates[t], r[:t + 1])
        if config.spike_blend is not None:
            corr = blend_correlation_spike(corr, average_correlation(sample_correlation(r[t - 20:t + 1])),
                                           *config.spike_blend)
        sigma_month = vol.monthly_vol()
        cov_d = daily_covariance(sigma_month, corr, config.risk.days)
        res = optimize_book(alpha_hat, cov_d, w_prev, loadings, config.risk)
        w = res.weights

        gross_pnl = float(w @ r[t + 1])
        expected = float(alpha_hat @ w)
        turnover = float(np.abs(w - w_prev).sum())
        cost = config.risk.tc * turnover
        rec = dict(date=dates[t], ic_target=ic_t, ic_realized=realized_ic(z, a_true),
                   sigma_hat=sigma_hat, gross=gross_pnl, expected=expected, surprise=gross_pnl - expected,
                   cost=cost, net=gross_pnl - cost,
                   turnover=turnover, gross_leverage=res.gross, net_exposure=float(w.sum()),
                   max_factor_exposure=float(np.abs(loadings.T @ w).max()),
                   ex_ante_vol_month=res.vol_month, vol_binding=res.vol_binding,
                   leverage_binding=res.leverage_binding, objective=res.objective,
                   transfer_coef=transfer_coefficient(alpha_hat, w, np.sqrt(np.diag(cov_d))),
                   solver_iterations=res.iterations, converged=res.converged)
        rows.append(rec)
        if config.store_weights:
            weights.append(w.copy())
        if on_day is not None:
            on_day(t, rec)
        w_prev = w

    daily = pd.DataFrame(rows).set_index("date")
    return BacktestResult(daily=daily, weights=np.array(weights) if config.store_weights else None,
                          config=config, n_assets=n, meta={"start": start, "ic_mu": ic_process.mu})

"""Synthetic factor market with a known covariance and calm/stressed regimes (SPEC §4, §8).

Daily excess returns R_t = B f_t + e_t, with f_t ~ N(0, F_regime) and e_t ~ N(0, D_regime).
The regime is a two-state Markov chain (0 = calm, 1 = stressed) in which factor vols and
idiosyncratic vols are scaled up. Used for tests and for analysis/run_risk_simulation.py; the true
covariance makes oracle correlation and vol forecasts available, so the risk model can be validated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import DAYS_PER_MONTH


@dataclass
class SyntheticMarket:
    """dates (T,), returns (T, N), factors (T, K), loadings (N, K), regime (T,) in {0, 1}.

    factor_vol: (2, K) daily factor sds per regime; idio_vol: (2, N) daily idiosyncratic sds.
    Factors are independent within a regime.
    """

    dates: pd.DatetimeIndex
    assets: list[str]
    returns: np.ndarray
    factors: np.ndarray
    loadings: np.ndarray
    regime: np.ndarray
    factor_vol: np.ndarray
    idio_vol: np.ndarray

    def true_covariance(self, t: int) -> np.ndarray:
        """(N, N) daily covariance of the returns of day t (decimal^2)."""
        k = int(self.regime[t])
        b = self.loadings
        return (b * self.factor_vol[k] ** 2) @ b.T + np.diag(self.idio_vol[k] ** 2)

    def true_correlation(self, t: int) -> np.ndarray:
        c = self.true_covariance(t)
        sd = np.sqrt(np.diag(c))
        out = c / np.outer(sd, sd)
        np.fill_diagonal(out, 1.0)
        return out

    def true_monthly_vol(self, t: int, days: int = DAYS_PER_MONTH) -> np.ndarray:
        """(N,) monthly vols if day t's regime persisted for the month."""
        return np.sqrt(days * np.diag(self.true_covariance(t)))

    def market_returns(self) -> np.ndarray:
        """(T,) equal-weighted market return, used to label stressed months."""
        return self.returns.mean(axis=1)


def make_market(n_assets: int = 100, n_days: int = 1000, n_factors: int = 3, seed: int = 0,
                p_calm_to_stress: float = 1 / 250, p_stress_to_calm: float = 1 / 40,
                stress_factor_mult: float = 2.0, stress_idio_mult: float = 1.5,
                start: str = "2015-01-02") -> SyntheticMarket:
    """Simulate a SyntheticMarket. Calm factor vols are 1.0% (market) and 0.5% (others) per day;
    idiosyncratic vols are uniform in [1.0%, 2.5%]; market loadings ~ N(1, 0.3^2), others ~ N(0, 0.7^2).
    """
    if n_assets < 2 or n_days < 2 or n_factors < 1:
        raise ValueError("need n_assets >= 2, n_days >= 2, n_factors >= 1")
    rng = np.random.default_rng(seed)
    b = np.column_stack([rng.normal(1.0, 0.3, n_assets)]
                        + [rng.normal(0.0, 0.7, n_assets) for _ in range(n_factors - 1)])
    fv_calm = np.array([0.010] + [0.005] * (n_factors - 1))
    factor_vol = np.vstack([fv_calm, fv_calm * stress_factor_mult])
    iv_calm = rng.uniform(0.010, 0.025, n_assets)
    idio_vol = np.vstack([iv_calm, iv_calm * stress_idio_mult])

    regime = np.zeros(n_days, dtype=np.int8)
    u = rng.uniform(size=n_days)
    for t in range(1, n_days):
        p = p_calm_to_stress if regime[t - 1] == 0 else 1 - p_stress_to_calm
        regime[t] = int(u[t] < p)
    f = rng.standard_normal((n_days, n_factors)) * factor_vol[regime]
    e = rng.standard_normal((n_days, n_assets)) * idio_vol[regime]
    r = f @ b.T + e
    dates = pd.bdate_range(start, periods=n_days)
    assets = [f"A{i:04d}" for i in range(n_assets)]
    return SyntheticMarket(dates, assets, r, f, b, regime, factor_vol, idio_vol)


class OracleCorrelation:
    """Correlation provider with the true correlation of the regime in force at the forecast date."""

    def __init__(self, market: SyntheticMarket):
        self.market = market
        self._loc = {d: k for k, d in enumerate(market.dates)}

    def __call__(self, date: pd.Timestamp, history: np.ndarray,
                 assets: np.ndarray | None = None) -> np.ndarray:
        c = self.market.true_correlation(self._loc[pd.Timestamp(date)])
        return c if assets is None else c[np.ix_(assets, assets)]

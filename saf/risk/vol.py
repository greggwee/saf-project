"""Monthly volatility forecasts, the fast part of the risk model (writeup §5; SPEC §3).

Inputs are daily simple excess returns in decimal, rows = trading days (most recent last),
columns = assets. Outputs are monthly vols (sd over DAYS_PER_MONTH trading days), decimal.
Vols are forecast at the monthly horizon directly, never as daily vol x sqrt(21).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

from .constants import DAYS_PER_MONTH, DAYS_PER_YEAR


def ewma_decay(half_life: float) -> float:
    """delta = 2^(-1/h): the weight of an observation halves every h days."""
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    return 2 ** (-1 / half_life)


def bartlett_weights(max_lag: int) -> np.ndarray:
    """(L,) weights 1 - k/(L+1) for k = 1..L (eq. 20)."""
    k = np.arange(1, max_lag + 1)
    return 1 - k / (max_lag + 1)


class LagEwmaVol:
    """Streaming lag-adjusted EWMA (eq. 19-20), O(N L) per day.

    gamma_hat(k) = sum_s delta^(t-s) r_s r_(s-k) / sum_s delta^(t-s), over the s where lag k exists
    (weights normalized over the available history, DECISIONS 7). The monthly variance is
    days * [gamma(0) + 2 sum_k (1 - k/(L+1)) gamma(k)], floored at floor_frac * gamma(0) inside the
    bracket.
    """

    def __init__(self, n_assets: int, half_life: float = 15.0, max_lag: int = 3,
                 floor_frac: float = 0.1, days: int = DAYS_PER_MONTH):
        if max_lag < 0 or not 0 < floor_frac <= 1:
            raise ValueError("need max_lag >= 0 and 0 < floor_frac <= 1")
        self.delta = ewma_decay(half_life)
        self.max_lag, self.floor_frac, self.days = max_lag, floor_frac, days
        self._s = np.zeros((max_lag + 1, n_assets))
        self._w = np.zeros(max_lag + 1)
        self._lags: deque[np.ndarray] = deque(maxlen=max(max_lag, 1))
        self._kernel = bartlett_weights(max_lag)
        self.n_obs = 0

    def update(self, r: np.ndarray) -> None:
        """Add the return row of day t, (N,)."""
        r = np.asarray(r, float)
        if not np.isfinite(r).all():
            raise ValueError("returns must be finite")
        self._s *= self.delta
        self._w *= self.delta
        self._s[0] += r * r
        self._w[0] += 1
        for k in range(1, self.max_lag + 1):
            if len(self._lags) >= k:
                self._s[k] += r * self._lags[-k]
                self._w[k] += 1
        if self.max_lag:
            self._lags.append(r)
        self.n_obs += 1

    def autocovariances(self) -> np.ndarray:
        """(L+1, N) gamma_hat(k); lags without data yet count as zero."""
        if self.n_obs == 0:
            raise ValueError("no observations yet")
        w = np.where(self._w > 0, self._w, np.inf)
        return self._s / w[:, None]

    def daily_variance(self) -> np.ndarray:
        """(N,) gamma_hat(0), the zero-mean EWMA daily variance."""
        return self.autocovariances()[0]

    def monthly_variance(self) -> np.ndarray:
        """(N,) eq. 20 with the floor."""
        g = self.autocovariances()
        bracket = g[0] + 2 * (self._kernel @ g[1:]) if self.max_lag else g[0].copy()
        bracket = np.maximum(bracket, self.floor_frac * g[0])
        return self.days * bracket

    def monthly_vol(self) -> np.ndarray:
        """(N,) monthly vol forecasts, decimal."""
        return np.sqrt(self.monthly_variance())


def lag_ewma_monthly_vol(returns: np.ndarray, half_life: float = 15.0, max_lag: int = 3,
                         floor_frac: float = 0.1, days: int = DAYS_PER_MONTH) -> np.ndarray:
    """Batch version of LagEwmaVol: (N,) monthly vols from the (T, N) history of rows <= t."""
    r = np.atleast_2d(np.asarray(returns, float))
    est = LagEwmaVol(r.shape[1], half_life, max_lag, floor_frac, days)
    for row in r:
        est.update(row)
    return est.monthly_vol()


# ---------------------------------------------------------------- GARCH(1,1), the alternative


@dataclass(frozen=True)
class Garch11:
    """sigma^2_{t+1} = omega + a r_t^2 + b sigma^2_t, with omega = long_run (1 - a - b)."""

    a: float
    b: float
    long_run: float

    @property
    def omega(self) -> float:
        return self.long_run * (1 - self.a - self.b)

    @property
    def persistence(self) -> float:
        return self.a + self.b


def garch_filter(params: Garch11, r: np.ndarray) -> tuple[np.ndarray, float]:
    """Conditional variances of a return series (T,) and the one-day-ahead variance after it.

    sigma^2_0 starts at the long-run variance. Returns (sigma2 (T,), sigma2_next).
    """
    r = np.asarray(r, float)
    x = params.omega + params.a * r**2
    y, _ = lfilter([1.0], [1.0, -params.b], x, zi=[params.b * params.long_run])
    sigma2 = np.concatenate([[params.long_run], y[:-1]])
    return sigma2, float(y[-1])


def _garch_nll(theta: np.ndarray, r: np.ndarray, long_run: float) -> float:
    p, k = theta
    params = Garch11(a=p * k, b=p * (1 - k), long_run=long_run)
    s2, _ = garch_filter(params, r)
    s2 = np.maximum(s2, 1e-12 * long_run)
    return 0.5 * float(np.sum(np.log(s2) + r**2 / s2))


def fit_garch11(r: np.ndarray, max_persistence: float = 0.999) -> Garch11:
    """Gaussian QMLE of GARCH(1,1) with variance targeting (DECISIONS 8).

    r: (T,) daily excess returns. The long-run variance is mean(r^2) (zero-mean returns), so only
    the persistence p = a + b and the ARCH share a/p are optimized (L-BFGS-B, bounded).
    """
    r = np.asarray(r, float)
    if len(r) < 50 or not np.isfinite(r).all():
        raise ValueError("GARCH needs at least 50 finite returns")
    long_run = float(np.mean(r**2))
    if long_run <= 0:
        raise ValueError("GARCH needs a non-constant return series")
    res = minimize(_garch_nll, x0=np.array([0.95, 0.1]), args=(r, long_run), method="L-BFGS-B",
                   bounds=[(0.0, max_persistence), (1e-4, 1.0)])
    p, k = res.x
    return Garch11(a=float(p * k), b=float(p * (1 - k)), long_run=long_run)


def garch_monthly_variance(params: Garch11, sigma2_next: np.ndarray | float,
                           days: int = DAYS_PER_MONTH) -> np.ndarray | float:
    """Eq. 21: sum over h = 1..days of [sbar^2 + (a + b)^(h-1) (sigma^2_{t+1} - sbar^2)]."""
    p = params.persistence
    geom = days if p == 1 else (1 - p**days) / (1 - p)
    return days * params.long_run + geom * (np.asarray(sigma2_next) - params.long_run)


class GarchVol:
    """Streaming GARCH(1,1) monthly vols for N assets, refit every `refit_every` days.

    Keeps up to `fit_window` past rows; each refit fits every asset on them, then filters to get
    sigma^2_{t+1}. Between refits sigma^2_{t+1} is updated by the recursion. Before
    `min_obs` rows the forecast falls back to the default LagEwmaVol.
    """

    def __init__(self, n_assets: int, refit_every: int = DAYS_PER_YEAR, fit_window: int = 1000,
                 min_obs: int = 250, days: int = DAYS_PER_MONTH):
        self.n_assets, self.refit_every, self.days, self.min_obs = n_assets, refit_every, days, min_obs
        self._hist: deque[np.ndarray] = deque(maxlen=fit_window)
        self._fallback = LagEwmaVol(n_assets, days=days)
        self.params: list[Garch11] | None = None
        self._sigma2_next: np.ndarray | None = None
        self._since_fit = 0

    def _refit(self) -> None:
        h = np.array(self._hist)
        self.params = [fit_garch11(h[:, i]) for i in range(self.n_assets)]
        self._sigma2_next = np.array([garch_filter(p, h[:, i])[1] for i, p in enumerate(self.params)])
        self._since_fit = 0

    def update(self, r: np.ndarray) -> None:
        """Add the return row of day t, (N,)."""
        r = np.asarray(r, float)
        self._hist.append(r)
        self._fallback.update(r)
        if self.params is not None:
            a = np.array([p.a for p in self.params])
            b = np.array([p.b for p in self.params])
            om = np.array([p.omega for p in self.params])
            self._sigma2_next = om + a * r**2 + b * self._sigma2_next
            self._since_fit += 1
        if len(self._hist) >= self.min_obs and (self.params is None or self._since_fit >= self.refit_every):
            self._refit()

    def monthly_vol(self) -> np.ndarray:
        """(N,) monthly vol forecasts (eq. 21), decimal."""
        if self.params is None:
            return self._fallback.monthly_vol()
        var = np.array([garch_monthly_variance(p, s, self.days) for p, s in zip(self.params, self._sigma2_next)])
        return np.sqrt(var)


def annualize_monthly(vol_month: np.ndarray | float) -> np.ndarray | float:
    """Monthly vol -> annual vol, x sqrt(12)."""
    return np.asarray(vol_month) * math.sqrt(DAYS_PER_YEAR / DAYS_PER_MONTH)

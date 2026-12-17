"""Simulated alpha with a target information coefficient (writeup §2-3; SPEC §2).

The simulator knows alpha_true (eq. 4) and degrades it into a unit-variance score z_t whose
cross-sectional correlation with alpha_true is IC_t in population (eq. 5). IC_t follows a discrete
Ornstein-Uhlenbeck process (eq. 11) fitted from a confidence interval (eq. 12). The idiosyncratic
error is a persistent AR(1), optionally with a factor component (eq. 6-8). The optimizer sees only
alpha_hat = IC * sigma_hat * z (eq. 9).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .constants import ERROR_PHI, IC_CLIP


def _standardize(x: np.ndarray) -> np.ndarray:
    """Cross-sectional demean and divide by the population sd (DECISIONS 6)."""
    x = np.asarray(x, float)
    c = x - x.mean()
    sd = c.std()
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("cannot standardize a constant cross-section")
    return c / sd


@dataclass(frozen=True)
class ICProcess:
    """Stationary OU process for the daily skill IC_t: dIC = theta (mu - IC) dt + sigma dW.

    mu: long-run IC; s: stationary sd; theta: mean-reversion speed per day (ln 2 / half-life).
    """

    mu: float
    s: float
    theta: float

    def __post_init__(self):
        if not (self.s >= 0 and self.theta > 0 and abs(self.mu) < 1):
            raise ValueError("ICProcess needs s >= 0, theta > 0 and |mu| < 1")

    @classmethod
    def from_interval(cls, ic_min: float, ic_max: float, half_life: float,
                      n_sd: float = 2.5) -> "ICProcess":
        """Eq. 12: the interval [min, max] is mu +- n_sd * s (stationary), theta = ln 2 / half-life."""
        if not ic_max > ic_min or half_life <= 0 or n_sd <= 0:
            raise ValueError("need ic_max > ic_min, half_life > 0 and n_sd > 0")
        return cls(mu=(ic_min + ic_max) / 2, s=(ic_max - ic_min) / (2 * n_sd),
                   theta=math.log(2) / half_life)

    @property
    def sigma(self) -> float:
        """Diffusion coefficient of the SDE, sigma_IC = s sqrt(2 theta)."""
        return self.s * math.sqrt(2 * self.theta)

    @property
    def decay(self) -> float:
        """One-day autoregressive coefficient e^{-theta}."""
        return math.exp(-self.theta)

    @property
    def shock_sd(self) -> float:
        """Sd of the daily shock of the exact discretization, s sqrt(1 - e^{-2 theta})."""
        return self.s * math.sqrt(1 - math.exp(-2 * self.theta))

    @property
    def half_life(self) -> float:
        return math.log(2) / self.theta

    def simulate(self, n_days: int, rng: np.random.Generator, ic0: float | None = None) -> np.ndarray:
        """Eq. 11, the exact discretization: (n_days,) path clipped to +-IC_CLIP (DECISIONS 5).

        The first value is ic0, or a draw from the stationary distribution N(mu, s^2).
        """
        if n_days < 1:
            raise ValueError("n_days must be positive")
        out = np.empty(n_days)
        out[0] = self.mu + self.s * rng.standard_normal() if ic0 is None else ic0
        shocks = rng.standard_normal(n_days - 1) * self.shock_sd
        a = self.decay
        for t in range(1, n_days):
            out[t] = self.mu + a * (out[t - 1] - self.mu) + shocks[t - 1]
        return np.clip(out, -IC_CLIP, IC_CLIP)


def remove_luck(s_obs: float, mu_ic: float, n_assets: int) -> float:
    """Skill sd from the sd of observed daily ICs: s^2 = s_obs^2 - (1 - mu^2) / N (writeup §3).

    Raises if the observed spread is no larger than the luck alone.
    """
    luck = (1 - mu_ic**2) / n_assets
    if s_obs**2 <= luck:
        raise ValueError(f"observed IC sd {s_obs:.4f} is within luck ({math.sqrt(luck):.4f}): no skill spread left")
    return math.sqrt(s_obs**2 - luck)


def luck_sd(ic: float, n_assets: int) -> float:
    """Approximate sd of the realized daily IC around the skill IC: sqrt((1 - IC^2) / N)."""
    return math.sqrt((1 - ic**2) / n_assets)


class ErrorProcess:
    """Persistent idiosyncratic error eta_t (eq. 6-8), standardized cross-sectionally each day.

    Raw state: eta~ = sqrt(psi / K) gamma g + sqrt(1 - psi) u, where g (K,) and u (N,) are AR(1)
    with autocorrelation phi and unit stationary variance and gamma (N, K) has i.i.d. N(0, 1)
    loadings drawn once. With n_factors = 0 the raw state is u. The raw state is carried forward;
    step() returns its demeaned, unit-sd version.
    """

    def __init__(self, n_assets: int, rng: np.random.Generator, phi: float = ERROR_PHI,
                 n_factors: int = 0, factor_share: float = 0.0):
        if n_assets < 2 or not -1 < phi < 1 or n_factors < 0 or not 0 <= factor_share < 1:
            raise ValueError("need n_assets >= 2, |phi| < 1, n_factors >= 0, 0 <= factor_share < 1")
        if n_factors == 0 and factor_share > 0:
            raise ValueError("factor_share > 0 needs n_factors > 0")
        self.n_assets, self.phi, self.n_factors, self.factor_share = n_assets, phi, n_factors, factor_share
        self._rng = rng
        self._innov = math.sqrt(1 - phi**2)
        self.u = rng.standard_normal(n_assets)
        self.g = rng.standard_normal(n_factors)
        self.gamma = rng.standard_normal((n_assets, n_factors))

    @property
    def raw(self) -> np.ndarray:
        """Current raw state eta~ (N,), before cross-sectional standardization."""
        out = math.sqrt(1 - self.factor_share) * self.u
        if self.n_factors:
            out = out + math.sqrt(self.factor_share / self.n_factors) * (self.gamma @ self.g)
        return out

    def step(self, mask: np.ndarray | None = None) -> np.ndarray:
        """Advance the AR(1) states one day and return eta_t (N,), mean 0 and sd 1.

        mask: boolean (N,) of the assets in the cross-section today (a changing universe). The raw
        state of every asset keeps evolving; eta is standardized over the masked assets only and is
        0 for the others.
        """
        self.u = self.phi * self.u + self._innov * self._rng.standard_normal(self.n_assets)
        if self.n_factors:
            self.g = self.phi * self.g + self._innov * self._rng.standard_normal(self.n_factors)
        if mask is None:
            return _standardize(self.raw)
        mask = np.asarray(mask, bool)
        if mask.shape != (self.n_assets,) or mask.sum() < 2:
            raise ValueError("mask must be a boolean (N,) array with at least two assets")
        out = np.zeros(self.n_assets)
        out[mask] = _standardize(self.raw[mask])
        return out


def simulate_scores(alpha_true: np.ndarray, ic: float, eta: np.ndarray,
                    orthogonalize: bool = False) -> np.ndarray:
    """Eq. 5: z = IC (alpha_true - mu) / sigma_{t+1} + sqrt(1 - IC^2) eta, unit variance.

    alpha_true: (N,) next-day residual returns; eta: (N,) standardized error.
    orthogonalize=True removes the chance overlap of eta with alpha_true ("luck") so the realized
    IC equals `ic` exactly; it is a side check only (writeup §2 remark), never the default.
    """
    if abs(ic) > 1:
        raise ValueError("|IC| must be at most 1")
    a = _standardize(alpha_true)
    e = np.asarray(eta, float)
    if orthogonalize:
        e = _standardize(e - (e @ a / len(a)) * a)
    return ic * a + math.sqrt(1 - ic**2) * e


def simulated_alpha(z: np.ndarray, sigma_target: float, mu: float = 0.0) -> np.ndarray:
    """alpha_sim = sigma_t z + mu_t (eq. 5): the score rescaled to a target dispersion."""
    return sigma_target * np.asarray(z, float) + mu


def expected_residual_return(z: np.ndarray, ic: float, sigma_hat: float) -> np.ndarray:
    """Eq. 9: alpha_hat = E[alpha_true | z] = IC sigma_hat z, the optimizer's input (decimal/day)."""
    return ic * sigma_hat * np.asarray(z, float)


def dispersion_forecast(past_residuals: np.ndarray, half_life: float = 21.0) -> float:
    """sigma_hat_t: EWMA (weights normalized) of the daily cross-sectional variance of residuals.

    past_residuals: (T, N) residual returns of rows <= t (most recent last). Returns a daily sd.
    """
    r = np.asarray(past_residuals, float)
    if r.ndim != 2 or len(r) == 0:
        raise ValueError("past_residuals must be a non-empty (T, N) array")
    var = r.var(axis=1)
    delta = 2 ** (-1 / half_life)
    w = delta ** np.arange(len(var) - 1, -1, -1, dtype=float)
    return float(math.sqrt(w @ var / w.sum()))


def realized_ic(scores: np.ndarray, alpha_true: np.ndarray) -> float:
    """Pearson cross-sectional correlation of the scores with the realized residual returns."""
    return float(np.corrcoef(scores, alpha_true)[0, 1])

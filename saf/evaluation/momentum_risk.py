"""A fixed momentum signal and long-only correlation-aware tracking-risk tilts.

Daily inputs are decimal simple total returns on timezone-naive exchange-local
session dates. Covariance and tracking budgets are annualized. No forecast
returns, future observations, short positions or borrowing are introduced.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def momentum_scores(daily: pd.DataFrame, asof: pd.Period, assets: list[str]) -> np.ndarray:
    """Return centered, bounded cross-sectional ranks of 12-minus-1 momentum.

    Compound calendar months asof-11 through asof-1, inclusive. The complete
    origin month is skipped. Every selected asset must have finite simple
    returns in all eleven calendar months; no filling or asset dropping occurs.
    Average ranks resolve ties deterministically. Scores lie in [-1, 1] and
    sum to zero; equal cumulative returns produce zero scores for all assets.
    """
    if (
        not isinstance(daily.index, pd.DatetimeIndex)
        or daily.index.tz is not None
        or daily.index.hasnans
        or daily.index.has_duplicates
        or not daily.index.is_monotonic_increasing
        or daily.columns.has_duplicates
    ):
        raise ValueError("Daily returns need sorted, unique timezone-naive session dates and IDs.")
    if len(assets) < 2 or len(set(assets)) != len(assets):
        raise ValueError("Momentum requires at least two distinct selected assets.")
    if not set(assets) <= set(daily.columns):
        raise ValueError("A selected momentum asset is missing from daily returns.")
    if not isinstance(asof, pd.Period) or asof.freqstr != "M":
        raise ValueError("asof must be a monthly pandas Period.")
    periods = daily.index.to_period("M")
    selected = (periods >= asof - 11) & (periods <= asof - 1)
    past = daily.loc[selected, assets]
    observed = list(past.index.to_period("M").unique())
    expected = list(pd.period_range(asof - 11, asof - 1, freq="M"))
    if observed != expected:
        raise ValueError(
            "Momentum requires eleven consecutive observed historical calendar months."
        )
    values = past.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < -1).any():
        raise ValueError("Momentum history must contain finite, complete simple returns >= -1.")
    with np.errstate(over="ignore", invalid="ignore"):
        cumulative = np.prod(1 + values, axis=0) - 1
    if not np.isfinite(cumulative).all():
        raise ValueError("Compounded momentum returns must be finite.")
    ranks = pd.Series(cumulative).rank(method="average").to_numpy()
    return 2 * (ranks - (len(assets) + 1) / 2) / (len(assets) - 1)


def solve_momentum_tracking(
    covariance: np.ndarray,
    scores: np.ndarray,
    max_weight: float = 0.25,
    tracking_budget: float = 0.05,
) -> np.ndarray:
    """Maximize a common momentum score within annual tracking risk of equal weight.

    Solve max scores'w with sum(w)=1, 0<=w<=max_weight and
    (w-b)'covariance(w-b)<=tracking_budget**2, where b is equal weight.
    The 5% annual tracking-risk default is a fixed experimental design choice,
    not a value fitted to test Sharpe. It is forecast active risk, not a guarantee
    about subsequently realized tracking error or total portfolio volatility.
    """
    cov = np.asarray(covariance, dtype=float)
    alpha = np.asarray(scores, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] < 2:
        raise ValueError("Momentum tilts require a square covariance for at least two assets.")
    n = cov.shape[0]
    if alpha.shape != (n,) or not np.isfinite(cov).all() or not np.isfinite(alpha).all():
        raise ValueError("Covariance and aligned momentum scores must be finite and complete.")
    if not np.isfinite(max_weight) or not 1 / n - 1e-12 <= max_weight <= 1:
        raise ValueError("The maximum stock weight is infeasible for this asset count.")
    if not np.isfinite(tracking_budget) or tracking_budget < 0:
        raise ValueError("The annual tracking-risk budget must be finite and nonnegative.")
    scale = float(np.trace(cov) / n)
    if scale <= 0 or (np.diag(cov) <= 0).any():
        raise ValueError("Covariance must have positive stock variances.")
    if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-12 * max(1, scale)):
        raise ValueError("Covariance must be symmetric.")
    cov = (cov + cov.T) / 2
    normalized = cov / scale
    if np.linalg.eigvalsh(normalized).min() < -1e-10:
        raise ValueError("Covariance must be positive semidefinite.")
    benchmark = np.full(n, 1 / n)
    if tracking_budget == 0 or max_weight <= 1 / n + 1e-12 or np.ptp(alpha) == 0:
        return benchmark
    # Translation and positive scaling preserve the common linear objective.
    alpha = alpha - alpha.mean()
    alpha /= np.max(np.abs(alpha))
    tilt_scale = tracking_budget / np.sqrt(scale)
    budget_scaled = tilt_scale**2

    def risk_squared(weights):
        active = weights - benchmark
        return float(np.einsum("i,ij,j->", active, normalized, active))

    def tilt_risk(tilt):
        return float(np.einsum("i,ij,j->", tilt, normalized, tilt))

    def tilt_risk_gradient(tilt):
        return 2 * np.einsum("ij,j->i", normalized, tilt)

    # Optimize dimensionless active tilts z with w=b+tilt_scale*z. Their
    # tracking constraint z'normalized_cov*z<=1 stays well scaled even for a
    # small annual risk budget. Positive scaling does not change the objective.
    result = minimize(
        lambda z: -float(alpha @ z),
        np.zeros(n),
        jac=lambda z: -alpha,
        method="SLSQP",
        bounds=[(-1 / n / tilt_scale, (max_weight - 1 / n) / tilt_scale)] * n,
        constraints=[
            {"type": "eq", "fun": lambda z: z.sum(), "jac": lambda z: np.ones(n)},
            {
                "type": "ineq",
                "fun": lambda z: 1 - tilt_risk(z),
                "jac": lambda z: -tilt_risk_gradient(z),
            },
        ],
        options={"ftol": 1e-8, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"Momentum tracking-risk optimization failed: {result.message}")
    weights = benchmark + tilt_scale * result.x
    if (
        not np.isfinite(weights).all()
        or abs(weights.sum() - 1) > 1e-8
        or weights.min() < -1e-8
        or weights.max() > max_weight + 1e-8
        or risk_squared(weights) > budget_scaled + 1e-8 * max(1, budget_scaled)
        or alpha @ weights < alpha @ benchmark - 1e-8
    ):
        raise RuntimeError(
            "Momentum optimizer violated portfolio risk, weight or objective checks."
        )
    # Remove roundoff-only negatives, then recheck the actual returned weights.
    weights = np.maximum(weights, 0)
    weights /= weights.sum()
    if weights.max() > max_weight + 1e-8 or risk_squared(weights) > budget_scaled + 1e-8:
        raise RuntimeError("Normalized momentum weights violate portfolio constraints.")
    return weights

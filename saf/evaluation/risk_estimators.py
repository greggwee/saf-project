"""Common historical volatilities and forecast-independent correlation baselines.

Inputs are decimal simple daily total returns on sorted, timezone-naive exchange
session dates. Volatilities are annual standard deviations using 252 sessions.
The caller supplies history already cut at the forecast origin; this module
never reads a future observation or any archived correlation forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EWMA_DECAY = 0.94
ANNUAL_SESSIONS = 252


def _history(frame: pd.DataFrame, observations: int, name: str) -> np.ndarray:
    if not isinstance(frame, pd.DataFrame) or len(frame) != observations:
        raise ValueError(f"{name} must contain exactly {observations} session rows.")
    if (
        not isinstance(frame.index, pd.DatetimeIndex)
        or frame.index.tz is not None
        or frame.index.hasnans
        or frame.index.has_duplicates
        or not frame.index.is_monotonic_increasing
        or not frame.index.equals(frame.index.normalize())
    ):
        raise ValueError(f"{name} needs sorted, unique timezone-naive session dates.")
    if (
        len(frame.columns) < 2
        or frame.columns.has_duplicates
        or any(not isinstance(asset, str) or not asset.strip() for asset in frame.columns)
    ):
        raise ValueError(f"{name} needs at least two unique, nonempty string security IDs.")
    try:
        values = frame.to_numpy(dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric decimal simple returns.") from exc
    if not np.isfinite(values).all() or (values < -1).any():
        raise ValueError(f"{name} returns must be finite, complete and no less than -1.")
    return values


def _ledoit_wolf_covariance(centered: np.ndarray) -> tuple[np.ndarray, float]:
    """Classic Ledoit-Wolf covariance shrinkage toward trace(S)/p times identity.

    S uses the maximum-likelihood 1/n divisor on already centered observations.
    beta estimates fourth-moment covariance noise, delta measures distance from
    the scaled identity, and shrinkage is clipped beta/delta. This is the
    ordinary Ledoit-Wolf estimator, not OAS or constant-correlation shrinkage.
    """
    n, p = centered.shape
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        empirical = np.einsum("ni,nj->ij", centered, centered, optimize=False) / n
        mean_variance = float(np.trace(empirical) / p)
        target = np.eye(p) * mean_variance
        delta = float(np.sum((empirical - target) ** 2) / p)
        squared_norms = np.einsum("ni,ni->n", centered, centered, optimize=False)
        fourth_moment = float(np.mean(squared_norms**2))
        beta = (fourth_moment - float(np.sum(empirical**2))) / (p * n)
        shrinkage = 0.0 if delta == 0 else float(np.clip(beta / delta, 0.0, 1.0))
        shrunk = (1 - shrinkage) * empirical + shrinkage * target
    return shrunk, shrinkage


def _correlation(covariance: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diag(covariance))
    if not np.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError("Correlation baselines require positive stock variances.")
    corr = covariance / np.outer(sd, sd)
    corr = np.clip((corr + corr.T) / 2, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    if not np.isfinite(corr).all():
        raise ValueError("Correlation estimation produced nonfinite values.")
    return corr


def common_risk_inputs(
    past63: pd.DataFrame,
    past252: pd.DataFrame,
    volatility: str = "ewma94",
) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """Return common stock vols, two historical correlations and diagnostics.

    ``ewma94`` uses zero-mean squared returns over exactly 252 sessions, weighted
    by 0.94**age and normalized to sum to one. ``sample63`` uses the 63-session
    sample variance with ddof=1. Both are annualized by 252. The same chosen
    volatilities must be used for every correlation method being compared.

    Baselines both use CENTERED past63 returns: ordinary Pearson correlation and
    classic scaled-identity Ledoit-Wolf covariance converted to correlation.
    Afterward the caller replaces each baseline's diagonal volatility with the
    same common sd vector. Thus the Ledoit-Wolf baseline here is a correlation
    comparison, not a comparison with its original full covariance estimator.

    Windows must have the same ordered security IDs and past63 must exactly
    match the final 63 session dates/values of past252. No filling, centering of
    the zero-mean EWMA, forecast adaptation, or mutation of inputs occurs.
    """
    if volatility not in {"ewma94", "sample63"}:
        raise ValueError("Volatility mode must be ewma94 or sample63.")
    short = _history(past63, 63, "past63")
    long = _history(past252, 252, "past252")
    if not past63.columns.equals(past252.columns):
        raise ValueError("Historical windows must have identically ordered security IDs.")
    if not past63.index.equals(past252.index[-63:]) or not np.array_equal(short, long[-63:]):
        raise ValueError("past63 must exactly match the final 63 sessions of past252.")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            centered = short - short.mean(axis=0)
            sample_cov = np.einsum("ni,nj->ij", centered, centered, optimize=False) / 62
            if (np.diag(sample_cov) <= 0).any():
                raise ValueError("Every stock needs positive past63 sample variance.")
            if volatility == "ewma94":
                weights = EWMA_DECAY ** np.arange(251, -1, -1, dtype=float)
                weights /= weights.sum()
                variance = np.einsum("n,ni,ni->i", weights, long, long, optimize=False)
            else:
                variance = np.diag(sample_cov).copy()
            sd = np.sqrt(variance * ANNUAL_SESSIONS)
            shrunk, coefficient = _ledoit_wolf_covariance(centered)
            correlations = {
                "daily_historical": _correlation(sample_cov),
                "ledoit_wolf": _correlation(shrunk),
            }
    except FloatingPointError as exc:
        raise ValueError("Return scale caused nonfinite risk estimates.") from exc
    if not np.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError("Common historical stock volatilities must be finite and positive.")
    diagnostics = {
        "lw_shrinkage": coefficient,
        "volatility_mode": volatility,
        "decay": EWMA_DECAY if volatility == "ewma94" else None,
        "volatility_observations": 252 if volatility == "ewma94" else 63,
        "correlation_observations": 63,
        "risk_inputs_through": past63.index[-1].date().isoformat(),
    }
    return sd, correlations, diagnostics

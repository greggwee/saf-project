"""Fixed portfolio constructions on every supplied monthly forecast security.

All return observations are decimal simple total returns. Dates are naive
exchange-session dates, risk is annualized, and no strategy sees a realized
target correlation or a return after its signal month. Monthly source names are
retained even when their histories require the explicit common signal prior.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from saf.evaluation.gmv import repair_correlation
from saf.evaluation.universe_allocations import (
    solve_universe_erc,
    solve_universe_maxdiv,
)
from saf.evaluation.universe_risk import UniverseRisk, archived_matrix


def _capped_proportional(scores: np.ndarray, max_weight: float) -> np.ndarray:
    """Normalize positive scores proportionally, saturating exact capital caps."""
    values = np.asarray(scores, dtype=float)
    n = len(values)
    if (
        values.ndim != 1
        or n < 2
        or not np.isfinite(values).all()
        or (values <= 0).any()
        or not np.isfinite(max_weight)
        or not 1 / n - 1e-14 <= max_weight <= 1
    ):
        raise ValueError("Use positive aligned scores and a feasible capital cap.")
    weights = np.zeros(n)
    active = np.ones(n, dtype=bool)
    remaining = 1.0
    for _ in range(n):
        proposed = remaining * values[active] / values[active].sum()
        binding = proposed > max_weight
        if not binding.any():
            weights[active] = proposed
            break
        positions = np.flatnonzero(active)
        weights[positions[binding]] = max_weight
        active[positions[binding]] = False
        remaining = 1.0 - float(weights.sum())
    if abs(weights.sum() - 1) > 1e-12 or weights.max() > max_weight + 1e-12:
        raise RuntimeError("Capped signal normalization failed its constraints.")
    return weights


def universe_momentum_signal(
    daily: pd.DataFrame,
    asof: pd.Period,
    assets: list[str],
    *,
    max_weight: float = 0.25,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Return a common long-only 12-minus-1 momentum portfolio and audit table.

    Compound all daily returns in the eleven calendar months ``asof-11`` through
    ``asof-1``, skipping the entire origin month. A security needs observed finite
    returns on every exchange session in that interval. Otherwise it receives a
    neutral percentile score of 0.5, not an invented return or exclusion. Complete
    histories are ranked only among complete histories, with average ranks for
    ties, and percentile ``(rank-0.5)/number_complete``. All scores are positive.
    Normalize proportionally subject to the same long-only capital cap.

    Missing-data eligibility uses past information only. The neutral score gives
    an incompletely observed security equal weight before any common cap binds;
    it does not change which securities participate in the forecast universe.
    """
    if (
        not isinstance(daily.index, pd.DatetimeIndex)
        or daily.index.tz is not None
        or daily.index.hasnans
        or daily.index.has_duplicates
        or not daily.index.is_monotonic_increasing
        or daily.columns.has_duplicates
    ):
        raise ValueError(
            "Daily history needs sorted unique naive session dates and IDs."
        )
    if len(assets) < 2 or len(set(assets)) != len(assets):
        raise ValueError("Momentum needs at least two distinct stock identifiers.")
    asof = pd.Period(asof, freq="M")
    periods = daily.index.to_period("M")
    selected = (periods >= asof - 11) & (periods <= asof - 1)
    past = daily.loc[selected].reindex(columns=assets)
    expected = list(pd.period_range(asof - 11, asof - 1, freq="M"))
    if list(past.index.to_period("M").unique()) != expected:
        raise ValueError(
            "Momentum needs eleven consecutive historical calendar months."
        )
    values = past.to_numpy(dtype=float)
    observed = np.isfinite(values)
    if np.isinf(values).any() or (values[observed] < -1).any():
        raise ValueError("Observed momentum returns must be finite and >= -1.")
    complete = observed.all(axis=0)
    cumulative = np.full(len(assets), np.nan)
    scores = np.full(len(assets), 0.5)
    if complete.any():
        with np.errstate(over="ignore", invalid="ignore"):
            cumulative[complete] = np.prod(1 + values[:, complete], axis=0) - 1
        if not np.isfinite(cumulative[complete]).all():
            raise ValueError("Compounded momentum returns must be finite.")
        ranks = pd.Series(cumulative[complete]).rank(method="average").to_numpy()
        scores[complete] = (ranks - 0.5) / complete.sum()
    weights = _capped_proportional(scores, max_weight)
    diagnostics = pd.DataFrame(
        {
            "asof_month": asof,
            "target_month": asof + 1,
            "stock": assets,
            "momentum_start_month": asof - 11,
            "momentum_end_month": asof - 1,
            "available_sessions": observed.sum(axis=0),
            "required_sessions": len(past),
            "neutral_signal_prior_used": ~complete,
            "momentum_total_return": cumulative,
            "momentum_percentile": scores,
            "common_momentum_weight": weights,
        }
    )
    return weights, diagnostics


def _portfolio_variance(weights: np.ndarray, covariance: np.ndarray) -> float:
    variance = float(
        np.einsum("i,ij,j->", weights, covariance, weights, optimize=False)
    )
    if not np.isfinite(variance) or variance < -1e-12:
        raise FloatingPointError("Invalid predicted portfolio variance.")
    return max(variance, 0.0)


def build_universe_strategy_targets(
    frame: pd.DataFrame,
    risk: UniverseRisk,
    daily_raw: pd.DataFrame,
    execution_date: pd.Timestamp,
    *,
    max_weight: float = 0.25,
    target_volatility: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build three fixed strategy families for Corrlib, LW and PCA5, plus a control.

    Inputs are one native archive month, a causal ``UniverseRisk`` in identical
    security order, unmodified daily histories, and the known next-session close.
    Return target rows compatible with ``simulate_universe_portfolios``, one row
    of construction diagnostics per strategy, and stock-level momentum-prior
    diagnostics. All source IDs receive a row, including zero-weight positions.

    Families: ``maxdiv``, ``erc``, and ``momentum_vol10``. The last family holds
    the SAME common momentum portfolio for every model, investing a fraction
    min(target annual volatility / predicted annual volatility, 1); the rest is
    cash. ``fixed_momentum`` is the unscaled common portfolio, with no correlation
    input. The 10% volatility target is a fixed design, not fitted to outcomes.
    """
    required = {"month", "target_month", "i", "j", "corrlib"}
    if frame.empty or not required.issubset(frame):
        raise ValueError(
            "Supply a nonempty native forecast month and correlation column."
        )
    origins = pd.PeriodIndex(frame.month, freq="M")
    targets = pd.PeriodIndex(frame.target_month, freq="M")
    if (
        origins.hasnans
        or targets.hasnans
        or origins.nunique() != 1
        or targets.nunique() != 1
        or targets[0] != origins[0] + 1
    ):
        raise ValueError(
            "Native forecasts need one origin and its following target month."
        )
    asof, target_month = origins[0], targets[0]
    source_assets = {str(int(value)) for value in set(frame.i) | set(frame.j)}
    if source_assets != set(risk.assets) or len(risk.assets) != len(source_assets):
        raise ValueError(
            "Risk inputs must retain exactly the native monthly forecast stocks."
        )
    if set(risk.correlations) != {"shrinkage", "pca5"}:
        raise ValueError(
            "Risk inputs require the unchanged shrinkage and PCA5 baselines."
        )
    execution_date = pd.Timestamp(execution_date)
    if (
        pd.isna(risk.signal_date)
        or risk.signal_date.to_period("M") != asof
        or pd.isna(execution_date)
        or execution_date.to_period("M") != target_month
        or execution_date <= risk.signal_date
    ):
        raise ValueError("Signal must precede its next-month execution close.")
    if not np.isfinite(target_volatility) or target_volatility <= 0:
        raise ValueError("Target annual volatility must be positive and finite.")
    n = len(risk.assets)
    variances = np.asarray(risk.annual_variances, dtype=float)
    if (
        variances.shape != (n,)
        or not np.isfinite(variances).all()
        or (variances <= 0).any()
    ):
        raise ValueError("Supply positive aligned common annual stock variances.")
    if not np.isfinite(max_weight) or not 1 / n - 1e-14 <= max_weight <= 1:
        raise ValueError("Capital cap is infeasible for this month's source universe.")
    momentum, signal_diagnostics = universe_momentum_signal(
        daily_raw, asof, risk.assets, max_weight=max_weight
    )
    correlations = dict(risk.correlations)
    correlations["corrlib"], absent_pairs = archived_matrix(
        frame, risk.assets, "corrlib", risk.correlations["shrinkage"]
    )
    vol_product = np.sqrt(np.outer(variances, variances))
    target_rows, diagnostic_rows = [], []

    def record(family, model, weights, covariance, construction):
        weights = np.asarray(weights, dtype=float)
        if (
            weights.shape != (n,)
            or not np.isfinite(weights).all()
            or weights.min() < 0
            or weights.max() > max_weight + 1e-10
            or weights.sum() > 1 + 1e-10
        ):
            raise RuntimeError(
                "Strategy targets violate long-only capital constraints."
            )
        strategy = family if model == "common" else f"{family}__{model}"
        variance = (
            _portfolio_variance(weights, covariance)
            if covariance is not None
            else np.nan
        )
        target_rows.append(
            pd.DataFrame(
                {
                    "strategy": strategy,
                    "family": family,
                    "model": model,
                    "asof_month": asof,
                    "target_month": target_month,
                    "signal_date": risk.signal_date,
                    "execution_date": execution_date,
                    "stock": risk.assets,
                    "weight": weights,
                    "is_oracle": False,
                    "forecast_variance": variance,
                }
            )
        )
        diagnostic_rows.append(
            {
                **construction,
                "strategy": strategy,
                "family": family,
                "model": model,
                "asof_month": asof,
                "target_month": target_month,
                "n_assets": n,
                "risky_weight": float(weights.sum()),
                "risky_exposure": float(weights.sum()),
                "target_cash_weight": max(0.0, 1 - float(weights.sum())),
                "portfolio_forecast_variance": variance,
                "sleeve_forecast_variance": construction.get(
                    "sleeve_forecast_variance", variance
                ),
                "forecast_annual_volatility": np.sqrt(variance)
                if np.isfinite(variance)
                else np.nan,
                "max_stock_weight": float(weights.max()),
                "is_oracle": False,
            }
        )

    for model in ["corrlib", "shrinkage", "pca5"]:
        repaired, correction = repair_correlation(correlations[model])
        covariance = repaired * vol_product
        common_diagnostics = {
            "correlation_psd_correction_frobenius": correction,
            "missing_pair_fills": absent_pairs if model == "corrlib" else 0,
            "variance_fit_through": asof,
        }
        for family, solver in [
            ("maxdiv", solve_universe_maxdiv),
            ("erc", solve_universe_erc),
        ]:
            weights, certificate = solver(
                covariance, max_weight, return_diagnostics=True
            )
            record(
                family,
                model,
                weights,
                covariance,
                {**certificate, **common_diagnostics},
            )
        common_variance = _portfolio_variance(momentum, covariance)
        predicted_volatility = np.sqrt(common_variance)
        risky_fraction = (
            min(target_volatility / predicted_volatility, 1.0)
            if predicted_volatility > 0
            else 1.0
        )
        record(
            "momentum_vol10",
            model,
            momentum * risky_fraction,
            covariance,
            {
                **common_diagnostics,
                "target_annual_volatility": target_volatility,
                "sleeve_forecast_variance": common_variance,
                "unscaled_momentum_forecast_volatility": predicted_volatility,
                "neutral_momentum_prior_stocks": int(
                    signal_diagnostics.neutral_signal_prior_used.sum()
                ),
                "solver": "common_rank_momentum_then_long_cash_vol_target",
            },
        )
    record(
        "fixed_momentum",
        "common",
        momentum,
        None,
        {
            "neutral_momentum_prior_stocks": int(
                signal_diagnostics.neutral_signal_prior_used.sum()
            ),
            "solver": "fixed_common_rank_momentum_no_correlation_input",
        },
    )
    return (
        pd.concat(target_rows, ignore_index=True),
        pd.DataFrame(diagnostic_rows),
        signal_diagnostics,
    )

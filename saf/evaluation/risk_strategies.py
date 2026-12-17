"""Correlation-focused allocation experiments with common past-only volatilities.

Forecasts and prices are known at month-end; trade at the next session's close.
Volatilities are annualized decimal-return standard deviations. No forecast of
future expected returns is inferred from correlation alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from saf.evaluation.gmv import matrix_for_month, repair_correlation, solve_gmv
from saf.evaluation.premium import validate_pair_forecasts


def solve_maximum_diversification(covariance: np.ndarray, max_weight: float = 0.25) -> np.ndarray:
    """Maximize (w'asset_vol)/sqrt(w'Cov w), with long-only capped stock weights.

    Solve a convex quadratic program in volatility-normalized weights z:
    min z'Corr z, sum(z)=1, z>=0, z_i/sd_i <= cap*sum(z/sd).
    Recover actual capital weights by normalizing z/sd. Constraints are on
    capital weights, not on the volatility-normalized optimization variables.
    """
    cov = np.asarray(covariance, dtype=float)
    n = len(cov)
    if cov.shape != (n, n) or n < 2 or not np.isfinite(cov).all():
        raise ValueError("Maximum diversification needs a finite square covariance.")
    if not 1 / n - 1e-12 <= max_weight <= 1:
        raise ValueError("Infeasible maximum stock weight.")
    cov = (cov + cov.T) / 2
    if np.linalg.eigvalsh(cov).min() < -1e-9 or (np.diag(cov) <= 0).any():
        raise ValueError("Covariance must be PSD with positive stock variances.")
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    inverse = (1 / sd) / np.mean(1 / sd)
    constraint = max_weight * np.tile(inverse, (n, 1)) - np.diag(inverse)
    result = minimize(
        lambda z: float(z @ corr @ z),
        sd / sd.sum(),  # This corresponds to feasible equal capital weights.
        jac=lambda z: 2 * corr @ z,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=[
            {"type": "eq", "fun": lambda z: z.sum() - 1, "jac": lambda z: np.ones(n)},
            {"type": "ineq", "fun": lambda z: constraint @ z, "jac": lambda z: constraint},
        ],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"Maximum-diversification optimization failed: {result.message}")
    weights = np.maximum(result.x, 0) / sd
    weights /= weights.sum()
    if weights.max() > max_weight + 1e-7:
        raise RuntimeError("Maximum-diversification weights violate the stock cap.")
    return weights


def build_risk_targets(
    forecasts: pd.DataFrame,
    daily: pd.DataFrame,
    *,
    lookback: int = 63,
    target_vol: float = 0.10,
    max_weight: float = 0.25,
    families: tuple[str, ...] = ("vol_target_ew", "max_diversification", "gmv"),
    tracking_budget: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build next-close allocations without reading any future return values.

    Each archived method and a common-window daily_historical baseline receive
    identical stock volatilities and constraints. Vol-target EW holds a fixed
    equal-weight risky basket and scales its exposure to [0,1], leaving cash.
    Maximum diversification and GMV are fully invested. Optional momentum
    tracking uses identical 12-1 rank scores and a 5% annual tracking-risk budget.
    Diagnostics describe the risky sleeve before any cash scaling.
    """
    valid = {"vol_target_ew", "max_diversification", "gmv", "momentum_tracking"}
    if (
        not families
        or len(set(families)) != len(families)
        or set(families) - valid
        or lookback < 2
        or not np.isfinite(target_vol)
        or target_vol <= 0
    ):
        raise ValueError("Use supported distinct families, positive target vol and valid lookback.")
    if (
        not isinstance(daily.index, pd.DatetimeIndex)
        or daily.index.has_duplicates
        or daily.columns.has_duplicates
        or not daily.index.is_monotonic_increasing
    ):
        raise ValueError("Daily returns need unique sorted dates and asset IDs.")
    f = validate_pair_forecasts(forecasts)
    if "daily_historical" in set(f.model):
        raise ValueError("daily_historical is reserved for the past-only benchmark.")
    rows, diagnostics = [], []
    for month, part in f.groupby("target_month", sort=True):
        origin = month - 1
        assets = sorted(set(part.stock_i) | set(part.stock_j))
        if set(assets) - set(daily):
            raise ValueError("Missing return history for a forecast security ID.")
        past = daily.loc[daily.index.to_period("M") <= origin, assets].tail(lookback)
        if len(past) != lookback or not np.isfinite(past.to_numpy()).all():
            raise ValueError(f"Incomplete past-only variance history at {origin}.")
        sd = np.sqrt(past.var(ddof=1).to_numpy() * 252)
        if not np.isfinite(sd).all() or (sd <= 0).any():
            raise ValueError("Historical stock volatilities must be finite and positive.")
        dates = daily.index[daily.index.to_period("M") == month]
        if len(dates) == 0:
            raise ValueError(f"No execution calendar for {month}.")
        covariances, repairs = {}, {}
        for model, pairs in part.groupby("model", sort=True):
            corr, adjustment = repair_correlation(matrix_for_month(pairs, assets))
            covariances[model] = corr * np.outer(sd, sd)
            repairs[model] = adjustment
        corr, adjustment = repair_correlation(past.corr().to_numpy())
        covariances["daily_historical"] = corr * np.outer(sd, sd)
        repairs["daily_historical"] = adjustment
        equal = np.full(len(assets), 1 / len(assets))
        scores = None
        if "momentum_tracking" in families:
            from saf.evaluation.momentum_risk import momentum_scores

            scores = momentum_scores(daily, origin, assets)
        for model, cov in covariances.items():
            for family in families:
                if family == "vol_target_ew":
                    sleeve = equal
                elif family == "max_diversification":
                    sleeve = solve_maximum_diversification(cov, max_weight)
                elif family == "gmv":
                    sleeve = solve_gmv(cov, max_weight)
                else:
                    from saf.evaluation.momentum_risk import solve_momentum_tracking

                    sleeve = solve_momentum_tracking(cov, scores, max_weight, tracking_budget)
                variance = float(sleeve @ cov @ sleeve)
                if not np.isfinite(variance) or variance <= 0:
                    raise ValueError("Portfolio forecast variance must be positive.")
                exposure = (
                    min(1.0, target_vol / np.sqrt(variance)) if family == "vol_target_ew" else 1.0
                )
                strategy = f"{family}__{model}"
                for stock, weight in zip(assets, sleeve * exposure, strict=True):
                    rows.append(
                        {
                            "strategy": strategy,
                            "asof_month": origin,
                            "target_month": month,
                            "signal_date": past.index[-1],
                            "execution_date": dates[0],
                            "stock": stock,
                            "weight": float(weight),
                            "is_oracle": False,
                        }
                    )
                diagnostics.append(
                    {
                        "target_month": month,
                        "asof_month": origin,
                        "strategy": strategy,
                        "family": family,
                        "model": model,
                        "forecast_variance": variance,
                        "forecast_volatility": np.sqrt(variance),
                        "risky_exposure": exposure,
                        "post_trade_forecast_volatility": exposure * np.sqrt(variance),
                        "equal_weight_forecast_variance": float(equal @ cov @ equal),
                        "psd_correction": repairs[model],
                        "lookback": lookback,
                        "variance_fit_through": past.index[-1],
                        "cap_bound_stocks": int((sleeve >= max_weight - 1e-7).sum()),
                        "diversification_ratio": float(sleeve @ sd / np.sqrt(variance)),
                        "sleeve_tracking_volatility": float(
                            np.sqrt(max(0.0, (sleeve - equal) @ cov @ (sleeve - equal)))
                        ),
                    }
                )
        for stock, weight in zip(assets, equal, strict=True):
            rows.append(
                {
                    "strategy": "equal_weight",
                    "asof_month": origin,
                    "target_month": month,
                    "signal_date": past.index[-1],
                    "execution_date": dates[0],
                    "stock": stock,
                    "weight": float(weight),
                    "is_oracle": False,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def score_basket_risk(
    diagnostics: pd.DataFrame, daily: pd.DataFrame, assets: list[str]
) -> pd.DataFrame:
    """Score a fixed EW basket's variance forecasts, separate from trading P&L.

    Realized variance is within-month daily-close sample covariance times 252.
    QLIKE is ratio-log(ratio)-1, with ratio=realized/predicted, so zero is ideal.
    Unlike allocation targets, this retrospective scoring function reads future
    returns. It does not feed any outcome back into portfolio decisions.
    """
    predictions = diagnostics.loc[diagnostics.family == diagnostics.family.iloc[0]].copy()
    if predictions.duplicated(["target_month", "model"]).any():
        raise ValueError("Basket risk predictions must be unique by model/month.")
    rows = []
    equal = np.full(len(assets), 1 / len(assets))
    for month, part in predictions.groupby("target_month", sort=True):
        future = daily.loc[daily.index.to_period("M") == month, assets]
        if len(future) < 3 or not np.isfinite(future.to_numpy()).all():
            raise ValueError("Realized basket-risk scoring requires complete observed returns.")
        realized = float(equal @ (future.cov().to_numpy() * 252) @ equal)
        if realized <= 0:
            raise ValueError("Realized basket variance must be positive.")
        for row in part.itertuples(index=False):
            predicted = row.equal_weight_forecast_variance
            ratio = realized / predicted
            rows.append(
                {
                    "target_month": month,
                    "model": row.model,
                    "predicted_variance": predicted,
                    "realized_variance": realized,
                    "predicted_volatility": np.sqrt(predicted),
                    "realized_volatility": np.sqrt(realized),
                    "qlike": ratio - np.log(ratio) - 1,
                    "squared_variance_error": (predicted - realized) ** 2,
                    "squared_volatility_error": (np.sqrt(predicted) - np.sqrt(realized)) ** 2,
                    "absolute_volatility_error": abs(np.sqrt(predicted) - np.sqrt(realized)),
                }
            )
    return pd.DataFrame(rows)

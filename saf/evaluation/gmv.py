"""Long-only GMV comparison with a daily self-financing ledger and hindsight oracles."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize


def repair_correlation(matrix: np.ndarray, floor: float = 1e-6) -> tuple[np.ndarray, float]:
    """Eigenvalue flooring and unit-diagonal rescaling; return correction norm."""
    c = np.asarray(matrix, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or not np.isfinite(c).all():
        raise ValueError("Correlation matrices must be square and completely observed.")
    c = (c + c.T) / 2
    np.fill_diagonal(c, 1)
    vals, vecs = np.linalg.eigh(c)
    # Apple Accelerate can raise stale floating-point flags on finite matmul.
    # Validate the result explicitly instead of emitting spurious backend warnings.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        fixed = (vecs * np.maximum(vals, floor)) @ vecs.T
    if not np.isfinite(fixed).all():
        raise FloatingPointError("Correlation repair produced nonfinite values.")
    sd = np.sqrt(np.diag(fixed))
    fixed /= np.outer(sd, sd)
    return fixed, float(np.linalg.norm(fixed - c, "fro"))


def solve_gmv(covariance: np.ndarray, max_weight: float = 0.25) -> np.ndarray:
    """Minimise w'Cov w subject to sum(w)=1 and 0<=w<=max_weight (no leverage)."""
    cov = np.asarray(covariance, dtype=float)
    n = len(cov)
    if cov.shape != (n, n) or not np.isfinite(cov).all() or n < 2:
        raise ValueError("GMV requires a finite square covariance matrix of at least two assets.")
    if not 1 / n - 1e-12 <= max_weight <= 1:
        raise ValueError("The maximum weight is infeasible for this month's asset count.")
    cov = (cov + cov.T) / 2
    if np.linalg.eigvalsh(cov).min() < -1e-9:
        raise ValueError("GMV covariance must be positive semidefinite.")
    scale = np.trace(cov) / n
    if scale <= 0:
        raise ValueError("GMV covariance must have positive variance.")
    a = cov / scale
    result = minimize(
        lambda w: float(w @ a @ w),
        np.full(n, 1 / n),
        jac=lambda w: 2 * a @ w,
        method="SLSQP",
        bounds=[(0, max_weight)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"GMV optimisation failed: {result.message}")
    weights = result.x
    if abs(weights.sum() - 1) > 1e-7 or weights.min() < -1e-7 or weights.max() > max_weight + 1e-7:
        raise RuntimeError("GMV weights violate portfolio constraints.")
    return np.maximum(weights, 0) / np.maximum(weights, 0).sum()


def matrix_for_month(forecasts: pd.DataFrame, assets: list[str]) -> np.ndarray:
    """Build a full correlation matrix from unique pairs; fail on missing pairs."""
    n = len(assets)
    if len(forecasts) != n * (n - 1) // 2:
        raise ValueError("Each model needs a complete correlation matrix for the as-of universe.")
    locations = {name: k for k, name in enumerate(assets)}
    c = np.eye(n)
    for row in forecasts.itertuples(index=False):
        i, j = locations[row.stock_i], locations[row.stock_j]
        c[i, j] = c[j, i] = row.correlation
    return c


def build_gmv_targets(
    forecasts: pd.DataFrame,
    daily: pd.DataFrame,
    target_covariances: dict,
    *,
    lookback: int = 252,
    max_weight: float = 0.25,
    realized_correlations: pd.DataFrame | None = None,
    include_correlation_oracle: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build causal model weights, plus explicitly labelled hindsight benchmarks.

    The forecast table at t defines the universe. Missing future returns never
    remove an asset. Both correlation models use the same trailing daily variances.
    The oracle variants are isolated in this function from the causal forecasts.
    The correlation oracle uses supplied pair targets when available. If any
    supplied label is missing, omit that hindsight strategy for the whole
    comparison while retaining every causal forecast asset. The full
    covariance oracle uses the supplied covariance store, else future daily-close
    sample covariance. Intraday pair targets and daily-close covariance can differ.
    """
    if lookback < 2:
        raise ValueError("Variance lookback must be at least two observations.")
    rows, diagnostics = [], []
    reserved = {"equal_weight", "oracle_correlation", "oracle_full_cov"}
    if reserved.intersection(forecasts.model.unique()):
        raise ValueError("A supplied model name conflicts with a GMV benchmark.")
    if realized_correlations is not None:
        from saf.evaluation.accuracy import validate_realized

        realized_correlations = validate_realized(
            realized_correlations, allow_missing_labels=True
        )
        keys = ["target_month", "stock_i", "stock_j"]
        support = forecasts[keys].drop_duplicates().merge(
            realized_correlations[keys + ["realized_correlation"]],
            on=keys, how="left", validate="one_to_one",
        )
        if support.realized_correlation.isna().any():
            include_correlation_oracle = False
    for target_month, frame in forecasts.groupby("target_month", sort=True):
        asof = target_month - 1
        assets = sorted(set(frame.stock_i) | set(frame.stock_j))
        missing = set(assets) - set(daily.columns)
        if missing:
            raise ValueError(f"No return history for asset IDs {sorted(missing)}.")
        past = daily.loc[daily.index.to_period("M") <= asof, assets].tail(lookback)
        if len(past) < lookback or not np.isfinite(past.to_numpy()).all():
            raise ValueError(
                f"Incomplete as-of variance history at {asof}; supply valid past returns."
            )
        dates = daily.index[daily.index.to_period("M") == target_month]
        if len(dates) < 3:
            raise ValueError(f"No holding-period return calendar for {target_month}.")
        variances = past.var(ddof=1).to_numpy() * 252
        if (variances <= 0).any():
            raise ValueError("As-of variances must be positive.")
        sd = np.sqrt(variances)
        # Retrospective oracle/evaluation data, never used for model weights.
        if target_month in target_covariances:
            realized = target_covariances[target_month].loc[assets, assets].to_numpy()
        else:
            future = daily.loc[dates, assets]
            if not np.isfinite(future.to_numpy()).all():
                raise ValueError(
                    f"Missing realized returns in {target_month}; do not fill with zero or drop stocks."
                )
            realized = future.cov().to_numpy() * 252
        if not np.isfinite(realized).all() or (np.diag(realized) <= 0).any():
            raise ValueError(
                f"Missing realized covariance for {target_month}; universe must be fixed at signal time."
            )
        realized_sd = np.sqrt(np.diag(realized))
        future_cov_corr, _ = repair_correlation(realized / np.outer(realized_sd, realized_sd))
        oracle_corr = future_cov_corr
        if include_correlation_oracle and realized_correlations is not None:
            observed = realized_correlations.loc[realized_correlations.target_month == target_month]
            observed = observed.loc[observed.stock_i.isin(assets) & observed.stock_j.isin(assets)]
            oracle_corr, _ = repair_correlation(
                matrix_for_month(
                    observed.rename(columns={"realized_correlation": "correlation"}), assets
                )
            )
        covariances = {}
        for model, pairs in frame.groupby("model", sort=True):
            corr = matrix_for_month(pairs, assets)
            corrected, correction = repair_correlation(corr)
            cov = corrected * np.outer(sd, sd)
            covariances[model] = cov
            raw_cov = corr * np.outer(sd, sd)
            diagnostics.append(
                {
                    "target_month": target_month,
                    "model": model,
                    "covariance_rmse": np.sqrt(np.mean((raw_cov - realized) ** 2)),
                    "correlation_psd_correction_frobenius": correction,
                    "variance_fit_through": asof,
                    "n_assets": len(assets),
                }
            )
        if include_correlation_oracle:
            covariances["oracle_correlation"] = oracle_corr * np.outer(sd, sd)
        covariances["oracle_full_cov"] = future_cov_corr * np.outer(realized_sd, realized_sd)
        for strategy, cov in covariances.items():
            weights = solve_gmv(cov, max_weight)
            for stock, weight in zip(assets, weights, strict=True):
                rows.append(
                    {
                        "strategy": strategy,
                        "asof_month": asof,
                        "target_month": target_month,
                        "signal_date": past.index[-1],
                        "execution_date": dates[0],
                        "stock": stock,
                        "weight": weight,
                        "is_oracle": strategy.startswith("oracle_"),
                        "forecast_variance": float(weights @ cov @ weights),
                        "realized_variance": float(weights @ realized @ weights),
                    }
                )
        for stock in assets:
            rows.append(
                {
                    "strategy": "equal_weight",
                    "asof_month": asof,
                    "target_month": target_month,
                    "signal_date": past.index[-1],
                    "execution_date": dates[0],
                    "stock": stock,
                    "weight": 1 / len(assets),
                    "is_oracle": False,
                    "forecast_variance": np.nan,
                    "realized_variance": float(
                        np.ones(len(assets)) @ realized @ np.ones(len(assets)) / len(assets) ** 2
                    ),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def rebalance_values(
    asset_values: np.ndarray, cash: float, weights: np.ndarray, fee_rate: float
) -> tuple[np.ndarray, float, float, float]:
    """Solve post-fee target weights; fees apply to dollars bought plus sold."""
    assets = np.asarray(asset_values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    nav = assets.sum() + cash
    if (
        not np.isfinite(np.r_[assets, cash, weights, fee_rate]).all()
        or nav <= 0
        or assets.min() < -1e-10
        or cash < -1e-10
        or weights.min() < 0
        or weights.sum() > 1 + 1e-8
        or not 0 <= fee_rate < 1
    ):
        raise ValueError("Invalid long-only holdings, weights or costs.")
    after = brentq(
        lambda v: v + fee_rate * np.abs(weights * v - assets).sum() - nav, 0, nav, xtol=1e-14
    )
    new_assets = weights * after
    traded = np.abs(new_assets - assets).sum()
    return new_assets, max(0.0, after - new_assets.sum()), fee_rate * traded, traded / nav


def cash_daily_returns(dates: pd.DatetimeIndex, market: pd.DataFrame) -> pd.Series:
    """Allocate realized monthly RF across observed sessions; not a forecasting input."""
    m = market.copy()
    m["target_month"] = pd.PeriodIndex(m.target_month, freq="M")
    if m.duplicated("target_month").any():
        raise ValueError("Duplicate risk-free month.")
    rf = m.set_index("target_month").risk_free_return
    period = dates.to_period("M")
    counts = pd.Series(period).value_counts()
    if (
        not set(period).issubset(rf.index)
        or not np.isfinite(rf.loc[counts.index]).all()
        or (rf.loc[counts.index] <= -1).any()
    ):
        raise ValueError("Missing or invalid realized risk-free return.")
    return pd.Series([(1 + rf.loc[p]) ** (1 / counts[p]) - 1 for p in period], index=dates)


def simulate_gmv(
    targets: pd.DataFrame, daily: pd.DataFrame, market: pd.DataFrame, cost_bps: float = 5
) -> pd.DataFrame:
    """Drift holdings daily and execute at the first next-month close, after returns.

    Missing returns for held assets stop the run; supply delisting-inclusive total
    returns rather than inventing zero returns. Ending holdings are not liquidated.
    """
    if not np.isfinite(cost_bps) or not 0 <= cost_bps < 10000:
        raise ValueError("Invalid transaction cost.")
    daily = daily.sort_index()
    first, last = targets.target_month.min(), targets.target_month.max()
    daily = daily.loc[(daily.index.to_period("M") >= first) & (daily.index.to_period("M") <= last)]
    rf = cash_daily_returns(daily.index, market)
    rows = []
    for strategy, frame in targets.groupby("strategy", sort=True):
        plan = (
            frame.pivot(index="execution_date", columns="stock", values="weight")
            .reindex(columns=daily.columns)
            .fillna(0)
        )
        if not set(plan.index).issubset(daily.index):
            raise ValueError("Execution dates must have observed return sessions.")
        values, cash, nav = np.zeros(daily.shape[1]), 1.0, 1.0
        for date, observation in daily.iterrows():
            r = observation.to_numpy(dtype=float)
            held = values > 1e-14
            if not np.isfinite(r[held]).all() or (r[held] < -1).any():
                raise ValueError(
                    f"Missing/invalid held-stock return at {date.date()}; delisting data may be required."
                )
            values[held] *= 1 + r[held]
            cash *= 1 + rf.loc[date]
            before = values.sum() + cash
            fee, traded = 0.0, 0.0
            if date in plan.index:
                needed = plan.loc[date].to_numpy() > 0
                if not np.isfinite(r[needed]).all():
                    raise ValueError(
                        f"Missing execution-day return at {date.date()}; no observed trading session for a target stock."
                    )
                values, cash, fee, traded = rebalance_values(
                    values, cash, plan.loc[date].to_numpy(), cost_bps / 10000
                )
            end = values.sum() + cash
            rows.append(
                {
                    "date": date,
                    "strategy": strategy,
                    "gross_return": before / nav - 1,
                    "net_return": end / nav - 1,
                    "risk_free_return": rf.loc[date],
                    "turnover": traded,
                    "fee_paid": fee,
                    "net_nav": end,
                    "is_oracle": strategy.startswith("oracle_"),
                }
            )
            nav = end
    return pd.DataFrame(rows)


def summarize_portfolios(daily: pd.DataFrame) -> pd.DataFrame:
    """CAGR, daily annualised volatility, excess Sharpe, drawdown and trade notional."""
    rows = []
    for strategy, frame in daily.groupby("strategy", sort=True):
        frame = frame.sort_values("date")
        n_months = pd.DatetimeIndex(frame.date).to_period("M").nunique()
        years = n_months / 12
        ex = frame.net_return - frame.risk_free_return
        wealth = np.r_[1.0, np.cumprod(1 + frame.net_return)]
        rows.append(
            {
                "strategy": strategy,
                "n_months": n_months,
                "net_cagr": wealth[-1] ** (1 / years) - 1,
                "annual_volatility": frame.net_return.std(ddof=1) * np.sqrt(252),
                "sharpe": ex.mean() / ex.std(ddof=1) * np.sqrt(252)
                if ex.std(ddof=1) > 1e-12
                else np.nan,
                "max_drawdown": (wealth / np.maximum.accumulate(wealth) - 1).min(),
                "traded_notional_per_year": frame.turnover.sum() / years,
                "ending_nav": wealth[-1],
                "is_oracle": strategy.startswith("oracle_"),
            }
        )
    return pd.DataFrame(rows)

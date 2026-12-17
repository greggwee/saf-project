"""Monthly data and equity-premium forecasts for section 5.2.

Correlation models are upstream of this module. They supply one row per
stock pair and forecast month; the historical baseline simply copies the
latest observed correlation into the next month's forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _require_columns(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def _months(values: pd.Series) -> pd.PeriodIndex:
    months = pd.PeriodIndex(values, freq="M")
    if months.isna().any():
        raise ValueError("Month columns cannot contain missing dates.")
    return months


def _numbers(values: pd.Series, name: str) -> np.ndarray:
    result = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite numbers.")
    return result


def historical_correlation_forecasts(realized: pd.DataFrame) -> pd.DataFrame:
    """Persistence forecast: rho_hat_(ij,t+1|t) = realized_rho_(ij,t)."""
    columns = ["asof_month", "stock_i", "stock_j", "correlation"]
    _require_columns(realized, columns, "realized_correlations")
    forecasts = realized[columns].copy()
    forecasts["asof_month"] = _months(forecasts["asof_month"])
    forecasts["target_month"] = forecasts["asof_month"] + 1
    forecasts["model"] = "historical"
    return forecasts


def _validate_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    columns = ["asof_month", "target_month", "stock_i", "stock_j", "model", "correlation"]
    _require_columns(forecasts, columns, "pair_forecasts")
    frame = forecasts[columns].copy()
    if frame.empty or frame.isna().any().any():
        raise ValueError("Pair forecasts must be nonempty and contain no missing values.")
    frame["asof_month"] = _months(frame["asof_month"])
    frame["target_month"] = _months(frame["target_month"])
    if not (frame["target_month"] == frame["asof_month"] + 1).all():
        raise ValueError("Every target_month must be one month after asof_month.")
    for column in ["stock_i", "stock_j", "model"]:
        frame[column] = frame[column].astype(str)
    if (frame["stock_i"] == frame["stock_j"]).any():
        raise ValueError("Exclude self-correlations: stock_i cannot equal stock_j.")

    # Canonicalize pair direction, so A/B and B/A are detected as duplicates.
    ordered = np.sort(frame[["stock_i", "stock_j"]].to_numpy(), axis=1)
    frame[["stock_i", "stock_j"]] = ordered
    keys = ["asof_month", "target_month", "stock_i", "stock_j", "model"]
    if frame.duplicated(keys).any():
        raise ValueError("Supply each unique stock pair once per month and model.")
    frame["correlation"] = _numbers(frame["correlation"], "correlation")
    if not frame["correlation"].between(-1, 1).all():
        raise ValueError("Correlations must lie between -1 and 1.")
    if not frame["model"].str.fullmatch(r"[A-Za-z][A-Za-z0-9_]*").all():
        raise ValueError(
            "Model names must start with a letter and use letters, numbers, or underscores."
        )

    # Compare models using identical dates and stock pairs.
    pair_keys = keys[:-1]
    coverage = [
        pd.MultiIndex.from_frame(group[pair_keys].sort_values(pair_keys))
        for _, group in frame.groupby("model", sort=True)
    ]
    if any(not coverage[0].equals(index) for index in coverage[1:]):
        raise ValueError(
            "Models must cover identical months and stock pairs. Filter inputs to common coverage first."
        )
    return frame


def validate_pair_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Validate the shared next-month pair-forecast input format."""
    return _validate_forecasts(forecasts)


def build_monthly_dataset(
    pair_forecasts: pd.DataFrame,
    market_caps: pd.DataFrame | None,
    market_returns: pd.DataFrame,
    cap_quantile: float = 0.90,
) -> pd.DataFrame:
    """Aggregate any supplied correlation forecasts into one row per month.

    Forecast contract:
        asof_month, target_month, stock_i, stock_j, model, correlation
    Capitalization contract (or None for equal weighting only):
        asof_month, stock, market_cap
    Return contract:
        target_month, market_return, risk_free_return

    Returns and risk-free returns must both be monthly simple returns in
    decimal units. Realized outcomes are joined retrospectively for evaluation;
    they are not inputs to correlation aggregation.
    """
    if not 0 < cap_quantile <= 1:
        raise ValueError("cap_quantile must be in (0, 1].")
    forecasts = _validate_forecasts(pair_forecasts)
    if market_caps is None:
        forecasts["pair_weight"] = 1.0
    else:
        cap_columns = ["asof_month", "stock", "market_cap"]
        _require_columns(market_caps, cap_columns, "market_caps")
        caps = market_caps[cap_columns].copy()
        if caps.isna().any().any():
            raise ValueError("Market capitalizations cannot contain missing values.")
        caps["asof_month"] = _months(caps["asof_month"])
        caps["stock"] = caps["stock"].astype(str)
        caps["market_cap"] = _numbers(caps["market_cap"], "market_cap")
        if caps.duplicated(["asof_month", "stock"]).any() or (caps["market_cap"] <= 0).any():
            raise ValueError("Supply one positive capitalization per stock and month.")
        active_stocks = pd.concat(
            [
                forecasts[["asof_month", "stock_i"]].rename(columns={"stock_i": "stock"}),
                forecasts[["asof_month", "stock_j"]].rename(columns={"stock_j": "stock"}),
            ]
        ).drop_duplicates()
        caps = active_stocks.merge(
            caps, on=["asof_month", "stock"], how="left", validate="one_to_one"
        )
        if caps["market_cap"].isna().any():
            raise ValueError("Missing as-of-month capitalizations for forecasted stocks.")
        thresholds = caps.groupby("asof_month")["market_cap"].transform(
            lambda x: x.quantile(cap_quantile)
        )
        caps["market_cap"] = caps["market_cap"].clip(upper=thresholds)

        for suffix in ["i", "j"]:
            lookup = caps.rename(
                columns={"stock": f"stock_{suffix}", "market_cap": f"cap_{suffix}"}
            )
            forecasts = forecasts.merge(
                lookup, on=["asof_month", f"stock_{suffix}"], how="left", validate="many_to_one"
            )
        forecasts["pair_weight"] = forecasts["cap_i"] * forecasts["cap_j"]
    forecasts["weighted_correlation"] = forecasts["pair_weight"] * forecasts["correlation"]
    grouped = forecasts.groupby(["asof_month", "target_month", "model"], sort=True).agg(
        ew=("correlation", "mean"),
        weighted_sum=("weighted_correlation", "sum"),
        weight_sum=("pair_weight", "sum"),
        n_pairs=("correlation", "size"),
    )
    grouped["vw"] = grouped["weighted_sum"] / grouped["weight_sum"]
    value_columns = ["ew"] if market_caps is None else ["ew", "vw"]
    wide = grouped[value_columns].unstack("model")
    wide.columns = [f"{model}_{weighting}" for weighting, model in wide.columns]
    wide = wide.reset_index()
    counts = grouped["n_pairs"].groupby(level=["asof_month", "target_month"]).first()
    wide = wide.merge(counts.rename("n_pairs").reset_index(), on=["asof_month", "target_month"])

    return_columns = ["target_month", "market_return", "risk_free_return"]
    _require_columns(market_returns, return_columns, "market_returns")
    returns = market_returns[return_columns].copy()
    returns["target_month"] = _months(returns["target_month"])
    if returns.duplicated("target_month").any():
        raise ValueError("Supply one market-return observation per target month.")
    for column in ["market_return", "risk_free_return"]:
        returns[column] = _numbers(returns[column], column)
    returns["market_excess_return"] = returns["market_return"] - returns["risk_free_return"]
    dataset = wide.merge(returns, on="target_month", how="left", validate="one_to_one")
    if dataset["market_excess_return"].isna().any():
        raise ValueError("Every forecast target needs a realized market return for this backtest.")
    return dataset.sort_values("target_month").reset_index(drop=True)


def expanding_window_predictions(
    monthly_dataset: pd.DataFrame,
    first_test_year: int = 2010,
    min_train_months: int = 60,
    predictor_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Fit y_(t+1) = alpha + beta * average_correlation_t, separately per predictor.

    Coefficients are refit at the first test observation of each calendar year
    and fixed for the rest of that year. The historical-mean benchmark updates
    every month. Both use only outcomes observed by the forecast's as-of month.
    """
    required = ["asof_month", "target_month", "market_excess_return"]
    _require_columns(monthly_dataset, required, "monthly_dataset")
    if min_train_months < 3:
        raise ValueError("min_train_months must be at least 3.")
    data = monthly_dataset.copy()
    for column in ["asof_month", "target_month"]:
        data[column] = _months(data[column])
    data = data.sort_values("target_month").reset_index(drop=True)
    if data.duplicated("target_month").any():
        raise ValueError("The monthly dataset must have one row per target month.")
    if not (data["target_month"] == data["asof_month"] + 1).all():
        raise ValueError("Every target_month must be one month after asof_month.")
    if predictor_columns is None:
        predictor_columns = [name for name in data.columns if name.endswith(("_ew", "_vw"))]
    if not predictor_columns:
        raise ValueError("No correlation predictors were supplied.")
    _require_columns(data, predictor_columns, "monthly_dataset")
    for column in ["market_excess_return", *predictor_columns]:
        data[column] = _numbers(data[column], column)
    test = data.loc[data["target_month"].dt.year >= first_test_year]
    if test.empty:
        raise ValueError("No target months fall in the requested testing period.")

    predictions = []
    for predictor in predictor_columns:
        fit_year = None
        for row in test.itertuples(index=False):
            # Critically, the current row's target outcome is not yet observed.
            available = data.loc[data["target_month"] <= row.asof_month]
            if len(available) < min_train_months:
                raise ValueError(
                    f"Only {len(available)} training months are available at {row.asof_month}."
                )
            if fit_year != row.target_month.year:
                x = np.column_stack([np.ones(len(available)), available[predictor].to_numpy()])
                if np.linalg.matrix_rank(x) < 2:
                    raise ValueError(f"Predictor {predictor} has no usable training variation.")
                alpha, beta = np.linalg.lstsq(
                    x, available["market_excess_return"].to_numpy(), rcond=None
                )[0]
                fit_year = row.target_month.year
                fit_through = available["target_month"].max()
                n_train = len(available)
            predictions.append(
                {
                    "asof_month": row.asof_month,
                    "target_month": row.target_month,
                    "predictor": predictor,
                    "fit_through_month": fit_through,
                    "n_train": n_train,
                    "alpha": alpha,
                    "beta": beta,
                    "predicted_excess_return": alpha + beta * getattr(row, predictor),
                    "historical_mean_forecast": available["market_excess_return"].mean(),
                    "actual_excess_return": row.market_excess_return,
                }
            )
    return pd.DataFrame(predictions)


def score_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Out-of-sample squared-error scores; these are not trading-strategy returns."""
    required = [
        "predictor",
        "actual_excess_return",
        "predicted_excess_return",
        "historical_mean_forecast",
    ]
    _require_columns(predictions, required, "predictions")
    rows = []
    for predictor, group in predictions.groupby("predictor", sort=True):
        mse = np.mean((group["actual_excess_return"] - group["predicted_excess_return"]) ** 2)
        benchmark_mse = np.mean(
            (group["actual_excess_return"] - group["historical_mean_forecast"]) ** 2
        )
        rows.append(
            {
                "predictor": predictor,
                "n_months": len(group),
                "mse": mse,
                "historical_mean_mse": benchmark_mse,
                "oos_r2": 1 - mse / benchmark_mse if benchmark_mse > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def paper_style_regressions(monthly_dataset: pd.DataFrame, hac_lags: int = 6) -> pd.DataFrame:
    """Full-sample predictive association, distinct from the walk-forward forecasts.

    Reports HAC t-statistics and adjusted R-squared. Macroeconomic controls are
    deliberately not fabricated; this first implementation uses correlation only.
    """
    import statsmodels.api as sm

    rows = []
    for column in monthly_dataset:
        if not column.endswith(("_ew", "_vw")):
            continue
        sample = monthly_dataset[[column, "market_excess_return"]].dropna()
        result = sm.OLS(sample.market_excess_return, sm.add_constant(sample[[column]])).fit(
            cov_type="HAC", cov_kwds={"maxlags": hac_lags}
        )
        rows.append(
            {
                "predictor": column,
                "n_months": len(sample),
                "alpha": result.params["const"],
                "beta": result.params[column],
                "hac_t_beta": result.tvalues[column],
                "adjusted_r2": result.rsquared_adj,
                "hac_lags": hac_lags,
                "controls": False,
                "fit_kind": "Full-sample association; not a tradable OOS return forecast",
            }
        )
    return pd.DataFrame(rows)

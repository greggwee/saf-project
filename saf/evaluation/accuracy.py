"""Direct evaluation of next-month correlation forecasts against realized estimates.

Forecast input: asof_month, target_month, stock_i, stock_j, model, correlation.
Realized input: target_month, stock_i, stock_j, realized_correlation.
All metrics use unique unordered pairs and exclude the correlation diagonal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from saf.evaluation.premium import validate_pair_forecasts


def validate_realized(realized: pd.DataFrame) -> pd.DataFrame:
    columns = ["target_month", "stock_i", "stock_j", "realized_correlation"]
    missing = sorted(set(columns) - set(realized.columns))
    if missing:
        raise ValueError(f"Realized correlations are missing columns: {missing}")
    frame = realized.copy()
    if frame.empty or frame[columns].isna().any().any():
        raise ValueError("Realized correlations must be nonempty with no missing required values.")
    frame["target_month"] = pd.PeriodIndex(frame.target_month, freq="M")
    if frame.target_month.isna().any():
        raise ValueError("Realized target months cannot be missing.")
    for name in ["stock_i", "stock_j"]:
        frame[name] = frame[name].astype(str)
    if (frame.stock_i == frame.stock_j).any():
        raise ValueError("Exclude self-correlations from the realized table.")
    frame[["stock_i", "stock_j"]] = np.sort(frame[["stock_i", "stock_j"]].to_numpy(), axis=1)
    if frame.duplicated(["target_month", "stock_i", "stock_j"]).any():
        raise ValueError("Duplicate realized stock pair and month, including reversed pairs.")
    frame["realized_correlation"] = pd.to_numeric(frame.realized_correlation, errors="raise")
    if (
        not np.isfinite(frame.realized_correlation).all()
        or not frame.realized_correlation.between(-1, 1).all()
    ):
        raise ValueError("Realized correlations must be finite and between -1 and 1.")
    return frame.sort_values(["target_month", "stock_i", "stock_j"]).reset_index(drop=True)


def realized_from_daily_returns(
    daily_returns: pd.DataFrame, min_observations: int = 10
) -> pd.DataFrame:
    """Estimate each month's correlation from that month's observed daily returns.

    Use common complete observations across the stocks, without forward filling.
    These are realized sample estimates, not the unobservable true correlations.
    """
    returns = daily_returns.copy().sort_index()
    if not isinstance(returns.index, pd.DatetimeIndex) or returns.index.has_duplicates:
        raise ValueError("Daily returns need a unique DatetimeIndex.")
    if returns.shape[1] < 2 or returns.columns.has_duplicates:
        raise ValueError("Supply at least two uniquely named stocks.")
    if min_observations < 3:
        raise ValueError("Use at least three observations per month.")
    if returns.index.isna().any() or np.isinf(returns.to_numpy(dtype=float)).any():
        raise ValueError("Observed daily returns must be finite.")
    i, j = np.triu_indices(returns.shape[1], k=1)
    stocks = returns.columns.astype(str).to_numpy()
    rows = []
    for month, raw in returns.groupby(returns.index.to_period("M")):
        complete = raw.dropna(how="any")
        if len(complete) < min_observations or (complete.std() == 0).any():
            raise ValueError(f"Insufficient observations or zero return variation in {month}.")
        matrix = complete.corr().to_numpy()
        rows.append(
            pd.DataFrame(
                {
                    "target_month": month,
                    "stock_i": stocks[i],
                    "stock_j": stocks[j],
                    "realized_correlation": np.clip(matrix[i, j], -1, 1),
                    "n_observations": len(complete),
                }
            )
        )
    if not rows:
        raise ValueError("No monthly returns were supplied.")
    return validate_realized(pd.concat(rows, ignore_index=True))


def simulate_correlation_data(
    n_stocks: int = 20,
    n_months: int = 240,
    first_target: str = "2006-01",
    warmup_months: int = 12,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a persistent market/sector factor process and monthly realized data.

    The simulation has structural comovement, changing market-factor strength,
    and noisy monthly sample correlations. All forecast models below receive
    observed correlation history only, never latent states or future returns.
    Dates use a weekday calendar; no real exchange holiday calendar is implied.
    """
    if n_stocks < 3 or n_months < 2 or warmup_months < 1:
        raise ValueError("Use at least 3 stocks, 2 target months, and 1 warmup month.")
    rng = np.random.default_rng(seed)
    months = pd.period_range(
        pd.Period(first_target, freq="M") - warmup_months,
        periods=n_months + warmup_months,
        freq="M",
    )
    stocks = [f"STOCK_{i:03d}" for i in range(n_stocks)]
    loading = rng.uniform(0.75, 1.15, n_stocks)
    sector = np.arange(n_stocks) % 4
    sector_loading = rng.uniform(0.25, 0.40, n_stocks)
    state, observed = 0.0, []
    for month in months:
        state = 0.94 * state + rng.normal(0, 0.30)
        market_strength = 0.20 + 0.40 / (1 + np.exp(-state))
        market_loading = market_strength * loading
        dates = pd.bdate_range(month.start_time, month.end_time)
        market = rng.normal(size=(len(dates), 1))
        sectors = rng.normal(size=(len(dates), 4))
        idiosyncratic = rng.normal(size=(len(dates), n_stocks))
        specific_loading = np.sqrt(1 - market_loading**2 - sector_loading**2)
        returns = 0.01 * (
            market * market_loading
            + sectors[:, sector] * sector_loading
            + idiosyncratic * specific_loading
        )
        observed.append(pd.DataFrame(returns, index=dates, columns=stocks))
    daily = pd.concat(observed)
    daily.index.name = "date"
    return daily, realized_from_daily_returns(daily)


def make_demo_forecasts(
    realized: pd.DataFrame,
    first_target: str,
    n_months: int,
    alpha: float = 0.25,
) -> pd.DataFrame:
    """Two causal demos: last month's estimate and EWMA of earlier estimates.

    The EWMA is a transparent illustrative stand-in, not the user's new method.
    Both are shifted one full calendar month before comparison with outcomes.
    """
    if not 0 < alpha <= 1 or n_months < 1:
        raise ValueError("Use alpha in (0, 1] and a positive target count.")
    observed = validate_realized(realized)
    panel = observed.pivot(
        index="target_month", columns=["stock_i", "stock_j"], values="realized_correlation"
    ).sort_index()
    if panel.isna().any().any():
        raise ValueError("Demo forecasts need complete pair history in every month.")
    if list(panel.index) != list(pd.period_range(panel.index.min(), panel.index.max(), freq="M")):
        raise ValueError("Historical correlation months must be consecutive.")
    targets = pd.period_range(first_target, periods=n_months, freq="M")
    if not targets.isin(panel.index).all() or targets[0] <= panel.index[0]:
        raise ValueError("Each target month needs at least one earlier observed month.")
    models = {
        "historical": panel.shift(1),
        "demo_smoothed": panel.ewm(alpha=alpha, adjust=False).mean().shift(1),
    }
    frames = []
    pairs = panel.columns
    for name, forecasts in models.items():
        subset = forecasts.loc[targets]
        frames.append(
            pd.DataFrame(
                {
                    "asof_month": np.repeat(targets - 1, len(pairs)),
                    "target_month": np.repeat(targets, len(pairs)),
                    "stock_i": np.tile(pairs.get_level_values(0), len(targets)),
                    "stock_j": np.tile(pairs.get_level_values(1), len(targets)),
                    "model": name,
                    "correlation": subset.to_numpy().ravel(),
                }
            )
        )
    return validate_pair_forecasts(pd.concat(frames, ignore_index=True))


def compare_correlation_forecasts(
    forecasts: pd.DataFrame,
    realized: pd.DataFrame,
    benchmark: str = "historical",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Join exact future outcomes and return pair-level, monthly, overall, pair scores.

    Every month is weighted equally; unique pairs within a month are weighted
    equally. Every model must cover the same dates and pairs. Missing outcomes
    raise an error rather than silently changing the evaluation sample.
    """
    predictions = validate_pair_forecasts(forecasts)
    observed = validate_realized(realized)
    if benchmark not in set(predictions.model):
        raise ValueError(f"The benchmark {benchmark!r} has no forecasts.")
    keys = ["target_month", "stock_i", "stock_j"]
    evaluated = predictions.merge(observed, on=keys, how="left", validate="many_to_one")
    if evaluated.realized_correlation.isna().any():
        raise ValueError("A forecast has no realized correlation for its target month and pair.")
    evaluated["error"] = evaluated.correlation - evaluated.realized_correlation
    evaluated["squared_error"] = evaluated.error**2
    evaluated["absolute_error"] = evaluated.error.abs()
    monthly = (
        evaluated.groupby(["model", "target_month"], sort=True)
        .agg(
            n_pairs=("error", "size"),
            mse=("squared_error", "mean"),
            mae=("absolute_error", "mean"),
            bias=("error", "mean"),
            forecast_average=("correlation", "mean"),
            realized_average=("realized_correlation", "mean"),
        )
        .reset_index()
    )
    monthly["rmse"] = np.sqrt(monthly.mse)
    reference_mse = monthly.loc[monthly.model == benchmark, "mse"].mean()
    records = []
    for name, group in monthly.groupby("model", sort=True):
        pair_count = (
            evaluated.loc[evaluated.model == name, ["stock_i", "stock_j"]]
            .drop_duplicates()
            .shape[0]
        )
        mse = group.mse.mean()
        records.append(
            {
                "model": name,
                "n_months": len(group),
                "n_unique_pairs": pair_count,
                "n_pair_months": int(group.n_pairs.sum()),
                "mse": mse,
                "rmse": np.sqrt(mse),
                "mae": group.mae.mean(),
                "bias": group.bias.mean(),
                "oos_r2_vs_benchmark": 1 - mse / reference_mse if reference_mse > 0 else np.nan,
            }
        )
    metrics = pd.DataFrame(records)
    pair_metrics = (
        evaluated.groupby(["model", "stock_i", "stock_j"], sort=True)
        .agg(
            n_months=("error", "size"),
            mse=("squared_error", "mean"),
            mae=("absolute_error", "mean"),
            bias=("error", "mean"),
        )
        .reset_index()
    )
    pair_metrics["rmse"] = np.sqrt(pair_metrics.mse)
    return evaluated, monthly, metrics, pair_metrics


def block_bootstrap_comparison(
    monthly_scores: pd.DataFrame,
    benchmark: str = "historical",
    block_length: int = 12,
    repetitions: int = 2000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Percentile 95% CIs for mean monthly MSE differences, using circular blocks.

    Aggregate all pair errors within each month BEFORE resampling contiguous
    month blocks. This avoids treating shared-stock pairs as independent and
    preserves local time dependence. Inference is approximate and conditional
    on supplied forecasts; block length and stationarity assumptions matter.
    """
    panel = monthly_scores.pivot(index="target_month", columns="model", values="mse").sort_index()
    if benchmark not in panel or panel.isna().any().any():
        raise ValueError(
            "Bootstrap comparisons require complete matched monthly scores and a benchmark."
        )
    n = len(panel)
    if n < 2 or not 1 <= block_length <= n or repetitions < 100:
        raise ValueError(
            "Use at least 2 months, a block length no longer than the sample, and at least 100 resamples."
        )
    months = pd.PeriodIndex(panel.index, freq="M")
    if list(months) != list(pd.period_range(months.min(), months.max(), freq="M")):
        raise ValueError("Month-block resampling requires consecutive calendar months.")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(repetitions, int(np.ceil(n / block_length))))
    indices = ((starts[:, :, None] + np.arange(block_length)) % n).reshape(repetitions, -1)[:, :n]
    rows = []
    for name in panel.columns:
        if name == benchmark:
            continue
        difference = (panel[name] - panel[benchmark]).to_numpy()
        bootstrap_means = difference[indices].mean(axis=1)
        low, high = np.quantile(bootstrap_means, [0.025, 0.975])
        rows.append(
            {
                "model": name,
                "benchmark": benchmark,
                "n_months": n,
                "mean_mse_difference": difference.mean(),
                "ci_95_low": low,
                "ci_95_high": high,
                "fraction_months_lower_mse": float((difference < 0).mean()),
                "block_length_months": block_length,
                "bootstrap_repetitions": repetitions,
            }
        )
    return pd.DataFrame(rows)


def calibration_bins(evaluated: pd.DataFrame) -> pd.DataFrame:
    frame = evaluated.copy()
    frame["forecast_bin"] = pd.cut(
        frame.correlation, bins=np.linspace(-1, 1, 11), include_lowest=True
    )
    return (
        frame.groupby(["model", "forecast_bin"], observed=True)
        .agg(
            n_pair_months=("error", "size"),
            forecast_mean=("correlation", "mean"),
            realized_mean=("realized_correlation", "mean"),
        )
        .reset_index()
    )

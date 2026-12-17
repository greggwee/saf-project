"""Turn archived section 5.2 return forecasts into a tradable market/cash test.

Forecasts exist at a month-end close. Transactions execute at the next trading
session's close, so the new holding earns returns starting after that close.
The engine holds adjusted SPY shares and cash, charging proportional trade fees.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_decisions(
    predictions: pd.DataFrame,
    spy_prices: pd.Series,
    risk_aversion: float = 3.0,
    variance_lookback: int = 252,
    rule: str = "mean_variance",
) -> pd.DataFrame:
    """Apply one prespecified position rule to each model and to the return mean.

    mean_variance: clip(expected_monthly_excess / (gamma * monthly_variance), 0, 1).
    sign: 100% SPY for a positive forecast, otherwise 100% cash.

    The common monthly market variance estimate is 21 times the sample variance
    of the latest variance_lookback daily SPY returns available at the signal date.
    It never uses the target month's realized volatility.
    """
    required = {
        "asof_month",
        "target_month",
        "predictor",
        "fit_through_month",
        "predicted_excess_return",
        "historical_mean_forecast",
    }
    if not required.issubset(predictions.columns):
        raise ValueError(
            f"Missing prediction columns: {sorted(required - set(predictions.columns))}"
        )
    if risk_aversion <= 0 or variance_lookback < 2 or rule not in {"mean_variance", "sign"}:
        raise ValueError(
            "Use positive risk aversion, at least two variance observations, and a supported rule."
        )
    data = predictions.copy()
    for column in ["asof_month", "target_month", "fit_through_month"]:
        data[column] = pd.PeriodIndex(data[column], freq="M")
        if data[column].isna().any():
            raise ValueError("Forecast dates cannot be missing.")
    if not (data.target_month == data.asof_month + 1).all():
        raise ValueError("Forecast targets must follow their as-of month.")
    if not (data.fit_through_month <= data.asof_month).all():
        raise ValueError("Return-regression fitting uses future outcomes.")
    if data.duplicated(["predictor", "target_month"]).any():
        raise ValueError("Duplicate forecasts for a predictor and target month.")
    for name in ["predicted_excess_return", "historical_mean_forecast"]:
        data[name] = pd.to_numeric(data[name], errors="raise")
        if not np.isfinite(data[name]).all():
            raise ValueError(f"{name} must contain finite values.")
    data = data.sort_values(["predictor", "target_month"])
    coverage = [tuple(group.target_month) for _, group in data.groupby("predictor")]
    if not coverage or any(coverage[0] != months for months in coverage[1:]):
        raise ValueError("All model forecasts must cover identical target months.")
    means = data.groupby("target_month").historical_mean_forecast
    if (means.max() - means.min()).abs().max() > 1e-12:
        raise ValueError("The historical-mean benchmark must be the same across models.")
    months = sorted(data.target_month.unique())
    if list(pd.period_range(months[0], months[-1], freq="M")) != months:
        raise ValueError("The test sample must contain consecutive months.")

    prices = spy_prices.sort_index().astype(float)
    if not isinstance(prices.index, pd.DatetimeIndex) or prices.index.has_duplicates:
        raise ValueError("SPY prices need a unique DatetimeIndex.")
    if prices.isna().any() or (prices <= 0).any() or not np.isfinite(prices).all():
        raise ValueError("SPY prices must be observed, positive, and finite.")
    daily_returns = prices.pct_change(fill_method=None)
    rows = []
    reference = data[data.predictor == data.predictor.iloc[0]]
    forecast_sets = [
        (name, group, "predicted_excess_return") for name, group in data.groupby("predictor")
    ]
    forecast_sets.append(("historical_mean", reference, "historical_mean_forecast"))
    if "historical_mean" in set(data.predictor) or {"buy_and_hold", "cash"}.intersection(
        data.predictor
    ):
        raise ValueError("A predictor name conflicts with a benchmark name.")
    for name, group, forecast_column in forecast_sets:
        for row in group.itertuples(index=False):
            asof_dates = prices.index[prices.index.to_period("M") == row.asof_month]
            target_dates = prices.index[prices.index.to_period("M") == row.target_month]
            if len(asof_dates) == 0 or len(target_dates) == 0:
                raise ValueError("SPY history does not cover a forecast or target month.")
            asof_date, execution_date = asof_dates[-1], target_dates[0]
            if execution_date <= asof_date:
                raise ValueError("Trades must execute after the signal is known.")
            past = daily_returns.loc[:asof_date].dropna().tail(variance_lookback)
            if len(past) < variance_lookback:
                raise ValueError(
                    f"Insufficient pre-signal volatility history at {asof_date.date()}."
                )
            variance = float(past.var(ddof=1) * 21)
            if not np.isfinite(variance) or variance <= 0:
                raise ValueError("Invalid market variance estimate.")
            forecast = float(getattr(row, forecast_column))
            weight = (
                float(np.clip(forecast / (risk_aversion * variance), 0, 1))
                if rule == "mean_variance"
                else float(forecast > 0)
            )
            rows.append(
                {
                    "strategy": name,
                    "asof_month": row.asof_month,
                    "target_month": row.target_month,
                    "signal_date": asof_date,
                    "execution_date": execution_date,
                    "forecast_excess_return": forecast,
                    "forecast_monthly_variance": variance,
                    "target_spy_weight": weight,
                }
            )
    for name, weight in [("buy_and_hold", 1.0), ("cash", 0.0)]:
        for row in reference.itertuples(index=False):
            asof_date = prices.index[prices.index.to_period("M") == row.asof_month][-1]
            execution_date = prices.index[prices.index.to_period("M") == row.target_month][0]
            rows.append(
                {
                    "strategy": name,
                    "asof_month": row.asof_month,
                    "target_month": row.target_month,
                    "signal_date": asof_date,
                    "execution_date": execution_date,
                    "forecast_excess_return": np.nan,
                    "forecast_monthly_variance": np.nan,
                    "target_spy_weight": weight,
                }
            )
    return pd.DataFrame(rows).sort_values(["strategy", "target_month"]).reset_index(drop=True)


def rebalance_long_cash(asset_value: float, cash: float, weight: float, fee_rate: float):
    """Solve the trade exactly, defining the target weight after paying fees.

    Fees are charged on dollars actually bought/sold, not on a normalized weight
    change that ignores portfolio drift. Returns asset value, cash, fee, turnover.
    """
    before = asset_value + cash
    if before <= 0 or asset_value < 0 or cash < 0 or not 0 <= weight <= 1 or not 0 <= fee_rate < 1:
        raise ValueError("Invalid long-only portfolio, weight, or fee rate.")
    buying = weight * before >= asset_value
    after = (
        (before + fee_rate * asset_value) / (1 + fee_rate * weight)
        if buying
        else (before - fee_rate * asset_value) / (1 - fee_rate * weight)
    )
    new_asset = weight * after
    traded_dollars = abs(new_asset - asset_value)
    fee = fee_rate * traded_dollars
    new_cash = before - fee - new_asset
    return new_asset, max(0.0, new_cash), fee, traded_dollars / before


def simulate_portfolios(
    decisions: pd.DataFrame,
    spy_prices: pd.Series,
    market_returns: pd.DataFrame,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Self-financing daily adjusted-share and cash ledger, with delayed execution.

    The French monthly RF is converted to equal compounded daily cash accruals
    within each month. This is a cash-return approximation; its use for realized
    cash accounting never changes the signal or pre-trade market risk estimate.
    """
    if not np.isfinite(cost_bps) or not 0 <= cost_bps < 10000:
        raise ValueError("Cost must be finite and between 0 and 10,000 basis points.")
    prices = spy_prices.sort_index().astype(float)
    first = pd.Period(decisions.target_month.min(), freq="M")
    last = pd.Period(decisions.target_month.max(), freq="M")
    trading = prices.loc[
        (prices.index.to_period("M") >= first) & (prices.index.to_period("M") <= last)
    ]
    rf = market_returns.copy()
    rf["target_month"] = pd.PeriodIndex(rf.target_month, freq="M")
    if rf.duplicated("target_month").any():
        raise ValueError("Duplicate risk-free observations.")
    rf = rf.set_index("target_month").risk_free_return
    counts = pd.Series(trading.index.to_period("M")).value_counts()
    daily_rf = {}
    for month, count in counts.items():
        if month not in rf.index or not np.isfinite(rf.loc[month]) or rf.loc[month] <= -1:
            raise ValueError(f"Missing or invalid monthly risk-free return for {month}.")
        daily_rf[month] = float((1 + rf.loc[month]) ** (1 / count) - 1)
    fee_rate, rows = cost_bps / 10000, []
    for strategy, group in decisions.groupby("strategy", sort=True):
        if group.duplicated("execution_date").any():
            raise ValueError("Duplicate strategy execution dates.")
        targets = group.set_index("execution_date").target_spy_weight
        if not set(targets.index).issubset(trading.index):
            raise ValueError("A scheduled execution date has no observed trading price.")
        shares, cash, nav = 0.0, 1.0, 1.0
        previous_price = float(prices.loc[prices.index < trading.index[0]].iloc[-1])
        for date, price in trading.items():
            rf_day = daily_rf[date.to_period("M")]
            beginning_weight = shares * previous_price / nav
            cash *= 1 + rf_day
            asset_value = shares * price
            before_trade = asset_value + cash
            gross_return = before_trade / nav - 1
            fee, turnover = 0.0, 0.0
            target = np.nan
            if date in targets.index:
                target = float(targets.loc[date])
                asset_value, cash, fee, turnover = rebalance_long_cash(
                    asset_value, cash, target, fee_rate
                )
                shares = asset_value / price
            end_nav = asset_value + cash
            rows.append(
                {
                    "date": date,
                    "strategy": strategy,
                    "gross_return": gross_return,
                    "net_return": end_nav / nav - 1,
                    "risk_free_return": rf_day,
                    "beginning_spy_weight": beginning_weight,
                    "ending_spy_weight": asset_value / end_nav,
                    "executed_target_weight": target,
                    "turnover": turnover,
                    "fee_paid": fee,
                    "net_nav": end_nav,
                }
            )
            nav, previous_price = end_nav, price
    return pd.DataFrame(rows)


def performance_summary(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, group in daily.groupby("strategy", sort=True):
        group = group.sort_values("date")
        months = pd.DatetimeIndex(group.date).to_period("M").nunique()
        years = months / 12
        net = group.net_return.to_numpy()
        gross = group.gross_return.to_numpy()
        excess = net - group.risk_free_return.to_numpy()
        sd = excess.std(ddof=1)
        wealth = np.r_[1.0, np.cumprod(1 + net)]
        rows.append(
            {
                "strategy": name,
                "months": months,
                "net_cagr": wealth[-1] ** (1 / years) - 1,
                "gross_cagr": np.prod(1 + gross) ** (1 / years) - 1,
                "annual_volatility": net.std(ddof=1) * np.sqrt(252),
                "sharpe": excess.mean() / sd * np.sqrt(252) if sd > 1e-12 else np.nan,
                "max_drawdown": np.min(wealth / np.maximum.accumulate(wealth) - 1),
                "average_spy_weight": group.beginning_spy_weight.mean(),
                "one_way_turnover_per_year": group.turnover.sum() / years,
                "trading_days_with_cost": int((group.fee_paid > 1e-12).sum()),
                "ending_nav": wealth[-1],
            }
        )
    return pd.DataFrame(rows)

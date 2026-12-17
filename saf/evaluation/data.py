"""Inputs shared by all four evaluations; dates are exchange-local trading dates.

Returns are decimal simple total returns; covariance matrices are annualised.
The adapter consumes the existing corrforecast run without changing its files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.accuracy import (
    make_demo_forecasts,
    realized_from_daily_returns,
    simulate_correlation_data,
)


@dataclass
class EvaluationInputs:
    daily_returns: pd.DataFrame
    market_prices: pd.Series
    market_returns: pd.DataFrame
    forecasts: pd.DataFrame
    realized: pd.DataFrame
    market_caps: pd.DataFrame | None = None
    realized_covariances: dict[pd.Period, pd.DataFrame] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


def simulate_inputs(
    n_stocks: int = 20, n_months: int = 240, first_target: str = "2006-01", seed: int = 2026
) -> EvaluationInputs:
    """Create observed daily returns; no return-predictability coefficient is planted.

    The synthetic market proxy shares stock shocks, with an additional shock.
    It is not actual SPY. The placeholder forecasts see past sample correlations.
    """
    daily, _ = simulate_correlation_data(n_stocks, n_months, first_target, seed=seed)
    daily = daily * np.linspace(0.7, 1.8, n_stocks) + 0.00025
    realized = realized_from_daily_returns(daily)
    forecasts = make_demo_forecasts(realized, first_target, n_months)
    rng = np.random.default_rng(seed + 1)
    proxy_returns = (
        1.4 * (daily.mean(axis=1) - 0.00025) + rng.normal(0, 0.003, len(daily)) + 0.00025
    )
    prices = (100 * (1 + proxy_returns).cumprod()).rename("adjusted_close")
    monthly = (1 + proxy_returns).groupby(daily.index.to_period("M")).prod() - 1
    market = pd.DataFrame(
        {
            "target_month": monthly.index,
            "market_return": monthly.to_numpy(),
            "risk_free_return": (1.02 ** (1 / 12) - 1),
        }
    )
    stock_prices = (1 + daily).cumprod()
    initial_caps = rng.lognormal(np.log(1e10), 1, n_stocks)
    cap_frame = stock_prices.mul(initial_caps).groupby(daily.index.to_period("M")).last()
    caps = (
        cap_frame.rename_axis(index="asof_month", columns="stock")
        .stack()
        .rename("market_cap")
        .reset_index()
    )
    return EvaluationInputs(
        daily,
        prices,
        market,
        forecasts,
        realized,
        caps,
        metadata={
            "data_kind": "simulated",
            "seed": seed,
            "market_proxy": "Synthetic market (not actual SPY)",
            "realized_target": "Within-month daily Pearson correlations",
            "placeholder": "demo_smoothed is historical EWMA, alpha=0.25; not the team model",
            "calendar": "Weekdays; not an exchange holiday calendar",
            "return_predictability": "No correlation-to-return relationship deliberately planted",
        },
    )


def read_spy_prices(path: Path) -> pd.Series:
    """Read date,adjusted_close CSV; adjusted prices must include distributions."""
    frame = pd.read_csv(path, parse_dates=["date"])
    if not {"date", "adjusted_close"}.issubset(frame):
        raise ValueError("SPY CSV must contain date,adjusted_close.")
    s = frame.set_index("date").adjusted_close.sort_index().astype(float)
    if s.index.has_duplicates or not np.isfinite(s).all() or (s <= 0).any():
        raise ValueError("SPY adjusted prices must be unique, positive and finite.")
    return s

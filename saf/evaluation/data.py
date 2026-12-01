"""Inputs shared by all four evaluations; dates are exchange-local trading dates.

Returns are decimal simple total returns; covariance matrices are annualised.
The adapter consumes the existing corrforecast run without changing its files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.accuracy import (
    make_demo_forecasts,
    realized_from_daily_returns,
    simulate_correlation_data,
)
from saf.evaluation.premium import validate_pair_forecasts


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


def load_team_run(
    run_dir: Path,
    spy_prices: Path,
    models: list[str] | None = None,
    forecast_csv: Path | None = None,
) -> EvaluationInputs:
    """Read archived pair forecasts, stable asset IDs, returns and realized targets.

    An optional CSV replaces ALL pair forecasts using the documented long format.
    Its history must include a separate ERP training period. Missing outcomes or
    incomplete covariance forecasts raise errors; assets are never selected using
    next-month return availability. External forecast training cannot be audited here.
    """
    from corrforecast.config import load_config
    from corrforecast.data.loaders import load_inputs
    from corrforecast.features.panel import load_monthly_matrices
    from corrforecast.models.rolling import load_predictions

    run_dir = Path(run_dir).resolve()
    cfg = load_config(run_dir / "config.resolved.yaml")
    repo_root = next(
        (p for p in run_dir.parents if (p / "pyproject.toml").is_file() and (p / "saf").is_dir()),
        Path.cwd(),
    )
    paths = {}
    for name in ("intraday", "daily", "monthly", "market", "universe"):
        value = getattr(cfg.data, name)
        if value is not None and not value.is_absolute():
            paths[name] = repo_root / value
    cfg = cfg.model_copy(update={"data": cfg.data.model_copy(update=paths)})
    raw = load_inputs(cfg.data, (), cfg.applications.equity_premium_controls)
    mm = load_monthly_matrices(run_dir / "features")
    assets = mm.assets.astype(str)
    if len(set(assets)) != len(assets):
        raise ValueError("Stable asset IDs must be unique after conversion to strings.")
    pred = load_predictions(run_dir)
    selected = models or list(cfg.applications.models)
    aliases = {m: re.sub(r"[^A-Za-z0-9_]", "_", m) for m in selected}
    if len(set(aliases.values())) != len(aliases):
        raise ValueError("Forecast model names collide after replacing punctuation.")
    frames = []
    for name in selected:
        if name not in pred:
            raise ValueError(f"No archived forecast column {name!r}.")
        frames.append(
            pd.DataFrame(
                {
                    "asof_month": pred.month.dt.to_period("M"),
                    "target_month": pred.target_month.dt.to_period("M"),
                    "stock_i": assets[pred.i.to_numpy()],
                    "stock_j": assets[pred.j.to_numpy()],
                    "model": aliases[name],
                    "correlation": pred[name],
                }
            )
        )
    forecasts = pd.read_csv(forecast_csv) if forecast_csv else pd.concat(frames, ignore_index=True)
    forecasts = validate_pair_forecasts(forecasts)
    i, j = np.triu_indices(len(assets), 1)
    observed, covs = [], {}
    for k, date in enumerate(mm.months):
        month = date.to_period("M")
        good = np.isfinite(mm.rc_m[k, i, j])
        observed.append(
            pd.DataFrame(
                {
                    "target_month": month,
                    "stock_i": assets[i[good]],
                    "stock_j": assets[j[good]],
                    "realized_correlation": mm.rc_m[k, i[good], j[good]],
                }
            )
        )
        covs[month] = pd.DataFrame(mm.cov_m[k], index=assets, columns=assets)
    daily = (
        raw.daily.assign(asset_id=raw.daily.asset_id.astype(str))
        .pivot(index="date", columns="asset_id", values="ret")
        .sort_index()
    )
    if raw.market is None:
        raise ValueError("The team run must have monthly mkt_excess and rf data.")
    market = raw.market.rename(columns={"month": "target_month", "rf": "risk_free_return"}).copy()
    market["target_month"] = market.target_month.dt.to_period("M")
    market["market_return"] = market.mkt_excess + market.risk_free_return
    caps = raw.monthly[["month", "asset_id", "mktcap"]].rename(
        columns={"month": "asof_month", "asset_id": "stock", "mktcap": "market_cap"}
    )
    caps["asof_month"] = caps.asof_month.dt.to_period("M")
    caps["stock"] = caps.stock.astype(str)
    return EvaluationInputs(
        daily,
        read_spy_prices(spy_prices),
        market,
        forecasts,
        pd.concat(observed, ignore_index=True),
        caps,
        covs,
        {
            "data_kind": "provided",
            "source_run": str(run_dir),
            "market_proxy": "SPY adjusted total-return price series",
            "realized_target": "Team run: correlation of monthly mean intraday covariance",
            "model_aliases": aliases,
            "input_warning": "Historical forecast labels do not verify point-in-time training",
        },
    )

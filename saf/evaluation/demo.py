"""A fast corrlib-format example using cached adjusted real prices.

Forecasts are causal historical placeholders, not the team's trained model. No
future correlations or invented caps are used to create forecasts. The fixed
survivor sample is exploratory, not a point-in-time S&P 500 universe.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.accuracy import make_demo_forecasts, realized_from_daily_returns
from saf.evaluation.corrlib import file_digest, load_corrlib_run, read_market_returns
from saf.evaluation.data import read_spy_prices
from saf.evaluation.gmv import matrix_for_month
from saf.evaluation.suite import EvaluationConfig, run_evaluation


def prepare_price_example(
    stock_prices: Path,
    spy_prices: Path,
    market_returns: Path,
    destination: Path,
    *,
    first_target: str = "2006-01",
    last_target: str = "2025-12",
) -> dict[str, Path]:
    """Write native wide forecasts, normalized returns and fixed eligibility.

    Prices: date plus adjusted total-return price columns per ticker. Market:
    target_month,market_return,risk_free_return, in decimal units. Artificial
    numeric demo IDs are explicit and never represented as CRSP PERMNOs.
    """
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Use an empty destination for each price-example archive.")
    prices = pd.read_csv(stock_prices, parse_dates=["date"]).set_index("date").sort_index()
    if prices.index.has_duplicates or prices.columns.has_duplicates or prices.shape[1] < 4:
        raise ValueError("The example needs unique dates and at least four stock-price columns.")
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError(
            "Adjusted prices must be complete and positive; no forward filling is performed."
        )
    stop = pd.Period(last_target, "M")
    prices = prices.loc[prices.index.to_period("M") <= stop]
    identifiers = {ticker: str(900001 + 97 * k) for k, ticker in enumerate(prices.columns)}
    daily = prices.rename(columns=identifiers).pct_change(fill_method=None).iloc[1:]
    realized = realized_from_daily_returns(daily, min_observations=15)
    n_months = stop.ordinal - pd.Period(first_target, "M").ordinal + 1
    forecasts = make_demo_forecasts(realized, first_target, n_months)
    wide = forecasts.pivot(
        index=["asof_month", "target_month", "stock_i", "stock_j"],
        columns="model",
        values="correlation",
    ).reset_index()
    wide = wide.merge(realized, on=["target_month", "stock_i", "stock_j"], validate="one_to_one")
    wide = wide.rename(
        columns={
            "asof_month": "month",
            "stock_i": "i",
            "stock_j": "j",
            "realized_correlation": "target",
        }
    )
    for column in ["month", "target_month"]:
        wide[column] = wide[column].dt.to_timestamp(how="end").dt.normalize()
    wide[["i", "j"]] = wide[["i", "j"]].astype("int32")
    wide["window"] = wide.target_month.dt.year - wide.target_month.dt.year.min()
    destination.mkdir(parents=True, exist_ok=True)
    run_dir = destination / "corrlib_placeholder_run"
    for year, part in wide.groupby(wide.target_month.dt.year):
        folder = run_dir / "predictions" / "forecasts" / "predictions" / f"year={year}"
        folder.mkdir(parents=True, exist_ok=True)
        part.to_parquet(folder / "part-demo.parquet", index=False)
    returns_path = destination / "daily_stock_returns.csv"
    daily.to_csv(returns_path, index_label="date")
    proxy = read_spy_prices_compatible(spy_prices)
    proxy_path = destination / "spy_adjusted.csv"
    proxy.loc[proxy.index.to_period("M") <= stop].to_csv(proxy_path, index_label="date")
    market_path = destination / "monthly_market_returns.csv"
    read_market_returns(market_returns).to_csv(market_path, index=False)
    eligible = pd.DataFrame({"asof_month": sorted(forecasts.asof_month.unique())}).merge(
        pd.DataFrame({"stock": list(identifiers.values())}), how="cross"
    )
    eligible_path = destination / "origin_eligibility.csv"
    eligible.to_csv(eligible_path, index=False)
    pd.DataFrame(
        {
            "ticker": list(identifiers),
            "asset_id": list(identifiers.values()),
            "is_real_permno": False,
        }
    ).to_csv(destination / "id_map.csv", index=False)
    description = {
        "forecast_kind": "historical_placeholders",
        "forecast_description": "Persistence of the previous month's daily Pearson correlation versus EWMA(alpha=0.25) of previous monthly correlations. Neither is the trained corrlib model.",
        "realized_target": "Within-month daily Pearson correlation from cached adjusted Yahoo Finance prices; not the team's intraday target",
        "universe": "Fixed exploratory survivor sample; selected previously using present-day knowledge, not a point-in-time index universe",
        "id_convention": "Artificial stable numeric demo IDs, not actual CRSP PERMNOs; see id_map.csv",
        "caps": "Historical market caps unavailable: EW only; no fabricated VW weights",
        "source_sha256": {
            str(Path(p).resolve()): file_digest(Path(p))
            for p in [stock_prices, spy_prices, market_returns]
        },
        "window_field": "Calendar-year partition label for this mock archive, not a fitted corrlib rolling window",
    }
    (run_dir / "evaluation_metadata.json").write_text(json.dumps(description, indent=2) + "\n")
    return {
        "run_dir": run_dir,
        "stock_returns": returns_path,
        "market_returns": market_path,
        "spy_prices": proxy_path,
        "eligibility": eligible_path,
    }


def read_spy_prices_compatible(path: Path) -> pd.Series:
    """Accept the old saved date,SPY snapshot as well as date,adjusted_close."""
    frame = pd.read_csv(path, parse_dates=["date"])
    if "adjusted_close" in frame:
        return read_spy_prices(path)
    if set(frame) != {"date", "SPY"}:
        raise ValueError("SPY prices need date,adjusted_close (or legacy date,SPY).")
    result = frame.set_index("date").SPY.astype(float).sort_index().rename("adjusted_close")
    if result.index.has_duplicates or not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError("SPY prices must be unique, positive and finite.")
    return result


def run_price_example(
    stock_prices: Path,
    spy_prices: Path,
    market_returns: Path,
    output_dir: Path,
    *,
    first_target: str = "2006-01",
    last_target: str = "2025-12",
    first_test_year: int = 2016,
) -> dict[str, pd.DataFrame]:
    """Prepare the archive, read it through the native adapter, run all four tests."""
    paths = prepare_price_example(
        stock_prices,
        spy_prices,
        market_returns,
        output_dir,
        first_target=first_target,
        last_target=last_target,
    )
    inputs = load_corrlib_run(**paths, models=["historical", "demo_smoothed"])
    config = EvaluationConfig(first_test_year=first_test_year)
    tables = run_evaluation(inputs, Path(output_dir) / "evaluation", config)
    # Save one small, labelled matrix/weight example for teammates to inspect.
    month = tables["gmv_targets"].target_month.min()
    sample = Path(output_dir) / "matrix_example"
    sample.mkdir()
    mapping = pd.read_csv(Path(output_dir) / "id_map.csv", dtype={"asset_id": str})
    names = mapping.set_index("asset_id").ticker.to_dict()
    assets = sorted(inputs.daily_returns.columns)
    for model, frame in inputs.forecasts.loc[inputs.forecasts.target_month == month].groupby(
        "model"
    ):
        matrix = matrix_for_month(frame, assets)
        pd.DataFrame(
            matrix, index=[names[a] for a in assets], columns=[names[a] for a in assets]
        ).to_csv(sample / f"{model}_{month}.csv", index_label="ticker")
    observed = inputs.realized.loc[inputs.realized.target_month == month].rename(
        columns={"realized_correlation": "correlation"}
    )
    pd.DataFrame(
        matrix_for_month(observed, assets),
        index=[names[a] for a in assets],
        columns=[names[a] for a in assets],
    ).to_csv(sample / f"realized_{month}.csv", index_label="ticker")
    weights = tables["gmv_targets"].loc[tables["gmv_targets"].target_month == month].copy()
    weights["ticker"] = weights.stock.map(names)
    weights.to_csv(sample / f"gmv_weights_{month}.csv", index=False)
    from saf.evaluation.report import export_report

    export_report(Path(output_dir) / "evaluation", Path(output_dir) / "comparison.pdf")
    return tables

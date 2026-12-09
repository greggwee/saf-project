"""Small real-price evaluations of archived corrlib forecasts, without training.

The explicitly added persistence benchmark uses the previous calendar month's
archived realized correlation. It is not HAR or a recovered producer forecast.
Dates are exchange-local session dates; returns are decimal simple total returns.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from saf.evaluation.corrlib import (
    file_digest,
    load_corrlib_run,
    prediction_files,
    read_market_returns,
)
from saf.evaluation.demo import read_spy_prices_compatible
from saf.evaluation.labels import nullable_correlation_labels
from saf.evaluation.suite import EvaluationConfig, run_evaluation


def add_persistence_benchmark(frame: pd.DataFrame) -> pd.DataFrame:
    """Add prior-calendar-month targets as forecasts; discard only the first month.

    Input is a native wide archive with month, target_month, i, j, target and
    corrlib. Current unknown future targets are retained and never select rows.
    Missing exact prior labels raise in this legacy helper, which has no causal
    LW fallback; a row shift must never bridge a missing calendar month.
    """
    required = {"month", "target_month", "i", "j", "target", "corrlib"}
    if not required <= set(frame) or frame.empty or "persistence" in frame:
        raise ValueError("Need nonempty native corrlib records without a persistence column.")
    result = frame.copy()
    if result[list(required - {"target"})].isna().any().any():
        raise ValueError("Forecast dates, IDs and forecasts must be observed.")
    target_month = pd.PeriodIndex(pd.to_datetime(result.target_month), freq="M")
    origin_month = pd.PeriodIndex(pd.to_datetime(result.month), freq="M")
    if not (origin_month + 1 == target_month).all():
        raise ValueError("Each forecast must target the calendar month after its origin.")
    if (result.i >= result.j).any():
        raise ValueError("Use one canonical i < j row per stock pair.")
    nullable_correlation_labels(result.target)
    values = result[["corrlib"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (np.abs(values) > 1).any():
        raise ValueError("Correlations must be finite and between -1 and 1.")
    result["_target_period"] = target_month
    keys = ["_target_period", "i", "j"]
    if result.duplicated(keys).any():
        raise ValueError("Duplicate pair/target month in forecast archive.")
    months = sorted(target_month.unique())
    if len(months) < 2 or months != list(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("Persistence requires at least two consecutive target months.")
    previous = result[keys + ["target"]].rename(columns={"target": "persistence"})
    previous["_target_period"] += 1
    result = result.loc[result._target_period != months[0]].merge(
        previous, on=keys, how="left", validate="one_to_one"
    )
    if result.persistence.isna().any():
        raise ValueError("Missing previous-calendar-month realized pair; do not impute it.")
    return result.drop(columns="_target_period").sort_values(["target_month", "i", "j"])


def prepare_shared_comparison(
    predictions: Path,
    stock_prices: Path,
    spy_prices: Path,
    market_returns: Path,
    destination: Path,
    stock_map: dict[str, str],
    *,
    first_target: str = "2015-01",
    last_target: str = "2025-12",
) -> dict[str, Path]:
    """Subset real forecasts, add persistence and normalize cached price inputs.

    stock_map explicitly maps price tickers to genuine archive IDs; it must be
    chosen before inspecting results. This fixed survivor sample is exploratory,
    not a point-in-time index. No missing pairs/returns are filled or dropped.
    """
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Use an empty destination for each shared-run comparison.")
    stock_map = {ticker: str(int(asset)) for ticker, asset in stock_map.items()}
    if len(stock_map) < 4 or len(set(stock_map.values())) != len(stock_map):
        raise ValueError("Supply at least four distinct ticker/security-ID mappings.")
    paths = prediction_files(predictions)
    dataset = ds.dataset([str(path) for path in paths], format="parquet")
    required = ["month", "target_month", "i", "j", "target", "corrlib"]
    if not set(required) <= set(dataset.schema.names):
        raise ValueError("The shared predictions need native dates, IDs, target and corrlib.")
    predicate = None
    for side in ["i", "j"]:
        ids = (
            list(map(int, stock_map.values()))
            if pa.types.is_integer(dataset.schema.field(side).type)
            else list(stock_map.values())
        )
        condition = ds.field(side).isin(ids)
        predicate = condition if predicate is None else predicate & condition
    start, stop = pd.Period(first_target, "M"), pd.Period(last_target, "M")
    if start >= stop:
        raise ValueError("At least two target months are required.")
    predicate &= ds.field("target_month") >= start.start_time.to_pydatetime()
    predicate &= ds.field("target_month") < (stop + 1).start_time.to_pydatetime()
    columns = required + [c for c in ["cap_i", "cap_j", "window"] if c in dataset.schema.names]
    frame = dataset.to_table(columns=columns, filter=predicate).to_pandas()
    frame[["i", "j"]] = frame[["i", "j"]].astype("int64")
    names = set(frame.i) | set(frame.j)
    if names != set(map(int, stock_map.values())):
        raise ValueError("Some explicitly selected security IDs lack archive coverage.")
    n_pairs = len(stock_map) * (len(stock_map) - 1) // 2
    counts = frame.groupby(pd.PeriodIndex(frame.target_month, freq="M")).size()
    if (
        list(counts.index) != list(pd.period_range(start, stop, freq="M"))
        or not counts.eq(n_pairs).all()
    ):
        raise ValueError("Every requested month needs all pairs of the fixed stock subset.")
    wide = add_persistence_benchmark(frame)

    prices = pd.read_csv(stock_prices, parse_dates=["date"]).set_index("date").sort_index()
    if prices.index.has_duplicates or prices.columns.has_duplicates:
        raise ValueError("Stock prices need unique dates and ticker columns.")
    if not set(stock_map) <= set(prices):
        raise ValueError("Missing adjusted prices for an explicitly selected ticker.")
    prices = prices.loc[prices.index.to_period("M") <= stop, list(stock_map)]
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError("Selected adjusted prices must be complete, finite and positive.")
    daily = prices.rename(columns=stock_map).pct_change(fill_method=None).iloc[1:]
    proxy = read_spy_prices_compatible(spy_prices)
    market = read_market_returns(market_returns)
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / ".incomplete_export"
    marker.touch()
    run_dir = destination / "comparison_run"
    for year, part in wide.groupby(pd.to_datetime(wide.target_month).dt.year):
        folder = run_dir / "predictions" / f"year={year}"
        folder.mkdir(parents=True, exist_ok=True)
        part.to_parquet(folder / "part-evaluation.parquet", index=False)
    returns_path = destination / "daily_stock_returns.csv"
    daily.to_csv(returns_path, index_label="date")
    proxy_path = destination / "spy_adjusted.csv"
    proxy.loc[proxy.index.to_period("M") <= stop].to_csv(proxy_path, index_label="date")
    market_path = destination / "monthly_market_returns.csv"
    market.loc[market.target_month <= stop].to_csv(market_path, index=False)
    origins = sorted(pd.PeriodIndex(wide.month, freq="M").unique())
    eligible = pd.DataFrame({"asof_month": origins}).merge(
        pd.DataFrame({"stock": list(stock_map.values())}), how="cross"
    )
    eligibility_path = destination / "fixed_sample.csv"
    eligible.to_csv(eligibility_path, index=False)
    pd.DataFrame({"ticker": list(stock_map), "permno": list(stock_map.values())}).to_csv(
        destination / "id_map.csv", index=False
    )
    description = {
        "forecast_kind": "archived_corrlib_with_persistence",
        "forecast_description": "Actual stored corrlib forecasts versus persistence of the previous month's archived realized correlation. Persistence is constructed locally, not HAR. No model is trained here.",
        "realized_target": "Unmodified archived corrlib next-month intraday realized correlation; daily close returns are used separately for portfolio P&L",
        "universe": "Fixed exploratory survivor subset selected before forecast inspection; not a PIT S&P 500 backtest. fixed_sample.csv enforces complete coverage, not index membership.",
        "price_source": "Supplied cached adjusted prices, converted to decimal simple returns without filling",
        "stock_map": stock_map,
        "benchmark": "persistence: previous calendar month's archived realized target, available at the forecast origin; not the absent HAR forecast",
        "baseline_availability_assumption": "Prior-month realized correlations are finalized by month-end; no publication/revision lag is modeled",
        "dropped_initial_target": str(start),
        "dropped_initial_reason": "Archive does not include the preceding realized month needed by persistence; remove only this first month from both methods",
        "source_run": str(Path(predictions).resolve()),
        "source_sha256": {
            str(Path(p).resolve()): file_digest(Path(p))
            for p in [*paths, stock_prices, spy_prices, market_returns]
        },
    }
    (run_dir / "evaluation_metadata.json").write_text(json.dumps(description, indent=2) + "\n")
    marker.unlink()
    return {
        "run_dir": run_dir,
        "stock_returns": returns_path,
        "spy_prices": proxy_path,
        "market_returns": market_path,
        "eligibility": eligibility_path,
    }


def run_shared_comparison(
    predictions: Path,
    stock_prices: Path,
    spy_prices: Path,
    market_returns: Path,
    output_dir: Path,
    stock_map: dict[str, str],
    *,
    first_target: str = "2015-01",
    last_target: str = "2025-12",
    first_test_year: int = 2021,
) -> dict[str, pd.DataFrame]:
    """Run the four existing tests using real corrlib and explicit persistence."""
    paths = prepare_shared_comparison(
        predictions,
        stock_prices,
        spy_prices,
        market_returns,
        output_dir,
        stock_map,
        first_target=first_target,
        last_target=last_target,
    )
    inputs = load_corrlib_run(**paths, models=["corrlib", "persistence"])
    tables = run_evaluation(
        inputs,
        Path(output_dir) / "evaluation",
        EvaluationConfig(first_test_year=first_test_year, benchmark="persistence"),
    )
    from saf.evaluation.report import export_report

    export_report(Path(output_dir) / "evaluation", Path(output_dir) / "comparison.pdf")
    return tables

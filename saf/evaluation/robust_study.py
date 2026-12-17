"""Exploratory robust allocations evaluated with one continuous causal ledger.

All available return history has already been exposed in earlier research.
Chronological calculations prevent implementation look-ahead, but do not make
this an independent discovery or restore an untouched statistical holdout.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.corrlib import file_digest
from saf.evaluation.gmv import (
    matrix_for_month,
    repair_correlation,
    simulate_gmv,
    summarize_portfolios,
)
from saf.evaluation.native_strategy import (
    _native_forecasts,
    _stock_mapping,
    read_native_inputs,
)
from saf.evaluation.premium import validate_pair_forecasts
from saf.evaluation.risk_strategies import solve_maximum_diversification
from saf.evaluation.strategy_study import EIGHT_TICKERS

FAMILIES = ("norm_gmv", "erc", "anchor_md50", "smooth_md25", "md_reference")
PERIODS = {
    "development": ("2015-02", "2020-12"),
    "validation": ("2021-01", "2022-12"),
    "exposed_2023_2025": ("2023-01", "2025-12"),
    "historical_2026": ("2026-01", "2026-06"),
    "continuous_2017_2026": ("2017-01", "2026-06"),
}


@dataclass(frozen=True)
class RobustStudyConfig:
    volatility_modes: tuple[str, ...] = ("ewma94", "sample63")
    costs_bps: tuple[float, ...] = (5, 0, 10)
    max_stock_weight: float = 0.25
    effective_fraction: float = 0.5
    families: tuple[str, ...] = FAMILIES


def build_robust_targets(
    forecasts: pd.DataFrame,
    daily: pd.DataFrame,
    *,
    max_weight: float = 0.25,
    effective_fraction: float = 0.5,
    volatility: str = "ewma94",
    families: tuple[str, ...] = FAMILIES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create past-only robust targets and explicitly labelled model controls.

    All methods share stock volatility. Ledoit-Wolf supplies only its normalized
    correlation, not a different stock-variance forecast. The 50/50 correlation
    ensemble is separate from pure corrlib. Smooth targets refer to the previous
    target; actual holdings and trading fees are computed later by the ledger.
    """
    from saf.evaluation.risk_estimators import common_risk_inputs
    from saf.evaluation.robust_allocations import solve_equal_risk, solve_norm_gmv

    if not families or len(set(families)) != len(families) or set(families) - set(FAMILIES):
        raise ValueError("Use distinct supported robust allocation families.")
    if (
        not isinstance(daily.index, pd.DatetimeIndex)
        or daily.index.has_duplicates
        or not daily.index.is_monotonic_increasing
        or daily.columns.has_duplicates
    ):
        raise ValueError("Returns require unique sorted dates and security IDs.")
    forecasts = validate_pair_forecasts(forecasts)
    if set(forecasts.model) != {"corrlib", "persistence"}:
        raise ValueError("The robust study requires explicit corrlib and persistence forecasts.")
    months = sorted(forecasts.target_month.unique())
    if months != list(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("Target smoothing requires consecutive forecast months.")
    rows, diagnostics, previous = [], [], {}
    prior_assets = None
    for month, frame in forecasts.groupby("target_month", sort=True):
        origin = month - 1
        assets = sorted(set(frame.stock_i) | set(frame.stock_j))
        if prior_assets is not None and assets != prior_assets:
            raise ValueError("This fixed-sample study cannot silently change its stock universe.")
        prior_assets = assets
        past252 = daily.loc[daily.index.to_period("M") <= origin, assets].tail(252)
        past63 = past252.tail(63)
        sd, correlations, estimator_info = common_risk_inputs(past63, past252, volatility)
        adjustments = {}
        for model, pairs in frame.groupby("model", sort=True):
            correlations[model] = matrix_for_month(pairs, assets)
        for model in list(correlations):
            correlations[model], adjustments[model] = repair_correlation(correlations[model])
        correlations["corrlib_blend50"] = (
            correlations["corrlib"] + correlations["daily_historical"]
        ) / 2
        adjustments["corrlib_blend50"] = 0.0
        equal = np.full(len(assets), 1 / len(assets))
        dates = daily.index[daily.index.to_period("M") == month]
        if len(dates) == 0:
            raise ValueError(f"No execution calendar for {month}.")
        for model, corr in correlations.items():
            cov = corr * np.outer(sd, sd)
            md = None
            if set(families) & {"anchor_md50", "smooth_md25", "md_reference"}:
                md = solve_maximum_diversification(cov, max_weight)
            for family in families:
                key = f"{family}__{model}"
                if family == "norm_gmv":
                    weights = solve_norm_gmv(cov, max_weight, effective_fraction)
                elif family == "erc":
                    weights = solve_equal_risk(cov, max_weight)
                elif family == "anchor_md50":
                    weights = 0.5 * md + 0.5 * equal
                elif family == "smooth_md25":
                    weights = 0.25 * md + 0.75 * previous.get(key, equal)
                    previous[key] = weights.copy()
                else:
                    weights = md
                variance = float(weights @ cov @ weights)
                contribution = weights * (cov @ weights) / variance
                for stock, weight in zip(assets, weights, strict=True):
                    rows.append(
                        {
                            "strategy": key,
                            "asof_month": origin,
                            "target_month": month,
                            "signal_date": past252.index[-1],
                            "execution_date": dates[0],
                            "stock": stock,
                            "weight": float(weight),
                            "is_oracle": False,
                        }
                    )
                diagnostics.append(
                    {
                        "strategy": key,
                        "family": family,
                        "model": model,
                        "asof_month": origin,
                        "target_month": month,
                        "volatility": volatility,
                        "forecast_variance": variance,
                        "forecast_volatility": np.sqrt(variance),
                        "effective_holdings": 1 / float(weights @ weights),
                        "largest_weight": float(weights.max()),
                        "risk_budget_max_deviation": float(
                            np.max(np.abs(contribution - 1 / len(assets)))
                        ),
                        "psd_correction_frobenius": adjustments[model],
                        "variance_fit_through": past252.index[-1],
                        **estimator_info,
                    }
                )
        for stock, weight in zip(assets, equal, strict=True):
            rows.append(
                {
                    "strategy": "equal_weight",
                    "asof_month": origin,
                    "target_month": month,
                    "signal_date": past252.index[-1],
                    "execution_date": dates[0],
                    "stock": stock,
                    "weight": float(weight),
                    "is_oracle": False,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def score_continuous_periods(
    ledger: pd.DataFrame, periods: dict[str, tuple[str, str]]
) -> pd.DataFrame:
    """Score slices of an already executed ledger without resetting any holdings."""
    required = {"date", "strategy", "net_return", "risk_free_return", "turnover", "is_oracle"}
    if not required <= set(ledger) or ledger.empty:
        raise ValueError("Need a complete continuous daily ledger.")
    data = ledger.copy()
    data["date"] = pd.to_datetime(data.date)
    if data.date.isna().any() or data.duplicated(["date", "strategy"]).any():
        raise ValueError("Ledger dates must be observed and unique per strategy.")
    calendar = None
    for _, part in data.groupby("strategy"):
        current = pd.DatetimeIndex(part.date.sort_values())
        if calendar is not None and not calendar.equals(current):
            raise ValueError("Every strategy needs the same continuous calendar.")
        calendar = current
    rows = []
    for name, (start, stop) in periods.items():
        lo, hi = pd.Period(start, "M"), pd.Period(stop, "M")
        selected = data.loc[data.date.dt.to_period("M").between(lo, hi)]
        if sorted(selected.date.dt.to_period("M").unique()) != list(
            pd.period_range(lo, hi, freq="M")
        ):
            raise ValueError(f"Incomplete requested scoring period {name}.")
        summary = summarize_portfolios(selected)
        summary["split"] = name
        summary["period_return"] = summary.ending_nav - 1
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)


def run_robust_study(
    predictions: Path,
    crsp_dir: Path,
    ff_monthly: Path,
    stock_map: Path,
    output_dir: Path,
    *,
    config: RobustStudyConfig = RobustStudyConfig(),
    protocol: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Evaluate all fixed robust variants; the entire study is exploratory."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use a new round-two output folder.")
    repo = Path(__file__).resolve().parents[2]
    protocol = Path(protocol) if protocol else repo / "docs/robust_strategy_protocol.md"
    if not protocol.is_file():
        raise FileNotFoundError("Record the exploratory protocol before running.")
    mapping, _ = _stock_mapping(stock_map)
    all_assets = sorted(mapping.values())
    wide, forecast_paths = _native_forecasts(predictions, all_assets)
    daily, index, market, return_paths = read_native_inputs(
        crsp_dir, ff_monthly, all_assets, start_month="2014-01", end_month="2026-06"
    )
    forecasts = wide.rename(columns={"month": "asof_month", "i": "stock_i", "j": "stock_j"}).melt(
        id_vars=["asof_month", "target_month", "stock_i", "stock_j"],
        value_vars=["corrlib", "persistence"],
        var_name="model",
        value_name="correlation",
    )
    forecasts = validate_pair_forecasts(forecasts)
    output_dir.mkdir(parents=True)
    marker = output_dir / ".incomplete_robust_study"
    marker.touch()
    shutil.copy2(protocol, output_dir / "frozen_protocol.md")
    source = output_dir / "inputs"
    source.mkdir()
    daily.to_csv(source / "native_stock_returns.csv", index_label="date")
    index.to_csv(source / "native_index_returns.csv", index_label="date")
    market.to_csv(source / "monthly_market_returns.csv", index=False)
    wide.to_parquet(source / "pair_forecasts.parquet", index=False)
    shutil.copy2(stock_map, source / "id_map.csv")
    summaries, diagnostic_summaries = [], []
    for count, assets in [(20, all_assets), (8, sorted(mapping[t] for t in EIGHT_TICKERS))]:
        selected = forecasts.loc[forecasts.stock_i.isin(assets) & forecasts.stock_j.isin(assets)]
        for volatility in config.volatility_modes:
            case = f"{count}stocks_{volatility}"
            print(f"Building robust {case}", flush=True)
            folder = output_dir / "cases" / case
            folder.mkdir(parents=True)
            targets, diagnostics = build_robust_targets(
                selected,
                daily[assets],
                max_weight=config.max_stock_weight,
                effective_fraction=config.effective_fraction,
                volatility=volatility,
                families=config.families,
            )
            dates = targets[
                ["asof_month", "target_month", "signal_date", "execution_date"]
            ].drop_duplicates()
            targets = pd.concat(
                [
                    targets,
                    dates.assign(
                        strategy="index_hold", stock="__INDEX__", weight=1.0, is_oracle=False
                    ),
                ],
                ignore_index=True,
            )
            targets.to_csv(folder / "targets.csv", index=False)
            diagnostics.to_csv(folder / "diagnostics.csv", index=False)
            for split, (start, stop) in PERIODS.items():
                part = diagnostics.loc[
                    diagnostics.target_month.between(pd.Period(start, "M"), pd.Period(stop, "M"))
                ]
                grouped = part.groupby(["strategy", "family", "model"])
                d = grouped.agg(
                    mean_effective_holdings=("effective_holdings", "mean"),
                    mean_largest_weight=("largest_weight", "mean"),
                    mean_risk_budget_deviation=("risk_budget_max_deviation", "mean"),
                ).reset_index()
                d["case"], d["split"] = case, split
                diagnostic_summaries.append(d)
            returns = daily[assets].assign(__INDEX__=index)
            for cost in config.costs_bps:
                ledger = simulate_gmv(targets, returns, market, cost)
                score = score_continuous_periods(ledger, PERIODS)
                score["case"], score["cost_bps"] = case, cost
                summaries.append(score)
                if cost == 5:
                    ledger.to_csv(folder / "continuous_daily.csv", index=False)
                    if case == "20stocks_ewma94":
                        ledger.to_csv(output_dir / "primary_daily.csv", index=False)
            print(f"Completed robust {case}", flush=True)
    tables = {
        "summary": pd.concat(summaries, ignore_index=True),
        "diagnostics_summary": pd.concat(diagnostic_summaries, ignore_index=True),
    }
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
    )
    metadata = {
        "study": "Round-two robust portfolio construction; exploratory after prior result exposure",
        "exploratory": True,
        "all_available_history_previously_exposed": True,
        "protocol_revision": "1d61dca",
        "protocol_sha256": file_digest(protocol),
        "git_revision": revision,
        "uncommitted_changes": dirty,
        "config": asdict(config),
        "periods": PERIODS,
        "primary_case": "20stocks_ewma94",
        "primary_cost_bps": 5,
        "primary_family": "norm_gmv",
        "ledger": "One continuous ledger, 2015-02..2026-06; positions and fees carry across reporting boundaries",
        "python": platform.python_version(),
        "package_versions": {
            name: version(name) for name in ["numpy", "pandas", "pyarrow", "scipy", "statsmodels"]
        },
        "source_sha256": {
            str(Path(p).resolve()): file_digest(Path(p))
            for p in [*forecast_paths, *return_paths, stock_map, protocol]
        },
        "evaluation_source_sha256": {
            p.name: file_digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        "normalized_input_sha256": {p.name: file_digest(p) for p in sorted(source.iterdir())},
        "universe": "Same 20 previously chosen survivor companies and 8-stock sensitivity; not a complete point-in-time S&P 500 universe",
        "correlation_controls": "Pure corrlib, persistence, daily historical and Ledoit-Wolf correlation with common stock volatilities; explicit 50/50 corrlib/daily ensemble",
        "limitations": [
            "No untouched holdout remains; rolling implementation does not undo earlier research selection.",
            "The native index tracker is not actual SPY ETF execution.",
            "Target availability and upstream training still need an audit.",
            "Six-month metrics are descriptive and multiple variants may produce chance winners.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    marker.unlink()
    return tables

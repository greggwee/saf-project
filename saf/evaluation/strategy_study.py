"""Reproducible, prespecified correlation-strategy study on archived forecasts."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.corrlib import file_digest, load_corrlib_run
from saf.evaluation.gmv import simulate_gmv, summarize_portfolios
from saf.evaluation.risk_statistics import paired_portfolio_interval
from saf.evaluation.risk_strategies import build_risk_targets, score_basket_risk
from saf.evaluation.shared_run import prepare_shared_comparison


@dataclass(frozen=True)
class StrategyStudyConfig:
    lookbacks: tuple[int, ...] = (63, 252)
    costs_bps: tuple[float, ...] = (5, 0, 10)
    target_volatility: float = 0.10
    max_stock_weight: float = 0.25
    tracking_budget: float = 0.05
    families: tuple[str, ...] = ("max_diversification", "vol_target_ew", "momentum_tracking", "gmv")
    last_target: str = "2025-12"
    bootstrap_repetitions: int = 2000
    seed: int = 2026


SPLITS = {
    "development": ("2015-02", "2020-12"),
    "validation": ("2021-01", "2022-12"),
    "test": ("2023-01", "2025-12"),
}
EIGHT_TICKERS = ("AAPL", "MSFT", "AMZN", "COST", "CSCO", "JPM", "PG", "TXN")


def _spy_targets(targets: pd.DataFrame) -> pd.DataFrame:
    plan = targets[
        ["asof_month", "target_month", "signal_date", "execution_date"]
    ].drop_duplicates()
    return plan.assign(strategy="spy_hold", stock="__SPY__", weight=1.0, is_oracle=False)


def run_strategy_study(
    predictions: Path,
    stock_prices: Path,
    spy_prices: Path,
    market_returns: Path,
    reference_ids: Path,
    output_dir: Path,
    *,
    config: StrategyStudyConfig = StrategyStudyConfig(),
    protocol: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Run all declared cases/splits/costs; retain unfavorable results and hashes.

    The original price-file columns define the primary stock sample. Mapping to
    native security IDs must be unique in the supplied committed reference file.
    Subsamples are named, not chosen using their outcomes. No model is trained.
    """
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use an empty study folder to preserve the research trail.")
    repo = Path(__file__).resolve().parents[2]
    protocol = Path(protocol) if protocol else repo / "docs/correlation_strategy_research.md"
    if not protocol.is_file():
        raise FileNotFoundError("The frozen study protocol is required before running.")
    tickers = pd.read_csv(stock_prices, nrows=1).columns.drop("date").tolist()
    reference = pd.read_csv(reference_ids)
    mapping = {}
    for ticker in tickers:
        ids = reference.loc[reference.crsp_ticker == ticker, "permno"].unique()
        if len(ids) != 1:
            raise ValueError(f"Ticker {ticker} needs an explicit unambiguous security-ID map.")
        mapping[ticker] = str(int(ids[0]))
    if len(mapping) != 20 or not set(EIGHT_TICKERS) <= set(mapping):
        raise ValueError("This frozen study expects the original20 stocks and declared8 subset.")
    paths = prepare_shared_comparison(
        predictions,
        stock_prices,
        spy_prices,
        market_returns,
        output_dir / "prepared_inputs",
        mapping,
        last_target=config.last_target,
    )
    marker = output_dir / ".incomplete_study"
    marker.touch()
    inputs = load_corrlib_run(**paths, models=["corrlib", "persistence"])
    shutil.copy2(protocol, output_dir / "frozen_protocol.md")
    summaries, risks, intervals = [], [], []
    primary_daily = None
    for count, assets in [
        (20, sorted(mapping.values())),
        (8, sorted(mapping[ticker] for ticker in EIGHT_TICKERS)),
    ]:
        forecasts = inputs.forecasts.loc[
            inputs.forecasts.stock_i.isin(assets) & inputs.forecasts.stock_j.isin(assets)
        ]
        daily = inputs.daily_returns.loc[:, assets]
        for lookback in config.lookbacks:
            case = f"{count}stocks_{lookback}days"
            print(f"Building {case}", flush=True)
            folder = output_dir / "cases" / case
            folder.mkdir(parents=True)
            targets, diagnostics = build_risk_targets(
                forecasts,
                daily,
                lookback=lookback,
                target_vol=config.target_volatility,
                max_weight=config.max_stock_weight,
                families=config.families,
                tracking_budget=config.tracking_budget,
            )
            risk = score_basket_risk(diagnostics, daily, assets)
            targets = pd.concat([targets, _spy_targets(targets)], ignore_index=True)
            returns = daily.copy()
            returns["__SPY__"] = inputs.market_prices.pct_change(fill_method=None).reindex(
                daily.index
            )
            targets.to_csv(folder / "targets.csv", index=False)
            diagnostics.to_csv(folder / "diagnostics.csv", index=False)
            risk.to_csv(folder / "basket_risk.csv", index=False)
            if case == "20stocks_63days":
                targets.to_csv(output_dir / "primary_targets.csv", index=False)
                diagnostics.to_csv(output_dir / "primary_diagnostics.csv", index=False)
            for split, (start, stop) in SPLITS.items():
                lo, hi = pd.Period(start, "M"), pd.Period(stop, "M")
                plan = targets.loc[targets.target_month.between(lo, hi)]
                observed = risk.loc[risk.target_month.between(lo, hi)]
                if plan.target_month.nunique() != len(pd.period_range(lo, hi, freq="M")):
                    raise ValueError(f"Incomplete declared period {split} for {case}.")
                for model, group in observed.groupby("model"):
                    risks.append(
                        {
                            "case": case,
                            "split": split,
                            "model": model,
                            "n_months": len(group),
                            "qlike": group.qlike.mean(),
                            "volatility_rmse": np.sqrt(group.squared_volatility_error.mean()),
                            "volatility_mae": group.absolute_volatility_error.mean(),
                        }
                    )
                for cost in config.costs_bps:
                    ledger = simulate_gmv(plan, returns, inputs.market_returns, cost)
                    score = summarize_portfolios(ledger)
                    score["case"], score["split"], score["cost_bps"] = case, split, cost
                    exposures = (
                        diagnostics.loc[diagnostics.target_month.between(lo, hi)]
                        .groupby("strategy")
                        .risky_exposure.mean()
                    )
                    score["mean_target_exposure"] = score.strategy.map(exposures).fillna(1.0)
                    summaries.append(score)
                    if cost == 5:
                        ledger.to_csv(folder / f"daily_{split}.csv", index=False)
                    if split == "test" and cost == 5:
                        if case == "20stocks_63days":
                            primary_daily = ledger
                        for family in config.families:
                            for baseline in ["persistence", "daily_historical"]:
                                for block in [6, 12]:
                                    result = paired_portfolio_interval(
                                        ledger,
                                        family,
                                        baseline,
                                        block,
                                        config.bootstrap_repetitions,
                                        config.seed,
                                    )
                                    intervals.append({"case": case, **result})
                print(f"Completed {case} / {split}", flush=True)
    tables = {
        "summary": pd.concat(summaries, ignore_index=True),
        "risk_summary": pd.DataFrame(risks),
        "uncertainty": pd.DataFrame(intervals),
    }
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    primary_daily.to_csv(output_dir / "primary_daily.csv", index=False)
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision, dirty = "unknown", True
    manifest = {
        "study": "Prespecified additional uses of actual corrlib forecasts",
        "config": asdict(config),
        "splits": SPLITS,
        "primary_case": "20stocks_63days",
        "primary_cost_bps": 5,
        "primary_candidate": "max_diversification",
        "protocol_sha256": file_digest(protocol),
        "protocol_revision": "ccd8ce4",
        "git_revision": revision,
        "uncommitted_changes": dirty,
        "prior_result_visibility": "Old eight-stock 2021-2025 aggregate GMV/timing results were seen. 2023-2025 was reserved for these new strategy choices, not a pristine external holdout.",
        "development_search": "Six families, two volatility windows and8/20 stocks were explored before freezing final candidates; complete earlier results retained separately.",
        "universe": "Original20 previously selected survivor stocks;8-stock sensitivity. Not a point-in-time S&P 500 backtest.",
        "execution": "Each split independently starts in cash; monthly trades after first next-month close, drift and proportional fees; no final liquidation.",
        "risk_free": "Historical monthly French RF spread retrospectively over each month's observed sessions.",
        "source_metadata": inputs.metadata,
        "reference_ids_sha256": file_digest(reference_ids),
        "evaluation_source_sha256": {
            p.name: file_digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        "limitations": [
            "Daily close risk/P&L differs from archived intraday correlation target.",
            "Fixed survivor stock selection, current vendor vintages and missing upstream training audit limit interpretation.",
            "Multiple strategies/windows/costs/universes are disclosed; isolated favorable results may occur by chance.",
            "Only36 final months; month-block intervals are approximate and unadjusted for multiple comparisons.",
            "HAR and other producer benchmark forecast columns remain absent.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    marker.unlink()
    return tables

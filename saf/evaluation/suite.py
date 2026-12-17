"""One reproducible run of accuracy, equity premium, market/cash and GMV tests."""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.accuracy import (
    accuracy_bootstrap_with_availability,
    calibration_bins,
    compare_correlation_forecasts,
)
from saf.evaluation.data import EvaluationInputs
from saf.evaluation.gmv import build_gmv_targets, simulate_gmv, summarize_portfolios
from saf.evaluation.premium import (
    build_monthly_dataset,
    expanding_window_predictions,
    paper_style_regressions,
    score_predictions,
    validate_pair_forecasts,
)
from saf.evaluation.timing import build_decisions, simulate_portfolios


@dataclass(frozen=True)
class EvaluationConfig:
    first_test_year: int = 2016
    min_train_months: int = 60
    benchmark: str = "historical"
    variance_lookback: int = 252
    cost_bps: float = 5.0
    risk_aversion: float = 3.0
    max_stock_weight: float = 0.25
    block_months: int = 12
    bootstrap_repetitions: int = 2000
    seed: int = 2026


def _input_checks(inputs: EvaluationInputs) -> None:
    daily = inputs.daily_returns
    if (
        not isinstance(daily.index, pd.DatetimeIndex)
        or daily.index.has_duplicates
        or daily.columns.has_duplicates
        or not daily.index.is_monotonic_increasing
    ):
        raise ValueError("Stock returns need sorted, unique dates and asset IDs.")
    if not all(isinstance(name, str) for name in daily.columns):
        raise ValueError("Use stable string asset IDs as return columns.")
    if np.isinf(daily.to_numpy(dtype=float)).any() or (daily < -1).any().any():
        raise ValueError("Stock simple total returns must be >= -1; infinity is invalid.")
    market = inputs.market_returns.copy()
    market["target_month"] = pd.PeriodIndex(market.target_month, freq="M")
    if market.duplicated("target_month").any():
        raise ValueError("Duplicate market return months.")
    periods = sorted(market.target_month)
    if periods != list(pd.period_range(periods[0], periods[-1], freq="M")):
        raise ValueError("Market return months must be consecutive.")
    prices = inputs.market_prices
    if (
        not isinstance(prices.index, pd.DatetimeIndex)
        or prices.index.has_duplicates
        or not prices.index.is_monotonic_increasing
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
    ):
        raise ValueError("Market proxy requires sorted, unique, positive adjusted prices.")


def run_evaluation(
    inputs: EvaluationInputs, output_dir: Path, config: EvaluationConfig = EvaluationConfig()
) -> dict[str, pd.DataFrame]:
    """Evaluate all methods on the same OOS months and save auditable CSVs.

    Training correlation histories must be separate from the OOS test years.
    Output folders are not overwritten: use a fresh folder for each experiment.
    """
    _input_checks(inputs)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use an empty output directory to preserve previous experiments.")
    forecasts = validate_pair_forecasts(inputs.forecasts)
    if forecasts.model.nunique() < 2:
        raise ValueError("Supply at least two correlation methods for a comparison.")
    forecasts = forecasts.sort_values(["model", "target_month", "stock_i", "stock_j"])
    all_months = sorted(forecasts.target_month.unique())
    if all_months != list(pd.period_range(all_months[0], all_months[-1], freq="M")):
        raise ValueError("Forecast history must contain consecutive months.")
    monthly_dataset = build_monthly_dataset(forecasts, inputs.market_caps, inputs.market_returns)
    premium_predictions = expanding_window_predictions(
        monthly_dataset, config.first_test_year, config.min_train_months
    )
    test_months = sorted(premium_predictions.target_month.unique())
    test = forecasts.loc[forecasts.target_month.isin(test_months)].copy()
    evaluated, monthly_accuracy, accuracy_summary, pair_accuracy = compare_correlation_forecasts(
        test, inputs.realized, config.benchmark
    )
    inference = accuracy_bootstrap_with_availability(
        monthly_accuracy,
        config.benchmark,
        config.block_months,
        config.bootstrap_repetitions,
        config.seed,
    )
    # EW is the prespecified primary trading experiment; VW remains an ERP robustness output.
    ew = premium_predictions.loc[premium_predictions.predictor.str.endswith("_ew")]
    decisions = build_decisions(
        ew, inputs.market_prices, config.risk_aversion, config.variance_lookback
    )
    market_daily = simulate_portfolios(
        decisions, inputs.market_prices, inputs.market_returns, config.cost_bps
    )
    # Enforce identical execution calendars across the two trading experiments.
    stock_dates = inputs.daily_returns.index[
        inputs.daily_returns.index.to_period("M").isin(test_months)
    ]
    proxy_dates = inputs.market_prices.index[
        inputs.market_prices.index.to_period("M").isin(test_months)
    ]
    if not stock_dates.equals(proxy_dates):
        raise ValueError(
            "Stock and market proxy calendars differ in the OOS sample; align source data explicitly."
        )
    targets, covariance_diagnostics = build_gmv_targets(
        test,
        inputs.daily_returns,
        inputs.realized_covariances,
        lookback=config.variance_lookback,
        max_weight=config.max_stock_weight,
        realized_correlations=inputs.realized,
    )
    gmv_daily = simulate_gmv(targets, inputs.daily_returns, inputs.market_returns, config.cost_bps)
    tables = {
        "accuracy_summary": accuracy_summary,
        "monthly_accuracy": monthly_accuracy,
        "pair_accuracy": pair_accuracy,
        "forecast_vs_realized": evaluated,
        **inference,
        "label_coverage": (
            evaluated.loc[evaluated.model == config.benchmark]
            .groupby(["asof_month", "target_month"], sort=True)
            .agg(
                n_forecast_pairs=("correlation", "size"),
                n_labelled_pairs=("realized_correlation", "count"),
            ).reset_index()
            .assign(
                n_missing_labels=lambda x: x.n_forecast_pairs - x.n_labelled_pairs,
                scoring_available=lambda x: x.n_labelled_pairs > 0,
            )
        ),
        "oracle_correlation_availability": pd.DataFrame([{
            "included_in_ledger": bool((targets.strategy == "oracle_correlation").any()),
            "reason": "available" if (targets.strategy == "oracle_correlation").any()
            else "unavailable_missing_future_labels",
        }]),
        "calibration_bins": calibration_bins(evaluated),
        "covariance_diagnostics": covariance_diagnostics,
        "monthly_dataset": monthly_dataset,
        "premium_regressions": paper_style_regressions(monthly_dataset),
        "premium_predictions": premium_predictions,
        "premium_scores": score_predictions(premium_predictions),
        "market_decisions": decisions,
        "market_daily": market_daily,
        "market_summary": summarize_portfolios(market_daily),
        "gmv_targets": targets,
        "gmv_daily": gmv_daily,
        "gmv_summary": summarize_portfolios(gmv_daily),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    source = output_dir / "inputs"
    source.mkdir()
    forecasts.to_csv(source / "pair_forecasts.csv", index=False)
    inputs.realized.to_csv(source / "realized_correlations.csv", index=False)
    inputs.market_returns.to_csv(source / "market_returns.csv", index=False)
    inputs.daily_returns.to_csv(source / "daily_stock_returns.csv", index_label="date")
    inputs.market_prices.to_csv(source / "market_proxy_prices.csv", index_label="date")
    if inputs.market_caps is not None:
        inputs.market_caps.to_csv(source / "market_caps.csv", index=False)
    if inputs.realized_covariances:
        assets = inputs.daily_returns.columns
        matrices = {
            str(month): frame.reindex(index=assets, columns=assets).to_numpy()
            for month, frame in inputs.realized_covariances.items()
        }
        np.savez_compressed(
            source / "realized_covariances.npz", assets=assets.to_numpy(dtype=str), **matrices
        )
    try:
        repo = Path(__file__).resolve().parents[2]
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=repo
        ).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True, cwd=repo).strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision, dirty = "unknown", True
    manifest = {
        **inputs.metadata,
        "config": asdict(config),
        "git_revision": revision,
        "uncommitted_changes": dirty,
        "python": platform.python_version(),
        "n_stocks": len(inputs.daily_returns.columns),
        "n_models": forecasts.model.nunique(),
        "history_start": str(all_months[0]),
        "history_end": str(all_months[-1]),
        "test_start": str(test_months[0]),
        "test_end": str(test_months[-1]),
        "n_test_months": len(test_months),
        "market_trading_predictors": "Equal-weighted average correlations",
        "execution": "First next-month session close; returns accrue before that close's trades",
        "cost_convention": "Basis points per dollar bought or sold; no final liquidation",
        "oracles": "Hindsight benchmarks only; not tradable or evidence of achievable returns",
        "limitations": [
            "Simulation performance does not validate an eventual supplied model.",
            "Realized correlations are noisy estimates, not latent ground truth.",
            "Macroeconomic controls are absent from the new ERP suite.",
            "SPY may differ from the market used as the ERP regression target.",
            "RF within a month is retrospectively spread across trading days.",
            "Missing held-stock returns stop evaluation; provide delisting-inclusive total returns.",
            "A forecast provider's training and universe selection require a separate point-in-time audit.",
        ],
    }
    manifest["package_versions"] = {}
    for name in ["numpy", "pandas", "pyarrow", "scipy", "statsmodels", "reportlab"]:
        try:
            manifest["package_versions"][name] = version(name)
        except PackageNotFoundError:
            manifest["package_versions"][name] = None
    manifest["input_sha256"] = {
        p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(source.iterdir())
    }
    manifest["evaluation_source_sha256"] = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).resolve().parent.glob("*.py"))
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return tables

"""Three fixed portfolio experiments on the complete monthly forecast archive.

No strategy settings are selected using this run's performance. Results from
previously inspected history are exploratory; all methods and families survive
into the report, including unfavorable results.
"""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.corrlib import prediction_files
from saf.evaluation.gmv import summarize_portfolios
from saf.evaluation.universe_risk import estimate_universe_risk
from saf.evaluation.universe_strategies import build_universe_strategy_targets
from saf.evaluation.universe_strategy_statistics import compare_universe_strategies
from saf.evaluation.universe_suite import (
    _future_covariance,
    native_months,
    simulate_universe_portfolios,
)


@dataclass(frozen=True)
class UniverseStrategyConfig:
    first_test_year: int = 2020
    lookback: int = 252
    min_variance_observations: int = 20
    max_weight: float = 0.25
    target_volatility: float = 0.10
    cost_bps: float = 5.0
    block_months: int = 12
    bootstrap_repetitions: int = 2000
    seed: int = 2026


def _load_reference(reference_dir, predictions, native_hashes, config, months):
    """Read original results only if source archive, rules and period agree."""
    if reference_dir is None:
        return {}, None
    reference_dir = Path(reference_dir)
    meta = json.loads((reference_dir / "manifest.json").read_text())
    expected = {
        str(p): sha256(p.read_bytes()).hexdigest()
        for p in prediction_files(predictions)
    }
    if meta["prediction_sha256"] != expected:
        raise ValueError(
            "Original reference portfolios use a different forecast archive."
        )
    if meta["native_source_sha256"] != native_hashes:
        raise ValueError(
            "Original reference portfolios use different native return sources."
        )
    if (
        meta["test_start"] != str(min(months))
        or meta["test_end"] != str(max(months))
        or meta["n_test_months"] != len(months)
        or meta["config"]["cost_bps"] != config.cost_bps
        or meta["config"]["lookback"] != config.lookback
        or meta["config"]["max_weight"] != config.max_weight
        or meta["config"]["min_variance_observations"]
        != config.min_variance_observations
        or meta["config"]["shrinkage"] is not None
        or meta["config"]["pca_factors"] != 5
    ):
        raise ValueError("Original reference rules or test dates differ.")
    for name in ["universe_data.py", "universe_risk.py", "universe_suite.py", "gmv.py"]:
        current = Path(__file__).parent / name
        if (
            sha256(current.read_bytes()).hexdigest()
            != meta["evaluation_source_sha256"][name]
        ):
            raise ValueError(f"Reference execution/risk source changed: {name}.")
    tables = {
        f"original_{name}": pd.read_csv(reference_dir / f"{name}.csv")
        for name in ["market_summary", "gmv_summary"]
    }
    return tables, {
        "directory": str(reference_dir.resolve()),
        "manifest_sha256": sha256(
            (reference_dir / "manifest.json").read_bytes()
        ).hexdigest(),
        "git_revision": meta["git_revision"],
        "verified_same_source_risk_execution_and_dates": True,
    }


def _annual_returns(daily):
    data = daily.copy()
    data["year"] = pd.to_datetime(data.date).dt.year
    data["month"] = pd.to_datetime(data.date).dt.to_period("M")
    rows = []
    for (strategy, year), frame in data.groupby(["strategy", "year"], sort=True):
        rows.append(
            {
                "strategy": strategy,
                "year": year,
                "n_months": frame.month.nunique(),
                "net_return": float((1 + frame.net_return).prod() - 1),
                "partial_year": frame.month.nunique() < 12,
            }
        )
    return pd.DataFrame(rows)


def run_universe_strategy_study(
    predictions: Path,
    native,
    output_dir: Path,
    config: UniverseStrategyConfig = UniverseStrategyConfig(),
    *,
    reference_dir: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Run max diversification, ERC and fixed-momentum volatility targeting.

    Each family compares Corrlib with the unchanged adaptive Ledoit-Wolf/PCA5
    baselines. Fixed fully invested momentum and equal weight are common controls.
    Every target is built before any target-month return is read. Only the
    separate diagnostic variance scoring uses future realized observations.
    """
    predictions, output_dir = Path(predictions), Path(output_dir)
    repo = Path(__file__).resolve().parents[2]
    protocol = repo / "docs/FULL_UNIVERSE_STRATEGY_PROTOCOL.md"
    protocol_hash = (
        sha256(protocol.read_bytes()).hexdigest() if protocol.exists() else None
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "Use a fresh output directory; previous studies are preserved."
        )
    if config.target_volatility <= 0 or not 0 <= config.cost_bps < 10000:
        raise ValueError(
            "Use a positive target volatility and valid transaction costs."
        )
    raw, accounting = native.raw_daily_returns, native.ledger_daily_returns
    market = native.market_returns
    terminals = {str(k): pd.Timestamp(v) for k, v in native.terminal_dates.items()}
    plans, diagnostics, signals, risks, coverage, basket_rows = [], [], [], [], [], []
    for month, frame in native_months(predictions):
        if month.year < config.first_test_year:
            continue
        assets = [str(x) for x in sorted(set(frame.i) | set(frame.j))]
        origin = month - 1
        risk = estimate_universe_risk(
            raw,
            assets,
            origin,
            lookback=config.lookback,
            min_variance_observations=config.min_variance_observations,
        )
        dates = raw.index[raw.index.to_period("M") == month]
        if len(dates) == 0:
            raise ValueError(f"No observed target-month calendar for {month}.")
        try:
            targets, detail, signal = build_universe_strategy_targets(
                frame,
                risk,
                raw,
                dates[0],
                max_weight=config.max_weight,
                target_volatility=config.target_volatility,
            )
        except (ValueError, RuntimeError) as exc:
            raise RuntimeError(
                f"Strategy construction failed at {month}: {exc}"
            ) from exc
        targets = pd.concat(
            [
                targets,
                pd.DataFrame(
                    {
                        "strategy": "equal_weight",
                        "family": "equal_weight",
                        "model": "common",
                        "asof_month": origin,
                        "target_month": month,
                        "signal_date": risk.signal_date,
                        "execution_date": dates[0],
                        "stock": assets,
                        "weight": 1 / len(assets),
                        "is_oracle": False,
                    }
                ),
            ],
            ignore_index=True,
        )
        for name, part in targets.groupby("strategy", sort=False):
            if set(part.stock) != set(assets) or len(part) != len(assets):
                raise ValueError(f"Target universe changed for {month}/{name}.")
        plans.append(targets)
        diagnostics.append(detail)
        signals.append(signal)
        risks.append(risk.diagnostics)
        coverage.append(
            {
                "target_month": month,
                "asof_month": origin,
                "n_assets": len(assets),
                "n_pairs": len(frame),
                "missing_pair_fills": len(assets) * (len(assets) - 1) // 2 - len(frame),
                "short_histories": int(
                    (risk.diagnostics.observations < config.lookback).sum()
                ),
                "variance_priors": int(risk.diagnostics.variance_prior_used.sum()),
            }
        )
        # Same risky basket for every model: this is a genuine matched forecast-
        # risk diagnostic, separate from each model's resulting cash allocation.
        fixed = targets.loc[targets.strategy.eq("fixed_momentum")].set_index("stock")
        sleeve = fixed.reindex(assets).weight.to_numpy(dtype=float)
        future_cov = _future_covariance(accounting, assets, month, terminals, market)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            actual = float(sleeve @ future_cov @ sleeve)
        for row in detail.loc[detail.family.eq("momentum_vol10")].itertuples(
            index=False
        ):
            predicted = float(row.sleeve_forecast_variance)
            if (
                predicted <= 0
                or actual <= 0
                or not np.isfinite([predicted, actual]).all()
            ):
                raise ValueError(f"Invalid matched-basket variance at {month}.")
            ratio = actual / predicted
            basket_rows.append(
                {
                    "target_month": month,
                    "model": row.model,
                    "predicted_variance": predicted,
                    "realized_variance": actual,
                    "squared_error": (predicted - actual) ** 2,
                    "qlike": ratio - np.log(ratio) - 1,
                }
            )
        if progress:
            progress(
                f"Built {month}: all {len(assets)} stocks, three families / three methods."
            )
    if not plans:
        raise ValueError("No forecast months fall within the requested test period.")
    targets = pd.concat(plans, ignore_index=True)
    months = sorted(targets.target_month.unique())
    if months != list(pd.period_range(months[0], months[-1], freq="M")):
        raise ValueError("The common strategy test must contain consecutive months.")
    daily, events = simulate_universe_portfolios(
        targets, accounting, market, terminals, cost_bps=config.cost_bps
    )
    zero_cost_daily, _ = simulate_universe_portfolios(
        targets, accounting, market, terminals, cost_bps=0
    )
    if progress:
        progress("Ledgers complete; calculating paired uncertainty intervals.")
    intervals = compare_universe_strategies(
        daily,
        block_months=config.block_months,
        repetitions=config.bootstrap_repetitions,
        seed=config.seed,
        target_volatility=config.target_volatility,
    )
    basket = pd.DataFrame(basket_rows)
    basket_summary = (
        basket.groupby("model", sort=True)
        .agg(
            n_months=("target_month", "size"),
            variance_mse=("squared_error", "mean"),
            qlike=("qlike", "mean"),
        )
        .reset_index()
    )
    tables = {
        "strategy_targets": targets,
        "strategy_diagnostics": pd.concat(diagnostics, ignore_index=True),
        "signal_diagnostics": pd.concat(signals, ignore_index=True),
        "risk_input_diagnostics": pd.concat(risks, ignore_index=True),
        "universe_coverage": pd.DataFrame(coverage),
        "strategy_daily": daily,
        "strategy_summary": summarize_portfolios(daily),
        "zero_cost_summary": summarize_portfolios(zero_cost_daily),
        "paired_intervals": intervals,
        "calendar_year_returns": _annual_returns(daily),
        "basket_variance_monthly": basket,
        "basket_variance_summary": basket_summary,
        "portfolio_accounting_events": events,
        "source_accounting_events": native.accounting_events,
    }
    native_paths = (
        list(Path(native.metadata["crsp_directory"]).glob("*.parquet"))
        if "crsp_directory" in native.metadata
        else []
    )
    if "ff_path" in native.metadata:
        native_paths.append(Path(native.metadata["ff_path"]))
    native_hashes = {
        str(p): sha256(p.read_bytes()).hexdigest() for p in sorted(native_paths)
    }
    references, reference_meta = _load_reference(
        reference_dir, predictions, native_hashes, config, months
    )
    tables.update(references)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, cwd=repo
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, cwd=repo
        ).strip()
    )
    counts = pd.DataFrame(coverage)
    manifest = {
        "experiment": "Three fixed full-archive portfolio strategies; all results reported",
        "config": asdict(config),
        "families": ["maxdiv", "erc", "momentum_vol10"],
        "models": ["corrlib", "shrinkage", "pca5"],
        "controls": ["equal_weight", "fixed_momentum"],
        "primary_metric": "Daily annualized net excess Sharpe, same 78-month calendar for each family/method",
        "secondary_metrics": "Volatility, drawdown, net CAGR, turnover, cash allocation, target risk error; fixed-basket QLIKE",
        "primary_cost_bps": config.cost_bps,
        "zero_cost_role": "Prespecified gross diagnostic only, not an alternative used to select a winning strategy",
        "test_start": str(min(months)),
        "test_end": str(max(months)),
        "n_months": len(months),
        "min_stocks_per_month": int(counts.n_assets.min()),
        "max_stocks_per_month": int(counts.n_assets.max()),
        "n_strategies": targets.strategy.nunique(),
        "execution": "Origin month-end signals; trade first next-month close after existing holdings earn that session's return. No final liquidation.",
        "cash_accounting": "Native FF monthly RF compounded equally over exchange sessions for realized cash; terminal CIZ return included once then marked proceeds retained as cash.",
        "selection": "Every source forecast PERMNO each month; no future-return/complete-case survivor filtering. Source archive selection remains conditional, including March2023 SVB/Signature omissions.",
        "risk_policy": "Unchanged common raw-return sample variance252, minimum20 else median prior; standardized mean-imputed past-only LW/PCA5; same corrlib PSD repair/gap fill as original four-section run.",
        "basket_diagnostic": "Common fixed momentum basket's predicted versus target-month daily-close covariance risk. Whole-month covariance is diagnostic and differs from delayed-execution/drifted portfolio P&L.",
        "inference": "Six paired core-versus-benchmark comparisons; nominal95% and Bonferroni99.1667% intervals from paired12-month circular blocks. Approximate exploratory intervals, not new holdout evidence.",
        "limitations": [
            "History has already been inspected, including smaller-sample strategy research. Frozen settings for this run do not create an untouched holdout.",
            "All three strategy families and both baselines must be reported; the best historical family cannot establish universal forecast superiority.",
            "Daily-close LW/PCA benchmarks differ in sampling frequency/horizon from intraday model inputs/targets.",
            "Archive membership can omit securities before adverse events; downstream accounting does not restore absent forecasts.",
            "No-leverage volatility targeting can undershoot a10% target when the risky sleeve's forecast risk is lower than10%.",
            "Merger cash settlement, sparse verified valuation bridges, fixed linear costs and within-month RF allocation are explicit approximations.",
        ],
        "git_revision": revision,
        "uncommitted_changes": dirty,
        "python": platform.python_version(),
        "native_data": native.metadata,
        "original_references": reference_meta,
        "prediction_sha256": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in prediction_files(predictions)
        },
        "native_source_sha256": native_hashes,
        "evaluation_source_sha256": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
        },
    }
    if protocol_hash is not None:
        if sha256(protocol.read_bytes()).hexdigest() != protocol_hash:
            raise RuntimeError(
                "The strategy protocol changed during the run; rerun frozen rules."
            )
        manifest["protocol_sha256"] = protocol_hash
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n"
    )
    return tables

"""Research checks that supplement, rather than select, the frozen primary studies.

The archive-only point-in-time limitation is retained explicitly. Cached primary
weights are repriced, a past-intraday diagnostic is added, and every unfavorable
result remains in the combined outputs. No model or strategy is tuned here.
"""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.accuracy import accuracy_bootstrap_with_availability
from saf.evaluation.corrlib import prediction_files
from saf.evaluation.erp_inference_audit import audit_erp_predictions
from saf.evaluation.gmv import repair_correlation, summarize_portfolios
from saf.evaluation.intraday_persistence_audit import IntradayPersistenceBenchmark
from saf.evaluation.large_portfolio import solve_large_gmv
from saf.evaluation.premium import (
    expanding_window_predictions,
    paper_style_regressions,
    score_predictions,
)
from saf.evaluation.research_robustness import run_research_robustness
from saf.evaluation.timing import build_decisions, simulate_portfolios
from saf.evaluation.universe_allocations import (
    solve_universe_erc,
    solve_universe_maxdiv,
)
from saf.evaluation.universe_risk import estimate_universe_risk
from saf.evaluation.universe_statistics import NativeStatisticsAccumulator
from saf.evaluation.universe_suite import native_months, simulate_universe_portfolios

METHODS = ("corrlib", "shrinkage", "pca5", "intraday_persistence")
FAMILIES = ("gmv", "maxdiv", "erc", "momentum_vol10", "timing")


@dataclass(frozen=True)
class ResearchAuditConfig:
    first_test_year: int = 2020
    lookback: int = 252
    min_variance_observations: int = 20
    max_weight: float = 0.25
    target_volatility: float = 0.10
    risk_aversion: float = 3.0
    primary_cost_bps: float = 5.0
    cost_grid_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 25.0)
    hac_lags: int = 6
    bootstrap_repetitions: int = 5000
    seed: int = 2026


def _read(path, name):
    return pd.read_csv(Path(path) / f"{name}.csv", dtype={"stock": str})


def _target_dates(frame):
    result = frame.copy()
    for column in ("asof_month", "target_month"):
        result[column] = pd.PeriodIndex(result[column], freq="M")
    for column in ("signal_date", "execution_date"):
        result[column] = pd.to_datetime(result[column])
    result["stock"] = result.stock.astype(str)
    return result


def _native_hashes(native):
    paths = (
        list(Path(native.metadata["crsp_directory"]).glob("*.parquet"))
        if "crsp_directory" in native.metadata
        else []
    )
    if "ff_path" in native.metadata:
        paths.append(Path(native.metadata["ff_path"]))
    return {str(p): sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def _verify_caches(original, strategies, predictions, native, config):
    """Require the same data and fixed primary rules before reusing targets."""
    manifests = [
        json.loads((Path(p) / "manifest.json").read_text())
        for p in (original, strategies)
    ]
    forecasts = {
        str(p): sha256(p.read_bytes()).hexdigest()
        for p in prediction_files(predictions)
    }
    native_hashes = _native_hashes(native)
    for meta in manifests:
        if meta["config"]["first_test_year"] != config.first_test_year:
            raise ValueError("Cached studies use a different first testing year.")
        if (
            meta["prediction_sha256"] != forecasts
            or meta["native_source_sha256"] != native_hashes
        ):
            raise ValueError(
                "Cached studies use different forecast/native input files."
            )
        cfg = meta["config"]
        if any(
            cfg[key] != getattr(config, key)
            for key in ("lookback", "min_variance_observations", "max_weight")
        ):
            raise ValueError(
                "Cached studies use different volatility/constraint rules."
            )
        if cfg["cost_bps"] != config.primary_cost_bps:
            raise ValueError("Cached study primary trading costs differ.")
        for name in (
            "gmv.py",
            "universe_data.py",
            "universe_risk.py",
            "universe_suite.py",
        ):
            current = Path(__file__).parent / name
            if (
                sha256(current.read_bytes()).hexdigest()
                != meta["evaluation_source_sha256"][name]
            ):
                raise ValueError(f"Cached execution/risk source changed: {name}.")
    first, second = manifests
    if first["config"]["risk_aversion"] != config.risk_aversion:
        raise ValueError("Cached timing risk aversion differs.")
    if first["config"]["min_train_months"] != 60:
        raise ValueError(
            "Cached ERP training history differs from the declared 60 months."
        )
    if (
        first["test_start"] != second["test_start"]
        or first["test_end"] != second["test_end"]
    ):
        raise ValueError("Cached studies cover different dates.")
    if first["config"]["shrinkage"] is not None or first["config"]["pca_factors"] != 5:
        raise ValueError(
            "Cached primary benchmarks are not the declared LW/PCA5 methods."
        )
    if second["config"]["target_volatility"] != config.target_volatility:
        raise ValueError("Cached momentum risk target differs.")
    return manifests, forecasts, native_hashes


def _cached_stock_targets(original, strategies):
    gmv = _target_dates(_read(original, "gmv_targets"))
    gmv = gmv.loc[gmv.strategy.isin(METHODS[:3])].copy()
    gmv["strategy"] = "gmv__" + gmv.strategy
    extra = _target_dates(_read(strategies, "strategy_targets"))
    cols = [
        "strategy",
        "asof_month",
        "target_month",
        "signal_date",
        "execution_date",
        "stock",
        "weight",
    ]
    return pd.concat([gmv[cols], extra[cols]], ignore_index=True)


def _alias_timing(name):
    return {
        "buy_and_hold": "market_hold",
        "historical_mean": "timing_mean",
        "cash": "cash",
    }.get(name, "timing__" + name.removesuffix("_ew"))


def _cached_daily(original, strategies):
    gmv = _read(original, "gmv_daily")
    gmv = gmv.loc[gmv.strategy.isin(METHODS[:3])].copy()
    gmv["strategy"] = "gmv__" + gmv.strategy
    stocks = _read(strategies, "strategy_daily")
    timing = _read(original, "market_daily")
    timing["strategy"] = timing.strategy.map(_alias_timing)
    combined = pd.concat([gmv, stocks, timing], ignore_index=True)
    combined["date"] = pd.to_datetime(combined.date)
    if combined.duplicated(["strategy", "date"]).any():
        raise ValueError("Cached daily series overlap; controls must appear only once.")
    return combined


def _reconcile_primary(primary, cached):
    columns = [
        "net_return",
        "gross_return",
        "risk_free_return",
        "fee_paid",
        "turnover",
        "net_nav",
    ]
    maximum = 0.0
    for name, old in cached.groupby("strategy", sort=True):
        current = primary.loc[primary.strategy.eq(name)].sort_values("date")
        old = old.sort_values("date")
        if not pd.DatetimeIndex(current.date).equals(pd.DatetimeIndex(old.date)):
            raise ValueError(f"Repriced primary dates changed: {name}.")
        error = float(
            np.abs(current[columns].to_numpy() - old[columns].to_numpy()).max()
        )
        maximum = max(maximum, error)
        if error > 1e-10:
            raise ValueError(
                f"Primary ledger no longer reconciles for {name}: {error}."
            )
    return maximum


def _check_primary_predictions(predictions, original):
    cached = _read(original, "premium_predictions")
    keys = ["predictor", "target_month"]
    current = predictions.copy()
    for frame in (current, cached):
        frame["target_month"] = frame.target_month.astype(str)
    current = current.loc[current.predictor.isin(cached.predictor.unique())]
    merged = current.merge(
        cached, on=keys, suffixes=("_new", "_old"), validate="one_to_one"
    )
    if len(merged) != len(cached):
        raise ValueError("Original ERP predictions lost observations.")
    for name in (
        "predicted_excess_return",
        "historical_mean_forecast",
        "actual_excess_return",
    ):
        if not np.allclose(
            merged[f"{name}_new"], merged[f"{name}_old"], rtol=0, atol=1e-12
        ):
            raise ValueError(f"Original ERP predictions changed: {name}.")


def _cost_differences(summary):
    rows = []
    for cost, group in summary.groupby("cost_bps", sort=True):
        scores = group.set_index("strategy")
        for family in FAMILIES:
            core = scores.loc[f"{family}__corrlib"]
            for benchmark in METHODS[1:]:
                other = scores.loc[f"{family}__{benchmark}"]
                rows.append(
                    {
                        "family": family,
                        "benchmark": benchmark,
                        "cost_bps": cost,
                        "sharpe_difference": core.sharpe - other.sharpe,
                        "cagr_difference": core.net_cagr - other.net_cagr,
                        "volatility_difference": core.annual_volatility
                        - other.annual_volatility,
                    }
                )
    return pd.DataFrame(rows)


def run_research_audit(
    predictions: Path,
    native,
    original_dir: Path,
    strategies_dir: Path,
    output_dir: Path,
    config: ResearchAuditConfig = ResearchAuditConfig(),
    *,
    producer_loss_dir: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Reconcile old results, add a frequency-matched diagnostic, and stress risk.

    All original primary forecasts/targets remain fixed. The additional benchmark
    uses the preceding month’s intraday labels; only origin-available LW fills
    missing prior pairs. Current outcomes are observed after allocation creation.
    """
    predictions, original_dir, strategies_dir, output_dir = map(
        Path, (predictions, original_dir, strategies_dir, output_dir)
    )
    repo = Path(__file__).resolve().parents[2]
    protocol_paths = [
        repo / "docs" / name
        for name in (
            "RESEARCH_METHODS_AUDIT.md",
            "RESEARCH_ROBUSTNESS_PROTOCOL.md",
            "RESEARCH_AUDIT_PROTOCOL.md",
        )
    ]
    protocol_hashes = {
        p.name: sha256(p.read_bytes()).hexdigest() for p in protocol_paths if p.exists()
    }
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use a fresh audit output folder.")
    if config.primary_cost_bps not in config.cost_grid_bps or len(
        set(config.cost_grid_bps)
    ) != len(config.cost_grid_bps):
        raise ValueError(
            "Cost diagnostics need distinct levels including the primary cost."
        )
    if any(
        not np.isfinite(cost) or not 0 <= cost < 10000 for cost in config.cost_grid_bps
    ):
        raise ValueError(
            "Every transaction cost must be finite and between 0 and 10000 bps."
        )
    manifests, prediction_hashes, native_hashes = _verify_caches(
        original_dir, strategies_dir, predictions, native, config
    )
    reference_files = [
        original_dir / f"{name}.csv"
        for name in ("gmv_targets", "gmv_daily", "market_daily", "premium_predictions")
    ] + [
        strategies_dir / f"{name}.csv"
        for name in ("strategy_targets", "strategy_daily", "basket_variance_monthly")
    ]
    reference_output_hashes = {
        str(p): sha256(p.read_bytes()).hexdigest() for p in reference_files
    }
    stock_targets = _cached_stock_targets(original_dir, strategies_dir)
    expected_stocks = {
        f"{family}__{model}" for family in FAMILIES[:-1] for model in METHODS[:3]
    }
    expected_stocks.update({"equal_weight", "fixed_momentum"})
    if set(stock_targets.strategy) != expected_stocks:
        raise ValueError(
            "Cached stock portfolios do not contain exactly the primary strategies and controls."
        )
    cached_months = stock_targets.groupby("target_month", sort=False)
    fixed = stock_targets.loc[stock_targets.strategy.eq("fixed_momentum")]
    fixed = {
        month: frame.set_index("stock").weight
        for month, frame in fixed.groupby("target_month")
    }
    basket_old = _read(strategies_dir, "basket_variance_monthly")
    basket_old["target_month"] = pd.PeriodIndex(basket_old.target_month, freq="M")
    basket_actual = basket_old.groupby("target_month").realized_variance
    if ((basket_actual.max() - basket_actual.min()).abs() > 1e-12).any():
        raise ValueError("Original fixed basket uses different realized risk by model.")
    actual_basket_variance = basket_actual.first()
    full, oos = (
        NativeStatisticsAccumulator(list(METHODS), "shrinkage"),
        NativeStatisticsAccumulator(list(METHODS), "shrinkage"),
    )
    state = IntradayPersistenceBenchmark()
    added_targets, cover, allocation, new_basket = [], [], [], []
    for month, frame in native_months(predictions):
        assets = [str(x) for x in sorted(set(frame.i) | set(frame.j))]
        risk = estimate_universe_risk(
            native.raw_daily_returns,
            assets,
            month - 1,
            lookback=config.lookback,
            min_variance_observations=config.min_variance_observations,
        )
        result = state.forecast(frame, assets, risk.correlations["shrinkage"])
        scored = result.frame
        pos = {int(name): n for n, name in enumerate(assets)}
        ii, jj = frame.i.map(pos).to_numpy(), frame.j.map(pos).to_numpy()
        for name, matrix in risk.correlations.items():
            scored[name] = matrix[ii, jj]
        full.update(scored)
        if month.year >= config.first_test_year:
            old_plans = cached_months.get_group(month)
            for name, plan in old_plans.groupby("strategy", sort=False):
                if len(plan) != len(assets) or set(plan.stock) != set(assets):
                    raise ValueError(
                        f"Cached portfolio universe differs at {month}/{name}."
                    )
            oos.update(scored)
            correlation, repair = repair_correlation(result.correlation)
            covariance = correlation * np.sqrt(
                np.outer(risk.annual_variances, risk.annual_variances)
            )
            dates = native.raw_daily_returns.index[
                native.raw_daily_returns.index.to_period("M") == month
            ]
            for family, solver in (
                ("gmv", solve_large_gmv),
                ("maxdiv", solve_universe_maxdiv),
                ("erc", solve_universe_erc),
            ):
                try:
                    weights, certificate = solver(
                        covariance, config.max_weight, return_diagnostics=True
                    )
                except (ValueError, RuntimeError) as exc:
                    raise RuntimeError(
                        f"Diagnostic allocation failed at {month}/{family}: {exc}"
                    ) from exc
                added_targets.append(
                    pd.DataFrame(
                        {
                            "strategy": f"{family}__intraday_persistence",
                            "asof_month": month - 1,
                            "target_month": month,
                            "signal_date": risk.signal_date,
                            "execution_date": dates[0],
                            "stock": assets,
                            "weight": weights,
                        }
                    )
                )
                allocation.append(
                    {
                        **certificate,
                        "target_month": month,
                        "family": family,
                        "model": "intraday_persistence",
                        "psd_correction": repair,
                    }
                )
            sleeve = fixed[month].reindex(assets).to_numpy(dtype=float)
            if not np.isfinite(sleeve).all() or abs(sleeve.sum() - 1) > 1e-10:
                raise ValueError("Fixed momentum control changed its monthly universe.")
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                variance = float(sleeve @ covariance @ sleeve)
            exposure = min(1.0, config.target_volatility / np.sqrt(variance))
            added_targets.append(
                pd.DataFrame(
                    {
                        "strategy": "momentum_vol10__intraday_persistence",
                        "asof_month": month - 1,
                        "target_month": month,
                        "signal_date": risk.signal_date,
                        "execution_date": dates[0],
                        "stock": assets,
                        "weight": sleeve * exposure,
                    }
                )
            )
            allocation.append(
                {
                    "target_month": month,
                    "family": "momentum_vol10",
                    "model": "intraday_persistence",
                    "psd_correction": repair,
                    "risky_exposure": exposure,
                    "forecast_variance": variance,
                }
            )
            actual = float(actual_basket_variance.loc[month])
            ratio = actual / variance
            new_basket.append(
                {
                    "target_month": month,
                    "model": "intraday_persistence",
                    "predicted_variance": variance,
                    "realized_variance": actual,
                    "squared_error": (variance - actual) ** 2,
                    "qlike": ratio - np.log(ratio) - 1,
                }
            )
        cover.append(result.diagnostics)
        # This month's outcome becomes available to the following origin only.
        state.observe(frame)
        if progress:
            progress(
                f"Audited {month}: {len(assets)} names; prior intraday label {result.diagnostics.get('prior_realized_month')}."
            )
    all_stats, test_stats = full.finalize(), oos.finalize()
    ff = native.monthly_factors.copy()
    market = ff[["target_month", "mktrf", "rf"]].rename(
        columns={"mktrf": "market_excess_return", "rf": "risk_free_return"}
    )
    market["market_return"] = market.market_excess_return + market.risk_free_return
    monthly = all_stats["premium_predictors"].merge(
        market, on="target_month", validate="one_to_one"
    )
    if len(monthly) != len(cover):
        raise ValueError("Missing factor months in ERP audit.")
    premium = expanding_window_predictions(monthly, config.first_test_year, 60)
    _check_primary_predictions(premium, original_dir)
    decisions = build_decisions(
        premium.loc[premium.predictor.str.endswith("_ew")],
        native.market_prices,
        config.risk_aversion,
        config.lookback,
    )
    stock_targets = pd.concat(
        [stock_targets, pd.concat(added_targets, ignore_index=True)], ignore_index=True
    )
    terminals = {str(k): pd.Timestamp(v) for k, v in native.terminal_dates.items()}
    summaries, event_tables, primary = [], [], None
    for cost in config.cost_grid_bps:
        stocks, events = simulate_universe_portfolios(
            stock_targets, native.ledger_daily_returns, market, terminals, cost_bps=cost
        )
        timing = simulate_portfolios(
            decisions, native.market_prices, market, cost_bps=cost
        )
        timing["strategy"] = timing.strategy.map(_alias_timing)
        combined = pd.concat([stocks, timing], ignore_index=True)
        summary = summarize_portfolios(combined)
        summary["cost_bps"] = cost
        summaries.append(summary)
        if not events.empty:
            events["cost_bps"] = cost
            event_tables.append(events)
        if cost == config.primary_cost_bps:
            primary = combined
        if progress:
            progress(f"Repriced every strategy at {cost:g} bps.")
    cache_error = _reconcile_primary(
        primary, _cached_daily(original_dir, strategies_dir)
    )
    sensitivity = pd.concat(summaries, ignore_index=True)
    for _, frame in sensitivity.groupby("strategy"):
        if (frame.sort_values("cost_bps").ending_nav.diff().dropna() > 1e-10).any():
            raise ValueError(
                "Higher trading fees increased terminal wealth under fixed targets."
            )
    robust = run_research_robustness(
        primary,
        ff,
        hac_lags=config.hac_lags,
        bootstrap_repetitions=config.bootstrap_repetitions,
        seed=config.seed,
    )
    erp_tests = audit_erp_predictions(
        premium,
        hac_lags=config.hac_lags,
        repetitions=config.bootstrap_repetitions,
        seed=config.seed,
    )
    basket = pd.concat([basket_old, pd.DataFrame(new_basket)], ignore_index=True)
    basket_summary = (
        basket.groupby("model")
        .agg(
            n_months=("target_month", "size"),
            variance_mse=("squared_error", "mean"),
            qlike=("qlike", "mean"),
        )
        .reset_index()
    )
    accuracy_inference = accuracy_bootstrap_with_availability(
        test_stats["monthly_accuracy"], "intraday_persistence", 12,
        config.bootstrap_repetitions, config.seed,
    )
    tables = {
        "accuracy_summary": test_stats["accuracy_summary"],
        "accuracy_summary_all_months": all_stats["accuracy_summary"],
        "monthly_accuracy": test_stats["monthly_accuracy"],
        "accuracy_loss_intervals_vs_intraday": accuracy_inference["loss_difference_intervals"],
        "accuracy_inference_availability": accuracy_inference["accuracy_inference_availability"],
        "label_coverage": test_stats["label_coverage"],
        "label_coverage_all_months": all_stats["label_coverage"],
        "pair_label_coverage": test_stats["pair_label_coverage"],
        "missing_label_pairs": all_stats["missing_label_pairs"],
        "premium_dataset": monthly,
        "premium_predictions": premium,
        "premium_scores": score_predictions(premium),
        "premium_regressions": paper_style_regressions(monthly, config.hac_lags),
        "timing_decisions": decisions,
        "persistence_coverage": pd.DataFrame(cover),
        "persistence_allocator_diagnostics": pd.DataFrame(allocation),
        "diagnostic_stock_targets": pd.concat(added_targets, ignore_index=True),
        "primary_daily_combined": primary,
        "performance_summary_all": sensitivity.loc[
            sensitivity.cost_bps.eq(config.primary_cost_bps)
        ].copy(),
        "cost_sensitivity": sensitivity,
        "cost_pairwise_differences": _cost_differences(sensitivity),
        "risk_basket_monthly": basket,
        "risk_basket_summary": basket_summary,
        "accounting_events_by_cost": pd.concat(event_tables, ignore_index=True)
        if event_tables
        else pd.DataFrame(),
        **erp_tests,
        **robust,
    }
    producer_metadata = None
    if producer_loss_dir is not None:
        from saf.evaluation.producer_loss_audit import audit_producer_losses

        producer = audit_producer_losses(
            producer_loss_dir,
            all_stats["monthly_accuracy"],
            first_test_year=config.first_test_year,
            repetitions=config.bootstrap_repetitions,
            seed=config.seed,
        )
        tables.update(producer["tables"])
        producer_metadata = producer["metadata"]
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
    metadata = {
        "experiment": "Post-result research audit: matched frequency, fees, factor exposures, stability, inference and upstream causality",
        "config": asdict(config),
        "test_start": str(premium.target_month.min()),
        "test_end": str(premium.target_month.max()),
        "n_test_months": premium.target_month.nunique(),
        "history_start": str(monthly.target_month.min()),
        "history_end": str(monthly.target_month.max()),
        "n_history_months": len(monthly),
        "min_stocks_per_month": min(int(x["n_assets"]) for x in cover),
        "max_stocks_per_month": max(int(x["n_assets"]) for x in cover),
        "models": list(METHODS),
        "families": list(FAMILIES),
        "diagnostic_benchmark": "Previous-month realized intraday correlations, with explicitly counted causal daily-LW gap fills; not an archived HAR forecast",
        "primary_ledger_cache_max_error": cache_error,
        "primary_preservation": "Old target weights and strategy parameters are unchanged; original ERP predictions and all cached 5bps daily ledgers reconcile.",
        "producer_aggregate_audit": producer_metadata,
        "quality_gates": {
            "numerical_reconciliation": "passed",
            "conditional_archive_research": "available with explicit limitations",
            "independently_certified_origin_universe": "not established; source path contains target-availability dependence",
            "faithful_full_paper_replication": "no; correlation-only adaptation with different sample/training span and absent macro controls",
            "untouched_confirmatory_strategy_test": "no; historical outcomes and earlier strategies were already inspected",
        },
        "causality_review": {
            "audited_upstream_main_revision": "e40e7c9f76cce57270bede61662edc4be31576f4",
            "actual_forecast_producer_revision": "not independently recovered from supplied predictions",
            "finding": "The reviewed pair builder filters on finite next-month targets; loader globally removes NaN targets; market_daily membership can be derived from those pair rows. These may affect forecast/investment universe and market feature composition if this path generated the archive.",
            "distinction": "Finite-label masks for historical fitting/scoring are legitimate. They must not define origin-known forecast/investable membership or current market-feature membership.",
            "required_fix": "Build origin-known universe/feature eligibility independently; forecast all eligible rows even when future target is missing; score labeled rows separately. Rebuild affected market features and re-export complete forecasts before point-in-time trading claims.",
        },
        "paper_audit": "Equation9 predicted-correlation predictor and 90th-percentile stock-cap winsorization match the basic adaptation. Our 60month training and2020–2026 test differ from paper10year train/2018–2020test; 8 Welch-Goyal controls absent; HAC6 is explicit choice.",
        "interpretation": "All added tests are post-result exploratory diagnostics, not a reset holdout. Cost grids/block choices are not selected for favorable outcomes; all families and methods remain reported.",
        "git_revision": revision,
        "uncommitted_changes": dirty,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "prediction_sha256": prediction_hashes,
        "native_source_sha256": native_hashes,
        "reference_manifests_sha256": {
            str(Path(p) / "manifest.json"): sha256(
                (Path(p) / "manifest.json").read_bytes()
            ).hexdigest()
            for p in (original_dir, strategies_dir)
        },
        "reference_revisions": [m["git_revision"] for m in manifests],
        "reference_output_sha256": reference_output_hashes,
        "evaluation_source_sha256": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
        },
    }
    for path in protocol_paths:
        if (
            path.name in protocol_hashes
            and sha256(path.read_bytes()).hexdigest() != protocol_hashes[path.name]
        ):
            raise RuntimeError(
                "A research protocol changed during the audit; rerun frozen methods."
            )
    metadata["protocol_sha256"] = protocol_hashes
    metadata["package_versions"] = {}
    for name in (
        "numpy",
        "pandas",
        "pyarrow",
        "scipy",
        "statsmodels",
        "reportlab",
        "pypdf",
    ):
        try:
            metadata["package_versions"][name] = version(name)
        except PackageNotFoundError:
            metadata["package_versions"][name] = None
    for path in reference_files:
        if sha256(path.read_bytes()).hexdigest() != reference_output_hashes[str(path)]:
            raise RuntimeError("A cached reference output changed during the audit.")
    (output_dir / "manifest.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n"
    )
    return tables

"""Streaming four-section evaluation on the entire archived monthly universe."""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from saf.evaluation.accuracy import accuracy_bootstrap_with_availability
from saf.evaluation.corrlib import prediction_files
from saf.evaluation.gmv import (
    cash_daily_returns,
    rebalance_values,
    repair_correlation,
    summarize_portfolios,
)
from saf.evaluation.large_portfolio import solve_large_gmv
from saf.evaluation.labels import nullable_correlation_labels
from saf.evaluation.premium import (
    expanding_window_predictions,
    paper_style_regressions,
    score_predictions,
)
from saf.evaluation.timing import build_decisions, simulate_portfolios
from saf.evaluation.universe_risk import archived_matrix, estimate_universe_risk
from saf.evaluation.universe_selection import audit_forecast_selection
from saf.evaluation.universe_statistics import NativeStatisticsAccumulator


@dataclass(frozen=True)
class FullUniverseConfig:
    first_test_year: int = 2020
    min_train_months: int = 60
    lookback: int = 252
    shrinkage: float | None = None
    pca_factors: int = 5
    min_variance_observations: int = 20
    max_weight: float = 0.25
    cost_bps: float = 5.0
    risk_aversion: float = 3.0
    bootstrap_repetitions: int = 2000
    seed: int = 2026


def native_months(root: Path):
    """Yield all native forecasts, retaining rows whose future label is unknown.

    A missing forecast remains an error. A missing future outcome is distinct:
    it cannot define the current universe or remove a valid prediction row.
    """
    previous = None
    for path in prediction_files(Path(root)):
        chunk = pd.read_parquet(
            path,
            columns=[
                "month",
                "target_month",
                "i",
                "j",
                "target",
                "cap_i",
                "cap_j",
                "corrlib",
            ],
        )
        chunk["target_month"] = pd.PeriodIndex(chunk.target_month, freq="M")
        if chunk.target_month.isna().any():
            raise ValueError("Archive target months cannot contain missing dates.")
        chunk["target"] = nullable_correlation_labels(chunk.target)
        values = pd.to_numeric(chunk.corrlib, errors="raise").to_numpy(
            dtype=float, na_value=np.nan
        )
        if not np.isfinite(values).all() or (np.abs(values) > 1).any():
            raise ValueError("corrlib forecasts must be finite correlations in [-1,1]; missing forecasts are not missing labels.")
        for month, frame in chunk.groupby("target_month", sort=True):
            if previous is not None and month != previous + 1:
                raise ValueError(
                    f"Archive must have unique consecutive months: {previous}, {month}."
                )
            previous = month
            yield month, frame.copy()


def simulate_universe_portfolios(
    targets: pd.DataFrame,
    daily: pd.DataFrame,
    market: pd.DataFrame,
    terminal_dates: dict[str, pd.Timestamp],
    *,
    cost_bps: float = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily self-financing ledger with documented terminal corporate settlements.

    Apply the supplied CIZ final return once, then transfer the holding's value to
    cash without an invented sale or fee. A target lacking an observed execution
    return, or already terminal, remains cash at that scheduled close; never
    redistribute its weight to surviving stocks. Unexplained held-return gaps
    stop the run. No future-return availability changes a month-end target.
    """
    if not 0 <= cost_bps < 10000:
        raise ValueError("Invalid proportional transaction cost.")
    if (
        not isinstance(daily.index, pd.DatetimeIndex)
        or daily.index.has_duplicates
        or not daily.index.is_monotonic_increasing
        or daily.columns.has_duplicates
    ):
        raise ValueError("Daily returns need sorted unique dates and stock columns.")
    if not set(targets.stock).issubset(daily.columns):
        raise ValueError("A target stock has no native return column.")
    if not np.isfinite(targets.weight.to_numpy(dtype=float)).all():
        raise ValueError("Target weights must be finite, not implicitly filled.")
    if targets.duplicated(["strategy", "execution_date", "stock"]).any():
        raise ValueError("Duplicate stock target at an execution close.")
    first, last = targets.target_month.min(), targets.target_month.max()
    daily = daily.loc[
        (daily.index.to_period("M") >= first) & (daily.index.to_period("M") <= last)
    ]
    rf = cash_daily_returns(daily.index, market)
    positions = {name: k for k, name in enumerate(daily.columns)}
    terminal_by_date = {}
    for asset, date in terminal_dates.items():
        if asset in positions:
            terminal_by_date.setdefault(pd.Timestamp(date), []).append(positions[asset])
    rows, events = [], []
    for strategy, frame in targets.groupby("strategy", sort=True):
        plan = frame.pivot(index="execution_date", columns="stock", values="weight")
        plan = plan.reindex(columns=daily.columns).fillna(0)
        if not set(plan.index).issubset(daily.index):
            raise ValueError("Execution dates require an observed exchange session.")
        if (plan.to_numpy() < 0).any() or (plan.sum(axis=1) > 1 + 1e-8).any():
            raise ValueError("Invalid long-only targets.")
        values, cash, nav = np.zeros(daily.shape[1]), 1.0, 1.0
        for date, returns in daily.iterrows():
            r = returns.to_numpy(dtype=float)
            held = values > 1e-14
            if not np.isfinite(r[held]).all() or (r[held] < -1).any():
                missing = daily.columns[held & ~np.isfinite(r)].tolist()
                raise ValueError(f"Unexplained held-return gap at {date}: {missing}.")
            values[held] *= 1 + r[held]
            cash *= 1 + rf.loc[date]
            before = values.sum() + cash
            for index in terminal_by_date.get(date, []):
                if values[index] > 0:
                    events.append(
                        {
                            "strategy": strategy,
                            "date": date,
                            "stock": daily.columns[index],
                            "event": "included_terminal_return_then_cash",
                            "value": values[index],
                        }
                    )
                    cash += values[index]
                    values[index] = 0
            fee, traded = 0.0, 0.0
            if date in plan.index:
                weights = plan.loc[date].to_numpy(copy=True)
                for index in np.flatnonzero(weights > 0):
                    asset = daily.columns[index]
                    terminal = terminal_dates.get(asset)
                    if not np.isfinite(r[index]) or (
                        terminal is not None and terminal <= date
                    ):
                        events.append(
                            {
                                "strategy": strategy,
                                "date": date,
                                "stock": asset,
                                "event": "unavailable_execution_weight_reserved_as_cash",
                                "value": weights[index],
                            }
                        )
                        weights[index] = 0
                values, cash, fee, traded = rebalance_values(
                    values, cash, weights, cost_bps / 10000
                )
            end = values.sum() + cash
            rows.append(
                {
                    "date": date,
                    "strategy": strategy,
                    "gross_return": before / nav - 1,
                    "net_return": end / nav - 1,
                    "risk_free_return": rf.loc[date],
                    "turnover": traded,
                    "fee_paid": fee,
                    "net_nav": end,
                    "cash_weight": cash / end,
                    "is_oracle": strategy.startswith("oracle_"),
                }
            )
            nav = end
    return pd.DataFrame(rows), pd.DataFrame(events)


def _future_covariance(daily, assets, month, terminals, market):
    """Hindsight-only daily covariance, retaining terminal cash value after exit."""
    future = (
        daily.loc[daily.index.to_period("M") == month].reindex(columns=assets).copy()
    )
    rf = cash_daily_returns(future.index, market)
    for asset in assets:
        if asset in terminals:
            after = future.index > terminals[asset]
            future.loc[after, asset] = rf.loc[after]
    if len(future) < 3 or not np.isfinite(future.to_numpy()).all():
        missing = future.columns[future.isna().any()].tolist()
        raise ValueError(
            f"Hindsight covariance has unexplained return gaps in {month}: {missing}."
        )
    return future.cov().to_numpy() * 252


def run_full_universe(
    predictions: Path,
    native,
    output_dir: Path,
    config: FullUniverseConfig = FullUniverseConfig(),
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Run all four sections using native monthly archive names, not a survivor list.

    ``native`` is the NativeUniverseData returned by universe_data. Forecast files
    remain source data; only compact statistics, targets, diagnostics and ledgers
    are written. The forecasting model itself is neither refitted nor replaced.
    """
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "Use a fresh output directory to preserve each experiment."
        )
    if config.pca_factors != 5:
        raise ValueError("The fixed benchmark name pca5 requires exactly five factors.")
    models = ["corrlib", "shrinkage", "pca5"]
    full = NativeStatisticsAccumulator(models, "shrinkage")
    oos = NativeStatisticsAccumulator(models, "shrinkage")
    diagnostics, risks, target_tables, solvers, coverage = [], [], [], [], []
    oracle_availability = []
    factors = native.monthly_factors.copy()
    factors["target_month"] = pd.PeriodIndex(factors.target_month, freq="M")
    market = factors[["target_month", "mktrf", "rf"]].rename(
        columns={"mktrf": "market_excess_return", "rf": "risk_free_return"}
    )
    market["market_return"] = market.market_excess_return + market.risk_free_return
    daily = native.raw_daily_returns
    accounting = native.ledger_daily_returns
    terminal_dates = {str(k): pd.Timestamp(v) for k, v in native.terminal_dates.items()}
    for month, frame in native_months(predictions):
        asof = month - 1
        assets = [str(x) for x in sorted(set(frame.i) | set(frame.j))]
        risk = estimate_universe_risk(
            daily,
            assets,
            asof,
            lookback=config.lookback,
            shrinkage=config.shrinkage,
            n_factors=config.pca_factors,
            min_variance_observations=config.min_variance_observations,
        )
        risks.append(risk.diagnostics)
        indices = {int(name): k for k, name in enumerate(assets)}
        ii, jj = frame.i.map(indices).to_numpy(), frame.j.map(indices).to_numpy()
        for name, matrix in risk.correlations.items():
            frame[name] = matrix[ii, jj]
        full.update(frame)
        if month.year >= config.first_test_year:
            oos.update(frame)
        n_missing = len(assets) * (len(assets) - 1) // 2 - len(frame)
        coverage.append(
            {
                "target_month": month,
                "asof_month": asof,
                "n_assets": len(assets),
                "observed_pairs": len(frame),
                "missing_pairs_filled_only_for_portfolios": n_missing,
                "stocks_with_short_window": int(
                    (risk.diagnostics.observations < config.lookback).sum()
                ),
                "stocks_using_variance_prior": int(
                    risk.diagnostics.variance_prior_used.sum()
                ),
                "min_past_observations": int(risk.diagnostics.observations.min()),
            }
        )
        if month.year >= config.first_test_year:
            future_cov = _future_covariance(
                accounting, assets, month, terminal_dates, market
            )
            correlations = dict(risk.correlations)
            correlations["corrlib"], _ = archived_matrix(
                frame, assets, "corrlib", risk.correlations["shrinkage"]
            )
            labels_complete = bool(frame.target.notna().all())
            oracle_availability.append({
                "target_month": month,
                "labels_complete": labels_complete,
                "n_missing_labels": int(frame.target.isna().sum()),
                "reason": "available" if labels_complete else "unavailable_missing_future_labels",
            })
            if labels_complete:
                oracle_corr, _ = archived_matrix(
                    frame, assets, "target", risk.correlations["shrinkage"]
                )
                correlations["oracle_correlation"] = oracle_corr
            vol_product = np.sqrt(
                np.outer(risk.annual_variances, risk.annual_variances)
            )
            covariance_store = {}
            for name, raw_corr in correlations.items():
                repaired, correction = repair_correlation(raw_corr)
                covariance_store[name] = repaired * vol_product
                diagnostics.append(
                    {
                        "target_month": month,
                        "model": name,
                        "n_assets": len(assets),
                        "variance_fit_through": asof,
                        "missing_pair_fills": n_missing
                        if name in {"corrlib", "oracle_correlation"}
                        else 0,
                        "correlation_psd_correction_frobenius": correction,
                        "covariance_rmse_vs_daily_realized": float(
                            np.sqrt(np.mean((raw_corr * vol_product - future_cov) ** 2))
                        ),
                    }
                )
            # The scalable solver handles the singular (about 21 by 500) sample
            # covariance directly; do not change the hindsight objective by ridge.
            covariance_store["oracle_full_cov"] = future_cov
            execution_dates = daily.index[daily.index.to_period("M") == month]
            for name, cov in covariance_store.items():
                try:
                    weights, certificate = solve_large_gmv(
                        cov, config.max_weight, return_diagnostics=True
                    )
                except (ValueError, RuntimeError) as exc:
                    raise RuntimeError(f"GMV failed for {month}/{name}: {exc}") from exc
                solvers.append({"target_month": month, "strategy": name, **certificate})
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    forecast_variance = float(weights @ cov @ weights)
                    realized_variance = float(weights @ future_cov @ weights)
                if not np.isfinite([forecast_variance, realized_variance]).all():
                    raise FloatingPointError("Nonfinite portfolio variance diagnostic.")
                target_tables.append(
                    pd.DataFrame(
                        {
                            "strategy": name,
                            "asof_month": asof,
                            "target_month": month,
                            "signal_date": risk.signal_date,
                            "execution_date": execution_dates[0],
                            "stock": assets,
                            "weight": weights,
                            "is_oracle": name.startswith("oracle_"),
                            "forecast_variance": forecast_variance,
                            "realized_variance": realized_variance,
                        }
                    )
                )
            target_tables.append(
                pd.DataFrame(
                    {
                        "strategy": "equal_weight",
                        "asof_month": asof,
                        "target_month": month,
                        "signal_date": risk.signal_date,
                        "execution_date": execution_dates[0],
                        "stock": assets,
                        "weight": 1 / len(assets),
                        "is_oracle": False,
                        "forecast_variance": np.nan,
                        "realized_variance": float(future_cov.sum() / len(assets) ** 2),
                    }
                )
            )
        if progress:
            progress(
                f"Processed {month}: {len(assets)} stocks, {len(frame):,} observed pairs, {n_missing} pair fills."
            )
    all_tables, test_tables = full.finalize(), oos.finalize()
    monthly = all_tables["premium_predictors"].merge(
        market, on="target_month", validate="one_to_one"
    )
    if len(monthly) != len(coverage):
        raise ValueError("Monthly factor coverage does not match every forecast month.")
    premium = expanding_window_predictions(
        monthly, config.first_test_year, config.min_train_months
    )
    market_daily = native.daily_market
    if "caldt" in market_daily:
        market_daily = market_daily.set_index("caldt")
    index_returns = market_daily.vwretd.reindex(daily.index)
    if not np.isfinite(index_returns).all():
        raise ValueError(
            "Native S&P universe total-return index calendar is incomplete."
        )
    prices = (1 + index_returns).cumprod() * 100
    decisions = build_decisions(
        premium.loc[premium.predictor.str.endswith("_ew")],
        prices,
        config.risk_aversion,
        config.lookback,
    )
    timing_daily = simulate_portfolios(decisions, prices, market, config.cost_bps)
    targets = pd.concat(target_tables, ignore_index=True)
    oracle_availability = pd.DataFrame(oracle_availability)
    oracle_available = bool(oracle_availability.labels_complete.all())
    oracle_availability["included_in_ledger"] = oracle_available
    if not oracle_available:
        # A partial oracle ledger would silently carry stale holdings over the
        # unlabelled months. Remove only that hindsight strategy for the whole
        # comparison; every causal target and return ledger stays unchanged.
        targets = targets.loc[targets.strategy != "oracle_correlation"].reset_index(drop=True)
        diagnostics = [x for x in diagnostics if x["model"] != "oracle_correlation"]
        solvers = [x for x in solvers if x["strategy"] != "oracle_correlation"]
    gmv_daily, execution_events = simulate_universe_portfolios(
        targets, accounting, market, terminal_dates, cost_bps=config.cost_bps
    )
    tables = {
        "accuracy_summary_all_months": all_tables["accuracy_summary"],
        "monthly_accuracy_all_months": all_tables["monthly_accuracy"],
        "accuracy_summary": test_tables["accuracy_summary"],
        "monthly_accuracy": test_tables["monthly_accuracy"],
        "pair_accuracy": test_tables["pair_accuracy"],
        "calibration_bins": test_tables["calibration_bins"],
        **accuracy_bootstrap_with_availability(
            test_tables["monthly_accuracy"],
            "shrinkage",
            12,
            config.bootstrap_repetitions,
            config.seed,
        ),
        "label_coverage": test_tables["label_coverage"],
        "label_coverage_all_months": all_tables["label_coverage"],
        "pair_label_coverage": test_tables["pair_label_coverage"],
        "missing_label_pairs": all_tables["missing_label_pairs"],
        "oracle_correlation_availability": oracle_availability,
        "universe_coverage": pd.DataFrame(coverage),
        "risk_input_diagnostics": pd.concat(risks, ignore_index=True),
        "covariance_diagnostics": pd.DataFrame(diagnostics),
        "optimizer_certificates": pd.DataFrame(solvers),
        "monthly_dataset": monthly,
        "premium_regressions": paper_style_regressions(monthly),
        "premium_predictions": premium,
        "premium_scores": score_predictions(premium),
        "market_decisions": decisions,
        "market_daily": timing_daily,
        "market_summary": summarize_portfolios(timing_daily),
        "gmv_targets": targets,
        "gmv_daily": gmv_daily,
        "gmv_summary": summarize_portfolios(gmv_daily),
        "source_accounting_events": native.accounting_events,
        "portfolio_accounting_events": execution_events,
    }
    repo = Path(__file__).resolve().parents[2]
    reference = repo / "data/universe/sp500_pit_identifiers_segments.csv"
    selection_summary = None
    if reference.exists():
        delistings_path = None
        if "crsp_directory" in native.metadata:
            candidate = (
                Path(native.metadata["crsp_directory"]) / "crsp_stkdelists.parquet"
            )
            if candidate.exists():
                delistings_path = candidate
        selection = audit_forecast_selection(predictions, reference, delistings_path)
        tables["universe_selection_monthly"] = selection["universe_selection_monthly"]
        tables["universe_selection_exceptions"] = selection[
            "universe_selection_exceptions"
        ]
        selection_summary = selection["universe_selection_summary"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, cwd=repo
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, cwd=repo
        ).strip()
    )
    cov = pd.DataFrame(coverage)
    manifest = {
        "experiment": "Full archived monthly forecast universe; four original evaluation sections",
        "config": asdict(config),
        "git_revision": revision,
        "uncommitted_changes": dirty,
        "python": platform.python_version(),
        "models": models,
        "benchmark": "shrinkage",
        "history_start": str(cov.target_month.min()),
        "history_end": str(cov.target_month.max()),
        "n_history_months": len(cov),
        "test_start": str(premium.target_month.min()),
        "test_end": str(premium.target_month.max()),
        "n_test_months": premium.target_month.nunique(),
        "min_stocks_per_month": int(cov.n_assets.min()),
        "max_stocks_per_month": int(cov.n_assets.max()),
        "missing_pair_fills": int(cov.missing_pairs_filled_only_for_portfolios.sum()),
        "variance_prior_asset_months": int(cov.stocks_using_variance_prior.sum()),
        "universe_rule": "All native PERMNOs appearing in either side of each origin's forecast pairs; no fixed survivor sample or future return filter.",
        "market_proxy": "CRSP dsp500_v2 vwretd, S&P 500-universe value-weighted total-return index proxy; not an executable SPY fund series.",
        "risk_free": "Native monthly French rf already in decimals; retrospectively compounded equally across target exchange sessions for realized cash accounting.",
        "execution": "First next-month close; apply existing holding returns before rebalancing; 5 bps per actual dollar bought/sold by default; no final liquidation.",
        "risk_policy": "Common trailing252-session available-observation sample variance; <20 observations uses median adequate origin-universe variance. Standardized missing histories mean-imputed only for PSD risk design, not investment P&L.",
        "benchmark_policy": "Ledoit-Wolf shrinkage to identity on standardized mean-imputed past histories (or an explicitly configured fixed coefficient), and PCA5 plus diagonal residual from the identical design. No baseline/model hyperparameters selected on these outcomes.",
        "missing_pairs": "Score finite known target labels identically across methods. Portfolio matrices fill absent forecast pairs using causal shrinkage; a missing future label never removes its forecast, asset or ERP pair weight. No realized target is fabricated.",
        "label_coverage": {
            "n_forecast_pair_months": int(all_tables["label_coverage"].n_forecast_pairs.sum()),
            "n_labelled_pair_months": int(all_tables["label_coverage"].n_labelled_pairs.sum()),
            "n_missing_labels": int(all_tables["label_coverage"].n_missing_labels.sum()),
            "n_entirely_unlabelled_months": int((~all_tables["label_coverage"].scoring_available).sum()),
            "oracle_correlation_included": oracle_available,
            "accuracy_inference_status": tables["accuracy_inference_availability"].iloc[0].status,
        },
        "limitations": [
            "Archive universe and pair availability are accepted conditionally; upstream timing and membership construction are not independently certified point-in-time.",
            "Forecast-origin membership must be checked against the independent reference. Inspect upstream_universe_audit and universe_selection_exceptions for omissions; archive row availability alone does not certify a PIT S&P 500 replication.",
            "History was previously inspected in smaller-sample research; this run is exploratory, not a fresh holdout.",
            "Intraday realized correlation targets and daily-close benchmark observations differ in sampling frequency.",
            "Shrinkage/PCA are explicit evaluation baselines, not archived HAR/blt_lasso predictions, which were not supplied.",
            "ERP is a correlation-only adaptation of the paper exercise, without its full controls or exact original sample.",
            "Index proxy execution, fixed linear costs and retrospective RF day allocation are backtest approximations.",
            "Hindsight correlation and covariance oracles are diagnostics, not tradable portfolios or guaranteed maximum-Sharpe bounds.",
        ],
        "native_data": native.metadata,
        "upstream_universe_audit": selection_summary,
        "prediction_sha256": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in prediction_files(Path(predictions))
        },
        "evaluation_source_sha256": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).resolve().parent.glob("*.py"))
        },
    }
    manifest["package_versions"] = {
        name: version(name)
        for name in ["numpy", "pandas", "pyarrow", "scipy", "statsmodels"]
    }
    native_paths = []
    if "crsp_directory" in native.metadata:
        native_paths.extend(Path(native.metadata["crsp_directory"]).glob("*.parquet"))
    if "ff_path" in native.metadata:
        native_paths.append(Path(native.metadata["ff_path"]))
    manifest["native_source_sha256"] = {
        str(path): sha256(path.read_bytes()).hexdigest()
        for path in sorted(native_paths)
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n"
    )
    return tables

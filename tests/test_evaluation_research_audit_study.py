"""Genuine synthetic caches exercise the complete post-result research audit."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.research_audit_study import (
    METHODS,
    ResearchAuditConfig,
    _cached_daily,
    _verify_caches,
    run_research_audit,
)
from saf.evaluation.universe_data import NativeUniverseData
from saf.evaluation.universe_strategy_study import (
    UniverseStrategyConfig,
    run_universe_strategy_study,
)
from saf.evaluation.universe_suite import FullUniverseConfig, run_full_universe


@pytest.fixture(scope="module")
def audit_example(tmp_path_factory):
    root = tmp_path_factory.mktemp("research_audit")
    rng = np.random.default_rng(801)
    dates = pd.bdate_range("2012-01-02", "2019-12-31")
    source_market = rng.normal(0.0003, 0.009, len(dates))
    values = source_market[:, None] * np.linspace(0.65, 1.2, 6)
    values += rng.normal(0, np.linspace(0.006, 0.014, 6), (len(dates), 6))
    complete = pd.DataFrame(
        values, index=dates, columns=[str(10001 + i) for i in range(6)]
    )
    raw = complete.copy()
    raw.loc["2017-08-01":"2017-12-15", "10006"] = np.nan
    daily_market = pd.DataFrame(
        {"vwretd": source_market, "sprtrn": source_market - 0.00002}, index=dates
    )
    all_months = pd.period_range("2012-01", "2019-12", freq="M")
    monthly_market = (1 + daily_market.vwretd).groupby(dates.to_period("M")).prod() - 1
    factors = pd.DataFrame(
        {
            "date": all_months.to_timestamp("M"),
            "target_month": all_months,
            "mktrf": monthly_market.reindex(all_months).to_numpy() - 0.001,
            "rf": 0.001,
            "smb": rng.normal(0, 0.02, len(all_months)),
            "hml": rng.normal(0, 0.025, len(all_months)),
            "umd": rng.normal(0, 0.03, len(all_months)),
        }
    )
    native = NativeUniverseData(
        raw,
        raw.copy(),
        daily_market,
        factors,
        pd.Series(dtype="datetime64[ns]"),
        pd.DataFrame(),
        {"synthetic": True},
    )
    forecasts = []
    for number, month in enumerate(pd.period_range("2013-01", "2019-12", freq="M")):
        n = 5 if number % 5 in {1, 2} else 6
        ii, jj = np.triu_indices(n, k=1)
        realized = (
            complete.loc[dates.to_period("M") == month].iloc[:, :n].corr().to_numpy()
        )
        piece = pd.DataFrame(
            {
                "month": str(month - 1),
                "target_month": str(month),
                "i": ii + 10001,
                "j": jj + 10001,
                "cap_i": 100 + ii * 10,
                "cap_j": 100 + jj * 10,
                "target": realized[ii, jj],
                "corrlib": 0.2 + 0.05 * np.sin(number / 5 + (ii + jj) / 7),
            }
        )
        if number % 7 == 0:
            piece = piece.iloc[1:].copy()
        forecasts.append(piece)
    source = pd.concat(forecasts, ignore_index=True)
    archive = root / "archive"
    for year, piece in source.groupby(
        pd.PeriodIndex(source.target_month, freq="M").year
    ):
        folder = archive / f"year={year}"
        folder.mkdir(parents=True)
        piece.to_parquet(folder / "part.parquet", index=False)
    original_dir, strategy_dir = root / "original", root / "strategies"
    run_full_universe(
        archive,
        native,
        original_dir,
        FullUniverseConfig(
            first_test_year=2018,
            min_train_months=60,
            lookback=40,
            min_variance_observations=20,
            bootstrap_repetitions=100,
        ),
    )
    run_universe_strategy_study(
        archive,
        native,
        strategy_dir,
        UniverseStrategyConfig(
            first_test_year=2018,
            lookback=40,
            min_variance_observations=20,
            bootstrap_repetitions=100,
        ),
        reference_dir=original_dir,
    )
    config = ResearchAuditConfig(
        first_test_year=2018,
        lookback=40,
        min_variance_observations=20,
        bootstrap_repetitions=100,
    )
    output = root / "audit"
    tables = run_research_audit(
        archive, native, original_dir, strategy_dir, output, config
    )
    return (
        root,
        archive,
        native,
        original_dir,
        strategy_dir,
        output,
        config,
        source,
        tables,
    )


def test_full_audit_retains_all_methods_series_costs_and_original_results(
    audit_example,
):
    _, _, _, original, strategies, output, _, _, tables = audit_example
    daily = tables["primary_daily_combined"]
    assert daily.strategy.nunique() == 25
    assert set(daily.strategy.str.split("__").str[-1]) >= set(METHODS)
    assert set(daily.groupby("strategy").date.nunique()) == {daily.date.nunique()}
    summary = tables["cost_sensitivity"]
    assert len(summary) == 100
    assert set(summary.cost_bps) == {0, 5, 10, 25}
    assert set(summary.n_months) == {24}
    cached = _cached_daily(original, strategies)
    assert cached.strategy.nunique() == 20
    columns = [
        "net_return",
        "gross_return",
        "net_nav",
        "fee_paid",
        "turnover",
        "risk_free_return",
    ]
    for strategy, part in cached.groupby("strategy"):
        actual = daily.loc[daily.strategy.eq(strategy)].sort_values("date")
        expected = part.sort_values("date")
        pd.testing.assert_index_equal(
            pd.DatetimeIndex(actual.date), pd.DatetimeIndex(expected.date)
        )
        np.testing.assert_allclose(
            actual[columns], expected[columns], rtol=0, atol=1e-12
        )
    meta = json.loads((output / "manifest.json").read_text())
    assert meta["primary_ledger_cache_max_error"] < 1e-12
    assert meta["n_history_months"] == 84 and meta["n_test_months"] == 24
    assert (
        "not established"
        in meta["quality_gates"]["independently_certified_origin_universe"]
    )
    assert meta["quality_gates"]["faithful_full_paper_replication"].startswith("no")


def test_all_four_forecasts_erp_inference_factor_models_and_stability_present(
    audit_example,
):
    tables = audit_example[-1]
    assert set(tables["accuracy_summary"].model) == set(METHODS)
    assert set(tables["accuracy_summary"].n_months) == {24}
    assert set(tables["accuracy_summary_all_months"].n_months) == {84}
    assert tables["premium_predictions"].predictor.nunique() == 8
    assert len(tables["premium_predictions"]) == 8 * 24
    assert len(tables["erp_pairwise_inference"]) == 6
    assert len(tables["erp_mean_benchmark_inference"]) == 8
    assert len(tables["factor_summary"]) == 40
    # A solver's descriptive certificate must not overwrite canonical family IDs.
    assert set(tables["persistence_allocator_diagnostics"].family) == {
        "gmv",
        "maxdiv",
        "erc",
        "momentum_vol10",
    }
    assert len(tables["factor_coefficients"]) == 200
    assert len(tables["leave_one_year_out_comparisons"]) == 2 * 15
    assert set(tables["bootstrap_block_sensitivity"].block_months) == {6, 12, 18}
    assert len(tables["bootstrap_block_sensitivity"]) == 18


def test_persistence_information_dates_gap_fills_and_all_stock_rows_are_preserved(
    audit_example,
):
    source, tables = audit_example[-2:]
    coverage = tables["persistence_coverage"]
    first = coverage.iloc[0]
    assert not first.history_available
    assert first.observed_pair_lw_fallbacks == first.n_observed_pairs
    assert coverage.iloc[1:].history_available.all()
    assert (
        coverage.iloc[1:].prior_realized_month == coverage.iloc[1:].asof_month
    ).all()
    assert coverage.observed_pair_lw_fallbacks.sum() > first.n_observed_pairs
    assert coverage.absent_current_pair_lw_fallbacks.sum() > 0
    targets = tables["diagnostic_stock_targets"]
    assert targets.strategy.nunique() == 4
    for month, part in targets.groupby("target_month"):
        native = source.loc[source.target_month.eq(str(month))]
        expected = {str(x) for x in set(native.i) | set(native.j)}
        for _, plan in part.groupby("strategy"):
            assert set(plan.stock) == expected
            assert len(plan) == len(expected)
            assert plan.weight.min() >= 0 and plan.weight.max() <= 0.25 + 1e-12
            assert plan.weight.sum() <= 1 + 1e-12
            assert (plan.signal_date < plan.execution_date).all()
    basket = tables["risk_basket_monthly"]
    assert basket.model.nunique() == 4
    for _, part in basket.groupby("target_month"):
        assert part.realized_variance.max() - part.realized_variance.min() < 1e-14


def test_cost_grid_is_fixed_targets_not_a_strategy_search(audit_example):
    summary = audit_example[-1]["cost_sensitivity"]
    for _, part in summary.groupby("strategy"):
        assert (part.sort_values("cost_bps").ending_nav.diff().dropna() <= 1e-12).all()
    cash = summary.loc[summary.strategy.eq("cash")]
    assert cash.ending_nav.max() - cash.ending_nav.min() < 1e-14
    equal = summary.loc[summary.strategy.eq("equal_weight")].set_index("cost_bps")
    assert equal.loc[0, "ending_nav"] > equal.loc[25, "ending_nav"]


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("lookback", 41, "volatility/constraint"),
        ("min_variance_observations", 21, "volatility/constraint"),
        ("max_weight", 0.3, "volatility/constraint"),
        ("primary_cost_bps", 10, "primary trading costs"),
        ("first_test_year", 2017, "first testing year"),
        ("risk_aversion", 4, "risk aversion"),
        ("target_volatility", 0.12, "momentum risk target"),
    ],
)
def test_cached_rule_mismatches_rejected_early(audit_example, field, value, match):
    _, archive, native, original, strategies, _, config, _, _ = audit_example
    with pytest.raises(ValueError, match=match):
        _verify_caches(
            original, strategies, archive, native, replace(config, **{field: value})
        )


@pytest.mark.parametrize(
    "defect,match",
    [
        ("forecast_hash", "different forecast/native"),
        ("native_hash", "different forecast/native"),
        ("source_hash", "execution/risk source"),
        ("training", "60 months"),
        ("dates", "different dates"),
        ("benchmark", "declared LW/PCA5"),
    ],
)
def test_cached_input_and_training_mismatches_rejected(
    audit_example, tmp_path, defect, match
):
    _, archive, native, original, strategies, _, config, _, _ = audit_example
    first = json.loads((original / "manifest.json").read_text())
    second = json.loads((strategies / "manifest.json").read_text())
    if defect == "forecast_hash":
        first["prediction_sha256"][next(iter(first["prediction_sha256"]))] = "bad"
    elif defect == "native_hash":
        first["native_source_sha256"]["fake.parquet"] = "bad"
    elif defect == "source_hash":
        first["evaluation_source_sha256"]["gmv.py"] = "bad"
    elif defect == "training":
        first["config"]["min_train_months"] = 3
    elif defect == "dates":
        first["test_end"] = "2019-11"
    else:
        first["config"]["shrinkage"] = 0.5
    old, extra = tmp_path / "original", tmp_path / "strategies"
    old.mkdir()
    extra.mkdir()
    (old / "manifest.json").write_text(json.dumps(first))
    (extra / "manifest.json").write_text(json.dumps(second))
    with pytest.raises(ValueError, match=match):
        _verify_caches(old, extra, archive, native, config)


def test_producer_aggregates_supplement_scores_without_fabricating_forecasts(
    audit_example, tmp_path
):
    _, archive, native, original, strategies, _, config, _, _ = audit_example
    raw = pd.read_csv(original / "monthly_accuracy_all_months.csv")
    core = raw.loc[raw.model.eq("corrlib")].sort_values("target_month")
    total = core.mse.to_numpy() * 2 * core.n_pairs.to_numpy()
    producer = pd.DataFrame(
        {
            "t": (pd.PeriodIndex(core.target_month, freq="M") - 1).astype(str),
            "corrlib": total,
            "HAR": total * 1.1,
            "blt_lasso": total * 0.98,
            "persistence": total * 1.2,
        }
    )
    shared = tmp_path / "shared"
    shared.mkdir()
    producer.to_csv(shared / "monthly_loss.csv", index=False)
    tables = run_research_audit(
        archive,
        native,
        original,
        strategies,
        tmp_path / "with_producer",
        config,
        producer_loss_dir=shared,
    )
    assert "producer_loss_summary" in tables
    summary = tables["producer_loss_summary"]
    assert set(summary.model) == {"corrlib", "HAR", "blt_lasso", "persistence"}
    assert not summary.pair_support_verified.any()
    # Aggregate losses are not forecasts and must never become portfolio inputs.
    assert tables["primary_daily_combined"].strategy.nunique() == 25
    assert (
        not tables["primary_daily_combined"]
        .strategy.str.contains("HAR|blt_lasso")
        .any()
    )

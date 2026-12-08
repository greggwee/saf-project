"""Integrated fixed-strategy study on a changing synthetic native archive."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.universe_data import NativeUniverseData
from saf.evaluation.universe_strategy_study import (
    UniverseStrategyConfig,
    _load_reference,
    run_universe_strategy_study,
)


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    folder = tmp_path_factory.mktemp("changing_universe_strategies")
    predictions = folder / "predictions"
    partition = predictions / "year=2019"
    partition.mkdir(parents=True)
    dates = pd.bdate_range("2017-01-02", "2019-12-31")
    rng = np.random.default_rng(491)
    common = rng.normal(0.0002, 0.012, len(dates))
    values = common[:, None] + rng.normal(0.0001, 0.008, (len(dates), 6))
    daily = pd.DataFrame(values, index=dates, columns=[str(i) for i in range(1, 7)])
    daily.loc[:"2018-12-14", "6"] = np.nan
    months = pd.period_range("2019-01", "2019-12", freq="M")
    frames, source_sets = [], {}
    for number, month in enumerate(months):
        ids = np.arange(1, 6 if month.month in [4, 5, 6] else 7)
        ii, jj = np.triu_indices(len(ids), 1)
        frame = pd.DataFrame(
            {
                "month": (month - 1).end_time.normalize(),
                "target_month": month.end_time.normalize(),
                "i": ids[ii],
                "j": ids[jj],
                "cap_i": ids[ii] * 100.0,
                "cap_j": ids[jj] * 100.0,
                "corrlib": 0.25 + number * 0.001,
                # A scoring label, never a construction input.
                "target": -0.95 if number % 2 else 0.95,
            }
        )
        if month.month == 2:
            frame = frame.iloc[1:]
        frames.append(frame)
        source_sets[month] = {str(i) for i in ids}
    pd.concat(frames, ignore_index=True).to_parquet(
        partition / "part.parquet", index=False
    )
    factor_months = dates.to_period("M").unique()
    factors = pd.DataFrame(
        {
            "date": factor_months.to_timestamp("M"),
            "target_month": factor_months,
            "rf": 0.001,
        }
    )
    market = pd.DataFrame({"vwretd": common, "sprtrn": common - 0.0001}, index=dates)
    native = NativeUniverseData(
        daily,
        daily.copy(),
        market,
        factors,
        pd.Series(dtype="datetime64[ns]"),
        pd.DataFrame(columns=["event", "stock", "date"]),
        {},
    )
    config = UniverseStrategyConfig(
        first_test_year=2019, block_months=3, bootstrap_repetitions=50
    )
    output = folder / "output"
    tables = run_universe_strategy_study(predictions, native, output, config)
    return folder, predictions, native, config, output, tables, source_sets


def test_all_variants_and_controls_keep_every_monthly_source_security(study):
    _, _, _, config, output, tables, source_sets = study
    targets = tables["strategy_targets"]
    expected = {
        f"{family}__{model}"
        for family in ["maxdiv", "erc", "momentum_vol10"]
        for model in ["corrlib", "shrinkage", "pca5"]
    } | {"equal_weight", "fixed_momentum"}
    assert set(targets.strategy) == expected
    assert targets.groupby(["strategy", "target_month"]).ngroups == 11 * 12
    assert len(targets) == 11 * sum(map(len, source_sets.values()))
    for (_, month), frame in targets.groupby(["strategy", "target_month"]):
        assert set(frame.stock) == source_sets[month]
        assert frame.weight.sum() <= 1 + 1e-12
        assert frame.weight.min() >= 0
        assert frame.weight.max() <= config.max_weight + 1e-12
        assert frame.signal_date.max() < frame.execution_date.min()
    coverage = tables["universe_coverage"]
    assert coverage.n_assets.min() == 5
    assert coverage.n_assets.max() == 6
    assert coverage.missing_pair_fills.sum() == 1
    assert coverage.variance_priors.sum() >= 1
    assert tables["signal_diagnostics"].neutral_signal_prior_used.any()
    meta = json.loads((output / "manifest.json").read_text())
    assert meta["n_months"] == 12
    assert meta["n_strategies"] == 11
    assert meta["config"]["target_volatility"] == 0.1
    assert meta["test_start"] == "2019-01"
    assert meta["test_end"] == "2019-12"
    assert all((output / f"{name}.csv").exists() for name in tables)


def test_shared_execution_cash_cost_and_zero_cost_ledgers(study):
    _, _, native, config, _, tables, _ = study
    daily = tables["strategy_daily"]
    expected_dates = native.raw_daily_returns.index[
        native.raw_daily_returns.index.year == 2019
    ]
    for _, frame in daily.groupby("strategy"):
        pd.testing.assert_index_equal(
            pd.DatetimeIndex(frame.date), expected_dates, check_names=False
        )
        np.testing.assert_allclose(
            frame.net_nav, np.cumprod(1 + frame.net_return), atol=1e-12, rtol=1e-12
        )
    starting = daily.loc[daily.date.eq(expected_dates[0])].set_index("strategy")
    weights = (
        tables["strategy_targets"]
        .loc[tables["strategy_targets"].target_month.eq(pd.Period("2019-01"))]
        .groupby("strategy")
        .weight.sum()
    )
    for name, row in starting.iterrows():
        expected = (1 + row.risk_free_return) / (
            1 + config.cost_bps / 10000 * weights[name]
        ) - 1
        assert row.gross_return == pytest.approx(row.risk_free_return, abs=1e-14)
        assert row.net_return == pytest.approx(expected, abs=1e-13)
    summary = tables["strategy_summary"].set_index("strategy")
    zero = tables["zero_cost_summary"].set_index("strategy")
    assert (zero.ending_nav > summary.ending_nav).all()
    assert (daily.fee_paid >= 0).all()
    assert daily.fee_paid.sum() > 0
    assert summary.n_months.eq(12).all()
    annual = tables["calendar_year_returns"]
    assert not annual.partial_year.any()
    assert annual.n_months.eq(12).all()
    for row in annual.itertuples(index=False):
        assert 1 + row.net_return == pytest.approx(
            summary.loc[row.strategy, "ending_nav"]
        )


def test_variance_diagnostics_score_the_same_risky_basket_and_all_comparisons(study):
    _, _, _, _, _, tables, _ = study
    basket = tables["basket_variance_monthly"]
    assert len(basket) == 3 * 12
    assert basket.groupby("target_month").realized_variance.nunique().eq(1).all()
    ratio = basket.realized_variance / basket.predicted_variance
    np.testing.assert_allclose(basket.qlike, ratio - np.log(ratio) - 1)
    np.testing.assert_allclose(
        basket.squared_error,
        (basket.predicted_variance - basket.realized_variance) ** 2,
    )
    assert (basket.qlike >= -1e-14).all()
    intervals = tables["paired_intervals"]
    assert len(intervals) == 6
    assert intervals.familywise_comparisons.eq(6).all()
    assert intervals.n_months.eq(12).all()
    assert intervals.familywise_interval_confidence.eq(1 - 0.05 / 6).all()
    assert (intervals.familywise_sharpe_ci_low <= intervals.sharpe_ci_low + 1e-14).all()
    assert (
        intervals.familywise_sharpe_ci_high >= intervals.sharpe_ci_high - 1e-14
    ).all()


def _reference(study, folder):
    _, predictions, _, config, _, tables, source_sets = study
    folder.mkdir()
    source = Path(__file__).resolve().parents[1] / "saf/evaluation"
    meta = {
        "prediction_sha256": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in sorted(predictions.glob("year=*/*.parquet"))
        },
        "native_source_sha256": {},
        "test_start": str(min(source_sets)),
        "test_end": str(max(source_sets)),
        "n_test_months": len(source_sets),
        "config": {**asdict(config), "shrinkage": None, "pca_factors": 5},
        "evaluation_source_sha256": {
            name: sha256((source / name).read_bytes()).hexdigest()
            for name in [
                "universe_data.py",
                "universe_risk.py",
                "universe_suite.py",
                "gmv.py",
            ]
        },
        "git_revision": "synthetic-reference",
    }
    for name in ["market_summary", "gmv_summary"]:
        tables["strategy_summary"].to_csv(folder / f"{name}.csv", index=False)
    (folder / "manifest.json").write_text(json.dumps(meta))
    return meta


def test_reference_validates_identical_sources_and_rules(study, tmp_path):
    _, predictions, _, config, _, _, source_sets = study
    folder = tmp_path / "reference"
    _reference(study, folder)
    tables, meta = _load_reference(folder, predictions, {}, config, list(source_sets))
    assert set(tables) == {"original_market_summary", "original_gmv_summary"}
    assert meta["verified_same_source_risk_execution_and_dates"] is True
    assert meta["git_revision"] == "synthetic-reference"


@pytest.mark.parametrize(
    "key,value",
    [
        ("cost_bps", 1.0),
        ("lookback", 126),
        ("max_weight", 0.3),
        ("min_variance_observations", 5),
        ("shrinkage", 0.5),
        ("pca_factors", 3),
    ],
)
def test_reference_rejects_changed_risk_or_trading_assumptions(
    study, tmp_path, key, value
):
    _, predictions, _, config, _, _, source_sets = study
    folder = tmp_path / "reference"
    meta = _reference(study, folder)
    meta["config"][key] = value
    (folder / "manifest.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="rules or test dates"):
        _load_reference(folder, predictions, {}, config, list(source_sets))


def test_reference_rejects_different_archive_and_execution_source(study, tmp_path):
    _, predictions, _, config, _, _, source_sets = study
    folder = tmp_path / "reference"
    meta = _reference(study, folder)
    original = dict(meta["prediction_sha256"])
    meta["prediction_sha256"] = {}
    (folder / "manifest.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="different forecast archive"):
        _load_reference(folder, predictions, {}, config, list(source_sets))
    meta["prediction_sha256"] = original
    meta["evaluation_source_sha256"]["universe_data.py"] = "changed"
    (folder / "manifest.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="execution/risk source changed"):
        _load_reference(folder, predictions, {}, config, list(source_sets))


def test_study_preserves_previous_outputs(study):
    _, predictions, native, config, output, _, _ = study
    with pytest.raises(FileExistsError, match="fresh output directory"):
        run_universe_strategy_study(predictions, native, output, config)

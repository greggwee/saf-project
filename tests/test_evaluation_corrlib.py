"""Native corrlib export -> four evaluations, ID/coverage and timing invariants."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.corrlib import (
    load_corrlib_run,
    prediction_files,
    read_market_returns,
)
from saf.evaluation.data import simulate_inputs
from saf.evaluation.gmv import build_gmv_targets
from saf.evaluation.suite import EvaluationConfig, run_evaluation


def test_future_availability_flag_cannot_be_selected_as_forecast_model(tmp_path):
    with pytest.raises(ValueError, match="metadata/targets"):
        load_corrlib_run(tmp_path, tmp_path, tmp_path, tmp_path, ["corrlib", "has_target"])


@pytest.fixture(scope="module")
def observed():
    inputs = simulate_inputs(n_stocks=5, n_months=72, first_target="2006-01", seed=71)
    ids = dict(
        zip(
            inputs.daily_returns.columns, ["10107", "14593", "84788", "90319", "97543"], strict=True
        )
    )
    inputs.daily_returns = inputs.daily_returns.rename(columns=ids)
    for table in [inputs.forecasts, inputs.realized]:
        table["stock_i"] = table.stock_i.map(ids)
        table["stock_j"] = table.stock_j.map(ids)
    inputs.market_caps["stock"] = inputs.market_caps.stock.map(ids)
    return inputs


@pytest.fixture
def native(tmp_path, observed):
    # Exercise the actual shared exporter; no model training is required here.
    pytest.importorskip("hmmlearn")
    pytest.importorskip("lightgbm")
    from saf.corrlib import Window, write_corrforecast_predictions

    wide = observed.forecasts.pivot(
        index=["asof_month", "stock_i", "stock_j"], columns="model", values="correlation"
    )
    wide = wide.rename(columns={"historical": "HAR", "demo_smoothed": "corrlib"}).reset_index()
    wide["asof_month"] = wide.asof_month.dt.to_timestamp(how="end").dt.normalize()
    wide[["stock_i", "stock_j"]] = wide[["stock_i", "stock_j"]].astype("int64")
    index = pd.MultiIndex.from_frame(
        wide[["asof_month", "stock_i", "stock_j"]], names=["t", "i", "j"]
    )
    preds = wide[["HAR", "corrlib"]].set_axis(index)
    lookup = observed.realized.assign(target_month=observed.realized.target_month - 1).rename(
        columns={"target_month": "asof_month"}
    )
    truth = observed.forecasts.loc[observed.forecasts.model == "historical"].merge(
        lookup, on=["asof_month", "stock_i", "stock_j"], validate="one_to_one"
    )
    truth["asof_month"] = truth.asof_month.dt.to_timestamp(how="end").dt.normalize()
    truth[["stock_i", "stock_j"]] = truth[["stock_i", "stock_j"]].astype("int64")
    target = truth.set_index(["asof_month", "stock_i", "stock_j"]).realized_correlation
    target.index.names = ["t", "i", "j"]
    win = Window(
        0,
        (pd.Period("2000-01", "M"), pd.Period("2003-12", "M")),
        (pd.Period("2004-01", "M"), pd.Period("2005-12", "M")),
        (pd.Period("2006-01", "M"), pd.Period("2011-12", "M")),
    )
    run = tmp_path / "run"
    write_corrforecast_predictions(run / "predictions", preds, target.reindex(index), [win])
    daily = tmp_path / "returns.csv"
    observed.daily_returns.to_csv(daily, index_label="date")
    market = tmp_path / "market.csv"
    observed.market_returns.to_csv(market, index=False)
    proxy = tmp_path / "spy.csv"
    observed.market_prices.to_csv(proxy, index_label="date")
    eligible = pd.DataFrame({"asof_month": sorted(observed.forecasts.asof_month.unique())}).merge(
        pd.DataFrame({"stock": observed.daily_returns.columns}), how="cross"
    )
    eligibility = tmp_path / "eligible.csv"
    eligible.to_csv(eligibility, index=False)
    return {
        "run_dir": run,
        "stock_returns": daily,
        "market_returns": market,
        "spy_prices": proxy,
        "eligibility": eligibility,
        "models": ["HAR", "corrlib"],
    }


def test_native_ids_and_all_four_evaluations(native, observed, tmp_path):
    inputs = load_corrlib_run(**native)
    assert set(inputs.daily_returns) == set(observed.daily_returns)
    assert set(inputs.forecasts.stock_i) | set(inputs.forecasts.stock_j) == set(
        observed.daily_returns
    )
    assert inputs.market_caps is None  # Missing historical caps never create imaginary VW weights.
    tables = run_evaluation(
        inputs,
        tmp_path / "evaluation",
        EvaluationConfig(
            first_test_year=2009,
            min_train_months=24,
            benchmark="HAR",
            variance_lookback=60,
            max_stock_weight=0.5,
            bootstrap_repetitions=100,
        ),
    )
    assert set(tables["accuracy_summary"].model) == {"HAR", "corrlib"}
    assert set(tables["market_summary"].n_months) == {36}
    assert set(tables["gmv_summary"].n_months) == {36}
    assert set(tables["premium_scores"].predictor) == {"HAR_ew", "corrlib_ew"}
    assert len(list((tmp_path / "evaluation").glob("*.csv"))) == 20


def test_subset_and_month_filters_keep_direct_ids(native):
    ids = ["10107", "84788", "97543"]
    # Omit eligibility here because this deliberately asks for a smaller universe.
    options = {**native, "eligibility": None}
    result = load_corrlib_run(**options, assets=ids, start_month="2008-01", end_month="2008-12")
    assert set(result.daily_returns) == set(ids)
    assert len(result.forecasts) == 12 * 3 * 2
    assert result.forecasts.target_month.min() == pd.Period("2008-01", "M")
    assert result.forecasts.target_month.max() == pd.Period("2008-12", "M")


def test_nullable_archive_targets_preserve_long_pipeline_signals_and_portfolios(native, tmp_path):
    before = load_corrlib_run(**native)
    for path in prediction_files(native["run_dir"]):
        frame = pd.read_parquet(path)
        frame["target"] = pd.Series([pd.NA] * len(frame), dtype="Float64")
        frame.to_parquet(path, index=False)
    after = load_corrlib_run(**native)
    pd.testing.assert_frame_equal(before.forecasts, after.forecasts)
    pd.testing.assert_frame_equal(before.daily_returns, after.daily_returns)
    assert len(before.realized) == len(after.realized)
    assert after.realized.realized_correlation.isna().all()
    assert after.metadata["label_coverage"]["n_missing_labels"] == len(after.realized)
    config = EvaluationConfig(
        first_test_year=2009, min_train_months=24, benchmark="HAR",
        variance_lookback=60, max_stock_weight=0.5, bootstrap_repetitions=100,
    )
    baseline = run_evaluation(before, tmp_path / "before", config)
    actual = run_evaluation(after, tmp_path / "after", config)
    for table in ["monthly_dataset", "premium_predictions", "premium_regressions", "market_decisions", "market_daily"]:
        pd.testing.assert_frame_equal(actual[table], baseline[table], check_exact=True)
    for table in ["gmv_targets", "gmv_daily", "gmv_summary"]:
        expected = baseline[table].loc[baseline[table].strategy != "oracle_correlation"].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual[table], expected, check_exact=True)
    assert actual["accuracy_summary"].mse.isna().all()
    assert actual["loss_difference_intervals"].empty
    assert actual["label_coverage"].n_missing_labels.sum() == len(after.realized.loc[after.realized.target_month.dt.year >= 2009])


def test_missing_baseline_fails_with_export_instructions(native):
    for path in prediction_files(native["run_dir"]):
        frame = pd.read_parquet(path).drop(columns="HAR")
        frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="rerun evaluate"):
        load_corrlib_run(**native)


def test_incomplete_origin_matrix_is_not_silently_filled(native):
    path = prediction_files(native["run_dir"])[0]
    pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Incomplete origin-eligible matrix"):
        load_corrlib_run(**native)


def test_hmm_daily_correlations_are_not_market_returns(tmp_path):
    path = tmp_path / "market_daily.parquet"
    pd.DataFrame({"date": ["2020-01-02"], "rc_ew": [0.4], "rv_ew": [-2.0]}).to_parquet(path)
    with pytest.raises(ValueError, match="actual monthly market returns"):
        read_market_returns(path)


def test_french_percent_units_are_explicit(tmp_path):
    path = tmp_path / "ff.csv"
    pd.DataFrame({"date": ["2020-01-01"], "mktrf": [2.0], "rf": [0.1]}).to_csv(path, index=False)
    market = read_market_returns(path, units="percent")
    assert market.market_return.iloc[0] == pytest.approx(0.021)
    assert market.risk_free_return.iloc[0] == pytest.approx(0.001)


def test_changing_archived_targets_only_changes_correlation_oracle(observed):
    month = pd.Period("2009-01", "M")
    f = observed.forecasts.loc[observed.forecasts.target_month == month]
    targets = observed.realized.copy()
    a, _ = build_gmv_targets(
        f, observed.daily_returns, {}, lookback=60, max_weight=0.5, realized_correlations=targets
    )
    targets.loc[targets.target_month == month, "realized_correlation"] = 0.0
    b, _ = build_gmv_targets(
        f, observed.daily_returns, {}, lookback=60, max_weight=0.5, realized_correlations=targets
    )
    unaffected = a.strategy != "oracle_correlation"
    np.testing.assert_allclose(a.loc[unaffected, "weight"], b.loc[unaffected, "weight"], atol=1e-12)
    assert not np.allclose(a.loc[~unaffected, "weight"], b.loc[~unaffected, "weight"])

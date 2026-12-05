"""Streaming native-universe statistics agree with the existing evaluation suite."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.accuracy import calibration_bins, compare_correlation_forecasts
from saf.evaluation.premium import build_monthly_dataset
from saf.evaluation.universe_statistics import (
    NativeStatisticsAccumulator,
    summarize_native_month,
)

MODELS = ["corrlib", "historical"]


def native_month(target="2020-02"):
    month = pd.Period(target, freq="M")
    return pd.DataFrame(
        {
            "month": (month - 1).to_timestamp("M"),
            "target_month": month.to_timestamp("M"),
            "i": [11, 11, 22],
            "j": [22, 33, 33],
            "target": [0.1, 0.2, 0.3],
            "cap_i": [1.0, 1.0, 10.0],
            "cap_j": [10.0, 100.0, 100.0],
            "corrlib": [0.1, 0.1, 0.4],
            "historical": [0.3, 0.0, 0.4],
        }
    )


def reference_inputs(frames):
    forecasts, caps, realized = [], [], []
    for frame in frames:
        asof, target = frame["month"].iloc[0], frame.target_month.iloc[0]
        for name in MODELS:
            forecasts.append(
                pd.DataFrame(
                    {
                        "asof_month": asof,
                        "target_month": target,
                        "stock_i": frame.i,
                        "stock_j": frame.j,
                        "model": name,
                        "correlation": frame[name],
                    }
                )
            )
        realized.append(
            pd.DataFrame(
                {
                    "target_month": target,
                    "stock_i": frame.i,
                    "stock_j": frame.j,
                    "realized_correlation": frame.target,
                }
            )
        )
        for side in ("i", "j"):
            caps.append(
                pd.DataFrame(
                    {
                        "asof_month": asof,
                        "stock": frame[side],
                        "market_cap": frame[f"cap_{side}"],
                    }
                )
            )
    return (
        pd.concat(forecasts, ignore_index=True),
        pd.concat(realized, ignore_index=True),
        pd.concat(caps, ignore_index=True).drop_duplicates(),
    )


def test_streaming_matches_original_suite_with_changing_incomplete_universe():
    first = native_month()
    second = native_month("2020-03").iloc[[0, 2]].copy()
    second.loc[second.j == 33, "j"] = 44
    second.loc[second.j == 44, "cap_j"] = 1000.0
    second["corrlib"] = [0.3, -0.1]
    second["historical"] = [0.1, 0.5]
    frames = [first, second]
    accumulator = NativeStatisticsAccumulator(MODELS, "historical")
    for frame in reversed(frames):
        accumulator.update(frame.sample(frac=1, random_state=3))
    actual = accumulator.finalize()
    forecasts, realized, caps = reference_inputs(frames)
    evaluated, monthly, summary, pairs = compare_correlation_forecasts(
        forecasts, realized, "historical"
    )
    pd.testing.assert_frame_equal(
        actual["monthly_accuracy"].drop(columns="asof_month"),
        monthly,
        check_exact=False,
    )
    pd.testing.assert_frame_equal(
        actual["accuracy_summary"], summary, check_exact=False
    )
    pd.testing.assert_frame_equal(actual["pair_accuracy"], pairs, check_exact=False)
    expected_calibration = calibration_bins(evaluated)
    pd.testing.assert_frame_equal(
        actual["calibration_bins"].drop(columns="forecast_bin"),
        expected_calibration.drop(columns="forecast_bin"),
        check_exact=False,
    )
    assert list(actual["calibration_bins"].forecast_bin) == list(
        expected_calibration.forecast_bin
    )
    market = pd.DataFrame(
        {
            "target_month": ["2020-02", "2020-03"],
            "market_return": [0.05, -0.03],
            "risk_free_return": [0.002, 0.002],
        }
    )
    expected_erp = build_monthly_dataset(forecasts, caps, market)
    actual_erp = actual["premium_predictors"]
    pd.testing.assert_frame_equal(
        actual_erp, expected_erp[actual_erp.columns], check_exact=False
    )
    # Finalization is repeatable and retains cumulative totals.
    for name, table in accumulator.finalize().items():
        pd.testing.assert_frame_equal(table, actual[name])


def test_hand_calculated_stock_cap_winsorization_precedes_pair_weighting():
    tables = summarize_native_month(native_month(), MODELS, "historical")
    # Three distinct stock caps [1, 10, 100] have a 90th percentile of 82.
    pair_weights = np.array([10.0, 82.0, 820.0])
    row = tables["premium_predictors"].iloc[0]
    assert row.corrlib_ew == pytest.approx(0.2)
    assert row.corrlib_vw == pytest.approx(np.dot(pair_weights, [0.1, 0.1, 0.4]) / 912)
    metrics = tables["model_metrics"].set_index("model")
    assert metrics.loc["historical", "mse"] == pytest.approx(0.09 / 3)
    assert set(metrics.n_pairs) == {3}


def test_realized_future_targets_never_enter_erp_predictors():
    frame = native_month()
    before = summarize_native_month(frame, MODELS, "historical")
    frame["target"] = [-0.9, 0.9, -0.5]
    after = summarize_native_month(frame, MODELS, "historical")
    pd.testing.assert_frame_equal(
        before["premium_predictors"], after["premium_predictors"]
    )
    assert not before["model_metrics"].mse.equals(after["model_metrics"].mse)


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        ("month", ["2020-02"] * 3, "one month after"),
        ("month", [None] * 3, "missing dates"),
        ("target_month", ["2020-02", "2020-03", "2020-02"], "exactly one"),
        ("i", [11, 11, 33], "self-correlations"),
        ("i", [11, 11, 11], "Duplicate unordered"),
        ("i", [11.5, 11, 22], "positive integer"),
        ("j", [0, 33, 33], "positive integer"),
        ("target", [np.nan, 0.2, 0.3], "finite numbers"),
        ("target", [0.1, np.inf, 0.3], "finite numbers"),
        ("corrlib", [0.1, 0.2, 1.01], "between -1 and 1"),
        ("historical", [0.1, np.nan, 0.3], "finite numbers"),
        ("cap_i", [1, 2, 10], "consistent"),
        ("cap_j", [10, -100, -100], "positive"),
        ("cap_j", [10, 100, np.nan], "finite numbers"),
    ],
)
def test_invalid_native_month_is_rejected(column, values, message):
    frame = native_month()
    frame[column] = values
    with pytest.raises(ValueError, match=message):
        summarize_native_month(frame, MODELS, "historical")


def test_reversed_pairs_cannot_be_scored_twice():
    frame = native_month()
    reverse = frame.iloc[[0]].rename(
        columns={"i": "j", "j": "i", "cap_i": "cap_j", "cap_j": "cap_i"}
    )
    with pytest.raises(ValueError, match="Duplicate unordered"):
        summarize_native_month(pd.concat([frame, reverse]), MODELS, "historical")


def test_reversed_pair_preserves_stock_cap_weights():
    frame = native_month()
    reverse = frame.rename(
        columns={"i": "j", "j": "i", "cap_i": "cap_j", "cap_j": "cap_i"}
    )
    first = summarize_native_month(frame, MODELS, "historical")
    second = summarize_native_month(reverse, MODELS, "historical")
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_invalid_model_configuration_and_repeated_month_are_rejected():
    with pytest.raises(ValueError, match="no forecasts"):
        NativeStatisticsAccumulator(MODELS, "missing")
    with pytest.raises(ValueError, match="distinct"):
        NativeStatisticsAccumulator(["corrlib", "corrlib"], "corrlib")
    with pytest.raises(ValueError, match="valid identifiers"):
        NativeStatisticsAccumulator(["target"], "target")
    with pytest.raises(ValueError, match="missing columns"):
        summarize_native_month(
            native_month().drop(columns="corrlib"), MODELS, "historical"
        )
    with pytest.raises(ValueError, match="cap_quantile"):
        NativeStatisticsAccumulator(MODELS, "historical", cap_quantile=0)
    accumulator = NativeStatisticsAccumulator(MODELS, "historical")
    with pytest.raises(ValueError, match="at least one"):
        accumulator.finalize()
    accumulator.update(native_month())
    with pytest.raises(ValueError, match="already accumulated"):
        accumulator.update(native_month())
    assert set(accumulator.finalize()["accuracy_summary"].n_months) == {1}


def test_calibration_keeps_endpoints_and_exact_bin_boundaries():
    frame = native_month()
    frame["corrlib"] = [-1, -0.8, 1]
    accumulator = NativeStatisticsAccumulator(MODELS, "historical")
    accumulator.update(frame)
    actual = accumulator.finalize()["calibration_bins"]
    selected = actual[actual.model == "corrlib"]
    assert selected.n_pair_months.sum() == 3
    assert selected.iloc[0].n_pair_months == 2
    assert selected.iloc[0].forecast_mean == pytest.approx(-0.9)
    assert selected.iloc[-1].forecast_mean == 1


def test_all_500_stocks_are_used_without_survivor_or_pair_subset():
    i, j = np.triu_indices(500, k=1)
    frame = pd.DataFrame(
        {
            "month": pd.Timestamp("2020-01-31"),
            "target_month": pd.Timestamp("2020-02-29"),
            "i": i + 10000,
            "j": j + 10000,
            "target": np.zeros(len(i)),
            "cap_i": (i + 1).astype(float),
            "cap_j": (j + 1).astype(float),
            "corrlib": np.full(len(i), 0.2),
            "historical": np.full(len(i), 0.5),
        }
    )
    accumulator = NativeStatisticsAccumulator(MODELS, "historical")
    accumulator.update(frame)
    tables = accumulator.finalize()
    assert set(tables["accuracy_summary"].n_unique_pairs) == {124750}
    assert set(tables["monthly_accuracy"].n_pairs) == {124750}
    assert len(tables["pair_accuracy"]) == 249500
    assert tables["premium_predictors"].iloc[0].corrlib_vw == pytest.approx(0.2)
    assert tables["accuracy_summary"].set_index("model").loc[
        "corrlib", "mse"
    ] == pytest.approx(0.04)

"""ERP loss inference agrees with independent HAC calculations and aligned data."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from saf.evaluation.erp_inference_audit import _hac_mean, _holm, audit_erp_predictions


@pytest.fixture
def forecasts():
    rng = np.random.default_rng(731)
    months = pd.period_range("2015-01", periods=120, freq="M")
    outcomes = rng.normal(0.005, 0.04, len(months))
    common_error = rng.normal(0, 0.003, len(months))
    rows = []
    for model, fraction in [
        ("corrlib", 0.92),
        ("shrinkage", 0.30),
        ("pca5", 0.40),
        ("intraday_persistence", 0.35),
    ]:
        for weighting, extra in [("ew", 0), ("vw", 0.0001)]:
            rows.append(
                pd.DataFrame(
                    {
                        "target_month": months,
                        "asof_month": months - 1,
                        "fit_through_month": pd.Period("2014-12", freq="M"),
                        "predictor": f"{model}_{weighting}",
                        "actual_excess_return": outcomes,
                        "predicted_excess_return": fraction * outcomes
                        + common_error
                        + extra,
                        "historical_mean_forecast": 0.005,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def test_hac_mean_matches_independent_intercept_only_statsmodels():
    rng = np.random.default_rng(33)
    values = np.empty(160)
    values[0] = 0
    for k in range(1, len(values)):
        values[k] = 0.00002 + 0.7 * values[k - 1] + rng.normal(0, 0.0001)
    result = _hac_mean(values, 6)
    expected = sm.OLS(values, np.ones((len(values), 1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": 6, "use_correction": False}
    )
    assert result["mean_mspe_gain"] == pytest.approx(expected.params[0], rel=1e-13)
    assert result["hac_standard_error"] == pytest.approx(expected.bse[0], rel=1e-13)
    assert result["hac_statistic"] == pytest.approx(expected.tvalues[0], rel=1e-13)
    assert result["p_equal_accuracy_two_sided"] == pytest.approx(
        expected.pvalues[0], rel=1e-13
    )
    scaled = _hac_mean(values * 1e-12, 6)
    assert scaled["hac_statistic"] == pytest.approx(result["hac_statistic"], rel=1e-13)


def test_holm_preserves_comparison_family_and_nan_status():
    np.testing.assert_allclose(_holm([0.04, 0.001, 0.02]), [0.04, 0.003, 0.04])
    actual = _holm([0.04, 0.001, np.nan, 0.02])
    np.testing.assert_allclose(actual[[0, 1, 3]], [0.08, 0.004, 0.06])
    assert np.isnan(actual[2])


def test_all_six_comparisons_and_mean_benchmarks_are_reported(forecasts):
    out = audit_erp_predictions(forecasts, repetitions=100)
    paired, mean = out["erp_pairwise_inference"], out["erp_mean_benchmark_inference"]
    assert len(paired) == 6 and len(mean) == 8
    assert set(paired.n_months) == {120}
    assert set(paired.comparison_family_size) == {6}
    assert (paired.mean_mspe_gain > 0).all()
    assert (paired.block_ci_95_low > 0).all()
    assert (paired.hac_ci_95_low > 0).all()
    assert (paired.holm_p_model_lower_mspe < 0.05).all()
    assert mean.interpretation.str.contains("not a Clark-West").all()
    direct = forecasts.loc[forecasts.predictor.eq("corrlib_ew")]
    expected_r2 = 1 - np.mean(
        (direct.actual_excess_return - direct.predicted_excess_return) ** 2
    ) / np.mean((direct.actual_excess_return - direct.historical_mean_forecast) ** 2)
    row = mean.set_index("predictor").loc["corrlib_ew"]
    assert row.oos_r2_vs_historical_mean == pytest.approx(expected_r2)


def test_identical_losses_do_not_create_significance(forecasts):
    forecasts.predicted_excess_return = 0.005
    out = audit_erp_predictions(forecasts, repetitions=100)
    paired = out["erp_pairwise_inference"]
    np.testing.assert_array_equal(paired.mean_mspe_gain, 0)
    np.testing.assert_array_equal(paired.p_model_lower_mspe_one_sided, 1)
    np.testing.assert_array_equal(paired.holm_p_model_lower_mspe, 1)
    np.testing.assert_array_equal(paired.block_ci_95_low, 0)
    np.testing.assert_array_equal(paired.block_ci_95_high, 0)
    assert set(paired.hac_status) == {"identical_losses"}


def test_degenerate_nonzero_losses_are_flagged_not_given_a_false_pvalue():
    actual = _hac_mean(np.full(30, 0.001), 6)
    assert np.isnan(actual["p_model_lower_mspe_one_sided"])
    assert "degenerate" in actual["hac_status"]


def test_input_order_does_not_change_comparisons(forecasts):
    first = audit_erp_predictions(forecasts, repetitions=100)
    second = audit_erp_predictions(
        forecasts.sample(frac=1, random_state=88), repetitions=100
    )
    for key in first:
        pd.testing.assert_frame_equal(first[key], second[key])


@pytest.mark.parametrize(
    "defect,match",
    [
        ("nonfinite", "finite"),
        ("outcomes", "identical outcomes"),
        ("historical_mean", "identical outcomes"),
        ("duplicate", "unique"),
        ("missing_predictor", "Every declared"),
        ("unaligned", "identical monthly"),
        ("future_fit", "precede"),
        ("missing_month", "consecutive"),
    ],
)
def test_bad_samples_do_not_silently_intersect(forecasts, defect, match):
    if defect == "nonfinite":
        forecasts.loc[0, "predicted_excess_return"] = np.nan
    elif defect == "outcomes":
        forecasts.loc[0, "actual_excess_return"] += 0.01
    elif defect == "historical_mean":
        forecasts.loc[0, "historical_mean_forecast"] += 0.01
    elif defect == "duplicate":
        forecasts = pd.concat([forecasts, forecasts.iloc[[0]]], ignore_index=True)
    elif defect == "missing_predictor":
        forecasts = forecasts.loc[~forecasts.predictor.eq("pca5_vw")]
    elif defect == "unaligned":
        forecasts = forecasts.drop(index=0)
    elif defect == "future_fit":
        forecasts.loc[0, "fit_through_month"] = forecasts.loc[0, "target_month"]
    else:
        forecasts = forecasts.loc[
            forecasts.target_month.ne(pd.Period("2017-06", freq="M"))
        ]
    with pytest.raises(ValueError, match=match):
        audit_erp_predictions(forecasts, repetitions=100)


@pytest.mark.parametrize(
    "kwargs", [{"hac_lags": -1}, {"block_months": 0}, {"repetitions": 10}]
)
def test_invalid_inference_settings_fail(forecasts, kwargs):
    with pytest.raises(ValueError):
        audit_erp_predictions(forecasts, **kwargs)

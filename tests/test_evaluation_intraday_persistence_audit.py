"""A frequency-matched benchmark must not consume its own future target."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.intraday_persistence_audit import (
    MODEL_NAME,
    IntradayPersistenceBenchmark,
)


def _frame(month="2020-01", names=(11, 22, 33)):
    target = pd.Period(month, freq="M")
    ii, jj = np.triu_indices(len(names), k=1)
    names = np.asarray(names)
    return pd.DataFrame(
        {
            "month": (target - 1).to_timestamp("M"),
            "target_month": target.to_timestamp("M"),
            "i": names[ii],
            "j": names[jj],
            "target": 0.1 + np.arange(len(ii)) / max(1, len(ii)) * 0.3,
            "corrlib": 0.3,
            "cap_i": 100.0 + names[ii],
            "cap_j": 100.0 + names[jj],
        }
    )


def _fallback(n, value=0.25):
    return (1 - value) * np.eye(n) + value * np.ones((n, n))


def test_no_history_is_explicit_lw_fallback_without_observing_current_labels():
    instance = IntradayPersistenceBenchmark()
    frame = _frame()
    fallback = _fallback(3)
    result = instance.forecast(frame, ["11", "22", "33"], fallback)
    np.testing.assert_array_equal(result.frame[MODEL_NAME], 0.25)
    np.testing.assert_array_equal(result.correlation, fallback)
    assert result.diagnostics["history_available"] is False
    assert result.diagnostics["observed_pair_lw_fallbacks"] == 3
    assert result.diagnostics["prior_realized_month"] is None
    assert instance.last_observed_target_month is None
    assert instance.observed_pair_count == 0
    pd.testing.assert_frame_equal(result.frame.drop(columns=MODEL_NAME), frame)


def test_prior_realized_values_are_lagged_and_matched_by_unordered_id():
    previous = _frame()
    previous["target"] = [0.12, 0.34, -0.21]
    instance = IntradayPersistenceBenchmark()
    instance.observe(previous)
    current = _frame("2020-02").iloc[[2, 0, 1]].copy()
    current = current.rename(
        columns={"i": "j", "j": "i", "cap_i": "cap_j", "cap_j": "cap_i"}
    )
    result = instance.forecast(current, ["33", "11", "22"], _fallback(3))
    np.testing.assert_array_equal(result.frame[MODEL_NAME], [-0.21, 0.12, 0.34])
    expected = np.array([[1, 0.34, -0.21], [0.34, 1, 0.12], [-0.21, 0.12, 1]])
    np.testing.assert_array_equal(result.correlation, expected)
    assert result.diagnostics["observed_pair_lw_fallbacks"] == 0
    assert result.diagnostics["prior_realized_month"] == pd.Period("2020-01")
    assert instance.last_observed_target_month == pd.Period("2020-01")


def test_new_names_prior_holes_and_current_matrix_holes_are_distinct():
    instance = IntradayPersistenceBenchmark()
    previous = _frame()
    previous["target"] = [0.1, 0.2, 0.3]
    instance.observe(previous)
    current = _frame("2020-02", names=(11, 22, 33, 44))
    current = current.loc[~((current.i == 11) & (current.j == 33))].copy()
    fallback = 0.5 ** np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
    result = instance.forecast(current, ["11", "22", "33", "44"], fallback)
    np.testing.assert_allclose(result.frame[MODEL_NAME], [0.1, 0.125, 0.3, 0.25, 0.5])
    # The source omitted this CURRENT pair: keep the common LW portfolio fill,
    # even though a prior intraday label would otherwise have been available.
    assert result.correlation[0, 2] == pytest.approx(0.25)
    assert result.diagnostics["n_assets"] == 4
    assert result.diagnostics["inherited_observed_pairs"] == 2
    assert result.diagnostics["observed_pair_lw_fallbacks"] == 3
    assert result.diagnostics["absent_current_pair_lw_fallbacks"] == 1
    assert result.diagnostics["total_portfolio_pair_lw_fallbacks"] == 4
    assert result.diagnostics["observed_pair_fallback_fraction"] == pytest.approx(3 / 5)
    assert result.diagnostics["portfolio_pair_fallback_fraction"] == pytest.approx(
        4 / 6
    )
    assert len(result.frame) == 5  # No invented accuracy row or dropped new name.


def test_current_realized_targets_can_be_absent_or_invalid_without_changing_forecast():
    instance = IntradayPersistenceBenchmark()
    instance.observe(_frame())
    current = _frame("2020-02")
    original = instance.forecast(current, ["11", "22", "33"], _fallback(3))
    current["target"] = [np.nan, np.inf, -100]
    modified = instance.forecast(current, ["11", "22", "33"], _fallback(3))
    absent = instance.forecast(
        current.drop(columns="target"), ["11", "22", "33"], _fallback(3)
    )
    np.testing.assert_array_equal(
        original.frame[MODEL_NAME], modified.frame[MODEL_NAME]
    )
    np.testing.assert_array_equal(original.frame[MODEL_NAME], absent.frame[MODEL_NAME])
    np.testing.assert_array_equal(original.correlation, modified.correlation)
    with pytest.raises(ValueError, match="finite"):
        instance.observe(current)
    with pytest.raises(ValueError, match="only when observing"):
        instance.observe(current.drop(columns="target"))
    assert instance.last_observed_target_month == pd.Period("2020-01")


def test_observe_affects_next_month_only_and_copies_input_values():
    instance = IntradayPersistenceBenchmark()
    previous = _frame()
    expected = previous.target.to_numpy(copy=True)
    instance.observe(previous)
    previous["target"] = -0.9
    current = _frame("2020-02")
    forecast = instance.forecast(current, ["11", "22", "33"], _fallback(3))
    np.testing.assert_array_equal(forecast.frame[MODEL_NAME], expected)
    current["target"] = [0.7, 0.6, 0.5]
    instance.observe(current)
    following = instance.forecast(_frame("2020-03"), ["11", "22", "33"], _fallback(3))
    np.testing.assert_array_equal(following.frame[MODEL_NAME], [0.7, 0.6, 0.5])
    np.testing.assert_array_equal(forecast.frame[MODEL_NAME], expected)


def test_returned_frame_and_matrix_do_not_alias_input_or_stored_history():
    instance = IntradayPersistenceBenchmark()
    previous = _frame()
    instance.observe(previous)
    current, fallback = _frame("2020-02"), _fallback(3)
    output = instance.forecast(current, ["11", "22", "33"], fallback)
    original = output.correlation.copy()
    fallback[:] = -7
    current["corrlib"] = -0.8
    np.testing.assert_array_equal(output.correlation, original)
    np.testing.assert_array_equal(output.frame.corrlib, 0.3)
    output.correlation[:] = 9
    output.frame[MODEL_NAME] = 10
    again = instance.forecast(_frame("2020-02"), ["11", "22", "33"], _fallback(3))
    np.testing.assert_array_equal(again.correlation, original)


@pytest.mark.parametrize("observed,word", [("2019-12", "stale"), ("2020-02", "future")])
def test_stale_or_future_history_is_not_silently_used(observed, word):
    instance = IntradayPersistenceBenchmark()
    instance.observe(_frame(observed))
    with pytest.raises(ValueError, match=word):
        instance.forecast(_frame("2020-02"), ["11", "22", "33"], _fallback(3))


def test_repeated_or_backwards_observation_is_rejected():
    instance = IntradayPersistenceBenchmark()
    instance.observe(_frame())
    for target in ("2020-01", "2019-12"):
        with pytest.raises(ValueError, match="strictly increasing"):
            instance.observe(_frame(target))


@pytest.mark.parametrize(
    "defect,match",
    [
        ("duplicate", "Duplicate unordered"),
        ("reverse_duplicate", "Duplicate unordered"),
        ("self", "self-correlations"),
        ("fractional_id", "positive integer"),
        ("missing_id", "finite"),
        ("wrong_origin", "immediately follow"),
        ("mixed_month", "exactly one"),
        ("missing_month", "exactly one"),
        ("preexisting_forecast", "already contains"),
    ],
)
def test_invalid_forecast_metadata_fails(defect, match):
    frame = _frame()
    if defect == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]])
    elif defect == "reverse_duplicate":
        reversed_pair = frame.iloc[[0]].rename(columns={"i": "j", "j": "i"})
        frame = pd.concat([frame, reversed_pair])
    elif defect == "self":
        frame.loc[0, "j"] = 11
    elif defect == "fractional_id":
        frame["i"] = frame.i.astype(float)
        frame.loc[0, "i"] = 11.5
    elif defect == "missing_id":
        frame.loc[0, "i"] = np.nan
    elif defect == "wrong_origin":
        frame["month"] = "2020-01"
    elif defect == "mixed_month":
        frame.loc[0, "target_month"] = pd.Timestamp("2020-02-29")
    elif defect == "missing_month":
        frame.loc[0, "month"] = pd.NaT
    else:
        frame[MODEL_NAME] = 0.1
    with pytest.raises(ValueError, match=match):
        IntradayPersistenceBenchmark().forecast(frame, ["11", "22", "33"], _fallback(3))


@pytest.mark.parametrize(
    "defect,match",
    [
        ("dimension", "square matrix"),
        ("missing", "finite"),
        ("asymmetric", "symmetric"),
        ("diagonal", "unit diagonal"),
        ("range", "correlations"),
        ("omit_name", "exactly"),
        ("duplicate_name", "unique"),
    ],
)
def test_invalid_fallback_or_universe_is_rejected(defect, match):
    matrix, names = _fallback(3), ["11", "22", "33"]
    if defect == "dimension":
        matrix = np.eye(2)
    elif defect == "missing":
        matrix[0, 1] = np.nan
    elif defect == "asymmetric":
        matrix[0, 1] = 0.5
    elif defect == "diagonal":
        matrix[0, 0] = 0.5
    elif defect == "range":
        matrix[0, 1] = matrix[1, 0] = 1.01
    elif defect == "omit_name":
        names[2] = "44"
    else:
        names[2] = "22"
    with pytest.raises(ValueError, match=match):
        IntradayPersistenceBenchmark().forecast(_frame(), names, matrix)


def test_observed_target_range_is_validated_without_mutating_state():
    instance = IntradayPersistenceBenchmark()
    instance.observe(_frame())
    invalid = _frame("2020-02")
    invalid.loc[0, "target"] = 1.01
    with pytest.raises(ValueError, match=r"in \[-1,1\]"):
        instance.observe(invalid)
    assert instance.last_observed_target_month == pd.Period("2020-01")


def test_nullable_past_labels_use_only_known_pairs_and_advance_empty_month():
    instance = IntradayPersistenceBenchmark()
    previous = _frame()
    previous["target"] = pd.Series([pd.NA, 0.34, -0.21], dtype="Float64")
    instance.observe(previous)
    assert instance.observed_pair_count == 2
    current = _frame("2020-02")
    result = instance.forecast(current, ["11", "22", "33"], _fallback(3))
    assert result.frame[MODEL_NAME].iloc[0] == _fallback(3)[0, 1]
    np.testing.assert_array_equal(result.frame[MODEL_NAME].iloc[1:], [0.34, -0.21])
    assert result.diagnostics["prior_archive_pairs"] == 3
    assert result.diagnostics["prior_labelled_pairs"] == 2
    assert result.diagnostics["prior_missing_labels"] == 1
    # No old labels survive an entirely unlabelled immediately prior month.
    instance.observe(current.assign(target=np.nan))
    assert instance.last_observed_target_month == pd.Period("2020-02")
    assert instance.observed_pair_count == 0
    future = instance.forecast(_frame("2020-03"), ["11", "22", "33"], _fallback(3))
    np.testing.assert_array_equal(future.correlation, _fallback(3))
    assert future.diagnostics["prior_missing_labels"] == 3
    assert future.diagnostics["observed_pair_lw_fallbacks"] == 3
    assert future.diagnostics["prior_month_recorded"] is True
    assert future.diagnostics["history_available"] is False


def test_500_stock_changing_universe_preserves_all_names_and_exact_fallback_counts():
    old = np.arange(10001, 10501)
    current_names = np.r_[old[:-1], 10501]
    instance = IntradayPersistenceBenchmark()
    previous = _frame(names=old)
    instance.observe(previous)
    current = _frame("2020-02", names=current_names).iloc[1:].copy()
    current["target"] = 0.99  # Deliberately unrelated current future labels.
    result = instance.forecast(
        current, current_names.astype(str).tolist(), _fallback(500)
    )
    assert len(result.frame) == 124749
    assert set(result.frame.i) | set(result.frame.j) == set(current_names)
    assert result.correlation.shape == (500, 500)
    assert result.diagnostics["inherited_observed_pairs"] == 124250
    assert result.diagnostics["observed_pair_lw_fallbacks"] == 499
    assert result.diagnostics["absent_current_pair_lw_fallbacks"] == 1
    assert result.diagnostics["total_portfolio_pair_lw_fallbacks"] == 500
    np.testing.assert_array_equal(result.correlation, result.correlation.T)
    np.testing.assert_array_equal(np.diag(result.correlation), 1)
    # The first old-name pair is absent in the current file, so its dense cell
    # uses the same portfolio fallback as all competing methods.
    assert result.correlation[0, 1] == 0.25
    new_name_rows = result.frame.j.eq(10501)
    np.testing.assert_array_equal(result.frame.loc[new_name_rows, MODEL_NAME], 0.25)

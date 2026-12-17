"""Origin-coverage diagnostics cannot repair inputs or screen future outcomes."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.native_audit import (
    audit_native_archives,
    audit_native_origin_coverage,
)


@pytest.fixture
def native_month():
    rng = np.random.default_rng(318)
    dates = pd.bdate_range("2019-09-01", "2020-03-31")
    daily = pd.DataFrame(rng.normal(0, 0.01, (len(dates), 3)), index=dates, columns=[1, 2, 3])
    frame = pd.DataFrame(
        {
            "month": pd.Timestamp("2019-12-31"),
            "target_month": pd.Timestamp("2020-01-31"),
            "i": [1, 1, 2],
            "j": [2, 3, 3],
            "corrlib": [0.2, 0.3, 0.4],
            "target": [0.9, 0.7, 0.8],
        }
    )
    return frame, daily


def test_complete_origin_coverage_preserves_native_identity(native_month):
    frame, daily = native_month
    result = audit_native_origin_coverage(frame, daily, {"1", "2", "3"})
    assert result["n_names"] == 3
    assert result["expected_pairs"] == result["observed_pairs"] == 3
    assert result["missing_pairs"] == 0
    assert result["missing_history_ids"] == []
    assert result["non_pit_names"] == result["missing_pit_names"] == []
    assert result["past_session_count"] == 63
    assert result["past_returns_through"] == "2019-12-31"
    assert result["complete_origin_coverage"] is True


def test_missing_pair_is_not_hidden_by_reversed_duplicate(native_month):
    frame, daily = native_month
    incomplete = frame.iloc[:2].copy()
    duplicate = incomplete.iloc[[0]].assign(i=2, j=1)
    result = audit_native_origin_coverage(pd.concat([incomplete, duplicate]), daily)
    assert result["observed_pairs"] == 2
    assert result["expected_pairs"] == 3
    assert result["duplicate_pair_rows"] == 1
    assert result["missing_pair_ids"] == [["2", "3"]]
    assert result["missing_pairs"] == 1
    assert result["complete_matrix_and_history"] is False


def test_point_in_time_mismatches_are_reported_without_changing_universe(native_month):
    frame, daily = native_month
    result = audit_native_origin_coverage(frame, daily, {1, 2, 4})
    assert result["n_names"] == 3
    assert result["non_pit_names"] == ["3"]
    assert result["missing_pit_names"] == ["4"]
    assert result["complete_matrix_and_history"] is True
    assert result["complete_origin_coverage"] is False


def test_missing_historical_returns_and_unknown_ids_are_not_filled(native_month):
    frame, daily = native_month
    daily = daily.drop(columns=3)
    daily.loc[pd.Timestamp("2019-12-20"), 2] = np.nan
    result = audit_native_origin_coverage(frame, daily)
    assert result["missing_history_ids"] == ["2", "3"]
    assert result["complete_matrix_and_history"] is False


def test_future_returns_cannot_supply_a_short_past_window(native_month):
    frame, daily = native_month
    past = daily.loc[:"2019-12-31"].tail(62)
    future = daily.loc["2020-01-01":]
    result = audit_native_origin_coverage(frame, pd.concat([past, future]))
    assert result["past_session_count"] == 62
    assert result["missing_history_ids"] == ["1", "2", "3"]


def test_future_outcome_changes_do_not_change_coverage_or_mutate_inputs(native_month):
    frame, daily = native_month
    before_frame, before_daily = frame.copy(), daily.copy()
    original = audit_native_origin_coverage(frame, daily, {1, 2, 3})
    changed_frame = frame.assign(target=np.nan, corrlib=-99.0)
    changed_daily = daily.copy()
    changed_daily.loc["2020-01-01":] = np.nan
    assert original == audit_native_origin_coverage(changed_frame, changed_daily, {1, 2, 3})
    pd.testing.assert_frame_equal(frame, before_frame)
    pd.testing.assert_frame_equal(daily, before_daily)


def test_eligibility_is_explicitly_unchecked_when_not_supplied(native_month):
    frame, daily = native_month
    result = audit_native_origin_coverage(frame, daily)
    assert result["eligibility_checked"] is False
    assert result["non_pit_names"] is None
    assert result["missing_pit_names"] is None
    assert result["complete_origin_coverage"] is None


def test_zero_variance_and_impossible_simple_returns_fail_history_check(native_month):
    frame, daily = native_month
    daily.loc[:"2019-12-31", 1] = 0.0
    daily.loc[pd.Timestamp("2019-12-20"), 2] = -2.0
    result = audit_native_origin_coverage(frame, daily)
    assert result["missing_history_ids"] == ["1", "2"]


def test_self_correlations_are_reported_and_do_not_count_as_missing_pairs(native_month):
    frame, daily = native_month
    result = audit_native_origin_coverage(pd.concat([frame, frame.iloc[[0]].assign(j=1)]), daily)
    assert result["observed_pairs"] == 3
    assert result["self_pair_rows"] == 1
    assert result["missing_pairs"] == 0
    assert result["complete_matrix_and_history"] is False


def test_mixed_forecast_origins_are_rejected(native_month):
    frame, daily = native_month
    frame.loc[0, "month"] = pd.Timestamp("2019-11-30")
    with pytest.raises(ValueError, match="one observed forecast origin"):
        audit_native_origin_coverage(frame, daily)


def test_return_id_collisions_are_rejected(native_month):
    frame, daily = native_month
    daily["1"] = daily[1]
    with pytest.raises(ValueError, match="unique after normalization"):
        audit_native_origin_coverage(frame, daily)


@pytest.fixture
def native_files(tmp_path):
    rng = np.random.default_rng(203)
    dates = pd.bdate_range("2019-09-01", "2020-03-31")
    stocks = tmp_path / "crsp"
    stocks.mkdir()
    daily = pd.DataFrame(
        {
            "dlycaldt": np.repeat(dates, 3),
            "permno": np.tile([1, 2, 3], len(dates)),
            "dlyret": rng.normal(0, 0.01, 3 * len(dates)),
        }
    )
    for year, frame in daily.groupby(daily.dlycaldt.dt.year):
        frame.to_parquet(stocks / f"crsp_dsf_v2_{year}.parquet", index=False)
    pd.DataFrame({"caldt": dates}).to_parquet(stocks / "crsp_dsp500_v2.parquet", index=False)
    predictions = tmp_path / "predictions"
    folder = predictions / "year=2020"
    folder.mkdir(parents=True)
    january = pd.DataFrame(
        {
            "month": pd.Timestamp("2019-12-31"),
            "target_month": pd.Timestamp("2020-01-31"),
            "i": [1, 1, 2],
            "j": [2, 3, 3],
            "cap_i": [100.0, 100.0, 200.0],
            "cap_j": [200.0, 300.0, 300.0],
            "target": np.nan,
        }
    )
    february = january.iloc[:2].assign(
        month=pd.Timestamp("2020-01-31"), target_month=pd.Timestamp("2020-02-29")
    )
    pd.concat([january, february]).to_parquet(folder / "part.parquet", index=False)
    reference = tmp_path / "identifiers.csv"
    pd.DataFrame(
        {
            "permno": [1, 2, 3],
            "crsp_tradingsymbol": ["ONE", "TWO", "THREE"],
            "valid_from": "1990-01-01",
            "valid_to": "2030-12-31",
            "member_from": "1990-01-01",
            "member_to": "2030-12-31",
        }
    ).to_csv(reference, index=False)
    return {
        "predictions": predictions,
        "crsp_dir": stocks,
        "reference_ids": reference,
        "start_target": "2020-01",
        "end_target": "2020-02",
        "lookback": 10,
    }


def test_native_file_audit_counts_incomplete_months_without_dropping_them(native_files):
    report = audit_native_archives(**native_files)
    summary = report["summary"]
    assert summary["n_expected_origins"] == summary["n_origins"] == 2
    assert summary["missing_target_months"] == []
    assert summary["complete_forecast_matrices"] == 1
    assert summary["complete_historical_return_windows"] == 2
    assert summary["complete_origin_coverage"] == 1
    assert summary["missing_pair_cells"] == 1
    january, february = report["monthly_origin_coverage"]
    assert january["capitalizations_checked"] is True
    assert january["largest_normalized_cap_weight"] == pytest.approx(0.5)
    assert february["missing_pair_ids"] == [["2", "3"]]
    assert len(report["source_sha256"]) == 5


def test_native_file_audit_reports_absent_target_months(native_files):
    path = next(native_files["predictions"].glob("year=*/*.parquet"))
    frame = pd.read_parquet(path)
    frame.loc[frame.target_month == "2020-01-31"].to_parquet(path, index=False)
    report = audit_native_archives(**native_files)
    assert report["summary"]["missing_target_months"] == ["2020-02"]
    assert report["summary"]["n_expected_origins"] == 2
    assert report["summary"]["n_origins"] == 1


def test_native_file_audit_explicitly_marks_missing_optional_caps(native_files):
    path = next(native_files["predictions"].glob("year=*/*.parquet"))
    pd.read_parquet(path).drop(columns=["cap_i", "cap_j"]).to_parquet(path, index=False)
    report = audit_native_archives(**native_files)
    assert all(not row["capitalizations_checked"] for row in report["monthly_origin_coverage"])


def test_native_file_audit_ignores_returns_after_last_forecast_origin(native_files):
    original = audit_native_archives(**native_files)
    path = native_files["crsp_dir"] / "crsp_dsf_v2_2020.parquet"
    daily = pd.read_parquet(path)
    daily.loc[daily.dlycaldt >= "2020-02-01", "dlyret"] = np.nan
    daily.to_parquet(path, index=False)
    changed = audit_native_archives(**native_files)
    assert original["monthly_origin_coverage"] == changed["monthly_origin_coverage"]
    assert original["summary"] == changed["summary"]

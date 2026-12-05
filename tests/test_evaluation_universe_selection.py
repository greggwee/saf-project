"""Origin membership diagnostics remain descriptive and outcome independent."""

import pandas as pd
import pytest

from saf.evaluation.universe_selection import (
    audit_forecast_selection,
    compare_origin_membership,
)


def selection_fixture():
    frame = pd.DataFrame(
        {
            "month": pd.Timestamp("2023-02-28"),
            "target_month": pd.Timestamp("2023-03-31"),
            "i": [1],
            "j": [2],
            "target": [0.5],
        }
    )
    segments = pd.DataFrame(
        {
            "permno": [1, 2, 3, 4],
            "crsp_tradingsymbol": ["ONE", "TWO", "BANK", "GOOGL"],
            "valid_from": pd.Timestamp("2000-01-01"),
            "valid_to": pd.Timestamp("2030-01-01"),
            "member_from": pd.Timestamp("2000-01-01"),
            "member_to": [
                pd.Timestamp("2030-01-01"),
                pd.Timestamp("2030-01-01"),
                pd.Timestamp("2023-03-13"),
                pd.Timestamp("2030-01-01"),
            ],
        }
    )
    delists = pd.DataFrame(
        {
            "permno": [3],
            "delistingdt": [pd.Timestamp("2023-03-10")],
            "delactiontype": ["GDR"],
        }
    )
    return frame, segments, delists


def test_origin_membership_uses_repository_exclusions_and_flags_future_events_only():
    frame, segments, delists = selection_fixture()
    before = frame.copy()
    summary, exceptions = compare_origin_membership(frame, segments, delists)
    assert summary["forecast_names"] == 2
    assert summary["eligible_origin_names"] == 3
    assert summary["missing_origin_names"] == 1
    assert summary["extra_origin_names"] == 0
    assert summary["missing_names_with_target_delisting"] == 1
    assert exceptions.stock.tolist() == ["3"]
    assert exceptions.iloc[0].membership_ends_during_target
    assert exceptions.iloc[0].diagnostic_only
    pd.testing.assert_frame_equal(frame, before)
    changed, _ = compare_origin_membership(frame.assign(target=-99), segments, delists)
    assert changed == summary


def test_future_delisting_change_cannot_change_origin_or_forecast_counts():
    frame, segments, delists = selection_fixture()
    original, _ = compare_origin_membership(frame, segments, delists)
    changed, _ = compare_origin_membership(
        frame, segments, delists.assign(delistingdt=pd.Timestamp("2024-03-10"))
    )
    for column in [
        "forecast_names",
        "eligible_origin_names",
        "missing_origin_names",
        "extra_origin_names",
    ]:
        assert original[column] == changed[column]
    assert changed["missing_names_with_target_delisting"] == 0


def test_extra_stock_and_missing_pair_are_reported_without_repair():
    frame, segments, delists = selection_fixture()
    frame = pd.concat([frame, frame.assign(i=1, j=5)], ignore_index=True)
    summary, exceptions = compare_origin_membership(frame, segments, delists)
    assert summary["forecast_names"] == 3
    assert summary["observed_unique_pairs"] == 2
    assert summary["missing_pair_cells"] == 1
    assert summary["extra_origin_names"] == 1
    assert set(exceptions.stock) == {"3", "5"}


def test_archive_audit_reads_only_identity_columns_and_hashes_sources(tmp_path):
    frame, segments, delists = selection_fixture()
    folder = tmp_path / "year=2023"
    folder.mkdir()
    frame.drop(columns="target").to_parquet(folder / "part.parquet", index=False)
    reference = tmp_path / "members.csv"
    segments.to_csv(reference, index=False)
    event_path = tmp_path / "delists.parquet"
    delists.to_parquet(event_path, index=False)
    result = audit_forecast_selection(tmp_path, reference, event_path)
    assert result["universe_selection_summary"]["missing_origin_member_months"] == 1
    assert len(result["universe_selection_summary"]["reference_sha256"]) == 64
    assert result["universe_selection_monthly"].target_month.astype(str).tolist() == [
        "2023-03"
    ]


def test_mixed_origin_rejected():
    frame, segments, delists = selection_fixture()
    with pytest.raises(ValueError, match="exactly one"):
        compare_origin_membership(
            pd.concat([frame, frame.assign(month=pd.Timestamp("2023-01-31"))]),
            segments,
            delists,
        )

"""Future outcomes may change label/score availability, never origin rows or HMM membership."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from saf.characteristics import RANKED
from saf.grid import nyse_sessions
from saf.model_inputs import (
    calendar_label_table,
    origin_universe,
    pair_eligibility,
    pair_frame,
    universe_eligibility,
    validate_origin_universe,
    write_origin_feature_completion,
)
from saf.origin_rebuild import rebuild_origin_features
from saf.pairs import COLUMNS, TARGET, pair_table
from saf.realized import DailyBlock, daily_block
from tests.test_model_inputs import toy_chars, toy_pairs
from tests.test_realized import synthetic_month

ROOT = Path(__file__).resolve().parents[1]


def run_inputs(source, out, *, end="2024-07", check=True):
    return subprocess.run([sys.executable, str(ROOT / "data/scripts/build_model_inputs.py"),
                           "--features", str(source), "--out", str(out), "--start", "2024-07", "--end", end],
                          cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, check=check,
                          capture_output=True, text=True)


def input_source(path, *, target_missing=False, future_present=True):
    (path / "daily").mkdir(parents=True)
    for month in ["2024-07", *(["2024-08"] if future_present else [])]:
        daily_block(synthetic_month(month), month).save(path / "daily" / f"{month}.npz")
    p, _ = toy_pairs("2024-07")
    if target_missing:
        p[TARGET] = np.nan
    p.to_parquet(path / "pairs_2024-07.parquet")
    toy_chars().to_parquet(path / "chars_2024-07.parquet")
    # Only three prior members: July's HMM must not use July's later four-name membership.
    origin_universe("2024-06", [10, 20, 30], [9., 2., 1.]).to_parquet(path / "origin_universe_2024-06.parquet")
    origin_universe("2024-07", [10, 20, 30, 40], [1., 2., 3., 4.]).to_parquet(path / "origin_universe_2024-07.parquet")
    write_origin_feature_completion(path, ["2024-07"], builder="synthetic_test_fixture")
    return path


def test_all_target_values_leave_origin_pairs_features_and_weights_unchanged():
    p, mats = toy_pairs()
    mats[TARGET][:] = np.nan
    q = pair_table("2019-03", np.array([10, 20, 30, 40]), mats, np.array([10, 10, 20, 0]),
                   np.arange(1., 5.), np.full(4, 500), np.full((4, 4), 20))
    pd.testing.assert_frame_equal(p.drop(columns=TARGET), q.drop(columns=TARGET))
    assert len(q) == 6 and q[TARGET].isna().all()
    a, b = pair_frame(p, toy_chars()), pair_frame(q, toy_chars())
    b.loc[0, "target"] = np.inf
    pd.testing.assert_frame_equal(pair_eligibility(a), pair_eligibility(b))


def test_incomplete_origin_history_and_caps_preserve_full_stock_membership():
    p, _ = toy_pairs()
    frame = pair_frame(p, toy_chars())
    frame.loc[(frame.i == 40) | (frame.j == 40), "RC_m"] = np.nan   # new listing
    frame.loc[(frame.i == 30) | (frame.j == 30), "cap_i"] = np.nan
    eligibility = pair_eligibility(frame)
    u = universe_eligibility(origin_universe("2019-03", [10, 20, 30, 40], [1., 2., 3., 4.]), eligibility)
    assert len(u) == 4 and u.origin_member.all()
    assert not u.set_index("permno").loc[40, "feature_eligible"]
    assert eligibility.loc[(eligibility.i == 40) | (eligibility.j == 40), "feature_eligibility_reason"].str.contains("missing_origin_features").all()
    assert len(eligibility) == 6 and eligibility.feature_eligible.sum() == 1


def test_legacy_target_filtered_pairs_fail_closed():
    pairs, _ = toy_pairs()
    u = origin_universe("2019-03", [10, 20, 30, 40], [1., 2., 3., 4.])
    validate_origin_universe(u, "2019-03", pairs)
    with pytest.raises(ValueError, match="not all origin-member pairs"):
        validate_origin_universe(u, "2019-03", pairs.iloc[1:])
    with pytest.raises(ValueError, match="missing independent origin universe"):
        validate_origin_universe(None, "2019-03", pairs)
    wrong = pairs.copy()
    wrong.loc[0, "mcap_i"] = 100.
    with pytest.raises(ValueError, match="capitalization differs"):
        validate_origin_universe(u, "2019-03", wrong)


def test_planned_label_interval_does_not_need_future_observations():
    labels = calendar_label_table(["2025-01", "2025-02"])
    for row in labels.itertuples():
        dates = nyse_sessions(str(row.target_month.to_period("M"))).index
        assert row.label_start == dates[0] and row.label_end == dates[-1] and row.n_days == len(dates)


def test_model_input_build_targets_do_not_select_rows_or_hmm_universe(tmp_path):
    a = input_source(tmp_path / "a")
    b = input_source(tmp_path / "b", target_missing=True, future_present=False)
    out_a, out_b = tmp_path / "out_a", tmp_path / "out_b"
    run_inputs(a, out_a)
    run_inputs(b, out_b)
    fa, fb = out_a / "features", out_b / "features"
    pa = pd.read_parquet(fa / "pairs/year=2024/part.parquet")
    pb = pd.read_parquet(fb / "pairs/year=2024/part.parquet")
    pd.testing.assert_frame_equal(pa.drop(columns="target"), pb.drop(columns="target"))
    assert len(pb) == 6 and pb.target.isna().all()
    for name in ["origin_universe.parquet", "pair_eligibility/year=2024/part.parquet", "labels.parquet"]:
        pd.testing.assert_frame_equal(pd.read_parquet(fa / name), pd.read_parquet(fb / name))
    ma, mb = pd.read_parquet(fa / "market_daily.parquet"), pd.read_parquet(fb / "market_daily.parquet")
    ma = ma.loc[ma.date.dt.month == 7].reset_index(drop=True)
    pd.testing.assert_frame_equal(ma, mb)
    assert ma.n_origin_members.eq(3).all() and ma.n_stocks.eq(3).all()
    assert ma.universe_asof_month.eq(pd.Timestamp("2024-06-30")).all()
    counts = pd.read_csv(fb / "dropped_rows.csv").iloc[0]
    assert counts.model_rows == 6 and counts.labeled_model_rows == 0 and counts.unlabeled_model_rows == 6
    assert not counts.target_used_for_row_selection
    manifest = json.loads((fb / "origin_coverage.json").read_text())
    assert manifest["build_status"] == "complete" and not manifest["target_used_for_row_selection"]


def test_model_input_build_has_no_current_membership_fallback_or_stale_overwrite(tmp_path):
    source = input_source(tmp_path / "source")
    (source / "origin_universe_2024-06.parquet").unlink()
    out = tmp_path / "out"
    result = run_inputs(source, out, check=False)
    assert result.returncode != 0 and "no pair-derived fallback" in result.stderr
    assert not (out / "features/columns.json").exists()
    origin_universe("2024-06", [10, 20, 30], [9., 2., 1.]).to_parquet(source / "origin_universe_2024-06.parquet")
    write_origin_feature_completion(source, ["2024-07"], builder="synthetic_test_fixture")
    run_inputs(source, out)
    result = run_inputs(source, out, check=False)
    assert result.returncode != 0 and "not empty" in result.stderr


def test_model_input_build_rejects_partial_or_changed_origin_sources(tmp_path):
    source = input_source(tmp_path / "source")
    marker = source / "origin_features_complete.json"
    saved = marker.read_text()
    marker.unlink()
    result = run_inputs(source, tmp_path / "partial", check=False)
    assert result.returncode != 0 and "Missing completed origin-feature manifest" in result.stderr
    assert not (tmp_path / "partial/features/columns.json").exists()
    marker.write_text(saved)
    pairs = pd.read_parquet(source / "pairs_2024-07.parquet")
    pairs.loc[0, TARGET] = np.nan
    pairs.to_parquet(source / "pairs_2024-07.parquet")
    result = run_inputs(source, tmp_path / "changed", check=False)
    assert result.returncode != 0 and "hash missing/mismatched" in result.stderr
    assert not (tmp_path / "changed/features/columns.json").exists()


def rebuild_fixture(path):
    (path / "daily").mkdir(parents=True)
    for month in ["2024-06", "2024-07", "2024-08"]:
        block = daily_block(synthetic_month(month), month)
        if month == "2024-08":
            # A target-month halt leaves <15 valid days for stock 10. Its origin rows must survive.
            block.kept[5:, 0] = False
            block.R[block.ptr[5]:, 0] = 0.
        block.save(path / "daily" / f"{month}.npz")
    for month in ["2024-06", "2024-07"]:
        chars = toy_chars()
        chars["sector"] = [10, 10, 20, 20]
        for feature in RANKED:
            if feature not in chars:
                chars[feature] = np.linspace(-1., 1., 4)
        chars.to_parquet(path / f"chars_{month}.parquet")
    seg = pd.DataFrame({"permno": [10, 20, 30, 40], "crsp_tradingsymbol": ["A", "B", "C", "D"],
                        "valid_from": "2020-01-01", "valid_to": "2030-12-31",
                        "member_from": "2020-01-01", "member_to": "2030-12-31"})
    seg.to_csv(path / "segments.csv", index=False)
    return path


def test_rebuild_target_halt_and_unknown_future_change_only_labels(tmp_path):
    source = rebuild_fixture(tmp_path / "source")
    first = tmp_path / "first"
    a = rebuild_origin_features(source, first, "2024-07", segments_path=source / "segments.csv")
    p = pd.read_parquet(first / "pairs_2024-07.parquet")
    assert list(p.columns) == COLUMNS and len(p) == 6
    assert p.loc[(p.permno_i == 10) | (p.permno_j == 10), TARGET].isna().all()
    (source / "daily/2024-08.npz").unlink()
    second = tmp_path / "second"
    b = rebuild_origin_features(source, second, "2024-07", segments_path=source / "segments.csv")
    q = pd.read_parquet(second / "pairs_2024-07.parquet")
    pd.testing.assert_frame_equal(p.drop(columns=TARGET), q.drop(columns=TARGET))
    assert q[TARGET].isna().all() and a["origin_month_counts"][0]["n_pairs"] == b["origin_month_counts"][0]["n_pairs"]
    assert b["build_status"] == "complete" and not b["target_used_for_row_selection"]
    with pytest.raises(ValueError, match="must be empty"):
        rebuild_origin_features(source, second, "2024-07", segments_path=source / "segments.csv")


def test_rebuild_refuses_missing_origin_members_and_internal_daily_gaps(tmp_path):
    source = rebuild_fixture(tmp_path / "source")
    chars = pd.read_parquet(source / "chars_2024-07.parquet")
    chars.iloc[1:].to_parquet(source / "chars_2024-07.parquet")
    with pytest.raises(ValueError, match="complete independent PIT membership"):
        rebuild_origin_features(source, tmp_path / "out", "2024-07", segments_path=source / "segments.csv")
    chars.to_parquet(source / "chars_2024-07.parquet")
    (source / "daily/2024-07.npz").unlink()
    with pytest.raises(ValueError, match="missing origin/past daily blocks"):
        rebuild_origin_features(source, tmp_path / "out2", "2024-07", segments_path=source / "segments.csv")


def truncate_block(path):
    block = DailyBlock.load(path)
    block.dates, block.kept = block.dates[:-1], block.kept[:-1]
    block.ptr = block.ptr[:-1]
    block.R = block.R[:block.ptr[-1]]
    block.save(path)


def test_truncated_past_fails_but_truncated_future_does_not_choose_origin_rows(tmp_path):
    source = rebuild_fixture(tmp_path / "source")
    first = tmp_path / "first"
    rebuild_origin_features(source, first, "2024-07", segments_path=source / "segments.csv")
    truncate_block(source / "daily/2024-08.npz")
    second = tmp_path / "second"
    result = rebuild_origin_features(source, second, "2024-07", segments_path=source / "segments.csv")
    p, q = pd.read_parquet(first / "pairs_2024-07.parquet"), pd.read_parquet(second / "pairs_2024-07.parquet")
    pd.testing.assert_frame_equal(p.drop(columns=TARGET), q.drop(columns=TARGET))
    assert q[TARGET].isna().all()
    assert result["origin_month_counts"][0]["target_block_status"] == "invalid_future_container_labels_unavailable"
    truncate_block(source / "daily/2024-07.npz")
    with pytest.raises(ValueError, match="full planned NYSE calendar"):
        rebuild_origin_features(source, tmp_path / "invalid_past", "2024-07", segments_path=source / "segments.csv")
    assert not (tmp_path / "invalid_past/origin_features_complete.json").exists()

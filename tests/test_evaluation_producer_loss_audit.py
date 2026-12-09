"""Synthetic producer aggregates retain timing, normalization and support caveats."""

from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.producer_loss_audit import audit_producer_losses


@pytest.fixture
def producer_example(tmp_path):
    rng = np.random.default_rng(65)
    target = pd.period_range("2019-01", periods=24, freq="M")
    counts = rng.integers(10, 90, len(target))
    primary = rng.uniform(0.01, 0.04, len(target))
    producer = pd.DataFrame(
        {
            "t": (target - 1).to_timestamp("M"),
            "corrlib": 2 * counts * primary,
            "HAR": 2 * counts * primary * 1.2,
            "blt_lasso": 2 * counts * primary * 0.99,
            "persistence": 2 * counts * primary * 1.5,
            "other_component": 2 * counts * primary * 1.1,
        }
    )
    native = pd.DataFrame(
        {
            "model": "corrlib",
            "asof_month": target - 1,
            "target_month": target,
            "n_pairs": counts,
            "mse": primary,
        }
    )
    producer.to_csv(tmp_path / "monthly_loss.csv", index=False)
    report = pd.DataFrame(
        [
            {
                "model": model,
                "period": "full",
                "R2_EW": 1 - producer[model].sum() / producer.HAR.sum(),
            }
            for model in producer.columns
            if model not in {"t", "HAR"}
        ]
    )
    report.to_csv(tmp_path / "oos.csv", index=False)
    return tmp_path, native, producer, report


def test_factor_two_native_reconciliation_and_every_model_reported(producer_example):
    path, native, producer, _ = producer_example
    result = audit_producer_losses(path, native, repetitions=100, block_months=3)
    tables, meta = result["tables"], result["metadata"]
    assert set(tables) == {
        "producer_monthly_normalized_loss",
        "producer_loss_summary",
        "producer_loss_intervals",
        "producer_loss_reconciliation",
        "producer_reported_r2_reconciliation",
    }
    summary = tables["producer_loss_summary"]
    assert len(summary) == 10
    assert set(summary.scope) == {"all_archive_months", "common_test"}
    assert set(summary.model) == set(producer.columns) - {"t"}
    full = summary.loc[summary.scope.eq("all_archive_months")].set_index("model")
    assert full.loc["corrlib", "mse_using_native_pair_count"] == pytest.approx(
        native.mse.mean()
    )
    assert full.loc["corrlib", "rmse_using_native_pair_count"] == pytest.approx(
        np.sqrt(native.mse.mean())
    )
    assert full.loc["HAR", "mse_using_native_pair_count"] == pytest.approx(
        native.mse.mean() * 1.2
    )
    assert tables["producer_loss_reconciliation"].passed.all()
    assert meta["primary_max_absolute_mse_error"] < 1e-15
    assert meta["n_history_months"] == 24 and meta["n_test_months"] == 12


def test_unknown_pair_support_is_not_certified_by_r2_arithmetic(producer_example):
    path, native, _, _ = producer_example
    result = audit_producer_losses(path, native, repetitions=100, block_months=3)
    assert result["metadata"]["pair_support_verified"] is False
    for name in [
        "producer_loss_summary",
        "producer_loss_intervals",
        "producer_monthly_normalized_loss",
        "producer_reported_r2_reconciliation",
    ]:
        assert not result["tables"][name].pair_support_verified.any()
    r2 = result["tables"]["producer_reported_r2_reconciliation"]
    assert r2.loc[r2.model.ne("HAR"), "arithmetic_reconciled"].all()
    assert r2.loc[r2.model.ne("HAR"), "absolute_r2_error"].max() < 1e-15
    assert any(
        "No pair forecasts or matrices" in item
        for item in result["metadata"]["limitations"]
    )


def test_intervals_have_consistent_direction_and_do_not_become_pair_proof(
    producer_example,
):
    path, native, _, _ = producer_example
    intervals = audit_producer_losses(path, native, repetitions=100, block_months=3)[
        "tables"
    ]["producer_loss_intervals"].set_index("benchmark")
    assert len(intervals) == 3
    assert intervals.loc["HAR", "mean_normalized_loss_difference"] < 0
    assert intervals.loc["blt_lasso", "mean_normalized_loss_difference"] > 0
    assert intervals.loc["persistence", "ci_95_high"] < 0
    assert not intervals.pair_support_verified.any()


def test_source_fingerprints_and_optional_missing_oos(producer_example):
    path, native, _, _ = producer_example
    result = audit_producer_losses(path, native, repetitions=100, block_months=3)
    assert (
        result["metadata"]["source_sha256"]["monthly_loss.csv"]
        == sha256((path / "monthly_loss.csv").read_bytes()).hexdigest()
    )
    (path / "oos.csv").unlink()
    result = audit_producer_losses(path, native, repetitions=100, block_months=3)
    assert not result["tables"][
        "producer_reported_r2_reconciliation"
    ].arithmetic_reconciled.any()
    assert set(result["metadata"]["source_sha256"]) == {"monthly_loss.csv"}


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_wrong_frobenius_pair_factor_is_rejected(producer_example, factor):
    path, native, producer, _ = producer_example
    producer["corrlib"] *= factor
    producer.to_csv(path / "monthly_loss.csv", index=False)
    with pytest.raises(ValueError, match="reconcile"):
        audit_producer_losses(path, native, repetitions=100, block_months=3)


@pytest.mark.parametrize(
    "defect,match",
    [
        ("wrong_timing", "ALL native"),
        ("duplicate_month", "unique"),
        ("missing_month", "ALL native"),
        ("invalid_loss", "finite nonnegative"),
        ("native_count", "positive integers"),
        ("missing_model", "available producer"),
        ("r2_mismatch", "pooled R2"),
        ("r2_nonfinite", "must be finite"),
    ],
)
def test_bad_timing_counts_models_or_report_do_not_silently_pass(
    producer_example, defect, match
):
    path, native, producer, report = producer_example
    if defect == "wrong_timing":
        producer["t"] = (pd.PeriodIndex(producer.t, freq="M") + 1).to_timestamp("M")
    elif defect == "duplicate_month":
        producer = pd.concat([producer, producer.iloc[[0]]], ignore_index=True)
    elif defect == "missing_month":
        producer = producer.drop(index=1)
    elif defect == "invalid_loss":
        producer.loc[0, "HAR"] = np.nan
    elif defect == "native_count":
        native["n_pairs"] = native.n_pairs.astype(float)
        native.loc[0, "n_pairs"] = 2.5
    elif defect == "missing_model":
        producer = producer.drop(columns="blt_lasso")
    elif defect == "r2_mismatch":
        report.loc[0, "R2_EW"] += 0.1
    else:
        report.loc[0, "R2_EW"] = np.nan
    producer.to_csv(path / "monthly_loss.csv", index=False)
    report.to_csv(path / "oos.csv", index=False)
    with pytest.raises(ValueError, match=match):
        audit_producer_losses(path, native, repetitions=100, block_months=3)

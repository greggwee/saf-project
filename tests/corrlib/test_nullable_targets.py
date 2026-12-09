"""Origin-row eligibility must not depend on the next month's realized label."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from saf.corrlib.evaluation import write_corrforecast_predictions
from saf.corrlib.evaluation.metrics import monthly_loss, relative_r2
from saf.corrlib.inputs import (
    InputError,
    assess_windows,
    from_corrforecast,
    validate_inputs,
)
from saf.corrlib.search import GridSearch, RollingRunner, SearchSpace
from saf.corrlib.synthetic import make_synthetic, write_corrforecast_run


@pytest.fixture(scope="module")
def origin_panel():
    panel, _ = make_synthetic(n_assets=8, last_target="2015-06", seed=11)
    return panel


def _test_mask(panel):
    return panel.block_rows(panel.windows[0], "test", require_y=False)


def _space():
    return SearchSpace(regime=("off", "hmm2"), leg1=[], max_leaves=(1,),
                       min_leaf_pairs=(2,), lam_var=(0.0,), lam=(0.0,), rho=(0.5,),
                       link=("identity",), per_leaf=(False,), full_grid=True)


@pytest.mark.parametrize("saved_splits", [False, True])
def test_complete_unlabeled_test_block_is_forecast_eligible(origin_panel, tmp_path, saved_splits):
    p = origin_panel
    te = _test_mask(p)
    q = replace(p, y=p.y.where(~te))
    run = write_corrforecast_run(q, tmp_path / "run")
    if not saved_splits:
        (run / "forecasts" / "splits.json").unlink()
    loaded = from_corrforecast(run)
    assert loaded.X.index.equals(p.X.index)
    assert loaded.windows[0].usable
    assert loaded.windows[0].n_months == {"train": 48, "val": 12, "test": 6}
    assert loaded.windows[0].n_feature_months["test"] == 6
    assert loaded.windows[0].n_labeled_months["test"] == 0
    assert loaded.meta["n_test_rows_unlabeled"] == int(te.sum())
    assert loaded.block_rows(loaded.windows[0], "test", require_y=False).sum() == te.sum()
    assert not loaded.block_rows(loaded.windows[0], "test").any()
    validate_inputs(loaded)


def test_old_saved_test_label_flag_does_not_suppress_origin_forecasts(origin_panel, tmp_path):
    p = origin_panel
    run = write_corrforecast_run(replace(p, y=p.y.where(~_test_mask(p))), tmp_path / "run")
    path = run / "forecasts" / "splits.json"
    data = json.loads(path.read_text())
    data["windows"][0].update(usable=False, reason="test n_months 0 < 6")
    data["windows"][0]["test"]["n_months"] = 0
    path.write_text(json.dumps(data))
    loaded = from_corrforecast(run)
    assert loaded.windows[0].usable
    assert loaded.windows[0].n_months["test"] == 6


@pytest.mark.parametrize("block", ["train", "val"])
def test_saved_split_claims_cannot_bypass_missing_fitting_labels(origin_panel, tmp_path, block):
    p = origin_panel
    w = p.windows[0]
    # Remove enough training labels to violate the minimum, or one validation month.
    months = w.months(block)[:13] if block == "train" else w.months(block)[:1]
    y = p.y.where(~p.rows(months, require_y=False))
    run = write_corrforecast_run(replace(p, y=y), tmp_path / "run")
    with pytest.raises(InputError, match="no usable window"):
        from_corrforecast(run)
    with pytest.raises(InputError, match="actual panel availability"):
        validate_inputs(replace(p, y=y))


def test_missing_origin_feature_month_is_not_invented(origin_panel, tmp_path):
    p = origin_panel
    keep = ~p.rows(p.windows[0].months("test")[-1:], require_y=False)
    q = replace(p, X=p.X[keep], y=p.y[keep], Z=p.Z[keep], caps=p.caps[keep])
    run = write_corrforecast_run(q, tmp_path / "run")
    with pytest.raises(InputError, match="no usable window"):
        from_corrforecast(run)


def test_automatic_latest_partial_feature_block_is_explicitly_unsupported(origin_panel, tmp_path):
    p = origin_panel
    keep = ~p.rows(p.windows[0].months("test")[-3:], require_y=False)
    q = replace(p, X=p.X[keep], y=p.y[keep], Z=p.Z[keep], caps=p.caps[keep])
    run = write_corrforecast_run(q, tmp_path / "run")
    (run / "forecasts" / "splits.json").unlink()
    with pytest.raises(InputError, match="latest partial test blocks are unsupported"):
        from_corrforecast(run)


def test_nonfinite_origin_features_are_rejected_even_without_target(origin_panel, tmp_path):
    p = origin_panel
    X = p.X.copy()
    X.iloc[np.flatnonzero(_test_mask(p))[0], 0] = np.nan
    run = write_corrforecast_run(replace(p, X=X, y=p.y.where(~_test_mask(p))), tmp_path / "run")
    with pytest.raises(InputError, match="X contains NaN or inf"):
        from_corrforecast(run)


@pytest.mark.parametrize("replacement", [np.nan, 0.9, -0.8])
def test_future_labels_do_not_change_train_selection_hmm_or_forecasts(
        origin_panel, tmp_path, replacement):
    p = origin_panel
    te = _test_mask(p)
    changed = p.y.copy()
    changed.loc[te] = replacement
    a = from_corrforecast(write_corrforecast_run(p, tmp_path / "known"))
    b = from_corrforecast(write_corrforecast_run(replace(p, y=changed), tmp_path / "changed"))
    ga, gb = GridSearch(a, a.windows[0], _space()), GridSearch(b, b.windows[0], _space())
    np.testing.assert_array_equal(ga.tr, gb.tr)
    np.testing.assert_array_equal(ga.va, gb.va)
    np.testing.assert_array_equal(ga.te, gb.te)
    ra, rb = ga.run(), gb.run()
    assert ra.selected == rb.selected
    pd.testing.assert_frame_equal(ra.table.drop(columns="seconds"), rb.table.drop(columns="seconds"))
    for regime in ("off", "hmm2"):
        ca, cb = ga.context(ra.selected.with_(regime=regime)), gb.context(rb.selected.with_(regime=regime))
        if ca.table is not None:
            pd.testing.assert_frame_equal(ca.table, cb.table)
        if ca.model is not None:
            assert ca.model.params_ == cb.model.params_
    pa, pb = ga.forecast(ra.selected), gb.forecast(rb.selected)
    pd.testing.assert_series_equal(pa, pb)
    assert pa.index.equals(a.X[te].index)


def test_unknown_labels_retained_in_export_and_only_removed_for_scoring(origin_panel, tmp_path):
    p = origin_panel
    te = _test_mask(p)
    y = p.y.copy()
    unknown = np.flatnonzero(te)[::3]
    y.iloc[unknown] = np.nan
    q = replace(p, y=y)
    runner = RollingRunner(q, _space()).run()
    preds = runner.predictions()
    expected = q.X[te].index
    assert preds.index.equals(expected)
    report = runner.evaluate()
    assert report["n_test_forecast_rows"] == int(te.sum())
    assert report["n_test_unlabeled_rows"] == len(unknown)
    assert report["n_test_scored_rows"] == int(te.sum()) - len(unknown)
    assert np.isfinite(preds.to_numpy()).all()
    files = write_corrforecast_predictions(tmp_path / "out", preds, q.y, q.windows, caps=q.caps)
    exported = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
    assert len(exported) == len(preds)
    assert int((~exported["has_target"]).sum()) == len(unknown)
    assert exported.loc[~exported["has_target"], "target"].isna().all()
    assert np.isfinite(exported["corrlib"]).all()
    assert any("excluded only from realized-label scoring" in n for n in report["notes"])


def test_no_realized_labels_produces_forecasts_and_no_claimed_oos_test(origin_panel):
    p = origin_panel
    q = replace(p, y=p.y.where(~_test_mask(p)))
    runner = RollingRunner(q, _space()).run()
    report = runner.evaluate()
    assert len(runner.predictions()) == int(_test_mask(p).sum())
    assert report["n_test_scored_rows"] == report["n_test_months"] == 0
    assert report["oos"]["DM_p"].isna().all()
    assert report["oos"]["R2_EW"].isna().all()
    assert report["oos"]["T"].eq(0).all()


def test_fitting_rows_and_window_counts_use_finite_labels(origin_panel):
    p = origin_panel
    y = p.y.copy()
    tr = p.block_rows(p.windows[0], "train", require_y=False)
    positions = np.flatnonzero(tr)[::7]
    y.iloc[positions] = np.inf
    q = replace(p, y=y)
    assessed = assess_windows(q.windows, q.target, q.has_y, q.label_intervals, q.config)
    assert assessed[0].usable
    gs = GridSearch(q, assessed[0], _space())
    assert np.isfinite(q.y[gs.tr]).all()
    assert int(gs.tr.sum()) == int(tr.sum()) - len(positions)


@pytest.mark.parametrize("invalid", [np.inf, -np.inf, 1.1, -1.1])
def test_invalid_observed_targets_fail_release_validation(origin_panel, tmp_path, invalid):
    p = origin_panel
    y = p.y.copy()
    y.iloc[np.flatnonzero(_test_mask(p))[0]] = invalid
    run = write_corrforecast_run(replace(p, y=y), tmp_path / "run")
    with pytest.raises(InputError, match="inf|correlations must lie"):
        from_corrforecast(run)


def test_missing_hmm_origin_month_is_not_silently_carried_forward(origin_panel, tmp_path):
    p = origin_panel
    missing = p.windows[0].test[1] - 1
    M = p.M[p.M.index.to_period("M") != missing]
    run = write_corrforecast_run(replace(p, M=M), tmp_path / "run")
    with pytest.raises(InputError, match="does not cover every origin month"):
        from_corrforecast(run)


def test_accuracy_metrics_ignore_all_nonfinite_labels(origin_panel):
    p = origin_panel
    y = p.y.iloc[:4].copy()
    pred = pd.Series([0.2, 0.3, 0.4, 0.5], index=y.index)
    y.iloc[1:3] = [np.nan, np.inf]
    keep = np.isfinite(y)
    pd.testing.assert_series_equal(monthly_loss(pred, y), monthly_loss(pred[keep], y[keep]))
    assert relative_r2(pred, pred + 0.1, y) == pytest.approx(
        relative_r2(pred[keep], (pred + 0.1)[keep], y[keep]))

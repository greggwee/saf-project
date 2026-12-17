"""Milestone 1: assembly, metrics, HAR parity, prediction export."""
import time

import numpy as np
import pandas as pd
import pytest

from saf.corrlib.assembly import nearest_correlation, project_predictions, to_matrix
from saf.corrlib.evaluation import (cross_stock_dm, relative_r2, value_weights,
                                write_corrforecast_predictions)
from saf.corrlib.models import HARModel
from saf.corrlib.synthetic import write_corrforecast_run


def _rows(p, w, block):
    m = p.block_rows(w, block)
    return p.X[m], p.y[m]


def test_assembly_valid_and_fast():
    rng = np.random.default_rng(0)
    n = 500
    iu = np.triu_indices(n, 1)
    vals = np.clip(0.3 + 0.4 * rng.normal(size=len(iu[0])), -1, 1)     # far from PSD
    idx = pd.MultiIndex.from_arrays([iu[0], iu[1]], names=["i", "j"])
    _, A = to_matrix(pd.Series(vals, index=idx))
    assert np.allclose(A, A.T) and np.all(np.diag(A) == 1) and np.abs(A).max() <= 1
    t0 = time.perf_counter()
    C = nearest_correlation(A, 1e-6)
    elapsed = time.perf_counter() - t0
    assert np.allclose(C, C.T, atol=1e-12)
    assert np.allclose(np.diag(C), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(C)[0] >= 1e-6 * (1 - 1e-9)
    assert elapsed < 2.0, f"projection took {elapsed:.2f}s"


def test_assembly_chunks_and_missing_pairs(synth):
    p, _ = synth
    w = p.windows[0]
    X, y = _rows(p, w, "test")
    pred = HARModel().fit(*_rows(p, w, "train")).predict(X)
    a = project_predictions(pred, chunk_months=1)
    b = project_predictions(pred, chunk_months=100)
    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())
    one = pred.xs(pred.index[0][0], level="t", drop_level=False).iloc[5:]      # unbalanced month
    proj = project_predictions(one)
    assert proj.notna().all()


def test_har_parity_with_corrforecast(synth):
    est = pytest.importorskip("corrforecast.models.estimators")
    p, _ = synth
    w = p.windows[0]
    m = p.block_rows(w, "train") | p.block_rows(w, "val")
    te = p.block_rows(w, "test")
    har = HARModel().fit(p.X[m], p.y[m])
    ours = har.predict(p.X[te]).to_numpy()
    cols = ["RC_d", "RC_w", "RC_m"]
    ref = est.make_model("ols").fit(p.X[m][cols].to_numpy(), p.y[m].to_numpy())
    theirs = np.clip(ref.predict(p.X[te][cols].to_numpy()), -1, 1)
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-10)


def test_metric(synth):
    p, _ = synth
    w = p.windows[0]
    X, y = _rows(p, w, "test")
    har = project_predictions(HARModel().fit(*_rows(p, w, "train")).predict(X))
    assert relative_r2(har, har, y) == 0.0
    noisy = project_predictions((har + 0.05 * np.sin(np.arange(len(har)))).clip(-1, 1))
    ours = relative_r2(noisy, har, y)
    met = pytest.importorskip("corrforecast.evaluation.metrics")
    assert ours == pytest.approx(met.r2_oos(y.to_numpy(), noisy.to_numpy(), har.to_numpy()), abs=1e-12)
    caps = p.caps[p.block_rows(w, "test")]
    df = pd.DataFrame({"month": X.index.get_level_values("t"), "i": X.index.get_level_values("i"),
                       "j": X.index.get_level_values("j"), "cap_i": caps["cap_i"].to_numpy(),
                       "cap_j": caps["cap_j"].to_numpy(), "target": y.to_numpy(),
                       "a": noisy.to_numpy(), "b": har.to_numpy()})
    vw = value_weights(caps)
    np.testing.assert_allclose(vw.to_numpy(), met.value_weights(df).to_numpy(), atol=1e-15)
    assert relative_r2(noisy, har, y, vw) == pytest.approx(
        met.r2_oos(y.to_numpy(), noisy.to_numpy(), har.to_numpy(), vw.to_numpy()), abs=1e-12)
    assert cross_stock_dm(noisy, har, y) == pytest.approx(met.dm_test(df, "a", "b"), rel=1e-10)


def test_prediction_export(synth, tmp_path):
    p, _ = synth
    run = write_corrforecast_run(p, tmp_path / "cf_run")
    before = sorted((q, q.stat().st_mtime_ns) for q in run.rglob("*"))
    out = tmp_path / "artifacts" / "corrlib" / "synthetic"
    preds, ys = [], []
    for w in p.usable_windows()[:3]:
        X, y = _rows(p, w, "test")
        har = HARModel().fit(*_rows(p, w, "train")).predict(X)
        preds.append(pd.DataFrame({"corrlib": project_predictions(har)}))
        ys.append(y)
    preds, ys = pd.concat(preds), pd.concat(ys)
    files = write_corrforecast_predictions(out, preds, ys, p.usable_windows()[:3], caps=p.caps,
                                           forbidden=[run])
    assert {f.name for f in files} == {"part-2015-01.parquet", "part-2015-07.parquet", "part-2016-01.parquet"}
    with pytest.raises(ValueError, match="refusing"):
        write_corrforecast_predictions(run / "forecasts", preds, ys, p.usable_windows()[:3], forbidden=[run])
    assert sorted((q, q.stat().st_mtime_ns) for q in run.rglob("*")) == before   # run folder untouched
    rolling = pytest.importorskip("corrforecast.models.rolling")
    df = rolling.load_predictions(out)
    assert not df.duplicated(["month", "i", "j"]).any() and len(df) == len(preds)
    for w in p.usable_windows()[:3]:
        tm = pd.PeriodIndex(df.loc[df["window"] == w.window, "target_month"], freq="M")
        assert tm.min() >= w.test[0] and tm.max() <= w.test[1]
    # the checks corrforecast's `external` model type runs when it joins the column (§6)
    native = pd.DataFrame({"month": ys.index.get_level_values("t"), "i": ys.index.get_level_values("i"),
                           "j": ys.index.get_level_values("j"), "target": ys.to_numpy(np.float32)})
    joined = native.merge(df[["month", "i", "j", "target_month", "target", "corrlib"]],
                          on=["month", "i", "j"], how="left", suffixes=("", "_ext"))
    assert np.isfinite(joined["corrlib"]).all()
    assert (joined["target_month"] == (joined["month"] + pd.offsets.MonthEnd(1)).dt.normalize()).all()
    assert np.abs(joined["target"] - joined["target_ext"]).max() < 1e-6

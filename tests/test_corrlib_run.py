"""End to end: saf feature panel -> build_model_inputs.py -> corrlib (one window) -> evaluation.

Skipped when corrlib's dependencies (hmmlearn, lightgbm, ...) are not installed:
``pip install -e ".[model]"``.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.corrlib import prediction_files
from saf.model_inputs import origin_universe, write_origin_feature_completion
from saf.pairs import FEATURES, TARGET, pair_table
from saf.realized import daily_block
from tests.test_realized import synthetic_month

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("hmmlearn")
pytest.importorskip("lightgbm")
corrlib = pytest.importorskip("saf.corrlib")
sys.path.insert(0, str(ROOT / "analysis"))
import run_corrlib  # noqa: E402

FIRST, LAST = "2009-12", "2015-05"          # target months 2010-01 .. 2015-06: exactly one window


def fake_features(dirpath, unknown_test_targets=False):
    """features/ with daily blocks, pairs and chars for 4 stocks; the target follows RC_m."""
    rng = np.random.default_rng(0)
    (dirpath / "daily").mkdir(parents=True)
    months = [str(m) for m in pd.period_range(FIRST, pd.Period(LAST, freq="M") + 1, freq="M")]
    for k, m in enumerate(months):
        b = daily_block(synthetic_month(m, seed=k), m)
        b.save(dirpath / "daily" / f"{m}.npz")
        if m > LAST:
            continue
        N = len(b.permnos)
        origin_universe(m, b.permnos, np.arange(1.0, N + 1)).to_parquet(
            dirpath / f"origin_universe_{m}.parquet", index=False)
        if k == 0:
            prior = pd.Period(m, freq="M") - 1
            origin_universe(prior, b.permnos, np.arange(1.0, N + 1)).to_parquet(
                dirpath / f"origin_universe_{prior}.parquet", index=False)
        level = 0.3 + 0.2 * np.sin(k / 6)
        mats = {f: np.clip(level + rng.normal(0, 0.05, (N, N)), -1, 1) for f in FEATURES}
        mats[TARGET] = np.clip(0.8 * mats["RC_m"] + 0.06 + rng.normal(0, 0.02, (N, N)), -1, 1)
        if unknown_test_targets and m >= "2014-12":
            mats[TARGET][:] = np.nan
        pair_table(m, b.permnos, mats, np.array([10, 10, 20, 20]), np.arange(1.0, N + 1), np.full(N, 500),
                   np.full((N, N), 20)).to_parquet(dirpath / f"pairs_{m}.parquet")
        pd.DataFrame({"permno": b.permnos, "mcap": np.arange(1.0, N + 1), "beta": rng.normal(1, .2, N),
                      **{f"{c}_rank": rng.uniform(-1, 1, N) for c in ("size", "bm", "rev", "mom")}}
                     ).to_parquet(dirpath / f"chars_{m}.parquet")
    write_origin_feature_completion(dirpath, pd.period_range(FIRST, LAST, freq="M"),
                                    builder="synthetic integration fixture")


@pytest.mark.parametrize("unknown_test_targets", [False, True])
def test_features_to_corrlib_end_to_end(tmp_path, unknown_test_targets):
    fake_features(tmp_path / "features", unknown_test_targets)
    inputs, out = tmp_path / "model_inputs", tmp_path / "results"
    subprocess.run([sys.executable, str(ROOT / "data/scripts/build_model_inputs.py"),
                    "--features", str(tmp_path / "features"), "--out", str(inputs)],
                   check=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
    panel = corrlib.from_corrforecast(inputs)               # validate_inputs passes
    assert panel.X.shape[1] == 25 and {"same_sector", "beta_i", "cap_rank_j"} <= set(panel.Z.columns)
    assert [w.window for w in panel.usable_windows()] == [0]
    w = panel.usable_windows()[0]
    assert (str(w.train[0]), str(w.test[0]), str(w.test[1])) == ("2010-01", "2015-01", "2015-06")
    assert run_corrlib.usable_windows(inputs) == [0]

    path = run_corrlib.fit_window(inputs, 0, out, space="smoke")
    assert path.exists()
    rep = run_corrlib.evaluate(inputs, out, space="smoke")
    assert rep["n_test_months"] == (0 if unknown_test_targets else 6)
    assert rep["n_test_forecast_rows"] == 36
    assert rep["n_test_unlabeled_rows"] == (36 if unknown_test_targets else 0)
    assert {"corrlib"} <= set(rep["oos"]["model"])
    assert (out / "oos.csv").exists() and (out / "selection.csv").exists()
    assert any((out / "predictions").rglob("*.parquet"))
    exported = pd.read_parquet(prediction_files(out / "predictions")[0])
    assert {"corrlib", "HAR", "persistence", "sector_block"} <= set(exported.columns)
    assert exported.has_target.eq(not unknown_test_targets).all()
    assert len(exported) == 36
    assert (out / "predictions/input_provenance.json").is_file()

    # A small handoff is extracted from this actual saved WindowResult, not refit.
    from saf.evaluation.handoff import export_saved_forecasts

    ids = sorted(set(exported.i) | set(exported.j))[:3]
    handoff = tmp_path / "evaluation_handoff"
    info = export_saved_forecasts(inputs, out, handoff, ids)
    subset = pd.concat([pd.read_parquet(p) for p in prediction_files(handoff)])
    expected = exported.loc[exported.i.isin(ids) & exported.j.isin(ids)]
    keys = ["month", "i", "j"]
    pd.testing.assert_frame_equal(
        subset.set_index(keys)[["target", "corrlib", "HAR"]].sort_index(),
        expected.set_index(keys)[["target", "corrlib", "HAR"]].sort_index(),
        check_dtype=False,
        check_index_type=False,
    )
    assert info["training_performed"] is False

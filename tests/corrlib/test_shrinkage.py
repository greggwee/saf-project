"""LW-style shrinkage benchmark: candidates, shrinkage, tuning on validation, loader, report."""
import numpy as np
import pandas as pd
import pytest

from saf.corrlib import from_corrforecast
from saf.corrlib.models.shrinkage import LWShrinkage, candidates, shrink
from saf.corrlib.synthetic import write_corrforecast_run


def test_shrink_endpoints_and_missing_values(synth):
    p, _ = synth
    s = p.X["RC_m"].iloc[:5000].copy()
    s.iloc[3] = np.nan
    np.testing.assert_allclose(shrink(s, 0.0).drop(s.index[3]), s.drop(s.index[3]).clip(-0.999, 0.999))
    one = shrink(s, 1.0)
    mean = s.groupby(level="t").transform("mean")
    np.testing.assert_allclose(one, mean)
    assert np.isclose(shrink(s, 0.0).iloc[3], mean.iloc[3])        # a missing value takes the month mean


def test_tuning_recovers_k_and_delta(synth):
    p, _ = synth
    X = p.X.iloc[:20000]
    s = X["RC_w"]
    y = 0.65 * s + 0.35 * s.groupby(level="t").transform("mean")    # y is exactly LW(k=5, δ=0.35)
    m = LWShrinkage().tune(X, y)
    assert (m.k_, m.delta_) == (5, 0.35)
    assert set(m.grid_["k"]) == {1, 5, 21} and len(m.grid_) == 3 * 21
    np.testing.assert_allclose(m.predict(X), y.clip(-0.999, 0.999), atol=1e-12)


def test_sample_corr_columns_join_the_candidates(synth):
    p, _ = synth
    X = p.X.iloc[:1000]
    bench = pd.DataFrame({"SC_63": X["RC_m"] * 0.5, "SC_5": X["RC_d"], "other": 1.0}, index=X.index)
    c = candidates(X, bench)
    assert list(c) == [1, 5, 21, 63]
    pd.testing.assert_series_equal(c[5], bench["SC_5"])              # SC_<k> replaces RC with the same k


def test_loader_reads_sample_corr(synth, tmp_path):
    p, _ = synth
    run = write_corrforecast_run(p, tmp_path / "run")
    idx = p.X.index
    sc = pd.DataFrame({"month": idx.get_level_values("t"), "i": idx.get_level_values("i"),
                       "j": idx.get_level_values("j"), "SC_63": np.linspace(-0.2, 0.8, len(idx))})
    part = run / "features" / "sample_corr" / "year=2010"
    part.mkdir(parents=True)
    sc.iloc[::-1].to_parquet(part / "part.parquet", index=False)       # order does not matter
    q = from_corrforecast(run, validate=False)
    assert list(q.bench.columns) == ["SC_63"]
    np.testing.assert_allclose(q.bench["SC_63"].reindex(q.X.index).to_numpy(),
                               sc.set_index(["month", "i", "j"])["SC_63"].reindex(q.X.index).to_numpy())
    assert from_corrforecast(write_corrforecast_run(p, tmp_path / "run2"), validate=False).bench is None

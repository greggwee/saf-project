"""Milestone 1: inputs, windows, purge, inner folds, loader."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from saf.corrlib.inputs import (InputError, LabelIntervals, Panel, RollingConfig, assess_windows,
                            from_corrforecast, inner_folds, make_windows, validate_inputs)
from saf.corrlib.inputs.windows import block_months
from saf.corrlib.names import ALL_FEATURES
from saf.corrlib.synthetic import make_synthetic, write_corrforecast_run


def _clone(p: Panel, **kw) -> Panel:
    base = dict(X=p.X, y=p.y, Z=p.Z, M=p.M, windows=p.windows, labels=p.labels, caps=p.caps,
                config=p.config)
    base.update(kw)
    return Panel(**base)


# ---------------------------------------------------------------- input validation
def test_input_validation(synth):
    p, _ = synth
    validate_inputs(p)
    with pytest.raises(InputError, match="misaligned"):
        validate_inputs(_clone(p, y=p.y.iloc[::-1]))
    sw = p.X.iloc[:5].copy()
    sw.index = pd.MultiIndex.from_tuples([(t, j, i) for t, i, j in sw.index], names=["t", "i", "j"])
    with pytest.raises(InputError, match="i < j"):
        validate_inputs(_clone(p, X=sw, y=p.y.iloc[:5].set_axis(sw.index),
                               Z=p.Z.iloc[:5].set_axis(sw.index), caps=None))
    dup = pd.concat([p.X.iloc[:3], p.X.iloc[:3]])
    with pytest.raises(InputError, match="duplicate"):
        validate_inputs(_clone(p, X=dup, y=pd.Series(0.0, index=dup.index),
                               Z=p.Z.iloc[:6].set_axis(dup.index), caps=None))
    bad = p.X.rename(columns={"RC_d": "rc_d"})
    with pytest.raises(InputError, match="ALL_FEATURES"):
        validate_inputs(_clone(p, X=bad))
    w0 = p.windows[0]
    long = replace(w0, train=(w0.train[0] - 1, w0.train[1]))
    with pytest.raises(InputError, match="spans"):
        validate_inputs(_clone(p, windows=[long] + p.windows[1:]))
    swapped = [p.windows[1], p.windows[0]] + p.windows[2:]
    with pytest.raises(InputError, match="order"):
        validate_inputs(_clone(p, windows=swapped))
    overl = [p.windows[0], replace(p.windows[1], window=1, train=(p.windows[0].train[0] + 3, p.windows[0].train[1] + 3),
                                   val=(p.windows[0].val[0] + 3, p.windows[0].val[1] + 3),
                                   test=(p.windows[0].test[0] + 3, p.windows[0].test[1] + 3))]
    with pytest.raises(InputError, match="adjacent"):
        validate_inputs(_clone(p, windows=overl))
    short = replace(w0, n_months={"train": 48, "val": 11, "test": 6})
    with pytest.raises(InputError, match="not full"):
        validate_inputs(_clone(p, windows=[short] + p.windows[1:]))


# ---------------------------------------------------------------- rolling scheme
def test_rolling_scheme_team_data():
    ws = make_windows("2015-01", "2026-06")
    assert len(ws) == 23
    w0, wl = ws[0], ws[-1]
    assert (str(w0.train[0]), str(w0.train[1])) == ("2010-01", "2013-12")
    assert (str(w0.val[0]), str(w0.val[1])) == ("2014-01", "2014-12")
    assert (str(w0.test[0]), str(w0.test[1])) == ("2015-01", "2015-06")
    assert (str(wl.test[0]), str(wl.test[1])) == ("2026-01", "2026-06")
    tested = np.concatenate([w.months("test") for w in ws])
    assert len(tested) == len(np.unique(tested)) == 138           # no overlap
    assert np.all(np.diff(tested) == 1)                           # no gap
    for w in ws:
        assert [len(w.months(b)) for b in ("train", "val", "test")] == [48, 12, 6]
        assert w.months("train").max() < w.months("val").min() < w.months("test").min()
    assert all(b.train[0].ordinal - a.train[0].ordinal == 6 for a, b in zip(ws, ws[1:]))
    with pytest.raises(InputError):
        make_windows("2015-01", "2015-08")                       # not a multiple of the step


def test_short_blocks_and_usable_flag(synth):
    p, _ = synth
    cfg = p.config
    L = p.label_intervals
    tm = p.target.copy()
    for drop, usable in ((10, True), (13, False)):
        keep = tm >= p.windows[0].train[0].ordinal + drop
        ws = assess_windows(make_windows("2015-01", "2015-06", cfg), tm[keep], np.ones(keep.sum(), bool), L, cfg)
        assert ws[0].usable is usable
        assert ws[0].n_months["train"] == 48 - drop
        if not usable:
            assert "train n_months 35 < 36" in ws[0].reason
    keep = tm != p.windows[0].val[0].ordinal + 3
    ws = assess_windows(make_windows("2015-01", "2015-06", cfg), tm[keep], np.ones(keep.sum(), bool), L, cfg)
    assert not ws[0].usable and "val n_months 11 < 12" in ws[0].reason


# ---------------------------------------------------------------- purge and embargo
def _shifted_labels(p: Panel, extra_months: int) -> pd.DataFrame:
    """Labels whose interval runs `extra_months` past the target month (overlapping labels)."""
    lab = p.labels.copy()
    ends = lab["label_end"].to_numpy()
    lab["label_end"] = np.concatenate([ends[extra_months:], np.repeat(ends[-1:], extra_months)])
    return lab


def test_purge_check(synth):
    p, _ = synth
    L = p.label_intervals
    for w in p.usable_windows():
        assert w.n_purged_rows == 0
        for b in ("train", "val", "test"):
            assert np.array_equal(block_months(w, b, L), w.months(b))     # calendar labels: nothing purged
        for f in inner_folds(block_months(w, "train", L), L):
            assert np.max(f.fit) < np.min(f.check)
            assert (L.end(f.fit) < L.cut(int(f.check[0]), 0)).all()
    # a 2-month label horizon purges exactly the last train month (and last validation month)
    L2 = LabelIntervals(_shifted_labels(p, 1))
    w = p.windows[0]
    tr, va = block_months(w, "train", L2), block_months(w, "val", L2)
    assert np.array_equal(tr, w.months("train")[:-1])
    assert np.array_equal(va, w.months("val")[:-1])
    for f in inner_folds(tr, L2):
        assert int(f.check[0]) - int(f.fit.max()) == 2                 # one month purged before the check
    # embargo of 1 month moves the cut one month earlier
    we = replace(w, embargo_months=1)
    assert np.array_equal(block_months(we, "train", L), w.months("train")[:-1])
    # validate_inputs re-checks: drop counts must equal splits.json
    p2 = _clone(p, labels=_shifted_labels(p, 1))
    with pytest.raises(InputError, match="n_purged_rows"):
        validate_inputs(p2)
    fixed = assess_windows(p.windows, p.target, p.has_y, p2.label_intervals, p.config)
    validate_inputs(_clone(p, labels=_shifted_labels(p, 1), windows=fixed))
    assert fixed[0].n_purged_rows == 2 * int(p.rows(w.months("train")[-1:]).sum())


def test_walk_forward_only(synth):
    p, _ = synth
    tr = p.windows[0].months("train")
    folds = inner_folds(tr, p.label_intervals)
    assert len(folds) == 4
    for f in folds:
        assert f.fit.max() < f.check.min() and np.isin(f.fit, tr).all() and np.isin(f.check, tr).all()
    with pytest.raises(InputError, match="walk-forward"):
        inner_folds(tr, p.label_intervals, splitter=KFold(4, shuffle=True, random_state=0))


def test_block_membership_by_target_month(synth):
    p, _ = synth
    w = p.windows[0]
    last_train_origin = pd.Timestamp("2013-12-31")       # origin = last train month -> target in val
    rows = p.X.index.get_level_values("t") == last_train_origin
    assert p.block_rows(w, "val")[rows].all() and not p.block_rows(w, "train")[rows].any()


# ---------------------------------------------------------------- corrforecast loader
def test_corrforecast_loader(synth, tmp_path):
    p, _ = synth
    run = write_corrforecast_run(p, tmp_path / "run")
    q = from_corrforecast(run)
    assert tuple(q.X.columns) == ALL_FEATURES
    assert set(np.unique(q.Z["same_sector"])) <= {0.0, 1.0}
    assert [w.to_json() for w in q.windows] == [w.to_json() for w in p.windows]
    assert [(w.train, w.val, w.test) for w in q.windows] == \
        [(w.train, w.val, w.test) for w in make_windows(str(p.windows[0].test[0]), str(p.windows[-1].test[1]))]
    np.testing.assert_allclose(q.yv, p.yv.astype(np.float32), rtol=0, atol=0)
    cf = pytest.importorskip("corrforecast.features.panel")
    ref = cf.load_pairs(run / "features")
    assert len(ref) == len(q.X)
    np.testing.assert_array_equal(ref["month"].to_numpy(), q.X.index.get_level_values("t").to_numpy())
    np.testing.assert_array_equal(ref["i"].to_numpy(), q.X.index.get_level_values("i").to_numpy())
    np.testing.assert_array_equal(ref["j"].to_numpy(), q.X.index.get_level_values("j").to_numpy())
    np.testing.assert_array_equal(ref["target"].to_numpy(np.float64), q.yv)
    np.testing.assert_array_equal(ref[list(ALL_FEATURES)].to_numpy(np.float64), q.Xv)


def test_names_match_corrforecast():
    names = pytest.importorskip("corrforecast.features.names")
    from saf.corrlib import names as ours
    assert ours.ALL_FEATURES == names.ALL_FEATURES
    assert ours.HAR_COLS == names.FEATURE_SETS["har"]

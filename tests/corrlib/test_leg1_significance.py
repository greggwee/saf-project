"""Milestone 5: TreeLeg and significance tests."""
import itertools
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

from saf.corrlib.grouping import build_split_vars
from saf.corrlib.models import LocalLinearTree
from saf.corrlib.models.base import origin_ordinals
from saf.corrlib.models.tree_leg import TreeLeg, es_split
from saf.corrlib.names import ALL_FEATURES
from saf.corrlib.regime import RegimeContext, regime_context, single_state
from saf.corrlib.significance import (clark_west, coefficient_stability, coefficient_tests, diebold_mariano,
                                  driscoll_kraay, leaf_equality_test, long_run_variance, nw_bandwidth)


# ------------------------------------------------------------------ a fast panel for the tests
def frames(n_assets=16, n_months=60, seed=0, split=False, shock=0.02, noise=0.05):
    """48 train + 12 validation months; y = tanh(θ·[1, x]) + month shock + noise.
    Planted: intercept 0.2, RC_d 0.3, RC_w -0.2, RC_m 0.25; other 22 slopes 0.
    split=True: pairs with size_absdiff >= 0.5 get a different θ."""
    rng = np.random.default_rng(seed)
    pairs = list(itertools.combinations(range(n_assets), 2))
    I = np.array([a for a, _ in pairs]); J = np.array([b for _, b in pairs])
    P = len(pairs)
    size = rng.uniform(-1, 1, n_assets)
    months = pd.period_range("2010-01", periods=n_months, freq="M")
    th = np.zeros(26); th[[0, 1, 2, 3]] = [0.2, 0.3, -0.2, 0.25]
    th2 = th.copy(); th2[[0, 3]] = [-0.1, 0.6]
    hi = np.abs(size[I] - size[J]) >= 0.5
    X = np.clip(0.3 * rng.normal(size=(n_months * P, 25)), -1, 1)
    F = np.column_stack([np.ones(len(X)), X])
    theta = np.where((split & np.tile(hi, n_months))[:, None], th2, th)
    y = np.tanh((F * theta).sum(1)) + np.repeat(shock * rng.normal(size=n_months), P) + noise * rng.normal(size=len(X))
    t = np.repeat(months.to_timestamp(how="end").normalize() - pd.offsets.MonthEnd(1), P)
    idx = pd.MultiIndex.from_arrays([t, np.tile(I, n_months), np.tile(J, n_months)], names=["t", "i", "j"])
    Z = pd.DataFrame({"same_sector": 0.0, "size_i": np.tile(size[I], n_months), "size_j": np.tile(size[J], n_months)},
                     index=idx)
    Xd = pd.DataFrame(X, index=idx, columns=list(ALL_FEATURES))
    ys = pd.Series(np.clip(y, -0.999, 0.999), index=idx)
    tr = np.repeat(np.arange(n_months) < 48, P)
    origins = origin_ordinals(idx)
    ctx = RegimeContext("off", single_state(np.unique(origins)))
    return Xd, ys, Z, tr, ctx


# ------------------------------------------------------------------ tree leg
def test_tree_leg_equals_global_fit_when_regime_off(small):
    p, _ = small
    w = p.windows[0]
    ctx = regime_context(p, w, "off")
    tr, va = p.block_rows(w, "train"), p.block_rows(w, "val")
    X, y, Z = p.X[tr], p.y[tr], p.Z[tr]
    leg = TreeLeg("gbt", learning_rate=0.1, num_leaves=15, min_child_samples=200).fit(X, y, Z, ctx)
    Xf = np.column_stack([X.to_numpy(), build_split_vars(Z)])
    fm, em = es_split(origin_ordinals(X.index) + 1, ctx)
    assert fm.any() and em.any() and origin_ordinals(X.index)[em].min() > origin_ordinals(X.index)[fm].max()
    assert len(np.unique(origin_ordinals(X.index)[em])) == 12
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = lgb.LGBMRegressor(n_estimators=2000, random_state=0, verbose=-1, n_jobs=1, learning_rate=0.1,
                                num_leaves=15, min_child_samples=200)
        ref.fit(Xf[fm], y.to_numpy()[fm], sample_weight=np.ones(fm.sum()), eval_set=[(Xf[em], y.to_numpy()[em])],
                eval_sample_weight=[np.ones(em.sum())], callbacks=[lgb.early_stopping(50, verbose=False)])
    Xv = np.column_stack([p.X[va].to_numpy(), build_split_vars(p.Z[va])])
    np.testing.assert_array_equal(leg.predict(p.X[va], p.Z[va], ctx).to_numpy(),
                                  np.clip(ref.predict(Xv, num_iteration=ref.best_iteration_), -0.999, 0.999))
    rf = TreeLeg("rf", min_samples_leaf=50, max_features=0.3, n_estimators=30).fit(X, y, Z, ctx)
    ref_rf = RandomForestRegressor(30, min_samples_leaf=50, max_features=0.3, random_state=0, n_jobs=-1).fit(
        Xf, y.to_numpy(), sample_weight=np.ones(len(Xf)))
    np.testing.assert_allclose(rf.predict(p.X[va], p.Z[va], ctx).to_numpy(),      # parallel tree averaging:
                               np.clip(ref_rf.predict(Xv), -0.999, 0.999), rtol=0, atol=1e-12)  # 1-ulp noise


def test_tree_leg_per_state(small):
    p, _ = small
    w = p.windows[0]
    ctx = regime_context(p, w, "hmm2")
    tr, va = p.block_rows(w, "train"), p.block_rows(w, "val")
    leg = TreeLeg("gbt", min_child_samples=200).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    assert len(leg.models_) == 2
    pred = leg.predict(p.X[va], p.Z[va], ctx)
    state = ctx.clusters.state.reindex(origin_ordinals(p.X[va].index)).to_numpy()
    Xv = np.column_stack([p.X[va].to_numpy(), build_split_vars(p.Z[va])])
    for s in range(2):
        on = state == s
        if on.any():
            np.testing.assert_allclose(pred.to_numpy()[on], np.clip(leg._predict_state(s, Xv[on]), -.999, .999))


# ------------------------------------------------------------------ Diebold–Mariano
def test_bandwidth_rule():
    assert nw_bandwidth(12) == 2 and nw_bandwidth(138) == 4 and nw_bandwidth(1) == 1


def test_diebold_mariano():
    rng = np.random.default_rng(0)
    loss = pd.Series(rng.gamma(2, size=138))
    r = diebold_mariano(loss, loss)
    assert r.p_value == pytest.approx(1.0)
    # HLN-corrected HAC statistic, by hand
    d = rng.normal(size=60) + 0.2
    r = diebold_mariano(d, np.zeros(60))
    L = nw_bandwidth(60)
    e = d - d.mean()
    lrv = e @ e / 60 + 2 * sum((1 - l / (L + 1)) * (e[l:] @ e[:-l]) / 60 for l in range(1, L + 1))
    assert r.stat == pytest.approx(d.mean() / np.sqrt(lrv / 60) * np.sqrt(59 / 60))
    assert r.p_value == pytest.approx(stats.t.cdf(r.stat, 59))
    # size on null data: two equally good forecasts with persistent (AR) errors
    T, reps = 138, 400
    rej = 0
    for k in range(reps):
        common = np.zeros(T)
        for t in range(1, T):
            common[t] = 0.5 * common[t - 1] + rng.normal()
        la = (common + rng.normal(size=T)) ** 2
        lb = (common + rng.normal(size=T)) ** 2
        rej += diebold_mariano(la, lb).p_value < 0.05
    assert rej / reps <= 0.10


# ------------------------------------------------------------------ Clark–West
def _nested(seed, beta, T=48, n=40, win=24):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(T, n))
    y = 0.3 + beta * x + rng.normal(size=(T, n))
    ls, lb, ps, pb = [], [], [], []
    for t in range(win, T):
        ytr, xtr = y[t - win:t].ravel(), x[t - win:t].ravel()
        small = np.full(n, ytr.mean())
        b = np.polyfit(xtr, ytr, 1)
        big = b[1] + b[0] * x[t]
        ls.append(2 * ((small - y[t]) ** 2).sum()); lb.append(2 * ((big - y[t]) ** 2).sum())
        ps.append(small); pb.append(big)
    adj = 2 * ((np.array(ps) - np.array(pb)) ** 2).sum(1)
    return np.array(ls), np.array(lb), adj


def test_clark_west():
    rej = sum(clark_west(*(_nested(s, 0.0)[:2]), adj=_nested(s, 0.0)[2]).p_value < 0.05 for s in range(200))
    assert rej / 200 <= 0.10
    ls, lb, adj = _nested(1, 0.3)
    assert clark_west(ls, lb, adj=adj).p_value < 0.05
    # identical forecasts: CW equals DM of big against small
    rng = np.random.default_rng(3)
    l1, l2 = rng.gamma(2, size=30), rng.gamma(2, size=30)
    assert clark_west(l1, l2, adj=np.zeros(30)).p_value == pytest.approx(diebold_mariano(l2, l1).p_value)
    idx = pd.MultiIndex.from_product([range(30), [0], [1]], names=["t", "i", "j"])
    same = pd.Series(0.3, index=idx)
    r = clark_west(pd.Series(l1), pd.Series(l2), same, same)
    assert r.p_value == pytest.approx(diebold_mariano(l2, l1).p_value)


# ------------------------------------------------------------------ Driscoll–Kraay and coefficient tests
def test_driscoll_kraay_matches_statsmodels():
    rng = np.random.default_rng(0)
    T, n = 24, 30
    month = np.repeat(np.arange(T), n)
    X = np.column_stack([np.ones(T * n), rng.normal(size=(T * n, 3))])
    y = X @ [0.1, 0.5, -0.2, 0.0] + np.repeat(rng.normal(size=T), n) + rng.normal(size=T * n)
    res = sm.OLS(y, X).fit()
    L = nw_bandwidth(T)
    ref = sm.OLS(y, X).fit(cov_type="hac-groupsum",
                           cov_kwds={"time": month, "maxlags": L, "use_correction": False}).cov_params()
    ours, TT = driscoll_kraay(X, res.resid, month)
    assert TT == T
    np.testing.assert_allclose(ours, ref, rtol=1e-8, atol=1e-14)


def test_coefficient_tests_power_and_size():
    reject = []
    for seed in range(50):
        X, y, Z, tr, ctx = frames(seed=seed)
        m = LocalLinearTree(lam=0.0, link="tanh").fit(X[tr], y[tr], Z[tr], ctx)
        tab = coefficient_tests(m, X[~tr], y[~tr], Z[~tr], ctx, ALL_FEATURES)
        assert (tab["T"] == 12).all()
        reject.append(tab.set_index("feature")["significant"])
    R = pd.concat(reject, axis=1)
    planted = ["RC_d", "RC_w", "RC_m"]
    assert (R.loc[planted].mean(axis=1) >= 0.8).all()
    zeros = [f for f in ALL_FEATURES if f not in planted]
    assert ((1 - R.loc[zeros].mean(axis=1)) >= 0.8).all()


def test_coefficient_tests_use_validation_months_only():
    X, y, Z, tr, ctx = frames(seed=7)
    m = LocalLinearTree(lam=0.0).fit(X[tr], y[tr], Z[tr], ctx)
    a = coefficient_tests(m, X[~tr], y[~tr], Z[~tr], ctx, ALL_FEATURES, window=0)
    y2 = y.copy(); y2[tr] = 0.0                       # other months' labels do not matter
    b = coefficient_tests(m, X[~tr], y2[~tr], Z[~tr], ctx, ALL_FEATURES, window=0)
    pd.testing.assert_frame_equal(a, b)
    boot = coefficient_tests(m, X[~tr], y[~tr], Z[~tr], ctx, ALL_FEATURES, bootstrap=True, n_boot=40)
    assert (boot["se"] > 0).all()
    stab = coefficient_stability([a, a.assign(window=1)])
    assert set(stab.columns) >= {"share_significant", "share_majority_sign"}
    assert (stab["share_majority_sign"] == 1.0).all()


def test_leaf_equality_rejects_planted_split():
    X, y, Z, tr, ctx = frames(seed=11, split=True)
    m = LocalLinearTree(max_leaves=2, min_leaf_pairs=10, lam=1e-3, prune=False).fit(X[tr], y[tr], Z[tr], ctx)
    assert m.split_names_[m.partition_.trees[0].nodes_[0].var] == "size_absdiff"
    res = leaf_equality_test(m, X[~tr], y[~tr], Z[~tr], ctx, state=0)
    assert res["p_value"] < 0.05 and res["T"] == 12


def test_leaf_equality_size_on_null():
    rej = 0
    reps = 40
    for seed in range(reps):
        X, y, Z, tr, ctx = frames(seed=100 + seed)
        m = LocalLinearTree(max_leaves=2, min_leaf_pairs=10, lam=1e-3, prune=False,
                            min_rel_gain=-np.inf).fit(X[tr], y[tr], Z[tr], ctx)
        assert m.partition_.trees[0].n_leaves == 2               # the tree was forced to grow
        rej += leaf_equality_test(m, X[~tr], y[~tr], Z[~tr], ctx, state=0)["p_value"] < 0.05
    assert rej / reps <= 0.10

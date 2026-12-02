"""Milestones 3-4: penalty, tanh-link NLS, sufficient statistics, model tree, LocalLinearTree."""
import time

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge

from saf.corrlib.grouping import ModelTree, build_split_vars, ridge_solve, suff_stats
from saf.corrlib.grouping.tree import _bin_stats
from saf.corrlib.models import LocalLinearTree, fit_leaves
from saf.corrlib.models.base import origin_ordinals, pair_codes
from saf.corrlib.models.nls import LeafData, LeafProblem
from saf.corrlib.penalty import Penalty, cross_leaf_variance, theta_bar
from saf.corrlib.regime import regime_context
from saf.corrlib.sampling import subsample_pairs


@pytest.fixture(scope="module")
def win(small):
    p, truth = small
    w = p.windows[0]
    ctx = regime_context(p, w, "hmm2")
    tr, va = p.block_rows(w, "train"), p.block_rows(w, "val")
    return p, truth, w, ctx, tr, va


def _design(n=4000, p=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p - 1))
    return np.column_stack([np.ones(n), X]), rng


# ------------------------------------------------------------------ sufficient statistics
def test_sufficient_statistics_ridge():
    F, rng = _design(3000, 8)
    y = F @ rng.normal(size=8) + rng.normal(size=3000)
    A, b, _, _ = suff_stats(F, y)
    ref = Ridge(alpha=2.5, fit_intercept=False, solver="cholesky").fit(F, y).coef_
    np.testing.assert_allclose(ridge_solve(A, b, 2.5), ref, atol=1e-8)
    # running sums over the sorted bins of a split variable equal direct sums
    zvar = rng.uniform(size=3000)
    edges = np.quantile(zvar, np.linspace(0, 1, 9)[1:-1])
    bins = np.searchsorted(edges, zvar, side="right")
    Ab, bb, _ = _bin_stats(F, y, np.ones(3000), bins, len(edges) + 1)
    k = 3
    left = zvar < edges[k]
    Al, bl, _, _ = suff_stats(F[left], y[left])
    np.testing.assert_allclose(np.cumsum(Ab, 0)[k], Al, atol=1e-8)
    ref_l = Ridge(alpha=1.0, fit_intercept=False, solver="cholesky").fit(F[left], y[left]).coef_
    np.testing.assert_allclose(ridge_solve(np.cumsum(Ab, 0)[k], np.cumsum(bb, 0)[k], 1.0), ref_l, atol=1e-8)


# ------------------------------------------------------------------ tanh link
def test_tanh_link():
    F, rng = _design(5000, 6)
    th = np.array([0.2, 0.4, -0.3, 0.1, 0.0, 0.25])
    y = np.tanh(F @ th)                                          # noise-free
    for init in (None, np.zeros((1, 6))):                       # Fisher-z start and a cold start
        est, prob = fit_leaves(F, y, np.zeros(5000, int), 1, Penalty(0, 0, 0), "tanh", init=init)
        np.testing.assert_allclose(est[0], th, atol=1e-3)
    pred = np.tanh(F @ est[0])
    assert np.all(np.abs(pred) < 1)
    leaf = rng.integers(0, 3, 5000)
    prob = LeafProblem(LeafData.build(F, np.clip(y + 0.1 * rng.normal(size=5000), -.99, .99), leaf, 3),
                       Penalty(0.7, 0.05, 0.3), "tanh")
    T = 0.1 * rng.normal(size=(3, 6))
    g = prob.gradient(T)
    fd = np.zeros_like(T)
    for i in range(3):
        for j in range(6):
            E = np.zeros_like(T); E[i, j] = 1e-6
            fd[i, j] = (prob.smooth(T + E) - prob.smooth(T - E)) / 2e-6
    np.testing.assert_allclose(g, fd, atol=1e-8)


def test_leg2_predictions_inside_unit_interval(win):
    p, _, w, ctx, tr, va = win
    m = LocalLinearTree(lam=1e-3).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    pred = m.predict(p.X[va], p.Z[va], ctx)
    assert pred.abs().max() < 1


# ------------------------------------------------------------------ variance penalty
def test_variance_penalty():
    F, rng = _design(6000, 6, seed=3)
    leaf = rng.choice(3, size=6000, p=[0.5, 0.3, 0.2])
    y = np.tanh(F @ np.array([0.2, 0.3, -0.2, 0.1, 0.0, 0.05]) + 0.3 * (leaf == 1)) + 0.05 * rng.normal(size=6000)
    for link in ("identity", "tanh"):
        pooled, _ = fit_leaves(F, y, np.zeros(6000, int), 1, Penalty(0, 0.0, 0.0), link)
        big, prob = fit_leaves(F, y, leaf, 3, Penalty(1e8, 0.0, 0.0), link)
        np.testing.assert_allclose(big, np.repeat(pooled, 3, 0), atol=1e-6)
        inf, _ = fit_leaves(F, y, leaf, 3, Penalty(np.inf, 0.0, 0.0), link)
        np.testing.assert_allclose(inf, np.repeat(pooled, 3, 0), atol=1e-10)
        zero, _ = fit_leaves(F, y, leaf, 3, Penalty(0.0, 0.01, 0.0), link)
        # λ_var = 0: independent leaves (the per-row loss is normalised by the state's N, so a
        # leaf fitted alone needs its ridge scaled by N / n_l to solve the same problem)
        indep = np.vstack([fit_leaves(F[leaf == l], y[leaf == l], np.zeros((leaf == l).sum(), int), 1,
                                      Penalty(0, 0.01 * 6000 / (leaf == l).sum(), 0.0), link)[0]
                           for l in range(3)])
        np.testing.assert_allclose(zero, indep, atol=1e-7)
    n_l = np.bincount(leaf)
    np.testing.assert_array_equal(prob.n_l, n_l)
    np.testing.assert_allclose(theta_bar(zero, n_l), (n_l[:, None] * zero).sum(0) / n_l.sum())
    assert cross_leaf_variance(np.repeat(pooled, 3, 0), n_l) == pytest.approx(0.0, abs=1e-20)


def test_leaf_sizes_are_row_counts_in_state(win):
    p, _, w, ctx, tr, va = win
    m = LocalLinearTree(max_leaves=4, min_leaf_pairs=20, lam_var=1.0, lam=1e-3).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    np.testing.assert_allclose(m.std_.mean_, p.X[tr].mean().to_numpy())    # train-row moments only (rule 1)
    np.testing.assert_allclose(m.std_.sd_, p.X[tr].std(ddof=0).to_numpy())
    state = ctx.clusters.state.reindex(origin_ordinals(p.X[tr].index)).to_numpy()
    leaves = m.partition_.leaves(build_split_vars(p.Z[tr], m.split_names_), state)
    for s in range(2):
        np.testing.assert_array_equal(m.leaf_sizes_[s], np.bincount(leaves[state == s], minlength=m.theta_[s].shape[0]))
        assert m.leaf_sizes_[s].sum() == (state == s).sum()          # D_s = exactly the cluster's rows


# ------------------------------------------------------------------ elastic net
def test_elastic_net():
    F, rng = _design(4000, 6, seed=5)
    y = np.tanh(F @ np.array([0.1, 0.3, -0.2, 0.0, 0.0, 0.1])) + 0.05 * rng.normal(size=4000)
    leaf = np.zeros(4000, int)
    for link in ("identity", "tanh"):
        lasso, _ = fit_leaves(F, y, leaf, 1, Penalty(0, 10.0, 1.0), link)
        assert np.all(lasso[0, 1:] == 0.0)
    ridge, _ = fit_leaves(F, y, leaf, 1, Penalty(0, 0.3, 0.0), "identity")
    reg = 0.3 * np.eye(6); reg[0, 0] = 0
    closed = np.linalg.solve(F.T @ F / 4000 + reg, F.T @ y / 4000)
    np.testing.assert_allclose(ridge[0], closed, atol=1e-10)
    nls, _ = fit_leaves(F, y, leaf, 1, Penalty(0, 0.0, 0.5), "tanh")
    ref = least_squares(lambda b: np.tanh(F @ b) - y, np.zeros(6), xtol=1e-15, ftol=1e-15, gtol=1e-15).x
    np.testing.assert_allclose(nls[0], ref, atol=1e-7)


# ------------------------------------------------------------------ model tree
def test_model_tree_recovery(synth):
    p, truth = synth
    w = p.windows[0]
    ctx = regime_context(p, w, "hmm2")
    tr = p.block_rows(w, "train")
    m = LocalLinearTree(max_leaves=4, min_leaf_pairs=50, lam=1e-3, n_bins=64).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    calm = m.partition_.trees[0]
    root = calm.nodes_[0]
    assert m.split_names_[root.var] == truth["split_var"]
    assert abs(root.thr - truth["threshold"]) <= 0.05 * truth["threshold"]
    assert m.partition_.trees[1].n_leaves == 1                     # no planted split in the stress state


def test_model_tree_respects_min_leaf_sizes(win):
    p, _, w, ctx, tr, va = win
    m = LocalLinearTree(max_leaves=8, min_leaf_pairs=60, lam=1e-3).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    state = ctx.clusters.state.reindex(origin_ordinals(p.X[tr].index)).to_numpy()
    S = build_split_vars(p.Z[tr], m.split_names_)
    pairs, months = pair_codes(p.X[tr].index), origin_ordinals(p.X[tr].index)
    for s, tree in enumerate(m.partition_.trees):
        lv = tree.apply(S[state == s])
        for l in range(tree.n_leaves):
            assert len(np.unique(pairs[state == s][lv == l])) >= 60
            assert len(np.unique(months[state == s][lv == l])) >= 12


# ------------------------------------------------------------------ per-leaf tuning
def test_per_leaf_tuning(win):
    p, _, w, ctx, tr, va = win
    kw = dict(max_leaves=4, min_leaf_pairs=20, lam=1e-3, rho=0.5, lam_grid=(0.0, 1e-3, 1e-1), rho_grid=(0.0, 1.0))
    tuned = LocalLinearTree(per_leaf_penalty=True, **kw).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    assert tuned.per_leaf_status_ == ["done", "done"]
    # inner folds lie inside the train window only
    for fc in ctx.folds:
        assert np.isin(np.concatenate([fc.fold.fit, fc.fold.check]), w.months("train")).all()
    # never worse than the shared (λ, ρ) on the inner folds
    shared = LocalLinearTree(**kw)
    origin = origin_ordinals(p.X[tr].index)
    F = tuned.std_.design(p.X[tr].to_numpy())
    S = build_split_vars(p.Z[tr], tuned.split_names_)
    for s in range(2):
        fw = [fc.weights(origin, origin + 1, s) for fc in ctx.folds]
        leaf = tuned.partition_.trees[s].apply(S)
        L = tuned.theta_[s].shape[0]
        base = shared._cv_loss(F, p.y[tr].to_numpy(), leaf, L, fw, np.full(L, 1e-3), np.full(L, 0.5))
        new = shared._cv_loss(F, p.y[tr].to_numpy(), leaf, L, fw, tuned.lam_l_[s], tuned.rho_l_[s])
        assert new <= base + 1e-12
    # validation labels never enter the tuning
    y2 = p.y.copy(); y2[va] = 0.0
    again = LocalLinearTree(per_leaf_penalty=True, **kw).fit(p.X[tr], y2[tr], p.Z[tr], ctx)
    for a, b in zip(again.lam_l_ + again.rho_l_, tuned.lam_l_ + tuned.rho_l_):
        np.testing.assert_array_equal(a, b)
    # budget: zero seconds -> fallback to the shared values; a small budget is respected
    fb = LocalLinearTree(per_leaf_penalty=True, per_leaf_budget_s=0.0, **kw).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    assert fb.per_leaf_status_ == ["fallback", "fallback"]
    assert all((l == 1e-3).all() and (r == 0.5).all() for l, r in zip(fb.lam_l_, fb.rho_l_))
    t0 = time.perf_counter()
    LocalLinearTree(per_leaf_penalty=True, per_leaf_budget_s=1.0, **kw).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    assert time.perf_counter() - t0 < 1.0 + 4.0                     # budget + one candidate + the final fit


# ------------------------------------------------------------------ prediction rules
def test_prediction_uses_assigned_state_and_no_y(win):
    p, _, w, ctx, tr, va = win
    m = LocalLinearTree(max_leaves=4, min_leaf_pairs=20, lam=1e-3).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    pred = m.predict(p.X[va], p.Z[va], ctx)
    state = ctx.clusters.state.reindex(origin_ordinals(p.X[va].index)).to_numpy()
    F = m.std_.design(p.X[va].to_numpy())
    S = build_split_vars(p.Z[va], m.split_names_)
    manual = np.empty(len(F))
    for s in range(2):
        on = state == s
        manual[on] = np.tanh((F[on] * m.theta_[s][m.partition_.trees[s].apply(S[on])]).sum(1))
    np.testing.assert_allclose(pred.to_numpy(), np.clip(manual, -0.999, 0.999), atol=1e-14)
    y2 = p.y.copy(); y2[va] = np.nan                              # y of predicted rows is never read
    m2 = LocalLinearTree(max_leaves=4, min_leaf_pairs=20, lam=1e-3).fit(p.X[tr], y2[tr], p.Z[tr], ctx)
    np.testing.assert_array_equal(m2.predict(p.X[va], p.Z[va], ctx).to_numpy(), pred.to_numpy())


# ------------------------------------------------------------------ warm start
def test_warm_start_cold_equals_warm(small):
    p, _ = small
    out = []
    for warm in (False, True):
        prev = None
        for w in p.windows[:2]:
            ctx = regime_context(p, w, "hmm2")
            tr = p.block_rows(w, "train")
            m = LocalLinearTree(max_leaves=2, min_leaf_pairs=20, lam=1e-2, rho=0.5, lam_var=0.1, link="identity")
            m.fit(p.X[tr], p.y[tr], p.Z[tr], ctx, warm_start=prev if warm else None)
            prev = m.theta_
        out.append(prev)
    for a, b in zip(*out):
        np.testing.assert_allclose(a, b, atol=1e-8)
    w = p.windows[0]
    ctx = regime_context(p, w, "off")
    tr = p.block_rows(w, "train")
    with pytest.raises(ValueError, match="never warm-start"):
        LocalLinearTree(link="tanh").fit(p.X[tr], p.y[tr], p.Z[tr], ctx, warm_start=out[0])


# ------------------------------------------------------------------ scale
def test_scale_subsampling_and_chunks(win):
    p, _, w, ctx, tr, va = win
    m = LocalLinearTree(max_leaves=4, min_leaf_pairs=20, lam=1e-3, max_train_pairs=60, min_pairs_per_pool=25)
    m.fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    S = build_split_vars(p.Z[tr], m.split_names_)
    pairs = pair_codes(p.X[tr].index)
    for s, tree in enumerate(m.partition_.trees):
        leaf = tree.apply(S)
        keep = subsample_pairs(pairs, leaf, 60, 25, m.seed + s)
        for l in range(tree.n_leaves):
            avail = len(np.unique(pairs[leaf == l]))
            assert len(np.unique(pairs[keep & (leaf == l)])) >= min(25, avail)
    a = LocalLinearTree(max_leaves=4, min_leaf_pairs=20, lam=1e-3, chunk_months=1).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    b_ = LocalLinearTree(max_leaves=4, min_leaf_pairs=20, lam=1e-3, chunk_months=10_000).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    np.testing.assert_array_equal(a.predict(p.X[va], p.Z[va], ctx).to_numpy(), b_.predict(p.X[va], p.Z[va], ctx).to_numpy())


def test_no_regime_leg2_runs(win):
    p, _, w, _, tr, va = win
    ctx1 = regime_context(p, w, "off")
    m = LocalLinearTree(max_leaves=2, min_leaf_pairs=20, lam=1e-3).fit(p.X[tr], p.y[tr], p.Z[tr], ctx1)
    assert len(m.theta_) == 1 and np.isfinite(m.predict(p.X[va], p.Z[va], ctx1)).all()

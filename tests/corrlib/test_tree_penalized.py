"""Penalized local-objective CART (ModelTree(penalty=...), LocalLinearTree(penalized_splits=True))."""
import numpy as np
import pytest
from scipy.optimize import minimize

from saf.corrlib.grouping import ModelTree, suff_stats
from saf.corrlib.grouping.ridge import penalized_fit, penalized_value, ridge_loss
from saf.corrlib.grouping.tree import working_response
from saf.corrlib.models import LocalLinearTree
from saf.corrlib.penalty import Penalty, theta_bar, variance_matrix
from saf.corrlib.regime import regime_context


def _data(seed=3, n_pairs=120, n_months=40, planted=True):
    """Pair-month rows; leaf slope on x1 is 0.5 below S0 = 0.4 and −0.2 above (if planted)."""
    rng = np.random.default_rng(seed)
    pairs = np.repeat(np.arange(n_pairs), n_months)
    months = np.tile(np.arange(n_months), n_pairs)
    n = len(pairs)
    S = rng.uniform(size=(n, 3))
    X = rng.normal(size=(n, 3))
    F = np.column_stack([np.ones(n), X])
    th = np.where(S[:, 0] < 0.4, 0.5, -0.2) if planted else np.full(n, 0.15)
    z = th * X[:, 0] + (0.3 * (S[:, 1] > 0.7) if planted else 0.0) + 0.1 * rng.normal(size=n)
    folds = [((months < 20).astype(float), ((months >= 20) & (months < 30)).astype(float)),
             ((months < 30).astype(float), (months >= 30).astype(float))]
    return F, z, S, months, pairs, np.ones(n), folds


def _scorer(F, y, folds, pen, link="identity"):
    """Inner-fold loss of the k-leaf subtree, as LocalLinearTree builds it."""
    m = LocalLinearTree(lam_var=pen.lam_var, lam=pen.lam, rho=pen.rho, link=link)
    return m._path_scorer(F, y, np.arange(len(y)), folds)


# ------------------------------------------------------------------ penalized_fit
def test_penalized_fit_closed_form_matches_numerical_optimum():
    F, z, *_ = _data()
    A, b, yy, N = suff_stats(F, z)
    c = np.array([0.1, -0.2, 0.3, 0.0])
    for mu, lam in ((0.0, 1e-2), (50.0, 0.0), (50.0, 1e-2)):
        v, th = penalized_fit(A, b, yy, N, c, mu, lam, 0.0)
        ref = minimize(lambda t: penalized_value(t, A, b, yy, N, c, mu, lam, 0.0), np.zeros(4), tol=1e-12).x
        np.testing.assert_allclose(th, ref, atol=1e-5)
        assert np.isclose(v, penalized_value(th, A, b, yy, N, c, mu, lam, 0.0))
    # μ = λ = 0 is OLS, and equals the old ridge_loss with a zero ridge
    v0, th0 = penalized_fit(A, b, yy, N)
    np.testing.assert_allclose(th0, np.linalg.solve(A, b), atol=1e-8)
    assert np.isclose(v0, ridge_loss(A, b, yy, 0.0)[0])


def test_penalized_fit_coordinate_descent_kkt_and_sparsity():
    F, z, *_ = _data()
    A, b, yy, N = suff_stats(F, z)
    c = np.zeros(4)
    for rho in (1e-9, 0.5, 1.0):
        lam, mu = 2e-2, 10.0
        v, th = penalized_fit(A, b, yy, N, c, mu, lam, rho, sweeps=500, tol=1e-12)
        if rho == 1e-9:                         # ρ → 0: CD agrees with the closed form at ρ = 0
            np.testing.assert_allclose(th, penalized_fit(A, b, yy, N, c, mu, lam, 0.0)[1], atol=1e-6)
        # KKT: 2(Aθ − b + μ(θ − c)) + 2Nλ(1−ρ)θ_j + 2Nλρ s_j = 0, |s_j| <= 1, s_j = sign(θ_j) if θ_j ≠ 0
        g = A @ th - b + mu * (th - c) + N * lam * (1 - rho) * np.r_[0, th[1:]]
        assert abs(g[0]) < 1e-6 * N
        t = N * lam * rho
        for j in range(1, 4):
            if th[j] != 0:
                assert abs(g[j] + t * np.sign(th[j])) < 1e-6 * N
            else:
                assert abs(g[j]) <= t * (1 + 1e-9)
    # a large lasso penalty zeroes every slope, never the intercept
    _, th = penalized_fit(A, b, yy, N, None, 0.0, 10.0, 1.0)
    assert np.all(th[1:] == 0) and th[0] != 0


def test_variance_term_matches_penalty_value():
    """Σ_l μ‖θ_l − θ̄‖² (μ = 2N·λ_var/L) = 2N · Penalty(λ_var, 0, 0).value(θ) = 2N·λ_var·tr(θᵀQθ)."""
    rng = np.random.default_rng(0)
    L, p, N, lam_var = 4, 5, 1000.0, 0.7
    theta, n_l = rng.normal(size=(L, p)), rng.uniform(10, 50, size=L)
    c = theta_bar(theta, n_l)
    zero = (np.zeros((p, p)), np.zeros(p), 0.0)
    built = sum(penalized_value(theta[l], *zero, N, c, 2 * N * lam_var / L, 0.0, 0.0) for l in range(L))
    assert np.isclose(built, 2 * N * Penalty(lam_var, 0.0, 0.0).value(theta, n_l))
    assert np.isclose(built, 2 * N * lam_var * np.trace(theta.T @ variance_matrix(n_l) @ theta))


# ------------------------------------------------------------------ the tree
def test_no_penalty_reproduces_the_previous_trees_exactly():
    F, z, S, months, pairs, w, folds = _data()
    t = ModelTree(max_leaves=4, min_leaf_pairs=10, min_leaf_months=5).fit(F, z, S, months, pairs, w, folds)
    assert t.splits() == [(0, 0.40897785649297047), (1, 0.6834855760071924), (1, 0.6834855760071924)]
    t = ModelTree(max_leaves=6, min_leaf_pairs=5, min_leaf_months=5, prune=False).fit(F, z, S, months, pairs, w,
                                                                                      folds)
    assert t.splits() == [(0, 0.40897785649297047), (1, 0.6834855760071924), (1, 0.6834855760071924),
                          (0, 0.37534018959095655), (0, 0.37534018959095655)]
    assert t.n_leaves == t.grown_leaves_ == 6


def test_identity_gain_equals_ridge_gain_with_N_lambda():
    """λ_var = 0, ρ = 0, identity link: the root's gain is the ridge-loss gain with penalty N·λ
    (the old split search used split_alpha·n, the node's own n)."""
    F, z, S, months, pairs, w, _ = _data()
    lam, N = 1e-3, w.sum()
    pen = Penalty(0.0, lam, 0.0)
    t = ModelTree(max_leaves=2, min_leaf_pairs=10, min_leaf_months=5, penalty=pen, link="identity",
                  min_rel_gain=0.0, prune=False).fit(F, z, S, months, pairs, w, y=z)
    j, thr = t.splits()[0]
    left = S[:, j] < thr

    def ridge(F_, z_):
        A, b, yy, _ = suff_stats(F_, z_)
        reg = N * lam * np.eye(4); reg[0, 0] = 1e-10 * max(A[0, 0], 1.0)
        th = np.linalg.solve(A + reg, b)
        return yy - 2 * th @ b + th @ A @ th + N * lam * th[1:] @ th[1:]
    expected = ridge(F, z) - ridge(F[left], z[left]) - ridge(F[~left], z[~left])
    assert np.isclose(_root_gain(F, z, S, months, pairs, w, pen), expected, rtol=1e-6)


def _root_gain(F, z, S, months, pairs, w, pen, link="identity", **kw):
    """The best split gain at the root, read before the split is applied."""
    t = ModelTree(max_leaves=2, min_leaf_pairs=10, min_leaf_months=5, penalty=pen, link=link,
                  min_rel_gain=0.0, prune=False, **kw)
    seen = {}
    orig = t._refresh

    def spy(targets, leaves):
        orig(targets, leaves)
        if leaves == [0]:
            seen["best"] = t.nodes_[0].best
    t._refresh = spy
    t.fit(F, z, S, months, pairs, w, y=z)
    return None if seen["best"] is None else seen["best"][0]


def test_huge_variance_penalty_keeps_one_leaf():
    F, z, S, months, pairs, w, folds = _data()
    t = ModelTree(max_leaves=4, min_leaf_pairs=10, min_leaf_months=5, penalty=Penalty(1e9, 0.0, 0.0),
                  link="identity", prune=False).fit(F, z, S, months, pairs, w, y=z)
    assert t.n_leaves == 1
    g_small = _root_gain(F, z, S, months, pairs, w, Penalty(0.0, 0.0, 0.0))
    g_big = _root_gain(F, z, S, months, pairs, w, Penalty(1e6, 0.0, 0.0))
    assert g_big < 1e-3 * g_small


def test_lasso_children_are_sparse():
    F, z, S, months, pairs, w, _ = _data()
    t = ModelTree(max_leaves=2, min_leaf_pairs=10, min_leaf_months=5, penalty=Penalty(0.0, 0.05, 1.0),
                  link="identity", prune=False)
    seen = {}
    orig = t._refresh
    t._refresh = lambda targets, leaves: (orig(targets, leaves), seen.setdefault("b", t.nodes_[0].best))
    t.fit(F, z, S, months, pairs, w, y=z)
    _, j, k, th_l, th_r = seen["b"]
    assert (th_l[1:] == 0).any() and (th_r[1:] == 0).any()
    assert th_l[1] != 0 and th_r[1] != 0                      # the planted slope survives on both sides


@pytest.mark.parametrize("link", ["identity", "tanh"])
def test_size_selection_recovers_the_planted_split(link):
    F, z, S, months, pairs, w, folds = _data()
    y = np.tanh(z) if link == "tanh" else z
    pen = Penalty(0.1, 1e-4, 0.0)
    t = ModelTree(max_leaves=6, min_leaf_pairs=10, min_leaf_months=5, penalty=pen, link=link)
    t.fit(F, z, S, months, pairs, w, folds, y=y, scorer=_scorer(F, y, folds, pen, link))
    assert len(t.cv_path_) == t.grown_leaves_ and t.n_leaves == t.selected_leaves_ > 1
    var, thr = t.splits()[0]
    assert var == 0 and abs(thr - 0.4) < 0.03


def test_size_selection_keeps_one_leaf_without_structure():
    F, z, S, months, pairs, w, folds = _data(seed=5, planted=False)
    pen = Penalty(0.1, 1e-4, 0.0)
    t = ModelTree(max_leaves=6, min_leaf_pairs=10, min_leaf_months=5, penalty=pen, link="identity",
                  min_rel_gain=0.0)
    t.fit(F, z, S, months, pairs, w, folds, y=z, scorer=_scorer(F, z, folds, pen))
    assert t.grown_leaves_ > 1 and t.n_leaves == 1


def test_leaf_maps_are_nested():
    F, z, S, months, pairs, w, folds = _data()
    t = ModelTree(max_leaves=6, min_leaf_pairs=5, min_leaf_months=5, penalty=Penalty(0.0, 1e-4, 0.0),
                  link="identity", prune=False)
    maps = {}

    def scorer(leaf, k):
        maps[k] = leaf.copy()
        return float(k)
    t.prune = True
    t.fit(F, z, S, months, pairs, w, folds, y=z, scorer=scorer)
    assert t.n_leaves == 1                                      # loss[k] = k: the smallest tree wins
    for k, m in maps.items():
        assert (m >= 0).all() and len(np.unique(m)) == k
        if k + 1 in maps:                                       # T_k ⊂ T_{k+1}: every leaf of T_{k+1}
            for l in np.unique(maps[k + 1]):                    # lies inside one leaf of T_k
                assert len(np.unique(m[maps[k + 1] == l])) == 1


def test_irls_gain_ranks_splits_like_a_brute_force_refit():
    """tanh link: the IRLS surrogate ranks candidate splits as a full nonlinear refit does."""
    from saf.corrlib.models import fit_leaves
    F, z, S, months, pairs, w, _ = _data(n_pairs=60, n_months=20)
    y = np.tanh(z)
    pen = Penalty(0.0, 1e-4, 0.0)
    root = fit_leaves(F, y, np.zeros(len(y), int), 1, pen, "tanh")[0][0]
    u, ww = working_response(F, y, w, root, "tanh")
    N = w.sum()
    scores = []
    for j, thr in ((0, 0.4), (0, 0.7), (1, 0.5), (2, 0.5)):
        left = S[:, j] < thr
        A, b, yy, _ = suff_stats(F, u, ww)
        Al, bl, yl, _ = suff_stats(F[left], u[left], ww[left])
        irls = (penalized_fit(A, b, yy, N, None, 0, 1e-4)[0] - penalized_fit(Al, bl, yl, N, None, 0, 1e-4)[0]
                - penalized_fit(A - Al, b - bl, yy - yl, N, None, 0, 1e-4)[0])
        th, prob = fit_leaves(F, y, left.astype(int), 2, pen, "tanh")
        brute = prob.objective(np.repeat(root[None], 2, 0)) - prob.objective(th)
        scores.append((irls, brute))
    irls, brute = np.array(scores).T
    assert (np.argsort(irls) == np.argsort(brute)).all() and (np.sign(irls) == np.sign(brute)).all()


def test_rows_outside_the_fit_and_folds_never_matter():
    """Zero weight in the state fit and in every inner fold: y on those rows cannot move the tree."""
    F, z, S, months, pairs, w, folds = _data()
    w = w.copy(); w[months >= 38] = 0.0
    folds = [(wf * (months < 38), wc * (months < 38)) for wf, wc in folds]
    pen = Penalty(0.1, 1e-4, 0.5)
    trees = []
    for scramble in (False, True):
        y = np.tanh(z).copy()
        if scramble:
            y[months >= 38] = -y[months >= 38]
        t = ModelTree(max_leaves=5, min_leaf_pairs=10, min_leaf_months=5, penalty=pen, link="tanh")
        trees.append(t.fit(F, np.arctanh(y), S, months, pairs, w, folds, y=y,
                           scorer=_scorer(F, y, folds, pen, "tanh")))
    assert trees[0].splits() == trees[1].splits()


# ------------------------------------------------------------------ Leg 2 end to end
def test_local_linear_tree_penalized_splits(synth):
    p, truth = synth
    w = p.windows[0]
    ctx = regime_context(p, w, "hmm2")
    tr = p.block_rows(w, "train")
    m = LocalLinearTree(max_leaves=4, min_leaf_pairs=50, lam=1e-3, lam_var=0.1, n_bins=64,
                        penalized_splits=True).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    calm = m.partition_.trees[0]
    root = calm.nodes_[0]
    assert m.split_names_[root.var] == truth["split_var"]
    assert abs(root.thr - truth["threshold"]) <= 0.05 * truth["threshold"]
    assert m.partition_.trees[1].n_leaves == 1
    assert len(calm.cv_path_) == calm.grown_leaves_


def test_path_sizes_and_report():
    F, z, S, months, pairs, w, folds = _data()
    pen = Penalty(0.0, 1e-4, 0.0)
    t = ModelTree(max_leaves=12, min_leaf_pairs=5, min_leaf_months=5, penalty=pen, link="identity",
                  max_path_evals=6, min_rel_gain=0.0)
    seen = []

    def scorer(leaf, k):
        seen.append(k)
        return abs(k - 4) + 1.0
    t.fit(F, z, S, months, pairs, w, folds, y=z, scorer=scorer)
    assert t.grown_leaves_ > 6
    assert seen == sorted(set(seen)) and seen[:3] == [1, 2, 3] and seen[-1] == t.grown_leaves_ and len(seen) <= 7
    assert np.isnan(t.cv_path_).sum() == t.grown_leaves_ - len(seen)
    rep = t.report()
    assert rep["leaves"] == t.n_leaves == 4 == rep["path_best_k"] and rep["grown_leaves"] == t.grown_leaves_
    assert rep["split_rule"] == "penalized" and rep["path_k"].split()[0] == "1"


def _grow(F, z, S, months, pairs, w, **kw):
    t = ModelTree(min_leaf_pairs=5, min_leaf_months=5, link="identity", prune=False, **kw)
    calls = [0]
    orig = t._best_penalized

    def spy(*a):
        calls[0] += 1
        return orig(*a)
    t._best_penalized = spy
    return t.fit(F, z, S, months, pairs, w, y=z), calls[0]


def test_lower_min_rel_gain_grows_larger_trees():
    F, z, S, months, pairs, w, _ = _data()
    pen = Penalty(0.01, 1e-4, 0.0)
    sizes = [_grow(F, z, S, months, pairs, w, max_leaves=40, penalty=pen, min_rel_gain=g)[0].grown_leaves_
             for g in (1e-2, 1e-4, 1e-7)]
    assert sizes == sorted(sizes) and sizes[-1] > sizes[0]


def test_refresh_schedule_cuts_rescoring_and_keeps_the_first_splits():
    F, z, S, months, pairs, w, _ = _data()
    pen = Penalty(0.01, 1e-4, 0.0)
    kw = dict(max_leaves=30, penalty=pen, min_rel_gain=1e-7)
    exact, n_exact = _grow(F, z, S, months, pairs, w, refresh_growth=1.0, **kw)
    lazy, n_lazy = _grow(F, z, S, months, pairs, w, refresh_growth=1.5, **kw)
    assert n_lazy < 0.6 * n_exact
    assert exact.splits()[:2] == lazy.splits()[:2]                   # full refreshes while L is small
    # λ_var = 0: nothing is stale, the schedule changes nothing
    a, _ = _grow(F, z, S, months, pairs, w, max_leaves=20, penalty=Penalty(0.0, 1e-4, 0.0), min_rel_gain=1e-7)
    b, _ = _grow(F, z, S, months, pairs, w, max_leaves=20, penalty=Penalty(0.0, 1e-4, 0.0), min_rel_gain=1e-7,
                 refresh_growth=2.0)
    assert a.splits() == b.splits()

"""PSD constraint in Leg 2 training (augmented Lagrangian, saf.corrlib.penalty.psd)."""
import itertools

import numpy as np
import pandas as pd
import pytest

from saf.corrlib.models.nls import fit_leaves
from saf.corrlib.penalty import Penalty
from saf.corrlib.penalty.psd import PSDConstraint, psd_months


def _panel(n=30, months=6, seed=0):
    """One feature x_ij ~ U(-0.9, 0.9), y = x: the unconstrained fit reproduces x, whose matrices
    are far from PSD. Returns F (intercept, x), y, leaf, index."""
    rng = np.random.default_rng(seed)
    pairs = list(itertools.combinations(range(n), 2))
    I = np.array([a for a, _ in pairs]); J = np.array([b for _, b in pairs])
    t = pd.date_range("2015-01-31", periods=months, freq="ME")
    idx = pd.MultiIndex.from_arrays([np.repeat(t, len(pairs)), np.tile(I, months), np.tile(J, months)],
                                    names=["t", "i", "j"])
    x = rng.uniform(-0.9, 0.9, size=len(idx))
    y = x + 0.01 * rng.normal(size=len(idx))
    F = np.column_stack([np.ones(len(x)), x])
    return F, y, np.zeros(len(x), int), idx


def _constraint(F, leaf, idx, **kw):
    return PSDConstraint(psd_months(F, leaf, idx, np.ones(len(leaf), bool), max_assets=None), **kw)


@pytest.mark.parametrize("link", ["identity", "tanh"])
def test_gradient_matches_finite_differences(link):
    F, y, leaf, idx = _panel(n=12, months=3)
    c = _constraint(F, leaf, idx, mu=5.0)
    theta = np.array([[0.05, 0.8]])
    c.update(theta, link)                                  # nonzero multipliers
    g, _ = c.grad_hess(theta, link)
    h = 1e-6
    num = np.array([(c.value(theta + h * e.reshape(1, 2), link) - c.value(theta - h * e.reshape(1, 2), link)) / (2 * h)
                    for e in np.eye(2)])
    np.testing.assert_allclose(g, num, rtol=1e-5, atol=1e-9)


def test_constrained_fit_is_psd_and_optimal():
    F, y, leaf, idx = _panel()
    free, _ = fit_leaves(F, y, leaf, 1, Penalty(), "identity")
    c = _constraint(F, leaf, idx, eps=1e-6, tol=1e-5)
    assert c.violation(free, "identity") > 0.5                 # the unconstrained fit is far from PSD
    con, prob = fit_leaves(F, y, leaf, 1, Penalty(), "identity", psd=c)
    assert c.violation(con, "identity") <= 1e-5
    assert c.report_["months_violating"] == 0 and c.report_["active_multipliers"] > 0
    # optimal: no feasible point on a fine grid has a lower data loss
    best = np.inf
    for b0, b1 in itertools.product(np.linspace(-0.2, 0.2, 41), np.linspace(0, 1, 101)):
        th = np.array([[b0, b1]])
        if c.violation(th, "identity") <= 1e-5:
            best = min(best, prob.data_loss(th))
    assert prob.data_loss(con) <= best + 1e-6
    # complementary slackness: the constraint binds (some month at the floor)
    assert c.min_eigs(con, "identity").min() == pytest.approx(0.0, abs=1e-3)


def test_inactive_constraint_changes_nothing():
    F, y, leaf, idx = _panel(n=20, months=4, seed=3)
    y = 0.3 + 0.05 * F[:, 1] + 0.01 * np.random.default_rng(0).normal(size=len(y))   # near-constant: PSD
    free, _ = fit_leaves(F, y, leaf, 1, Penalty(0, 1e-3, 0.5), "tanh")
    c = _constraint(F, leaf, idx)
    assert c.violation(free, "tanh") == 0.0
    con, _ = fit_leaves(F, y, leaf, 1, Penalty(0, 1e-3, 0.5), "tanh", psd=c)
    np.testing.assert_allclose(con, free, atol=1e-10)


def test_months_subsample_assets_and_keep_leaves():
    F, y, leaf, idx = _panel(n=30, months=2)
    leaf = (F[:, 1] > 0).astype(int)
    ms = psd_months(F, leaf, idx, np.ones(len(y), bool), max_assets=10, seed=1)
    assert len(ms) == 2 and all(m.n == 10 and m.complete for m in ms)
    for m in ms:
        assert set(np.unique(m.leaf)) <= {0, 1}
        assert (m.ii < m.jj).all()

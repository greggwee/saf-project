"""Milestone 2: K-state HMM on daily ρ̄ (K = 2 unless a test says otherwise), causal filter, month-end states, time clusters."""
import logging

import numpy as np
import pandas as pd
import pytest
from hmmlearn import _hmmc
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp

from saf.corrlib.inputs import inner_folds
from saf.corrlib.regime import (ClusterTooSmall, RegimeModel, TimeClusters, fit_period, fold_period, forward_filter,
                            month_states, regime_context)

PARAMS = ("mu_0", "mu_1", "sigma_0", "sigma_1", "p_00", "p_11")


@pytest.fixture(scope="module")
def fitted(synth):
    p, _ = synth
    w = p.windows[0]
    return RegimeModel("hmm2").fit(p.M, *fit_period(w)), w


def _perturb_after(M: pd.DataFrame, day) -> pd.DataFrame:
    M2 = M.copy()
    late = M2.index > pd.Timestamp(day)
    M2.loc[late] = M2.loc[late].to_numpy()[::-1] * 1.3           # scrambled future
    return M2


def test_hmm_fitted_on_train(synth, fitted):
    p, _ = synth
    r, w = fitted
    a, b = fit_period(w)
    assert a == pd.Timestamp("2009-12-01") and b == w.train[1].end_time
    r2 = RegimeModel("hmm2").fit(_perturb_after(p.M, b), a, b)
    for k in PARAMS:
        assert r2.params_[k] == pytest.approx(r.params_[k], rel=1e-9, abs=1e-12)


def test_hmm_fit_and_order(synth, fitted):
    p, _ = synth
    r, w = fitted
    again = RegimeModel("hmm2").fit(p.M, *fit_period(w))
    for k in PARAMS:
        assert again.params_[k] == pytest.approx(r.params_[k], rel=1e-9, abs=1e-12)
    for wk in p.windows:                                           # μ_0 < μ_1 after every fit
        f = RegimeModel("hmm2").fit(p.M, *fit_period(wk))
        assert f.means_[0] < f.means_[1]
    # the spec's estimator: one diag GaussianHMM with random_state=0 on raw ρ̄
    rho = p.M.loc[fit_period(w)[0]:fit_period(w)[1], "rc_ew"].to_numpy()[:, None]
    h = GaussianHMM(2, "diag", n_iter=200, tol=1e-4, random_state=0).fit(rho)
    np.testing.assert_allclose(np.sort(h.means_[:, 0]), r.means_, rtol=1e-9)


def test_forward_filter_equals_hmmlearn_and_is_causal(synth, fitted):
    p, _ = synth
    r, w = fitted
    rho = p.M.loc[fit_period(w)[0]:w.test[1].end_time, "rc_ew"].to_numpy()
    cov = (r.sds_ ** 2)[:, None, None]
    ours = forward_filter(rho, r.startprob_, r.transmat_, r.means_[:, None], cov)
    h = GaussianHMM(2, "diag")
    h.startprob_, h.transmat_, h.means_ = r.startprob_, r.transmat_, r.means_[:, None]
    h.covars_ = (r.sds_ ** 2)[:, None]
    h.n_features = 1
    _, fwd = _hmmc.forward_log(h.startprob_, h.transmat_, h._compute_log_likelihood(rho[:, None]))
    np.testing.assert_allclose(ours, np.exp(fwd - logsumexp(fwd, axis=1, keepdims=True)), atol=1e-10)
    cut = 600
    rho2 = rho.copy(); rho2[cut:] = rho2[cut:][::-1] + 0.3
    np.testing.assert_array_equal(forward_filter(rho2, r.startprob_, r.transmat_, r.means_[:, None], cov)[:cut],
                                  ours[:cut])
    # a missing day gets the prediction step only
    rho3 = rho.copy(); rho3[cut] = np.nan
    gap = forward_filter(rho3, r.startprob_, r.transmat_, r.means_[:, None], cov)
    np.testing.assert_allclose(gap[cut], ours[cut - 1] @ r.transmat_, atol=1e-15)


def test_continuous_filter(synth, fitted):
    p, _ = synth
    r, w = fitted
    full = r.filter(p.M, end=w.test[1].end_time)
    upto_val = r.filter(p.M, end=w.val[1].end_time)
    np.testing.assert_array_equal(full.loc[upto_val.index].to_numpy(), upto_val.to_numpy())
    assert full.index[0] == p.M.index[p.M.index >= fit_period(w)[0]][0]       # starts at the first fitting day
    one_pass = forward_filter(p.M.loc[full.index[0]:full.index[-1], "rc_ew"].to_numpy(), r.startprob_,
                              r.transmat_, r.means_[:, None], (r.sds_ ** 2)[:, None, None])
    np.testing.assert_array_equal(full.to_numpy(), one_pass)


def test_month_state(synth, fitted):
    p, _ = synth
    r, w = fitted
    tab = r.month_table(p.M, w)
    pi = r.filter(p.M, end=w.test[1].end_time)
    assert set(tab.columns) == {"p_stress", "state", "block"} and len(tab) == 66
    for t in tab.index:
        d_t = pi.index[pi.index <= pd.Period(ordinal=int(t), freq="M").end_time][-1]     # last trading day
        assert d_t.to_period("M").ordinal == t
        assert tab.loc[t, "p_stress"] == pi.loc[d_t, "pi_1"]
        assert tab.loc[t, "state"] == int(np.argmax(pi.loc[d_t].to_numpy()))
        assert tab.loc[t, "state"] == int(pi.loc[d_t, "pi_1"] > 0.5)
    t = w.months("val")[3] - 1
    d_t = pi.index[pi.index <= pd.Period(ordinal=int(t), freq="M").end_time][-1]
    tab2 = r.month_table(_perturb_after(p.M, d_t), w)              # only ρ̄ up to d(t) is used
    pd.testing.assert_frame_equal(tab2.loc[:t], tab.loc[:t])
    ties = month_states(pd.DataFrame({"pi_0": [0.5], "pi_1": [0.5]}, index=[pd.Timestamp("2012-01-31")]),
                        np.array([pd.Period("2012-01", "M").ordinal]))
    assert ties["state"].iloc[0] == 0                              # a tie goes to calm


def test_filtered_assignment_in_training(synth, fitted):
    p, _ = synth
    r, w = fitted
    ctx = regime_context(p, w, "hmm2")
    tr = p.block_rows(w, "train")
    W = ctx.clusters.fit_weights(p.origin[tr])
    assert (pd.DataFrame(W, index=p.origin[tr]).groupby(level=0).nunique() == 1).all().all()
    np.testing.assert_array_equal(ctx.clusters.state.to_numpy(), r.month_table(p.M, w)["state"].to_numpy())
    assert not any(c in ("state", "p_stress") or c.startswith("pi_") for c in list(p.X.columns) + list(p.Z.columns))


def test_time_clusters_and_fallback(synth, fitted, caplog):
    p, _ = synth
    r, w = fitted
    ctx = regime_context(p, w, "hmm2")
    tr = w.months("train") - 1
    W = ctx.clusters.fit_weights(tr)
    assert np.array_equal(W.sum(1), np.ones(len(tr)))                      # each train month in one cluster
    tab = r.month_table(p.M, w)
    np.testing.assert_array_equal(W.argmax(1), (tab.loc[tr, "p_stress"] > 0.5).astype(int))
    lop = tab.copy()
    lop.loc[lop.index[:40], "state"] = 0                                    # 8 or fewer stress months
    with pytest.raises(ClusterTooSmall):
        TimeClusters(lop, 2).check(tr, 12)
    # a window with < 12 train months in a state falls back to regime="off", and says so
    M2 = p.M.copy()
    calm_until = w.train[0].start_time + pd.offsets.MonthEnd(40)
    M2.loc[M2.index <= calm_until, "rc_ew"] = 0.30 + 0.06 * np.random.default_rng(0).normal(
        size=(M2.index <= calm_until).sum())
    p2 = type(p)(X=p.X, y=p.y, Z=p.Z, M=M2, windows=p.windows, labels=p.labels, caps=p.caps, config=p.config)
    with caplog.at_level(logging.INFO, logger="saf.corrlib.regime.context"):
        ctx2 = regime_context(p2, w, "hmm2")
    assert ctx2.n_states == 1 and ctx2.effective == "off" and "hmm2 -> off" in ctx2.fallback
    assert any("falls back" in rec.message for rec in caplog.records)


def test_regime_recovery(synth, fitted):
    p, truth = synth
    r, w = fitted
    pi = r.filter(p.M, end=w.test[1].end_time)
    acc = (pi.to_numpy().argmax(1) == truth["daily_state"].reindex(pi.index).to_numpy()).mean()
    assert acc >= 0.85


def test_state_ordering_across_windows(synth):
    p, _ = synth
    fits = [RegimeModel("hmm2").fit(p.M, *fit_period(w)) for w in p.windows[:2]]
    end = p.windows[1].test[1].end_time
    a, b = (f.filter(p.M, end=end) for f in fits)
    common = a.index.intersection(b.index)
    assert (a.loc[common].to_numpy().argmax(1) == b.loc[common].to_numpy().argmax(1)).mean() > 0.97
    np.testing.assert_allclose(fits[0].means_, fits[1].means_, atol=0.02)


def test_no_regime_case(synth):
    p, _ = synth
    w = p.windows[0]
    r = RegimeModel("off").fit(p.M, *fit_period(w))
    tab = r.month_table(p.M, w)
    assert (tab["state"] == 0).all() and (tab["p_stress"] == 0).all()
    ctx = regime_context(p, w, "off")
    assert ctx.n_states == 1 and ctx.model is None and ctx.fallback is None
    assert (ctx.clusters.fit_weights(w.months("val") - 1) == 1).all()


def test_inner_fold_hmm_ignores_check_days(synth):
    p, _ = synth
    w = p.windows[0]
    f = inner_folds(w.months("train"), p.label_intervals)[1]
    a, b = fold_period(f.fit)
    assert b < pd.Period(ordinal=int(f.check[0]), freq="M").start_time
    r1 = RegimeModel("hmm2").fit(p.M, a, b)
    r2 = RegimeModel("hmm2").fit(_perturb_after(p.M, b), a, b)
    for k in PARAMS:
        assert r2.params_[k] == pytest.approx(r1.params_[k], rel=1e-9, abs=1e-12)
    ctx = regime_context(p, w, "hmm2")
    assert len(ctx.folds) == 4                       # one HMM refit per inner fold


# ------------------------------------------------------------------ K states (K is a hyperparameter)
def test_k_state_hmm_orders_states_and_labels_months(synth):
    p, _ = synth
    w = p.windows[0]
    r = RegimeModel("hmm3").fit(p.M, *fit_period(w))
    assert r.n_states == 3 and np.all(np.diff(r.means_) > 0)          # μ_0 < μ_1 < μ_2
    assert {"mu_2", "sigma_2", "p_22"} <= set(r.params_)
    tab = r.month_table(p.M, w)
    assert set(tab["state"]) <= {0, 1, 2}
    pi = r.filter(p.M, end=w.test[1].end_time)
    np.testing.assert_allclose(pi.sum(1), 1.0)
    np.testing.assert_allclose(tab["p_stress"].to_numpy(),            # p_stress = most stressed state
                               month_states(pi, tab.index.to_numpy())["p_stress"].to_numpy())
    with pytest.raises(ValueError):
        RegimeModel("hmm1")


def test_k_state_fallback_steps_down_one_state_at_a_time(synth):
    p, _ = synth
    w = p.windows[0]
    ctx = regime_context(p, w, "hmm4")                 # the planted process has two states
    assert ctx.n_states in (1, 2, 3, 4)
    if ctx.n_states < 4:
        assert ctx.fallback.startswith("hmm4 -> hmm3")
    assert ctx.effective == ("off" if ctx.n_states == 1 else f"hmm{ctx.n_states}")
    for fc in ctx.folds:                              # inner folds use the same number of states
        assert fc.clusters.n_states == ctx.n_states

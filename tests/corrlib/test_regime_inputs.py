"""Configurable HMM input sets: names, multi-column fit, causality, loader, search plumbing."""
import numpy as np
import pandas as pd
import pytest

from saf.corrlib import from_corrforecast
from saf.corrlib.regime import RegimeModel, fit_period, regime_context
from saf.corrlib.regime import regime_name
from saf.corrlib.regime.inputs import INPUT_SETS, expand_regimes, observations, parse_regime
from saf.corrlib.search import GridSearch, SearchSpace, params
from saf.corrlib.synthetic import write_corrforecast_run

PARAMS = ("mu_0", "mu_1", "sigma_0", "sigma_1", "p_00", "p_11")


def test_parse_regime():
    assert parse_regime("off") == (1, ())
    assert parse_regime("hmm2") == (2, ("rc_ew",)) == parse_regime("hmm2:A")
    assert parse_regime("hmm3") == (3, ("rc_ew",))
    assert parse_regime("hmm4:D") == (4, INPUT_SETS["D"])
    assert parse_regime("hmm2:rc_ew+rv_ew") == (2, ("rc_ew", "rv_ew"))
    for bad in ("hmm1", "hmm", "hmm2:", "hmm2:rc_ew+rc_ew", "hmm2:not a column", "HMM2"):
        with pytest.raises(ValueError):
            parse_regime(bad)


def test_fallback_names_keep_the_input_set():
    assert regime_name(2, "hmm3:D") == "hmm2:D" and regime_name(1, "hmm3:D") == "off"
    assert regime_name(3) == "hmm3" and regime_name(2, "hmm4:rc_ew+rv_ew") == "hmm2:rc_ew+rv_ew"


def test_expand_regimes():
    assert expand_regimes(("off", "hmm2", "hmm3"), ("A", "D")) == ("off", "hmm2", "hmm2:D", "hmm3", "hmm3:D")
    assert expand_regimes(("hmm2",)) == ("off", "hmm2")
    with pytest.raises(ValueError):
        expand_regimes(("hmm2",), ("not a set",))


def test_default_set_is_the_original_model(synth):
    p, _ = synth
    w = p.windows[0]
    base = RegimeModel("hmm2").fit(p.M, *fit_period(w))
    for name in ("hmm2:A", "hmm2:rc_ew"):
        r = RegimeModel(name).fit(p.M, *fit_period(w))
        for k in PARAMS:
            assert r.params_[k] == base.params_[k]
        np.testing.assert_array_equal(r.filter(p.M).to_numpy(), base.filter(p.M).to_numpy())
    assert base.n_params_ == 7 and np.isclose(base.bic_, -2 * base.loglik_ + 7 * np.log(base.n_obs_))


def test_multi_column_fit_filter_and_states(synth):
    p, _ = synth
    w = p.windows[0]
    r = RegimeModel("hmm2:D").fit(p.M, *fit_period(w))
    assert r.columns == INPUT_SETS["D"] and r.covars_.shape == (2, 3, 3) and r.means_full_.shape == (2, 3)
    assert r.means_[0] < r.means_[1]                                  # the first column orders the states
    assert r.n_params_ == 2 * 3 + 2 * 6 + 3
    pi = r.filter(p.M, end=w.test[1].end_time)
    assert np.allclose(pi.sum(axis=1), 1.0) and pi.shape[1] == 2
    tab = r.month_table(p.M, w)
    assert set(tab["state"]) <= {0, 1} and tab["p_stress"].between(0, 1).all()
    assert len(tab) == len(np.concatenate([w.months(b) for b in ("train", "val", "test")]))


def test_multi_column_fit_is_causal_and_standardises_on_fit_days(synth):
    p, _ = synth
    w = p.windows[0]
    a, b = fit_period(w)
    r = RegimeModel("hmm2:D").fit(p.M, a, b)
    M2 = p.M.copy()
    late = M2.index > b
    M2.loc[late] = M2.loc[late].to_numpy()[::-1] * 1.3                # scrambled future
    r2 = RegimeModel("hmm2:D").fit(M2, a, b)
    np.testing.assert_allclose(r2.loc_, r.loc_, rtol=1e-12)
    np.testing.assert_allclose(r2.scale_, r.scale_, rtol=1e-12)
    np.testing.assert_allclose(r2.means_full_, r.means_full_, rtol=1e-9, atol=1e-12)
    # a day's probability depends on the past only
    full = r.filter(p.M)
    cut = r.filter(p.M, end=full.index[300])
    np.testing.assert_allclose(cut.to_numpy(), full.to_numpy()[:301], rtol=1e-12)


def test_fisher_only_for_several_columns(synth):
    p, _ = synth
    one = observations(p.M, ("rc_ew",))
    two = observations(p.M, ("rc_ew", "rv_ew"))
    np.testing.assert_array_equal(one[:, 0], p.M["rc_ew"].to_numpy())
    np.testing.assert_allclose(two[:, 0], np.arctanh(p.M["rc_ew"].to_numpy()))
    np.testing.assert_array_equal(two[:, 1], p.M["rv_ew"].to_numpy())


def test_missing_column_is_a_clear_error(synth):
    p, _ = synth
    with pytest.raises(KeyError, match="pc2_5_share"):
        RegimeModel("hmm2:F").fit(p.M, *fit_period(p.windows[0]))


def test_context_and_search_with_two_input_sets(synth):
    p, _ = synth
    w = p.windows[0]
    ctx = regime_context(p, w, "hmm2:D")
    assert ctx.regime == "hmm2:D" and ctx.n_states in (1, 2)
    assert ctx.effective in ("off", "hmm2:D")
    space = SearchSpace(regime=("off", "hmm2", "hmm2:D"), leg1=[("gbt", params(dict(learning_rate=0.1, num_leaves=7,
                        min_child_samples=20)))], max_leaves=(1,), min_leaf_pairs=(3,), lam_var=(0.0,), lam=(0.0,),
                        rho=(0.5,), link=("tanh",), per_leaf=(False,), max_configs_per_stage=4, max_train_pairs=2000,
                        min_pairs_per_pool=3)
    gs = GridSearch(p, w, space)
    gs.run()
    seen = {e.config.regime for e in gs.evaluated.values() if e.stage == "1-hmm"}
    assert seen == {"off", "hmm2", "hmm2:D"}
    assert gs.hmm_context("hmm2:D") is gs._ctx["hmm2:D"]


def test_loader_adds_the_regime_daily_columns(synth, tmp_path):
    p, _ = synth
    run = write_corrforecast_run(p, tmp_path / "run")
    dates = p.M.index
    extra = pd.DataFrame({"date": dates.to_numpy().astype("datetime64[s]"),
                          "pc2_5_share": np.linspace(0.1, 0.2, len(dates)),
                          "rc_ew": 99.0})                              # a duplicate name never overwrites
    extra.to_parquet(run / "features" / "regime_daily.parquet", index=False)
    q = from_corrforecast(run, validate=False)
    assert "pc2_5_share" in q.M.columns and q.M["rc_ew"].between(-1, 1).all()
    np.testing.assert_allclose(q.M["pc2_5_share"].to_numpy(), extra["pc2_5_share"].to_numpy())

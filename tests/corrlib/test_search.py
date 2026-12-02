"""Milestone 6: grid search with ablation, rolling runner, CorrelationForecaster, out of sample."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from saf.corrlib import CorrelationForecaster, from_corrforecast
from saf.corrlib.assembly import project_predictions
from saf.corrlib.models import LocalLinearTree
from saf.corrlib.models.tree_leg import TreeLeg
from saf.corrlib.regime import regime_context
from saf.corrlib.search import COMPONENTS, Config, GridSearch, RollingRunner, SearchSpace, params


def small_space(**kw) -> SearchSpace:
    base = dict(regime=("off", "hmm2"),
                leg1=[("gbt", params(dict(learning_rate=0.1, num_leaves=15, min_child_samples=200)))],
                max_leaves=(1, 4), min_leaf_pairs=(20,), lam_var=(0.0, 1.0), lam=(0.0, 1e-3), rho=(0.5,),
                link=("tanh", "identity"), per_leaf=(True, False), leg_lam_grid=(0.0, 1e-3, 1e-1),
                leg_rho_grid=(0.0, 1.0), max_train_pairs=None, per_leaf_budget_frac=0.5)
    base.update(kw)
    return SearchSpace(**base)


@pytest.fixture(scope="module")
def planted(small):
    p, _ = small
    fc = CorrelationForecaster(p, small_space()).fit()
    return p, fc, fc.evaluate()


@pytest.fixture(scope="module")
def null_run(null_small):
    p, _ = null_small
    fc = CorrelationForecaster(p, small_space(leg1=[])).fit()
    return p, fc


# ------------------------------------------------------------------ ablation and selection
def test_ablation_table_has_every_component(planted):
    _, fc, rep = planted
    ab = rep["ablation"]
    for w in [r.window for r in fc.runner.results] + ["pooled"]:
        assert set(ab.loc[ab["window"] == w, "component"]) == set(COMPONENTS)
    pooled = ab[ab["window"] == "pooled"].set_index("component")
    assert pooled.loc["hmm", "kept (share of windows when pooled)"] == 1.0
    assert pooled.loc["tree", "kept (share of windows when pooled)"] == 1.0
    assert pooled.loc["hmm", "cw_p_value"] < 0.05 and pooled.loc["tree", "cw_p_value"] < 0.05


def test_no_regime_case_end_to_end(small):
    p, _ = small
    fc = CorrelationForecaster(p, small_space(regime=("off",), leg1=[], max_leaves=(1, 4), per_leaf=(False,)),
                               windows=[0]).fit()
    r = fc.runner.results[0]
    assert r.selected.regime == "off" and (r.test_regime == 0).all()
    assert np.isfinite(fc.predict()).all()


def test_regime_fallback_is_reported(small):
    p, _ = small
    M2 = p.M.copy()
    M2["rc_ew"] = 0.30 + 0.06 * np.random.default_rng(1).normal(size=len(M2))   # (almost) no stress months
    M2.loc[M2.index.month == 3, "rc_ew"] += 0.25                               # one stress month a year
    p2 = type(p)(X=p.X, y=p.y, Z=p.Z, M=M2, windows=p.windows, labels=p.labels, caps=p.caps, config=p.config)
    fc = CorrelationForecaster(p2, small_space(leg1=[], max_leaves=(1,), per_leaf=(False,)), windows=[0]).fit()
    rep = fc.evaluate()
    assert rep["regimes"]["hmm2_fallback"].iloc[0].startswith("hmm2 -> off")
    assert any("fell back to 'off'" in n for n in rep["notes"])
    assert fc.runner.results[0].selected.regime == "off"


def test_ablation_null_switches_off_hmm_and_tree(null_run):
    _, fc = null_run
    sel = [r.selected.on() for r in fc.runner.results]
    assert np.mean([not s["hmm"] for s in sel]) > 0.5
    assert np.mean([not s["tree"] for s in sel]) > 0.5


def test_every_grid_has_off_settings_and_all_permutations(planted):
    _, fc, _ = planted
    tab = fc.runner.results[0].search.table
    final = tab[tab["stage"] == "final"]
    for comp in COMPONENTS:
        assert final[f"on_{comp}"].any() and (~final[f"on_{comp}"]).any(), comp
    assert not (~final["on_leg1"] & ~final["on_leg2"]).any()          # at least one leg is always on
    with pytest.raises(ValueError):
        Config(leg1="off", leg2=False)


def test_selection_rule_simplest_within_one_se(planted):
    _, fc, _ = planted
    for r in fc.runner.results:
        ok = r.search.table[r.search.table["status"] == "ok"]
        best = ok["r2_rel"].max()
        sel = ok[ok["selected"]].iloc[0]
        assert best - sel["r2_rel"] <= sel["se"] + 1e-12
        within = ok[best - ok["r2_rel"] <= ok["se"] + 1e-12]
        assert sel["complexity"] == within["complexity"].min()


def test_staged_search_and_random_fallback(small):
    p, _ = small
    gs = GridSearch(p, p.windows[0], small_space(max_configs_per_stage=3, lam=(0.0, 1e-3, 1e-2, 1e-1)))
    res = gs.run()
    stages = res.table.groupby("stage").size()
    assert set(stages.index) >= {"1-hmm", "2.1-leg1", "2.2-tree", "2.2-penalty", "2.2-per-leaf", "final"}
    assert stages["2.2-penalty"] <= 3
    assert {e.config.regime for e in gs.evaluated.values() if e.stage == "1-hmm"} == {"off", "hmm2"}
    # regime fits are cached per (window, regime): one window fit + one per inner fold
    assert len([k for k in gs._hmm if k[-1] == "window"]) == 1
    assert len(gs._hmm) == 1 + 4


# ------------------------------------------------------------------ no refit, no y, warm starts
def test_no_refit_after_selection(planted):
    p, fc, _ = planted
    r = fc.runner.results[0]
    w = next(x for x in p.windows if x.window == r.window)
    cfg = r.selected
    sp = fc.space
    ctx = regime_context(p, w, cfg.regime)
    tr, te = p.block_rows(w, "train"), p.block_rows(w, "test")
    parts = []
    if cfg.leg1 != "off":
        parts.append(TreeLeg(**cfg.leg1_kwargs()).fit(p.X[tr], p.y[tr], p.Z[tr], ctx).predict(p.X[te], p.Z[te], ctx))
    if cfg.leg2:
        m = LocalLinearTree(**cfg.leg2_kwargs(), lam_grid=sp.leg_lam_grid, rho_grid=sp.leg_rho_grid)
        assert not cfg.per_leaf                       # (per-leaf runs depend on the window's time budget)
        parts.append(m.fit(p.X[tr], p.y[tr], p.Z[tr], ctx).predict(p.X[te], p.Z[te], ctx))
    manual = project_predictions(sum(parts) / len(parts))
    np.testing.assert_allclose(r.test_pred.to_numpy(), manual.to_numpy(), atol=1e-10)


def test_no_y_at_prediction(planted):
    p, fc, _ = planted
    r = fc.runner.results[0]
    w = next(x for x in p.windows if x.window == r.window)
    gs = r.search
    te = p.block_rows(w, "test")
    assert r.test_pred.index.equals(p.X[te].index)
    # forecasts come from models fitted on train rows; test labels are only read in evaluate()
    p2 = type(p)(X=p.X, y=p.y.where(~te), Z=p.Z, M=p.M, windows=p.windows, labels=p.labels, caps=p.caps,
                 config=p.config)
    gs2 = GridSearch(p2, w, fc.space)
    gs2.evaluate(r.selected, "check")
    np.testing.assert_allclose(gs2.forecast(r.selected, "test").to_numpy(), r.test_pred.to_numpy(), atol=1e-10)


def test_warm_start_cold_equals_warm(small):
    p, _ = small
    sp = small_space(regime=("off",), leg1=[], max_leaves=(1, 2), link=("identity",), per_leaf=(False,),
                     lam=(0.0, 1e-3), rho=(0.5,))
    cold = RollingRunner(p, sp, windows=[0, 1], warm_start=False).run()
    warm = RollingRunner(p, sp, windows=[0, 1], warm_start=True).run()
    for a, b in zip(cold.results, warm.results):
        assert a.selected == b.selected
        np.testing.assert_allclose(a.test_pred.to_numpy(), b.test_pred.to_numpy(), atol=1e-8)


# ------------------------------------------------------------------ out of sample
def test_end_to_end_beats_har(planted):
    _, fc, rep = planted
    oos = rep["oos"]
    row = oos[(oos["model"] == "corrlib") & (oos["period"] == "full")].iloc[0]
    assert row["R2_EW"] > 0 and row["DM_p"] < 0.05
    assert rep["n_test_months"] == 6 * len(fc.runner.results)
    assert set(rep["breakdown"]["grouping"]) >= {"regime", "window", "leaf", "sector_pair", "subperiod"}
    assert len(rep["coefficients"]) and len(rep["coefficient_stability"]) and len(rep["leaf_equality"])


def test_out_of_sample_evaluated_once(planted):
    _, fc, _ = planted
    with pytest.raises(RuntimeError, match="already"):
        fc.evaluate()


def test_test_blocks_tile_and_identical_rows(planted):
    p, fc, _ = planted
    preds = fc.runner.predictions()
    months = np.unique(pd.PeriodIndex(preds.index.get_level_values("t"), freq="M").asi8 + 1)
    tested = np.concatenate([w.months("test") for w in p.usable_windows()])
    np.testing.assert_array_equal(months, tested)
    assert preds[["corrlib", "HAR"]].notna().all().all()         # same rows for model and HAR


def test_har_on_test_uses_train_plus_validation(planted):
    from saf.corrlib.models import HARModel
    p, fc, _ = planted
    r = fc.runner.results[1]
    w = next(x for x in p.windows if x.window == r.window)
    ols = p.block_rows(w, "train") | p.block_rows(w, "val")
    te = p.block_rows(w, "test")
    ref = project_predictions(HARModel().fit(p.X[ols], p.y[ols]).predict(p.X[te]))
    np.testing.assert_allclose(r.test_har.to_numpy(), ref.to_numpy(), atol=1e-12)


def test_write_predictions(planted, tmp_path):
    _, fc, _ = planted
    files = fc.write_predictions(tmp_path / "corrlib" / "synthetic")
    assert len(files) == len(fc.runner.results)


def test_refit_on_train_plus_val_option(small):
    p, _ = small
    sp = small_space(regime=("off",), leg1=[], max_leaves=(1,), link=("identity",), per_leaf=(False,), lam=(1e-3,))
    a = RollingRunner(p, sp, windows=[0]).run()
    b = RollingRunner(p, sp, windows=[0], refit_on_train_plus_val=True).run()
    assert not np.allclose(a.results[0].test_pred.to_numpy(), b.results[0].test_pred.to_numpy())
    assert any("refit_on_train_plus_val" in n for n in b._notes())


# ------------------------------------------------------------------ smoke test on a real corrforecast run
@pytest.mark.skipif(not os.environ.get("CORRFORECAST_RUN_DIR"),
                    reason="set CORRFORECAST_RUN_DIR to a corrforecast run with market_daily.parquet, "
                           "labels.parquet and splits.json (corrforecast does not write them yet)")
def test_smoke_on_corrforecast_run():
    run = Path(os.environ["CORRFORECAST_RUN_DIR"])
    panel = from_corrforecast(run)
    fc = CorrelationForecaster(panel, small_space(min_leaf_pairs=(50,)), windows=[panel.usable_windows()[0].window])
    fc.fit()
    assert np.isfinite(fc.predict()).all()

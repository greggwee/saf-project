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
                leg_rho_grid=(0.0, 1.0), max_train_pairs=None, per_leaf_budget_frac=0.5, psd=(False,),
                lasso_benchmark=False)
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
    # the planted split is on a feature: either Leg 2's model tree or Leg 1's GBT can carry it
    assert all(r.selected.on()["tree"] or r.selected.on()["leg1"] for r in fc.runner.results)
    assert pooled.loc["tree", "kept (share of windows when pooled)"] >= 0.5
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
    assert rep["regimes"]["regime_fallback"].iloc[0].startswith("hmm2 -> off")
    assert any("fell back to fewer states" in n for n in rep["notes"])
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
        if comp in ("psd", "denoised"):       # small_space() leaves PSD out (speed); the denoised
            assert not final[f"on_{comp}"].any()   # feature set is searched in coordinate mode only
            continue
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


# ------------------------------------------------------------------ K, PSD, random search, relevance
def test_k_is_tuned_and_psd_searched(small):
    p, _ = small
    sp = small_space(regime=("off", "hmm2", "hmm3"), leg1=[], max_leaves=(1,), lam=(0.0,), per_leaf=(False,),
                     link=("identity",), psd=(False, True), lasso_benchmark=True)
    gs = GridSearch(p, p.windows[0], sp)
    res = gs.run()
    stage1 = {e.config.regime for e in gs.evaluated.values() if e.stage == "1-hmm"}
    assert stage1 == {"off", "hmm2", "hmm3"}
    assert {e.config.psd for e in gs.evaluated.values() if e.stage == "2.2-penalty"} == {False, True}
    lasso = [e.config for e in gs.evaluated.values() if e.stage == "bench-lasso"]
    assert lasso and all(c.rho == 1.0 and c.link == "identity" and c.regime == "off" for c in lasso)
    assert "psd" in set(res.ablation["component"])
    assert {"K", "psd", "lam", "description"} <= set(res.table.columns)


def test_random_mode_draws_within_ranges_and_is_reproducible(small):
    p, _ = small
    from saf.corrlib.search import fast_space
    sp = fast_space(regime=("off", "hmm2"), max_leaves=(1, 2, 4), min_leaf_pairs_range=(10, 40),
                    n_random={"leg1": 2, "tree": 2, "penalty": 4}, psd=(False,), max_train_pairs=None,
                    gbt_ranges={"learning_rate": (0.05, 0.2), "num_leaves": (7, 15), "min_child_samples": (50, 200)},
                    leg1_kinds=("gbt",), per_leaf=(False,))
    a = GridSearch(p, p.windows[0], sp)
    ra = a.run()
    b = GridSearch(p, p.windows[0], sp)
    rb = b.run()
    assert ra.selected == rb.selected and list(a.evaluated) == list(b.evaluated)
    for e in a.evaluated.values():
        c = e.config
        if e.stage == "2.2-penalty" and c.lam > 0:
            assert sp.lam_range[0] <= c.lam <= sp.lam_range[1] and 0.0 <= c.rho <= 1.0
        if e.stage == "2.2-tree" and c.max_leaves > 1:
            assert 10 <= c.min_leaf_pairs <= 40
        if c.leg1 == "gbt":
            prm = dict(c.leg1_params)
            assert 0.05 <= prm["learning_rate"] <= 0.2 and 7 <= prm["num_leaves"] <= 15
    assert any(e.stage == "final" for e in a.evaluated.values())          # one-at-a-time ablation ran
    assert sp.ablation == "one_off"


def test_hyperparameter_relevance_and_families(planted):
    p, fc, rep = planted
    hp = rep["hyperparameters"]
    assert {"hyperparameter", "value", "n_windows", "mean_best_val_R2", "mean_gap_to_best",
            "share_selected"} <= set(hp.columns)
    assert {"K", "max_leaves", "lam"} <= set(hp["hyperparameter"])
    assert (hp["mean_gap_to_best"] >= -1e-12).all()
    for h, d in hp.groupby("hyperparameter"):
        assert d["share_selected"].sum() <= 1.0 + 1e-12
    oos = rep["oos"]
    assert {"corrlib", "leg2_no_regime", "hmm_leg2"} <= set(oos["model"])
    assert {"BLT_DM_EW_p"} <= set(oos.columns)


def test_complexity_counts_extra_states():
    assert Config(regime="hmm3").complexity == Config(regime="hmm2").complexity + 1
    assert Config(regime="off").complexity == Config(regime="hmm2").complexity - 1
    with pytest.raises(ValueError):
        Config(regime="hmm1")


# ------------------------------------------------------------------ Leg 2 grid (coordinate search)
def test_leg2_space_grids():
    from saf.corrlib.search import leg2_space
    from saf.corrlib.search.space import LAM_GRID, LAM_VAR_GRID, RHO_GRID
    sp = leg2_space()
    assert len(sp.lam_var) == len(sp.lam) == len(sp.rho) == 15
    assert sp.lam_var == LAM_VAR_GRID and sp.lam == LAM_GRID and sp.rho == RHO_GRID
    assert sp.lam_var[0] == 0.0 and sp.lam_var[1] == 0.01 and sp.lam_var[-1] == 100.0
    assert sp.lam[0] == 0.0 and sp.lam[1] == 1e-5 and sp.lam[-1] == 0.1
    assert sp.rho[0] == 0.0 and sp.rho[1] == 0.071 and 0.5 in sp.rho and sp.rho[-1] == 1.0
    assert all(np.diff(g).min() > 0 for g in (sp.lam_var, sp.lam, sp.rho))
    assert all(float(f"{v:.2g}") == v for v in sp.lam_var + sp.lam + sp.rho)      # 2 significant digits
    assert sp.leg1 == [] and sp.leg1_kinds == () and sp.link == ("tanh",) and sp.psd == (True,)
    assert sp.max_leaves == (1, 100) and sp.split_lam_var == (0.0, 1e-2, 1e-1) and sp.min_leaf_pairs == (500,) and sp.max_train_pairs == 60_000
    assert sp.max_path_evals == 60 and sp.min_rel_gain == 1e-7 and sp.refresh_growth == 1.1
    assert sp.regime == ("off", "hmm2") and "leg1" not in sp.components and sp.penalized_splits


def _leg2_small(**kw):
    from saf.corrlib.search import leg2_space
    base = dict(max_leaves=(1, 4), min_leaf_pairs=(20,), lam_var=(0.0, 1.0), lam=(0.0, 1e-3, 1e-2),
                rho=(0.0, 0.5, 1.0), max_train_pairs=None, min_pairs_per_pool=3, leg_lam_grid=(0.0, 1e-3),
                leg_rho_grid=(0.5,), psd=(False,), n_passes=1)
    base.update(kw)
    return leg2_space(**base)


def test_coordinate_search_stages_and_ablation_without_leg1(small):
    p, _ = small
    gs = GridSearch(p, p.windows[0], _leg2_small())
    res = gs.run()
    t = res.table
    assert (t["leg1_kind"] == "off").all()
    stages = set(t["stage"])
    assert {"1-hmm", "2-tree", "3-lam-1", "final"} <= stages
    assert set(t.loc[t["stage"] == "1-hmm", "config"].str.extract(r"regime=(\S+)")[0]) == {"off", "hmm2"}
    tree_on = t[(t["stage"] == "2-tree") & (t["max_leaves"] > 1)]
    sp = _leg2_small()
    assert sorted(tree_on["split_lam_var"]) == sorted(sp.split_lam_var)   # one tree per growth λ_var
    assert (tree_on["lam_var"] == tree_on["split_lam_var"]).all()          # leaf fit starts there
    assert set(res.ablation["component"]) == {"hmm", "tree", "var", "enet", "per_leaf", "denoised"}
    sel = res.selected
    assert sel.leg1 == "off" and sel.link == "tanh"
    # the selected configuration is the simplest within one SE among in-space configurations
    ok = t[t["status"].str.startswith("ok") & (t["link"] == "tanh")]
    best = ok["r2_rel"].max()
    within = ok[best - ok["r2_rel"] <= ok["se"]]
    assert t.loc[t["selected"], "complexity"].iloc[0] == within["complexity"].min()


def test_coordinate_search_sweeps_each_penalty_on_its_grid(small):
    p, _ = small
    sp = _leg2_small()
    gs = GridSearch(p, p.windows[0], sp)
    gs.run()
    t = gs.table()
    # a value already evaluated in an earlier stage keeps that stage's label (cache)
    lam_sweep = t[t["stage"] == "3-lam-1"]
    assert len(lam_sweep) >= len(sp.lam) - 1 and set(lam_sweep["lam"]) <= set(sp.lam)
    assert set(t["lam"].dropna()) >= set(sp.lam)
    var_sweep = t[t["stage"] == "3-lam_var-1"]
    if len(var_sweep):                                                  # only when the tree is on
        assert (var_sweep["max_leaves"] > 1).all() and set(var_sweep["lam_var"]) <= set(sp.lam_var)
        assert len(var_sweep) >= len(sp.lam_var) - 1


def test_lam_var_is_irrelevant_without_the_tree():
    from saf.corrlib.search import switch_off
    c = Config(max_leaves=4, lam_var=3.0, lam=1e-3, per_leaf=True, psd=True, penalized_splits=True)
    off = switch_off(c, "tree")
    assert off.max_leaves == 1 and off.lam_var == 0.0 and not off.per_leaf
    assert Config(max_leaves=1, lam_var=3.0).leg2_key == Config(max_leaves=1, lam_var=0.0).leg2_key
    assert not Config(max_leaves=1, lam_var=3.0).on()["var"]
    # the tree's cache key carries the split rule and its growth λ_var, never the leaf-fit penalties
    a = Config(max_leaves=4, penalized_splits=True, lam=1e-3, split_lam_var=0.0)
    assert a.tree_key == a.with_(lam=1e-2, lam_var=5.0).tree_key != a.with_(penalized_splits=False).tree_key
    assert Config(max_leaves=1, penalized_splits=True).tree_key == Config(max_leaves=1).tree_key
    assert c.complexity_of(("hmm", "tree", "var", "enet", "per_leaf")) == 4


def test_leg2_run_reports_both_benchmarks_blt_and_trees(small):
    """One window of the leg2 search, evaluated: R² against HAR and against LW for every model,
    the BLT lasso replication as a row, the tuned LW parameters and the tree size diagnostics."""
    p, _ = small
    runner = RollingRunner(p, _leg2_small(max_leaves=(1, 4, 8), max_path_evals=4), windows=[0]).run()
    rep = runner.evaluate()
    full = rep["oos"][rep["oos"]["period"] == "full"].set_index("model")
    assert {"corrlib", "blt_lasso", "LW", "HAR"} <= set(full.index)
    assert full[["R2_EW_LW", "R2_VW_LW"]].drop(index="LW").notna().all().all()
    assert np.isclose(full.loc["LW", "R2_EW_LW"], 0.0) and np.isnan(full.loc["HAR", "R2_EW"])
    y = p.y.reindex(runner.predictions().index)
    pr = runner.predictions()
    keep = y.notna()
    sse = lambda c: float(((pr[c] - y)[keep] ** 2).sum())
    assert np.isclose(full.loc["corrlib", "R2_EW_LW"], 1 - sse("corrlib") / sse("LW"))
    lw = rep["lw_benchmark"]
    assert len(lw) == 1 and lw["k"].iloc[0] in (1, 5, 21) and 0 <= lw["delta"].iloc[0] <= 1
    trees = rep["trees"]
    assert set(trees["max_leaves"]) == {4, 8} and (trees["leaves"] <= trees["grown_leaves"]).all()
    t = runner.results[0].search.table
    assert "r2_rel_lw" in t and (t.loc[t["max_leaves"] == 1, "leaves"].str.split("/").explode() == "1").all()


# ------------------------------------------------------------------ denoised feature set (Leg 2)
def _with_denoised(p, noise=0.0, seed=0):
    from dataclasses import replace
    rng = np.random.default_rng(seed)
    Xd = p.X + noise * rng.normal(size=p.X.shape) * p.X.std().to_numpy()[None, :]
    return replace(p, Xd=Xd)


def test_denoised_feature_set_is_searched_and_ablated(small):
    p, _ = small
    q = _with_denoised(p, noise=2.0)                                   # a much noisier "denoised" set
    gs = GridSearch(q, q.windows[0], _leg2_small())
    res = gs.run()
    t = res.table
    dn = t[t["stage"] == "1b-features"]                               # the raw twin was scored in stage 1
    assert len(dn) == 1 and dn["features"].iloc[0] == "denoised"
    twin = t.set_index("config")["r2_rel"][dn["config"].iloc[0].replace(",denoised", "")]
    assert twin > dn["r2_rel"].iloc[0]                                 # Leg 2 really used Xd
    assert res.selected.features == "raw"
    assert "denoised" in set(res.ablation["component"])
    # same features in both sets: identical scores, but separate fits and cache keys
    same = _with_denoised(p, noise=0.0)
    gs2 = GridSearch(same, same.windows[0], _leg2_small(n_passes=0, per_leaf=(False,)))
    gs2.run()
    t2 = gs2.table()
    dn2 = t2[t2["stage"] == "1b-features"]
    assert np.isclose(t2.set_index("config")["r2_rel"][dn2["config"].iloc[0].replace(",denoised", "")],
                      dn2["r2_rel"].iloc[0])
    c = Config(max_leaves=4, features="denoised")
    assert c.tree_key != c.with_(features="raw").tree_key and c.on()["denoised"]


def test_denoised_absent_skips_the_stage(small):
    p, _ = small
    gs = GridSearch(p, p.windows[0], _leg2_small(n_passes=0))
    gs.run()
    assert "1b-features" not in set(gs.table()["stage"])
    with pytest.raises(KeyError, match="denoised"):
        p.features("denoised")


def test_loader_reads_the_denoised_features(synth, tmp_path):
    from saf.corrlib.synthetic import write_corrforecast_run
    p, _ = synth
    run = write_corrforecast_run(p, tmp_path / "run")
    idx = p.X.index
    keep = np.arange(len(idx)) % 3 != 0                                 # a third of the rows missing
    d = pd.DataFrame(0.5 * p.X.to_numpy()[keep], columns=p.X.columns)
    d.insert(0, "j", idx.get_level_values("j")[keep]); d.insert(0, "i", idx.get_level_values("i")[keep])
    d.insert(0, "month", idx.get_level_values("t")[keep])
    part = run / "features" / "denoised" / "year=2010"
    part.mkdir(parents=True)
    d.to_parquet(part / "part.parquet", index=False)
    (part.parent / "source.json").write_text("{}")                     # build_denoised.py writes it there
    q = from_corrforecast(run, validate=False)
    Xd = q.features("denoised")
    assert list(Xd.columns) == list(q.X.columns) and Xd.index.equals(q.X.index)
    x = q.X.reindex(idx)
    np.testing.assert_allclose(Xd.reindex(idx).to_numpy()[keep], 0.5 * x.to_numpy()[keep])
    np.testing.assert_allclose(Xd.reindex(idx).to_numpy()[~keep], x.to_numpy()[~keep])   # filled with raw
    assert q.meta["n_denoised_values_filled_raw"] == (~keep).sum() * p.X.shape[1]


def test_growth_lam_var_keys_the_tree_and_survives_the_leaf_sweep():
    a = Config(max_leaves=4, penalized_splits=True, lam_var=0.1, split_lam_var=0.1)
    assert a.tree_key != a.with_(split_lam_var=1.0).tree_key           # a different tree per growth value
    assert a.tree_key == a.with_(lam_var=5.0).tree_key                  # the leaf sweep reuses the tree
    assert a.with_(split_lam_var=None).growth_lam_var == 0.1 and a.with_(lam_var=3.0).growth_lam_var == 0.1
    assert Config(max_leaves=4, lam_var=2.0).tree_key == Config(max_leaves=4, lam_var=0.0).tree_key  # ridge-z rule
    from saf.corrlib.search import switch_off
    assert switch_off(a, "tree").split_lam_var is None
    assert "pen-splits(var=0.1)" in a.label()


def test_growth_lam_var_changes_the_grown_tree(small):
    """λ_var = 0 in the split search grows the planted split; a huge λ_var keeps one leaf."""
    p, truth = small
    w = p.windows[0]
    ctx = regime_context(p, w, "hmm2")
    tr = p.block_rows(w, "train")
    kw = dict(max_leaves=4, min_leaf_pairs=20, lam=1e-3, lam_var=1.0, penalized_splits=True)
    free = LocalLinearTree(split_lam_var=0.0, **kw).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    tied = LocalLinearTree(split_lam_var=1e9, **kw).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    assert max(r["grown_leaves"] for r in free.tree_report_) > 1
    assert all(r["grown_leaves"] == 1 for r in tied.tree_report_)


def test_growth_without_elastic_net_grows_larger_trees(small):
    """The per-leaf elastic net in the split gain costs N·λ‖β‖² per new leaf: growing at λ = 0
    (split_lam = 0, the leg2 default) gives trees at least as large as growing at the leaf λ."""
    from saf.corrlib.search import leg2_space
    p, _ = small
    w = p.windows[0]
    ctx = regime_context(p, w, "hmm2")
    tr = p.block_rows(w, "train")
    kw = dict(max_leaves=40, min_leaf_pairs=20, lam=0.01, lam_var=0.0, split_lam_var=0.0, penalized_splits=True,
              min_rel_gain=1e-7, prune=False)
    with_net = LocalLinearTree(**kw).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    no_net = LocalLinearTree(split_lam=0.0, **kw).fit(p.X[tr], p.y[tr], p.Z[tr], ctx)
    g = lambda m: sum(r["grown_leaves"] for r in m.tree_report_)
    assert g(no_net) > 2 * g(with_net)                                   # [15, 25] vs [4, 1] leaves
    assert leg2_space().split_lam == 0.0 and SearchSpace().split_lam is None

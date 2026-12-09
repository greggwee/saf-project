"""Rolling over windows: search per window, forecast its test block once, evaluate once at the end."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from ..assembly import project_predictions
from ..evaluation.metrics import (cross_stock_dm, monthly_loss, relative_r2, report, subperiod_labels,
                                  value_weights)
from ..inputs.panel import Panel
from ..models.base import origin_ordinals
from ..models.har import HARModel
from ..models.local_linear import LocalLinearTree
from ..names import ALL_FEATURES
from ..significance import (clark_west, coefficient_stability, coefficient_tests, diebold_mariano,
                            leaf_equality_test)
from .grid import GridSearch, SearchResult
from .space import Config, SearchSpace

log = logging.getLogger(__name__)

SUBPERIODS = [(2008, 2011), (2012, 2015), (2016, 2020), (2021, 2026)]

#: Restricted model families reported next to the selected model (best validation R² within each,
#: forecast on test like the selected one). Names are the `model` column of oos.csv.
FAMILIES = {
    "blt_lasso": lambda c: (c.regime == "off" and c.leg1 == "off" and c.leg2 and c.max_leaves == 1
                            and c.link == "identity" and c.rho == 1.0 and not c.psd),
    "leg2_no_regime": lambda c: c.regime == "off" and c.leg1 == "off" and c.leg2,
    "leg1_no_regime": lambda c: c.regime == "off" and c.leg1 != "off" and not c.leg2,
    "hmm_leg1": lambda c: c.regime != "off" and c.leg1 != "off" and not c.leg2,
    "hmm_leg2": lambda c: c.regime != "off" and c.leg1 == "off" and c.leg2,
    "leg2_denoised": lambda c: c.leg1 == "off" and c.leg2 and c.features == "denoised",
}


@dataclass
class WindowResult:
    window: int
    search: SearchResult
    selected: Config
    test_pred: pd.Series                     # projected, selected configuration (train-fitted)
    test_har: pd.Series                      # projected HAR fitted on train ∪ validation
    test_regime: pd.Series                   # ŝ_t per test row
    test_leaf: pd.Series | None
    pair_preds: dict = field(default_factory=dict)      # component -> (big, small) projected test preds
    coef_tests: pd.DataFrame | None = None
    leaf_tests: list = field(default_factory=list)
    regime_summary: dict = field(default_factory=dict)
    short_train: bool = False
    family_preds: dict = field(default_factory=dict)     # family -> projected test preds
    family_configs: dict = field(default_factory=dict)   # family -> Config
    test_lw: pd.Series | None = None         # projected LW-shrinkage benchmark, (k, δ) tuned on validation
    lw_params: dict = field(default_factory=dict)


class RollingRunner:
    """Run `GridSearch` once per usable window, forecast each test block with the selected,
    train-fitted configuration (no refit), and evaluate out of sample once after the last window."""

    def __init__(self, panel: Panel, space: SearchSpace | None = None, windows: list[int] | None = None,
                 refit_on_train_plus_val: bool | None = None, warm_start: bool = True,
                 subperiods=SUBPERIODS, verbose: bool = False, checkpoints: Callable | None = None):
        """`checkpoints`: window number -> `Checkpoint` (or None), to make each window's search
        resumable after an interruption (checkpoint.py)."""
        self.panel, self.space = panel, space or SearchSpace()
        self.checkpoints = checkpoints
        self.windows = [w for w in panel.usable_windows() if windows is None or w.window in windows]
        self.refit = panel.config.refit_on_train_plus_val if refit_on_train_plus_val is None \
            else refit_on_train_plus_val
        self.warm_start, self.subperiods, self.verbose = warm_start, subperiods, verbose
        self.results: list[WindowResult] = []
        self._evaluated = False

    def run(self) -> "RollingRunner":
        warm = {}
        for w in self.windows:
            gs = GridSearch(self.panel, w, self.space, warm_starts=warm if self.warm_start else None,
                            verbose=self.verbose,
                            checkpoint=self.checkpoints(w.window) if self.checkpoints else None)
            res = gs.run()
            warm = gs.thetas_out
            self.results.append(self._forecast(gs, res))
            log.info("window %d selected %s (val R2 %.4f)", w.window, res.selected.label(),
                     gs.evaluated[res.selected.key].r2)
        return self

    # ---------------------------------------------------------------- per window
    def _forecast(self, gs: GridSearch, res: SearchResult) -> WindowResult:
        p, w = self.panel, gs.window
        cfg = res.selected
        if self.refit:
            pred = self._refit_forecast(gs, cfg)
        else:
            pred = gs.forecast(cfg, "test")
        ols = gs.tr | gs.va
        har = project_predictions(HARModel(p.har_cols).fit(p.X[ols], p.y[ols]).predict(p.X[gs.te]))
        ctx = gs.context(cfg)
        origin = origin_ordinals(p.X[gs.te].index)
        regime = pd.Series(ctx.clusters.state.reindex(origin).to_numpy(), index=pred.index)
        leaf = None
        if cfg.leg2:
            m = gs.leg2(cfg)
            leaf = pd.Series(m.leaves(gs._rows("test", cfg.features)[0], p.Z[gs.te], ctx), index=pred.index)
        pair_preds = {c: (gs.forecast(b, "test"), gs.forecast(s, "test")) for c, (b, s) in gs.pairs_.items()}
        # Leg 2 coefficient and leaf-equality tests on the validation months (sample splitting)
        l2cfg = cfg if cfg.leg2 else self._best_leg2(gs)
        coef, leafs = None, []
        if l2cfg is not None:
            model = gs.leg2(l2cfg)
            ctx2 = gs.context(l2cfg)
            X, y, Z = gs._rows("val", l2cfg.features)
            coef = coefficient_tests(model, X, y, Z, ctx2, ALL_FEATURES, window=w.window)
            for s in range(ctx2.n_states):
                r = leaf_equality_test(model, X, y, Z, ctx2, s)
                if r is not None:
                    leafs.append({"window": w.window, **r})
        summary = {"regime": cfg.regime, "K": ctx.n_states, "regime_fallback": gs.regime_fallback}
        hcfg = cfg if cfg.regime != "off" else self._best_where(gs, lambda c: c.regime != "off")
        hctx = gs._ctx.get(hcfg.regime) if hcfg is not None else None
        if hctx is not None and hctx.model is not None and hctx.table is not None:
            tab = hctx.table
            train, test = tab[tab["block"] == "train"], tab[tab["block"] == "test"]
            K = hctx.n_states
            summary.update({"hmm_regime": hcfg.regime, "hmm_K": K})
            if hctx.model.n_states == K:
                summary.update({k: float(v) for k, v in hctx.model.params_.items()})
            summary["train_months_per_state"] = "/".join(str(int((train["state"] == k).sum())) for k in range(K))
            summary["test_months_top_state"] = int((test["state"] == K - 1).sum()) if K > 1 else 0
        families, fam_cfg = {}, {}
        for name, keep in FAMILIES.items():
            fc = self._best_where(gs, keep)
            if fc is not None:
                fam_cfg[name] = fc
                families[name] = pred if fc == cfg and not self.refit else gs.forecast(fc, "test")
        short = (w.n_months.get("train") or p.config.train_months) < p.config.train_months
        lw = project_predictions(gs.lw.predict(p.X[gs.te], gs.bench("test"))).rename("pred")
        lw_params = {"window": w.window, "k": gs.lw.k_, "delta": gs.lw.delta_,
                     "val_R2_vs_HAR": float(1.0 - gs.lw_loss.sum() / gs.har_loss.sum())}
        return WindowResult(w.window, res, cfg, pred, har, regime, leaf, pair_preds, coef, leafs, summary, short,
                            families, fam_cfg, lw, lw_params)

    @staticmethod
    def _best_where(gs: GridSearch, keep) -> Config | None:
        ok = [e for e in gs.evaluated.values() if e.status.startswith("ok") and keep(e.config)]
        return max(ok, key=lambda e: e.r2).config if ok else None

    @staticmethod
    def _best_leg2(gs: GridSearch) -> Config | None:
        ok = [e for e in gs.evaluated.values() if e.status.startswith("ok") and e.config.leg2]
        return max(ok, key=lambda e: e.r2).config if ok else None

    def _refit_forecast(self, gs: GridSearch, cfg: Config) -> pd.Series:
        """Option: refit everything except the HMM on train ∪ validation, then forecast test."""
        from ..models.tree_leg import TreeLeg
        p = self.panel
        rows = gs.tr | gs.va
        X, y, Z = p.X[rows], p.y[rows], p.Z[rows]
        Xt, Zt = p.X[gs.te], p.Z[gs.te]
        ctx = gs.context(cfg)
        parts = []
        if cfg.leg1 != "off":
            parts.append(TreeLeg(**cfg.leg1_kwargs(), max_train_pairs=self.space.max_train_pairs)
                         .fit(X, y, Z, ctx).predict(Xt, Zt, ctx))
        if cfg.leg2:
            Xf = p.features(cfg.features)
            parts.append(LocalLinearTree(**cfg.leg2_kwargs(), max_train_pairs=self.space.max_train_pairs)
                         .fit(Xf[rows], y, Z, ctx).predict(Xf[gs.te], Zt, ctx))
        return project_predictions(sum(parts) / len(parts))

    # ---------------------------------------------------------------- out of sample, once
    def predictions(self) -> pd.DataFrame:
        """Concatenated projected test forecasts: corrlib (selected per window), HAR, the restricted
        families (`FAMILIES`, where every window has one), persistence, sector block."""
        pred = pd.concat([r.test_pred for r in self.results]).rename("corrlib")
        har = pd.concat([r.test_har for r in self.results]).rename("HAR")
        out = pd.concat([pred, har], axis=1)
        if all(getattr(r, "test_lw", None) is not None for r in self.results):
            out["LW"] = pd.concat([r.test_lw for r in self.results]).reindex(out.index)
        for name in FAMILIES:
            parts = [r.family_preds[name] for r in self.results if name in r.family_preds]
            if parts:
                out[name] = pd.concat(parts).reindex(out.index)
        for name, s in benchmarks(self.panel, self.results).items():
            out[name] = s.reindex(out.index)
        return out

    def evaluate(self, external: pd.DataFrame | None = None) -> dict:
        """The out-of-sample evaluation. Allowed exactly once (Leakage rule 5).

        external: optional extra benchmark columns (e.g. corrforecast's SHAR, SHAR-F, LASSO
        forecasts) indexed like the predictions.
        """
        if self._evaluated:
            raise RuntimeError("the out-of-sample evaluation has already been run")
        if not self.results:
            raise RuntimeError("run() first")
        self._evaluated = True
        p = self.panel
        preds = self.predictions()
        if external is not None:
            preds = preds.join(external, how="left")
        y = p.y.reindex(preds.index)
        keep = np.isfinite(y)
        n_forecast, n_unlabeled = len(preds), int((~keep).sum())
        preds, y = preds[keep], y[keep]
        caps = p.caps.reindex(preds.index) if p.caps is not None else None
        vw = value_weights(caps) if caps is not None else None
        sub = subperiod_labels(preds.index, self.subperiods)
        loss = {c: monthly_loss(preds[c], y) for c in preds.columns}
        r2 = []
        has_lw = "LW" in preds.columns

        def vs_lw(c, m=slice(None)):
            """R²_rel against the LW-shrinkage benchmark (EW, VW) on rows m."""
            if not has_lw:
                return {}
            return {"R2_EW_LW": relative_r2(preds[c][m], preds["LW"][m], y[m]),
                    "R2_VW_LW": relative_r2(preds[c][m], preds["LW"][m], y[m], vw[m]) if vw is not None else np.nan}
        if has_lw:
            r2.append({"model": "HAR", "period": "full", "T": len(loss["HAR"]) if len(y) else 0, **vs_lw("HAR")})
        for c in preds.columns:
            if c == "HAR":
                continue
            row = {"model": c, "period": "full", "R2_EW": relative_r2(preds[c], preds["HAR"], y),
                   "R2_VW": relative_r2(preds[c], preds["HAR"], y, vw) if vw is not None else np.nan,
                   **vs_lw(c)}
            dm = diebold_mariano(loss[c], loss["HAR"]) if len(y) else None
            ew = cross_stock_dm(preds[c], preds["HAR"], y)
            vwd = cross_stock_dm(preds[c], preds["HAR"], y, vw) if vw is not None else np.nan
            row.update({"DM_stat": dm.stat if dm else np.nan, "DM_p": dm.p_value if dm else np.nan,
                        "T": dm.T if dm else 0,
                        "BLT_DM_EW": ew, "BLT_DM_EW_p": float(stats.norm.sf(ew)) if np.isfinite(ew) else np.nan,
                        "BLT_DM_VW": vwd, "BLT_DM_VW_p": float(stats.norm.sf(vwd)) if np.isfinite(vwd) else np.nan,
                        "n_windows": int(sum(c == "corrlib" or c not in FAMILIES or c in r.family_preds
                                             for r in self.results))})
            r2.append(row)
            for per in sorted(set(sub)):
                m = (sub == per).to_numpy()
                if m.any() and per != "other":
                    r2.append({"model": c, "period": per,
                               "R2_EW": relative_r2(preds[c][m], preds["HAR"][m], y[m]),
                               "R2_VW": relative_r2(preds[c][m], preds["HAR"][m], y[m], vw[m]) if vw is not None else np.nan,
                               **vs_lw(c, m)})
        regime = pd.concat([r.test_regime for r in self.results]).reindex(preds.index)
        window = pd.Series(np.concatenate([[r.window] * len(r.test_pred) for r in self.results]),
                           index=pd.concat([r.test_pred for r in self.results]).index).reindex(preds.index)
        groups = {"regime": regime.to_numpy(), "window": window.to_numpy(), "subperiod": sub.to_numpy()}
        if "sector_i" in p.Z.columns:
            z = p.Z.reindex(preds.index)
            a, b = z["sector_i"].astype(int).to_numpy(), z["sector_j"].astype(int).to_numpy()
            groups["sector_pair"] = np.char.add(np.char.add(np.minimum(a, b).astype(str), "-"),
                                                np.maximum(a, b).astype(str))
        leaves = [r.test_leaf for r in self.results if r.test_leaf is not None]
        if leaves:
            lv = pd.concat(leaves).reindex(preds.index)
            groups["leaf"] = np.where(lv.isna(), "none", "s" + regime.astype(str) + "/l" + lv.fillna(-1).astype(int).astype(str))
        self.report_ = {
            "oos": pd.DataFrame(r2),
            "breakdown": report(preds["corrlib"], preds["HAR"], y, groups),
            "selection": self.selection_table(),
            "ablation": self.ablation_table(),
            "coefficients": pd.concat([r.coef_tests for r in self.results if r.coef_tests is not None],
                                      ignore_index=True) if any(r.coef_tests is not None for r in self.results)
            else pd.DataFrame(),
            "coefficient_stability": coefficient_stability([r.coef_tests for r in self.results
                                                            if r.coef_tests is not None]),
            "leaf_equality": pd.DataFrame([x for r in self.results for x in r.leaf_tests]),
            "regimes": pd.DataFrame([{"window": r.window, **r.regime_summary} for r in self.results]),
            "hyperparameters": self.hyperparameter_table(),
            "families": pd.DataFrame([{"window": r.window, "family": k, "config": c.label(),
                                       "description": c.describe(),
                                       "val_R2": r.search.evaluated[c.key].r2}
                                      for r in self.results for k, c in r.family_configs.items()]),
            "trees": pd.DataFrame([t for r in self.results for t in getattr(r.search, "trees", [])]),
            "lw_benchmark": pd.DataFrame([r.lw_params for r in self.results if getattr(r, "lw_params", None)]),
            "notes": self._notes(),
            "monthly_loss": pd.DataFrame(loss).rename_axis("t").reset_index(),
            "regime_path": self.regime_path(),
            "n_test_months": int(len(loss["HAR"])),
            "n_test_forecast_rows": n_forecast,
            "n_test_scored_rows": len(y),
            "n_test_unlabeled_rows": n_unlabeled,
        }
        return self.report_

    def regime_path(self) -> pd.DataFrame:
        """Daily filtered probability of the most stressed HMM state over each window's test
        origin months, from the window's train-fitted HMM (the selected K, or the best HMM's K
        when the selected model has no regimes). For figures; refits are cheap and identical."""
        from ..regime.hmm import RegimeModel, fit_period, regime_name
        rows = []
        for r in self.results:
            K = r.regime_summary.get("hmm_K")
            if not K or K < 2:
                continue
            w = next(x for x in self.panel.windows if x.window == r.window)
            like = r.regime_summary.get("hmm_regime")
            hmm = RegimeModel(regime_name(int(K), like)).fit(self.panel.M, *fit_period(w))
            first, last = (w.test[0] - 1).start_time, (w.test[1] - 1).end_time
            pi = hmm.filter(self.panel.M, end=last)
            pi = pi[pi.index >= first]
            rows.append(pd.DataFrame({"window": r.window, "date": pi.index, "K": int(K), "hmm_regime": hmm.regime,
                                      "selected_regime": r.selected.regime != "off",
                                      "p_top": pi.iloc[:, -1].to_numpy(),
                                      "rc_ew": self.panel.M.loc[pi.index, "rc_ew"].to_numpy()}))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    def _notes(self) -> list[str]:
        notes = []
        short = [r.window for r in self.results if r.short_train]
        if short:
            notes.append(f"short train blocks (accepted, >= min_train_months) in windows {short}")
        fb = [r.window for r in self.results if r.regime_summary.get("regime_fallback")]
        if fb:
            notes.append(f"an HMM regime fell back to fewer states (a state had < 12 train months) in windows {fb}")
        dropped = [w.window for w in self.panel.windows if not w.usable]
        if dropped:
            notes.append(f"dropped windows {dropped}: out-of-sample metrics cover the usable test months only")
        if self.refit:
            notes.append("refit_on_train_plus_val=True: legs refitted on train + validation (HMM not)")
        if self.results:
            idx = pd.concat([r.test_pred for r in self.results]).index
            n_nan = int((~np.isfinite(self.panel.y.reindex(idx))).sum())
            notes.append(f"test forecasts retained with unknown targets: {n_nan}; "
                         "excluded only from realized-label scoring")
        return notes

    def selection_table(self) -> pd.DataFrame:
        rows = []
        for r in self.results:
            w = next(x for x in self.panel.windows if x.window == r.window)
            ev = r.search.evaluated[r.selected.key]
            best = r.search.evaluated[r.search.best.key]
            rows.append({"window": r.window, "test": f"{w.test[0]}..{w.test[1]}",
                         "selected": r.selected.label(), "description": r.selected.describe(),
                         "K": r.regime_summary.get("K", r.selected.n_states),
                         "val_R2": ev.r2, "best_val_R2": best.r2, "har_val_loss": float(r.search.har_loss.mean()),
                         "components_on": r.selected.complexity_of(self.space.components), "n_configs": len(r.search.table),
                         **{k: v for k, v in r.selected.on().items()}})
        return pd.DataFrame(rows)

    def hyperparameter_table(self) -> pd.DataFrame:
        """Relevance of every hyperparameter value: for each (hyperparameter, value), the number of
        windows where it was evaluated, the mean over those windows of the best validation R²_rel
        among configurations with that value, its gap to the window's best, and the share of
        windows whose selected configuration has it. Scale parameters are binned by half-decade
        (random mode draws continuous values). A hyperparameter whose values all give the same best R² is irrelevant
        on this data; one whose null value is selected everywhere is switched off."""
        tabs = [r.search.table for r in self.results]
        if not tabs:
            return pd.DataFrame()
        t = pd.concat(tabs, ignore_index=True)
        t = t[t["status"].astype(str).str.startswith("ok")]
        cols = ["K", "leg1_kind", "gbt_learning_rate", "gbt_num_leaves", "gbt_min_child_samples",
                "rf_min_samples_leaf", "rf_max_features", "max_leaves", "min_leaf_pairs", "lam_var", "lam", "rho",
                "link", "per_leaf", "psd", "split_lam_var", "features"]
        best_w = t.groupby("window")["r2_rel"].max()
        rows = []
        for c in cols:
            if c not in t:
                continue
            v = t[c].map(lambda x, c=c: _bin_value(c, x))
            ok = v.notna()
            if not ok.any():
                continue
            g = t[ok].assign(value=v[ok]).groupby(["value", "window"])["r2_rel"].max().reset_index()
            sel = t[ok & t["selected"].astype(bool)].assign(value=v[ok])
            for val, d in g.groupby("value"):
                rows.append({"hyperparameter": c, "value": val, "n_windows": int(d["window"].nunique()),
                             "mean_best_val_R2": float(d["r2_rel"].mean()),
                             "mean_gap_to_best": float((best_w.reindex(d["window"]).to_numpy() - d["r2_rel"]).mean()),
                             "share_selected": float((sel["value"] == val).sum() / len(self.results))})
        return pd.DataFrame(rows)

    def ablation_table(self) -> pd.DataFrame:
        """Per window and pooled: best R² on/off, difference, Clark–West p (validation per window,
        concatenated test months pooled), and the share of windows keeping each component."""
        per = pd.concat([r.search.ablation for r in self.results], ignore_index=True)
        pooled = []
        y = self.panel.y
        for comp in self.space.components:
            d = per[per["component"] == comp]
            big = [r.pair_preds[comp][0] for r in self.results if comp in r.pair_preds]
            small = [r.pair_preds[comp][1] for r in self.results if comp in r.pair_preds]
            p_test = np.nan
            if big:
                b, s = pd.concat(big), pd.concat(small)
                yy = y.reindex(b.index)
                keep = np.isfinite(yy) & np.isfinite(b) & np.isfinite(s)
                if keep.any():
                    b, s, yy = b[keep], s[keep], yy[keep]
                    p_test = clark_west(monthly_loss(s, yy), monthly_loss(b, yy), s, b).p_value
            pooled.append({"window": "pooled", "component": comp, "best_on": d["best_on"].mean(),
                           "best_off": d["best_off"].mean(), "diff": d["diff"].mean(),
                           "cw_p_value": p_test, "kept": d["kept"].mean()})
        out = pd.concat([per, pd.DataFrame(pooled)], ignore_index=True)
        return out.rename(columns={"kept": "kept (share of windows when pooled)"})


LOG_SCALE = {"gbt_learning_rate", "gbt_num_leaves", "gbt_min_child_samples", "rf_min_samples_leaf",
             "min_leaf_pairs", "lam_var", "lam", "split_lam_var"}


def _bin_value(col, v):
    """Hyperparameter value for the relevance table. NaN/None -> None (not relevant); scale
    parameters -> half-decade bins, labelled by their lower end 1eK or 3eK ("0" kept apart: the null); fractions -> one decimal; integers,
    booleans and strings as they are."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (bool, np.bool_, str)):
        return str(v)
    x = float(v)
    if x == 0:
        return "0"
    if col in LOG_SCALE:                       # bins [1, 3.16) and [3.16, 10) times a power of ten
        h = int(np.floor(2 * np.log10(x) + 1e-9))
        return f"{1 if h % 2 == 0 else 3}e{h // 2:+d}"
    if col in ("rho", "rf_max_features"):
        return f"{x:.1f}"
    return f"{x:g}"


def benchmarks(panel: Panel, results: list[WindowResult]) -> dict[str, pd.Series]:
    """Persistence (RC_m) and block constant correlation by sector pair (mean label over
    train ∪ validation), on the test rows; projected."""
    out = {"persistence": [], "sector_block": []}
    for r in results:
        w = next(x for x in panel.windows if x.window == r.window)
        te = panel.block_rows(w, "test", require_y=False)
        X = panel.X[te]
        out["persistence"].append(project_predictions(X["RC_m"].rename("pred")))
        if "sector_i" in panel.Z.columns:
            ols = panel.block_rows(w, "train") | panel.block_rows(w, "val")
            key = lambda Z: (np.minimum(Z["sector_i"], Z["sector_j"]).astype(int).astype(str) + "-"
                             + np.maximum(Z["sector_i"], Z["sector_j"]).astype(int).astype(str))
            means = panel.y[ols].groupby(key(panel.Z[ols]).to_numpy()).mean()
            v = key(panel.Z[te]).map(means).fillna(panel.y[ols].mean())
            out["sector_block"].append(project_predictions(pd.Series(v.to_numpy(), index=X.index, name="pred")))
    return {k: pd.concat(v) for k, v in out.items() if v}

"""Grid search in one window: fit on train, score on validation, ablate, select (SPEC search/).

Stages (default):
  1    HMM (set 1): regime ∈ {off, hmm2, hmm3, …, hmmK:<input set>} (the number of states K
       and the HMM's input columns, regime/inputs.py), with Leg 2 at
       max_leaves = 1 and mid-range penalties; off is always evaluated.
  bench  BLT-style pooled lasso (no regime, one leaf, identity link, ρ = 1) over the λ grid.
  2.1  Leg 1 (set 2.1) with the best HMM.
  2.2  Leg 2 (set 2.2) with the best HMM: tree size, then penalties, link and PSD
       constraint, then per-leaf tuning.
  final  `ablation="permutations"` (grid mode): every on/off permutation of the components,
       with each "on" component at its tuned value; `ablation="one_off"` (random mode): the
       best configurations with each component switched off in turn.
`mode="coordinate"` (the `leg2` space) replaces 2.1–2.2 by a staged coordinate search:
  1    HMM on/off (λ = `stage1_lam`, ρ = `stage1_rho`, one leaf);
  2    tree on/off; with penalized splits, one tree per (max leaves, λ_var of growth in
       `space.split_lam_var`), the leaf fit starting at the same λ_var. The chosen tree's partition
       is reused by every later configuration (penalties are fixed during growth);
  3    sweeps of λ_var (tree on only), then λ, then ρ (λ > 0 only), each over its whole grid with
       the others at the current best, repeated `n_passes` times;
  4    per-leaf tuning on/off (tree on only);
  final  one-at-a-time ablation of `space.components`.
Then the selection rule: the simplest configuration (fewest of `space.components` on) within one
HAC standard error of the best validation R²_rel, among configurations inside the space (the
lasso benchmark is reported but not selectable when its link or PSD setting is outside it). Grid mode evaluates every grid point of a
stage; random mode draws `space.n_random[stage]` points from the continuous ranges.
`full_grid=True` evaluates the joint grid instead.
Caches: regime fits and contexts per regime; tree partitions per (regime, tree
size); fitted legs per configuration.
"""
from __future__ import annotations

import itertools
import logging
import time
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..assembly import project_predictions
from ..evaluation.metrics import monthly_loss
from ..inputs.panel import Panel
from ..inputs.windows import Window
from ..models.har import HARModel
from ..models.local_linear import LocalLinearTree
from ..models.shrinkage import LWShrinkage
from ..models.tree_leg import TreeLeg
from ..regime.context import regime_context
from ..significance.forecast import clark_west, loss_se
from .space import Config, SearchSpace

log = logging.getLogger(__name__)


@dataclass
class Evaluated:
    config: Config
    stage: str
    status: str = "ok"
    r2: float = float("nan")
    loss: pd.Series | None = None          # monthly validation Frobenius loss
    pred: pd.Series | None = None          # projected validation predictions
    seconds: float = 0.0
    r2_lw: float = float("nan")            # validation R² relative to the LW-shrinkage benchmark
    leaves: str = ""                       # Leg 2 leaves kept per state, e.g. "37/1"


@dataclass
class SearchResult:
    window: int
    table: pd.DataFrame                    # one row per evaluated configuration
    selected: Config
    best: Config
    ablation: pd.DataFrame
    evaluated: dict = field(repr=False, default_factory=dict)
    har_loss: pd.Series | None = None
    per_leaf_status: list = field(default_factory=list)
    trees: list = field(default_factory=list)      # one row per grown tree and state (size diagnostics)


def switch_off(cfg: Config, comp: str) -> Config | None:
    """The same configuration with one component switched off (None if impossible)."""
    if comp == "hmm":
        return cfg.with_(regime="off")
    if comp == "tree":
        return cfg.with_(max_leaves=1, lam_var=0.0, per_leaf=False, split_lam_var=None)
    if comp == "var":
        return cfg.with_(lam_var=0.0)
    if comp == "enet":
        return cfg.with_(lam=0.0)
    if comp == "link":
        return cfg.with_(link="identity")
    if comp == "per_leaf":
        return cfg.with_(per_leaf=False)
    if comp == "psd":
        return cfg.with_(psd=False)
    if comp == "denoised":
        return cfg.with_(features="raw")
    if comp == "leg1":
        return cfg.with_(leg1="off", leg1_params=()) if cfg.leg2 else None
    if comp == "leg2":
        return cfg.with_(leg2=False) if cfg.leg1 != "off" else None
    raise KeyError(comp)


def hyperparameters(c: Config) -> dict:
    """The tuned values of a configuration, with NaN where a value is irrelevant (component off)."""
    nan = np.nan
    l2, tree = c.leg2, c.leg2 and c.max_leaves > 1
    p1 = dict(c.leg1_params)
    return {"K": c.n_states, "leg1_kind": c.leg1,
            "gbt_learning_rate": p1.get("learning_rate", nan), "gbt_num_leaves": p1.get("num_leaves", nan),
            "gbt_min_child_samples": p1.get("min_child_samples", nan),
            "rf_min_samples_leaf": p1.get("min_samples_leaf", nan), "rf_max_features": p1.get("max_features", nan),
            "max_leaves": c.max_leaves if l2 else nan, "min_leaf_pairs": c.min_leaf_pairs if tree else nan,
            "lam_var": c.lam_var if tree else nan, "lam": c.lam if l2 else nan,
            "rho": c.rho if l2 and c.lam > 0 else nan, "link": c.link if l2 else None,
            "per_leaf": c.per_leaf if tree else None, "psd": c.psd if l2 else None,
            "features": c.features if l2 else None,
            "split_lam_var": c.growth_lam_var if tree and c.penalized_splits else nan}


class GridSearch:
    """Fit every configuration on the window's train months, score on its validation months."""

    def __init__(self, panel: Panel, window: Window, space: SearchSpace | None = None,
                 warm_starts: dict | None = None, verbose: bool = False, checkpoint=None):
        """`checkpoint`: a `Checkpoint` (checkpoint.py) to resume from and save to, or None."""
        self.panel, self.window = panel, window
        self.space = space or SearchSpace()
        self.warm_starts = warm_starts or {}
        self.verbose = verbose
        p = panel
        self.tr, self.va = p.block_rows(window, "train"), p.block_rows(window, "val")
        self.te = p.block_rows(window, "test", require_y=False)    # forecasting never needs y
        self._hmm: dict = {}
        self._ctx: dict = {}
        self._leg1: dict = {}
        self._leg2: dict = {}
        self._partitions: dict = {}
        self._raw: dict = {}
        self.evaluated: dict = {}
        self.thetas_out: dict = {}             # identity-link leaf θ, for the next window's warm starts
        self.leg2_seconds = 0.0
        self.per_leaf_seconds = 0.0
        self.per_leaf_status: list = []
        self.trees: list = []
        har = HARModel(p.har_cols).fit(p.X[self.tr], p.y[self.tr])      # train only during validation
        self.har_val = project_predictions(har.predict(p.X[self.va]))
        self.y_val = p.y[self.va]
        self.har_loss = monthly_loss(self.har_val, self.y_val)
        # second benchmark: LW-style shrinkage, (k, δ) tuned on these validation months
        self.lw = LWShrinkage().tune(p.X[self.va], self.y_val, self.bench("val"))
        self.lw_val = project_predictions(self.lw.predict(p.X[self.va], self.bench("val")))
        self.lw_loss = monthly_loss(self.lw_val, self.y_val)
        log.info("window %d: %s, validation R2 vs HAR %.4f", window.window, self.lw.label(),
                 1.0 - self.lw_loss.sum() / self.har_loss.sum())
        self.checkpoint = checkpoint
        if checkpoint is not None:
            checkpoint.restore(self)

    # ---------------------------------------------------------------- caches
    def context(self, cfg: Config):
        k = cfg.regime_key
        if k not in self._ctx:
            self._ctx[k] = regime_context(self.panel, self.window, cfg.regime, cache=self._hmm)
        return self._ctx[k]

    @property
    def regime_fallbacks(self) -> dict:
        """regime -> why it fell back to fewer states in this window (only regimes that did)."""
        return {k: c.fallback for k, c in self._ctx.items() if c.fallback}

    @property
    def regime_fallback(self) -> str | None:
        """All fallbacks of this window in one string (None if no regime fell back)."""
        fb = self.regime_fallbacks
        return "; ".join(fb.values()) if fb else None

    def hmm_context(self, regime: str | None = None):
        """Context of `regime` if it ran, else of the first HMM regime that ran (None if only off ran)."""
        if regime in self._ctx and regime != "off":
            return self._ctx[regime]
        return next((c for k, c in self._ctx.items() if k != "off"), None)

    def bench(self, block):
        """Benchmark-only inputs (SC_<k>) of a block's rows, or None."""
        b = self.panel.bench
        return None if b is None else b[{"train": self.tr, "val": self.va, "test": self.te}[block]]

    def _rows(self, block, features: str = "raw"):
        """(X, y, Z) of a block's rows; X is the raw features or Leg 2's alternative set."""
        m = {"train": self.tr, "val": self.va, "test": self.te}[block]
        p = self.panel
        return p.features(features)[m], p.y[m], p.Z[m]

    def leg1(self, cfg: Config) -> TreeLeg:
        k = cfg.leg1_key
        if k not in self._leg1:
            X, y, Z = self._rows("train")
            self._leg1[k] = TreeLeg(**cfg.leg1_kwargs(), max_train_pairs=self.space.max_train_pairs,
                                    seed=self.space.seed).fit(X, y, Z, self.context(cfg))
        return self._leg1[k]

    def leg2(self, cfg: Config) -> LocalLinearTree:
        k = cfg.leg2_key
        if k in self._leg2:
            return self._leg2[k]
        X, y, Z = self._rows("train", cfg.features)
        sp = self.space
        budget = None
        if cfg.per_leaf:
            budget = max(sp.per_leaf_budget_frac * self.leg2_seconds - self.per_leaf_seconds, 0.0)
        model = LocalLinearTree(**cfg.leg2_kwargs(), per_leaf_budget_s=budget, cv_tol=sp.cv_tol,
                                max_path_evals=sp.max_path_evals, min_rel_gain=sp.min_rel_gain,
                                refresh_growth=sp.refresh_growth, split_lam=sp.split_lam,
                                lam_grid=sp.leg_lam_grid or sp.lam, rho_grid=sp.leg_rho_grid or sp.rho,
                                max_train_pairs=sp.max_train_pairs, min_pairs_per_pool=sp.min_pairs_per_pool,
                                seed=sp.seed)
        warm = self.warm_starts.get(k) if model.convex else None
        t0 = time.perf_counter()
        model.fit(X, y, Z, self.context(cfg), warm_start=warm, partition=self._partitions.get(cfg.tree_key))
        dt = time.perf_counter() - t0
        if cfg.per_leaf:
            self.per_leaf_seconds += dt
            self.per_leaf_status.append((cfg.label(), model.per_leaf_status_))
        else:
            self.leg2_seconds += dt
        if cfg.max_leaves > 1 and cfg.tree_key not in self._partitions:
            for rep in model.tree_report_:
                self.trees.append({"window": self.window.window, "regime": cfg.regime, "config": cfg.label(),
                                   "seconds": dt, **rep})
        self._partitions.setdefault(cfg.tree_key, model.partition_)
        if model.convex:
            self.thetas_out[k] = model.theta_
        self._leg2[k] = model
        return model

    def raw_predict(self, cfg: Config, block: str) -> pd.Series:
        """Unprojected forecast of a block: one leg, or the average of both legs."""
        k = (cfg.key, block)
        if k not in self._raw:
            X, _, Z = self._rows(block)
            ctx = self.context(cfg)
            parts = []
            if cfg.leg1 != "off":
                parts.append(self.leg1(cfg).predict(X, Z, ctx))
            if cfg.leg2:
                parts.append(self.leg2(cfg).predict(self._rows(block, cfg.features)[0], Z, ctx))
            self._raw[k] = (sum(parts) / len(parts)).rename("pred")
        return self._raw[k]

    def forecast(self, cfg: Config, block: str = "test") -> pd.Series:
        """Projected forecast of a block with the train-fitted configuration (no refit)."""
        return project_predictions(self.raw_predict(cfg, block))

    # ---------------------------------------------------------------- evaluation
    def evaluate(self, cfg: Config, stage: str) -> Evaluated:
        if cfg.key in self.evaluated:
            return self.evaluated[cfg.key]
        t0 = time.perf_counter()
        pred = self.forecast(cfg, "val")
        loss = monthly_loss(pred, self.y_val)
        r2 = 1.0 - loss.sum() / self.har_loss.sum()
        status = "ok"
        ctx = self.context(cfg)
        if cfg.regime != "off" and ctx.fallback:
            status = f"ok ({cfg.regime} fell back to {ctx.effective})"
        ev = Evaluated(cfg, stage, status, float(r2), loss, pred)
        ev.r2_lw = float(1.0 - loss.sum() / self.lw_loss.sum())
        if cfg.leg2:
            ev.leaves = "/".join(str(r["leaves"]) for r in self.leg2(cfg).tree_report_)
        ev.seconds = time.perf_counter() - t0
        self.evaluated[cfg.key] = ev
        if self.checkpoint is not None:
            self.checkpoint.add(self, ev)
        if self.verbose:
            print(f"[w{self.window.window} {stage}] {cfg.label()}: {ev.r2:.4f} {ev.status}")
        return ev

    def _rng(self, stage: str):
        """Seeded per (space seed, window, stage), so a window's draws never depend on another's."""
        return np.random.default_rng([self.space.seed, self.window.window, zlib.crc32(stage.encode())])

    def _sample(self, cfgs: list[Config]) -> list[Config]:
        cfgs = list(dict.fromkeys(cfgs))
        cap = self.space.max_configs_per_stage
        if cap is None or len(cfgs) <= cap:
            return cfgs
        rng = np.random.default_rng(self.space.seed + self.window.window)
        keep = sorted(rng.choice(len(cfgs), size=cap, replace=False))
        return [cfgs[i] for i in keep]

    def _draws(self, stage: str, draw, n: int) -> list:
        """`n` distinct random draws (fewer if the space is small); `draw(rng)` returns one."""
        rng, out = self._rng(stage), []
        for _ in range(20 * max(n, 1)):
            if len(out) >= n:
                break
            d = draw(rng)
            if d not in out:
                out.append(d)
        return out

    def _best(self, cfgs, pred=lambda c: True) -> Config | None:
        ok = [self.evaluated[c.key] for c in cfgs if c.key in self.evaluated]
        ok = [e for e in ok if e.status.startswith("ok") and pred(e.config)]
        return max(ok, key=lambda e: e.r2).config if ok else None

    # ---------------------------------------------------------------- stages
    def run(self) -> SearchResult:
        sp = self.space
        if sp.full_grid:
            cfgs = self._full_grid()
            for c in cfgs:
                self.evaluate(c, "full")
            final = cfgs
        else:
            final = self._staged()
        if self.checkpoint is not None:
            self.checkpoint.flush(self)
        best_ev = max(self._selectable(), key=lambda e: e.r2)
        selected = self._select(best_ev)
        ablation = self.ablation(final, selected)
        return SearchResult(self.window.window, self.table(selected), selected, best_ev.config, ablation,
                            self.evaluated, self.har_loss, self.per_leaf_status, self.trees)

    def _hmm_grid(self, base: Config) -> list[Config]:
        return [base.with_(regime=r) for r in dict.fromkeys(("off", *self.space.regime))]

    def _pen_grid(self, base: Config) -> list[Config]:
        sp = self.space
        out = []
        for v, l, r, k, q in itertools.product(sp.lam_var if base.max_leaves > 1 else (0.0,), sp.lam, sp.rho,
                                               sp.link, sp.psd):
            if l == 0 and r != sp.rho[0]:
                continue                                  # ρ is irrelevant without the net
            out.append(base.with_(lam_var=float(v), lam=float(l), rho=float(r), link=k, psd=bool(q)))
        return out

    # ---------------------------------------------------------------- candidates per stage
    def _leg1_candidates(self, hmm: dict) -> list[Config]:
        sp = self.space
        if not sp.leg1:
            return []                                     # leg1=[]: Leg 1 not searched
        if sp.mode == "grid":
            return self._sample([Config(**hmm, leg1=k, leg1_params=prm, leg2=False) for k, prm in sp.leg1])
        if not sp.leg1_kinds:
            return []
        draws = self._draws("leg1", sp.draw_leg1, sp.n_random.get("leg1", 0))
        return [Config(**hmm, leg1=k, leg1_params=prm, leg2=False) for k, prm in draws]

    def _tree_candidates(self, base: Config) -> list[Config]:
        sp = self.space
        one = base.with_(max_leaves=1, min_leaf_pairs=sp.min_leaf_pairs[0])
        if sp.mode == "grid":
            trees = [base.with_(max_leaves=L, min_leaf_pairs=mp if L > 1 else sp.min_leaf_pairs[0])
                     for L in sp.max_leaves for mp in (sp.min_leaf_pairs if L > 1 else sp.min_leaf_pairs[:1])]
            return self._sample(trees)
        if not any(L > 1 for L in sp.max_leaves):
            return [one]
        draws = self._draws("tree", sp.draw_tree, sp.n_random.get("tree", 0))
        return [one] + [base.with_(max_leaves=L, min_leaf_pairs=mp) for L, mp in draws]

    def _pen_candidates(self, base: Config) -> list[Config]:
        sp = self.space
        if sp.mode == "grid":
            return self._sample(self._pen_grid(base))
        null = base.with_(lam_var=0.0, lam=0.0, rho=sp.stage1_rho, psd=False)
        draws = self._draws("penalty", lambda rng: sp.draw_penalty(rng, base.max_leaves > 1),
                            sp.n_random.get("penalty", 0))
        return list(dict.fromkeys([null] + [base.with_(**d) for d in draws]))

    def _lasso_benchmark(self) -> list[Config]:
        """BLT's pooled lasso: no regime, one leaf, identity link, ρ = 1, λ over the grid (0 = OLS)."""
        lams = sorted(set(self.space.lam) | {0.0})
        return [Config(leg2=True, max_leaves=1, lam=float(l), rho=1.0, link="identity") for l in lams]

    def _staged(self) -> list[Config]:
        sp = self.space
        if sp.mode == "coordinate":
            return self._coordinate()
        base = Config(leg2=True, max_leaves=1, lam=sp.stage1_lam, rho=sp.stage1_rho, link="tanh")
        # 1: HMM, the number of states K
        s1 = self._hmm_grid(base)                          # off is always kept
        for c in s1:
            self.evaluate(c, "1-hmm")
        best_any = self._best(s1)
        hmm = dict(regime=best_any.regime)
        best_hmm = (self._best(s1, lambda c: c.regime != "off" and not self.context(c).fallback)
                    or self._best(s1, lambda c: c.regime != "off"))   # prefer a regime that kept its K
        hmm_on = dict(regime=best_hmm.regime) if best_hmm is not None else None
        # benchmark: BLT-style pooled lasso
        if sp.lasso_benchmark:
            for c in self._lasso_benchmark():
                self.evaluate(c, "bench-lasso")
        # 2.1: Leg 1
        s21 = self._leg1_candidates(hmm)
        for c in s21:
            self.evaluate(c, "2.1-leg1")
        best_l1 = self._best(s21)
        # 2.2: Leg 2 — tree size, then penalties, link and PSD constraint, then per-leaf tuning
        trees = self._tree_candidates(base.with_(**hmm))
        for c in trees:
            self.evaluate(c, "2.2-tree")
        best_tree = self._best(trees) or base.with_(**hmm)
        pens = self._pen_candidates(best_tree)
        for c in pens:
            self.evaluate(c, "2.2-penalty")
        best_pen = self._best(pens) or best_tree
        pl = [best_pen.with_(per_leaf=v) for v in sp.per_leaf if v is False or best_pen.max_leaves > 1]
        for c in pl:
            self.evaluate(c, "2.2-per-leaf")
        best_l2 = self._best(pl + [best_pen]) or best_pen
        if sp.ablation == "permutations":
            # every on/off permutation, "on" components at their tuned values
            on = self._on_values(best_l2, hmm_on, trees, pens, best_l1)
            final = self._permutations(on)
            for c in final:
                self.evaluate(c, "final")
            return final
        for c in self._one_off(best_l2, best_l1, hmm_on):
            self.evaluate(c, "final")
        return [e.config for e in self.evaluated.values()]

    def _coordinate(self) -> list[Config]:
        """Staged coordinate search (module doc, `mode="coordinate"`). Returns every configuration
        evaluated, for the ablation."""
        sp = self.space
        base = Config(leg2=True, max_leaves=1, min_leaf_pairs=sp.min_leaf_pairs[0], lam=sp.stage1_lam,
                      rho=sp.stage1_rho, link=sp.link[0], psd=bool(sp.psd[0]), penalized_splits=sp.penalized_splits)
        # 1: HMM on/off (and the number of states / input sets the space lists)
        s1 = self._hmm_grid(base)
        for c in s1:
            self.evaluate(c, "1-hmm")
        cur = self._best(s1) or base
        best_hmm = (self._best(s1, lambda c: c.regime != "off" and not self.context(c).fallback)
                    or self._best(s1, lambda c: c.regime != "off"))
        hmm_on = dict(regime=best_hmm.regime) if best_hmm is not None else None
        # 1b: Leg 2's feature set (raw or denoised), when the panel has the alternative set
        alts = [f for f in sp.features if f != "raw" and self.panel.has_features(f)]
        if alts:
            s1b = [cur] + [cur.with_(features=f) for f in alts]
            for c in s1b:
                self.evaluate(c, "1b-features")
            cur = self._best(s1b) or cur
        elif len(sp.features) > 1:
            log.info("window %d: no %s features in the panel, Leg 2 uses raw features",
                     self.window.window, "/".join(f for f in sp.features if f != "raw"))
        if sp.lasso_benchmark:
            for c in self._lasso_benchmark():
                self.evaluate(c, "bench-lasso")
        # 2: tree on/off
        trees = [cur.with_(max_leaves=1, lam_var=0.0)]
        grow = sp.split_lam_var if sp.penalized_splits else (None,)
        trees += [cur.with_(max_leaves=int(L), min_leaf_pairs=int(mp), lam_var=float(v or 0.0),
                            split_lam_var=None if v is None else float(v))
                  for L in sp.max_leaves if L > 1 for mp in sp.min_leaf_pairs for v in grow]
        for c in trees:
            self.evaluate(c, "2-tree")
        cur = self._best(trees) or cur
        # 3: sweeps of λ_var, λ, ρ
        for it in range(1, sp.n_passes + 1):
            for name, grid in (("lam_var", sp.lam_var), ("lam", sp.lam), ("rho", sp.rho)):
                if (name == "lam_var" and cur.max_leaves <= 1) or (name == "rho" and cur.lam == 0):
                    continue
                cands = [cur.with_(**{name: float(v)}) for v in grid]
                for c in cands:
                    self.evaluate(c, f"3-{name}-{it}")
                cur = self._best(cands + [cur]) or cur
        # 4: per-leaf tuning on/off
        if cur.max_leaves > 1 and True in sp.per_leaf:
            pl = cur.with_(per_leaf=True)
            self.evaluate(pl, "4-per-leaf")
            cur = self._best([cur, pl]) or cur
        for c in self._one_off(cur, None, hmm_on):
            self.evaluate(c, "final")
        return [e.config for e in self.evaluated.values()]

    def _one_off(self, best_l2: Config, best_l1: Config | None, hmm_on: dict | None) -> list[Config]:
        """Random-mode ablation: the best Leg 2, the best Leg 1, both legs averaged, each with
        and without the HMM, and every one of them with each component switched off in turn."""
        cands = [best_l2]
        if best_l1 is not None:
            cands += [best_l1, best_l2.with_(leg1=best_l1.leg1, leg1_params=best_l1.leg1_params)]
        if hmm_on is not None:
            cands += [c.with_(**hmm_on) for c in cands if c.regime == "off"]
        out = list(cands)
        for c in cands:
            for comp in self.space.components:
                if c.on()[comp]:
                    small = switch_off(c, comp)
                    if small is not None:
                        out.append(small)
        return list(dict.fromkeys(out))

    def _on_values(self, best_l2, hmm_on, trees, pens, best_l1) -> dict:
        tree_on = best_l2 if best_l2.max_leaves > 1 else self._best(trees, lambda c: c.max_leaves > 1)
        var_on = best_l2.lam_var if best_l2.lam_var > 0 else \
            getattr(self._best(pens, lambda c: c.lam_var > 0), "lam_var", None)
        enet = best_l2 if best_l2.lam > 0 else self._best(pens, lambda c: c.lam > 0)
        return {"hmm": hmm_on,
                "tree": None if tree_on is None else (tree_on.max_leaves, tree_on.min_leaf_pairs),
                "var": var_on or None,
                "enet": None if enet is None else (enet.lam, enet.rho),
                "per_leaf": True in self.space.per_leaf,
                "psd": True in self.space.psd,
                "link": "tanh" in self.space.link,
                "leg1": None if best_l1 is None else (best_l1.leg1, best_l1.leg1_params)}

    def _permutations(self, on: dict) -> list[Config]:
        out = []
        hmm_opts = [dict(regime="off")] + ([on["hmm"]] if on["hmm"] else [])
        tree_opts = [(1, self.space.min_leaf_pairs[0])] + ([on["tree"]] if on["tree"] else [])
        enet_opts = [(0.0, self.space.stage1_rho)] + ([on["enet"]] if on["enet"] else [])
        link_opts = ["identity"] + (["tanh"] if on["link"] else [])
        legs = [("leg2",)] + ([("leg1",), ("leg1", "leg2")] if on["leg1"] else [])
        for h in hmm_opts:
            for lg in legs:
                l1 = dict(leg1=on["leg1"][0], leg1_params=on["leg1"][1]) if "leg1" in lg else {}
                if lg == ("leg1",):
                    out.append(Config(**h, **l1, leg2=False))
                    continue
                psd_opts = [False] + ([True] if on["psd"] else [])
                for (L, mp), (lam, rho), link, q in itertools.product(tree_opts, enet_opts, link_opts, psd_opts):
                    var_opts = [0.0] + ([on["var"]] if on["var"] and L > 1 else [])
                    pl_opts = [False] + ([True] if on["per_leaf"] and L > 1 else [])
                    for v, pl in itertools.product(var_opts, pl_opts):
                        out.append(Config(**h, **l1, leg2=True, max_leaves=L, min_leaf_pairs=mp, lam_var=v,
                                          lam=lam, rho=rho, link=link, per_leaf=pl, psd=q))
        return list(dict.fromkeys(out))

    def _full_grid(self) -> list[Config]:
        sp = self.space
        out = []
        for h in self._hmm_grid(Config()):
            hm = dict(regime=h.regime)
            l1s = [("off", ())] + list(sp.leg1)
            for (k1, p1) in l1s:
                if k1 != "off":
                    out.append(Config(**hm, leg1=k1, leg1_params=p1, leg2=False))
                for L in sp.max_leaves:
                    for mp in (sp.min_leaf_pairs if L > 1 else sp.min_leaf_pairs[:1]):
                        base = Config(**hm, leg1=k1, leg1_params=p1, max_leaves=L, min_leaf_pairs=mp)
                        for c in self._pen_grid(base):
                            out.extend([c.with_(per_leaf=v) for v in sp.per_leaf if v is False or L > 1])
        return list(dict.fromkeys(out))

    # ---------------------------------------------------------------- selection
    def se_r2(self, ev: Evaluated, best: Evaluated) -> float:
        """HAC SE of the mean monthly loss differential vs the best, in R²_rel units."""
        T = len(self.har_loss)
        return T * loss_se(ev.loss, best.loss) / float(self.har_loss.sum())

    def _in_space(self, c: Config) -> bool:
        """Whether a configuration's fixed settings are in the space (link, PSD, Leg 1)."""
        sp = self.space
        return ((not c.leg2 or (c.link in sp.link and c.psd in sp.psd))
                and (c.leg1 == "off" or "leg1" in sp.components))

    def _selectable(self) -> list[Evaluated]:
        return [e for e in self.evaluated.values() if e.status.startswith("ok") and self._in_space(e.config)]

    def _select(self, best: Evaluated) -> Config:
        within = [e for e in self._selectable() if best.r2 - e.r2 <= self.se_r2(e, best)]
        comps = self.space.components
        pick = min(within, key=lambda e: (e.config.complexity_of(comps), -e.r2))
        return pick.config

    def table(self, selected: Config | None = None) -> pd.DataFrame:
        best = max(self._selectable(), key=lambda e: e.r2)
        rows = []
        for e in self.evaluated.values():
            c = e.config
            rows.append({"window": self.window.window, "stage": e.stage, "config": c.label(),
                         "description": c.describe(), "status": e.status,
                         "r2_rel": e.r2, "r2_rel_lw": e.r2_lw, "se": self.se_r2(e, best) if e.status.startswith("ok") else np.nan,
                         "leaves": e.leaves, "complexity": c.complexity_of(self.space.components),
                         "selected": c == selected,
                         "seconds": e.seconds,
                         **hyperparameters(c), **{f"on_{k}": v for k, v in c.on().items()}})
        return pd.DataFrame(rows)

    # ---------------------------------------------------------------- ablation
    def ablation_pairs(self, final: list[Config]) -> dict:
        """For each component: (big, small) = best configuration with it on, and the same
        configuration with it switched off."""
        ok = [self.evaluated[c.key] for c in final if c.key in self.evaluated
              and self.evaluated[c.key].status.startswith("ok")]
        pairs = {}
        for comp in self.space.components:
            on = sorted((e for e in ok if e.config.on()[comp]), key=lambda e: -e.r2)
            for e in on:                     # best "on" configuration that can be switched off
                small = switch_off(e.config, comp)
                if small is None:
                    continue
                if self.evaluate(small, "ablation").status.startswith("ok"):
                    pairs[comp] = (e.config, small)
                    break
        return pairs

    def ablation(self, final: list[Config], selected: Config) -> pd.DataFrame:
        ok = [self.evaluated[c.key] for c in final if c.key in self.evaluated
              and self.evaluated[c.key].status.startswith("ok")]
        pairs = self.ablation_pairs(final)
        rows = []
        for comp in self.space.components:
            on = [e for e in ok if e.config.on()[comp]]
            off = [e for e in ok if not e.config.on()[comp]]
            r = {"window": self.window.window, "component": comp,
                 "best_on": max((e.r2 for e in on), default=np.nan),
                 "best_off": max((e.r2 for e in off), default=np.nan),
                 "kept": bool(selected.on()[comp]), "cw_p_value": np.nan}
            r["diff"] = r["best_on"] - r["best_off"]
            if comp in pairs:
                big, small = pairs[comp]
                eb, es = self.evaluated[big.key], self.evaluated[small.key]
                r["cw_p_value"] = clark_west(es.loss, eb.loss, es.pred, eb.pred).p_value
                r["pair"] = f"{big.label()} | off: {small.label()}"
            rows.append(r)
        self.pairs_ = pairs
        return pd.DataFrame(rows)

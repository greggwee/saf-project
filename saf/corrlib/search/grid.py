"""Grid search in one window: fit on train, score on validation, ablate, select (SPEC search/).

Stages (default):
  1    HMM (set 1): regime ∈ {off, hmm2}, with Leg 2 at max_leaves = 1 and mid-grid
       penalties; off is always evaluated.
  2.1  Leg 1 (set 2.1) with the best HMM.
  2.2  Leg 2 (set 2.2) with the best HMM: tree size, then penalties and link, then
       per-leaf tuning.
  final  every on/off permutation of the components, with each "on" component at its
       tuned value; then the selection rule: the simplest configuration (fewest
       components on) within one HAC standard error of the best validation R²_rel.
`full_grid=True` evaluates the joint grid instead.
Caches: regime fits and contexts per regime; tree partitions per (regime, tree
size); fitted legs per configuration.
"""
from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..assembly import project_predictions
from ..evaluation.metrics import monthly_loss
from ..inputs.panel import Panel
from ..inputs.windows import Window
from ..models.har import HARModel
from ..models.local_linear import LocalLinearTree
from ..models.tree_leg import TreeLeg
from ..regime.context import regime_context
from ..significance.forecast import clark_west, loss_se
from .space import COMPONENTS, Config, SearchSpace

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


def switch_off(cfg: Config, comp: str) -> Config | None:
    """The same configuration with one component switched off (None if impossible)."""
    if comp == "hmm":
        return cfg.with_(regime="off")
    if comp == "tree":
        return cfg.with_(max_leaves=1, lam_var=0.0, per_leaf=False)
    if comp == "var":
        return cfg.with_(lam_var=0.0)
    if comp == "enet":
        return cfg.with_(lam=0.0)
    if comp == "link":
        return cfg.with_(link="identity")
    if comp == "per_leaf":
        return cfg.with_(per_leaf=False)
    if comp == "leg1":
        return cfg.with_(leg1="off", leg1_params=()) if cfg.leg2 else None
    if comp == "leg2":
        return cfg.with_(leg2=False) if cfg.leg1 != "off" else None
    raise KeyError(comp)


class GridSearch:
    """Fit every configuration on the window's train months, score on its validation months."""

    def __init__(self, panel: Panel, window: Window, space: SearchSpace | None = None,
                 warm_starts: dict | None = None, verbose: bool = False):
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
        har = HARModel(p.har_cols).fit(p.X[self.tr], p.y[self.tr])      # train only during validation
        self.har_val = project_predictions(har.predict(p.X[self.va]))
        self.y_val = p.y[self.va]
        self.har_loss = monthly_loss(self.har_val, self.y_val)

    # ---------------------------------------------------------------- caches
    def context(self, cfg: Config):
        k = cfg.regime_key
        if k not in self._ctx:
            self._ctx[k] = regime_context(self.panel, self.window, cfg.regime, cache=self._hmm)
        return self._ctx[k]

    @property
    def regime_fallback(self) -> str | None:
        """Why the HMM regimes fell back to 'off' in this window (None if none did)."""
        fb = [c.fallback for k, c in self._ctx.items() if k != "off" and c.fallback]
        return "; ".join(fb) if fb else None

    def hmm_context(self, regime: str | None = None):
        """Context of `regime` if it ran, else of the first HMM regime that ran (None if only off ran)."""
        if regime in self._ctx and regime != "off":
            return self._ctx[regime]
        return next((c for k, c in self._ctx.items() if k != "off"), None)

    def _rows(self, block):
        m = {"train": self.tr, "val": self.va, "test": self.te}[block]
        p = self.panel
        return p.X[m], p.y[m], p.Z[m]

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
        X, y, Z = self._rows("train")
        sp = self.space
        budget = None
        if cfg.per_leaf:
            budget = max(sp.per_leaf_budget_frac * self.leg2_seconds - self.per_leaf_seconds, 0.0)
        model = LocalLinearTree(**cfg.leg2_kwargs(), per_leaf_budget_s=budget,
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
                parts.append(self.leg2(cfg).predict(X, Z, ctx))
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
        if cfg.regime != "off" and self.context(cfg).fallback:
            status = "ok (hmm2 fell back to off)"
        ev = Evaluated(cfg, stage, status, float(r2), loss, pred)
        ev.seconds = time.perf_counter() - t0
        self.evaluated[cfg.key] = ev
        if self.verbose:
            print(f"[w{self.window.window} {stage}] {cfg.label()}: {ev.r2:.4f} {ev.status}")
        return ev

    def _sample(self, cfgs: list[Config]) -> list[Config]:
        cfgs = list(dict.fromkeys(cfgs))
        cap = self.space.max_configs_per_stage
        if cap is None or len(cfgs) <= cap:
            return cfgs
        rng = np.random.default_rng(self.space.seed + self.window.window)
        keep = sorted(rng.choice(len(cfgs), size=cap, replace=False))
        return [cfgs[i] for i in keep]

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
        best_ev = max((e for e in self.evaluated.values() if e.status.startswith("ok")), key=lambda e: e.r2)
        selected = self._select(best_ev)
        ablation = self.ablation(final, selected)
        return SearchResult(self.window.window, self.table(selected), selected, best_ev.config, ablation,
                            self.evaluated, self.har_loss, self.per_leaf_status)

    def _hmm_grid(self, base: Config) -> list[Config]:
        return [base.with_(regime=r) for r in dict.fromkeys(("off", *self.space.regime))]

    def _pen_grid(self, base: Config) -> list[Config]:
        sp = self.space
        out = []
        for v, l, r, k in itertools.product(sp.lam_var if base.max_leaves > 1 else (0.0,), sp.lam, sp.rho, sp.link):
            if l == 0 and r != sp.rho[0]:
                continue                                  # ρ is irrelevant without the net
            out.append(base.with_(lam_var=float(v), lam=float(l), rho=float(r), link=k))
        return out

    def _staged(self) -> list[Config]:
        sp = self.space
        base = Config(leg2=True, max_leaves=1, lam=sp.stage1_lam, rho=sp.stage1_rho, link="tanh")
        # 1: HMM
        s1 = self._hmm_grid(base)                          # off is always kept
        for c in s1:
            self.evaluate(c, "1-hmm")
        best_any = self._best(s1)
        hmm = dict(regime=best_any.regime)
        best_hmm = (self._best(s1, lambda c: c.regime != "off" and not self.context(c).fallback)
                    or self._best(s1, lambda c: c.regime != "off"))   # the best input set when several run
        hmm_on = dict(regime=best_hmm.regime) if best_hmm is not None else dict(regime="off")
        # 2.1: Leg 1
        s21 = self._sample([Config(**hmm, leg1=k, leg1_params=prm, leg2=False) for k, prm in sp.leg1])
        for c in s21:
            self.evaluate(c, "2.1-leg1")
        best_l1 = self._best(s21)
        # 2.2: Leg 2 — tree size, then penalties and link, then per-leaf tuning
        trees = [base.with_(**hmm, max_leaves=L, min_leaf_pairs=mp if L > 1 else sp.min_leaf_pairs[0])
                 for L in sp.max_leaves for mp in (sp.min_leaf_pairs if L > 1 else sp.min_leaf_pairs[:1])]
        trees = self._sample(trees)
        for c in trees:
            self.evaluate(c, "2.2-tree")
        best_tree = self._best(trees) or base.with_(**hmm)
        pens = self._sample(self._pen_grid(best_tree))
        for c in pens:
            self.evaluate(c, "2.2-penalty")
        best_pen = self._best(pens) or best_tree
        pl = [best_pen.with_(per_leaf=v) for v in sp.per_leaf]
        for c in pl:
            self.evaluate(c, "2.2-per-leaf")
        best_l2 = self._best(pl + [best_pen]) or best_pen
        # final: every on/off permutation, "on" components at their tuned values
        on = self._on_values(best_l2, hmm_on, trees, pens, best_l1)
        final = self._permutations(on)
        for c in final:
            self.evaluate(c, "final")
        return final

    def _on_values(self, best_l2, hmm_on, trees, pens, best_l1) -> dict:
        tree_on = best_l2 if best_l2.max_leaves > 1 else self._best(trees, lambda c: c.max_leaves > 1)
        var_on = best_l2.lam_var if best_l2.lam_var > 0 else \
            getattr(self._best(pens, lambda c: c.lam_var > 0), "lam_var", None)
        enet = best_l2 if best_l2.lam > 0 else self._best(pens, lambda c: c.lam > 0)
        return {"hmm": hmm_on if hmm_on["regime"] != "off" else None,
                "tree": None if tree_on is None else (tree_on.max_leaves, tree_on.min_leaf_pairs),
                "var": var_on or None,
                "enet": None if enet is None else (enet.lam, enet.rho),
                "per_leaf": True in self.space.per_leaf,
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
                for (L, mp), (lam, rho), link in itertools.product(tree_opts, enet_opts, link_opts):
                    var_opts = [0.0] + ([on["var"]] if on["var"] and L > 1 else [])
                    pl_opts = [False] + ([True] if on["per_leaf"] and L > 1 else [])
                    for v, pl in itertools.product(var_opts, pl_opts):
                        out.append(Config(**h, **l1, leg2=True, max_leaves=L, min_leaf_pairs=mp, lam_var=v,
                                          lam=lam, rho=rho, link=link, per_leaf=pl))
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

    def _select(self, best: Evaluated) -> Config:
        ok = [e for e in self.evaluated.values() if e.status.startswith("ok")]
        within = [e for e in ok if best.r2 - e.r2 <= self.se_r2(e, best)]
        pick = min(within, key=lambda e: (e.config.complexity, -e.r2))
        return pick.config

    def table(self, selected: Config | None = None) -> pd.DataFrame:
        best = max((e for e in self.evaluated.values() if e.status.startswith("ok")), key=lambda e: e.r2)
        rows = []
        for e in self.evaluated.values():
            c = e.config
            rows.append({"window": self.window.window, "stage": e.stage, "config": c.label(), "status": e.status,
                         "r2_rel": e.r2, "se": self.se_r2(e, best) if e.status.startswith("ok") else np.nan,
                         "complexity": c.complexity, "selected": c == selected, "seconds": e.seconds,
                         **{f"on_{k}": v for k, v in c.on().items()}})
        return pd.DataFrame(rows)

    # ---------------------------------------------------------------- ablation
    def ablation_pairs(self, final: list[Config]) -> dict:
        """For each component: (big, small) = best configuration with it on, and the same
        configuration with it switched off."""
        ok = [self.evaluated[c.key] for c in final if c.key in self.evaluated
              and self.evaluated[c.key].status.startswith("ok")]
        pairs = {}
        for comp in COMPONENTS:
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
        for comp in COMPONENTS:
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

"""Hyperparameter search over the walk-forward folds.

Default: three stages.
  1. grouping (HMM states, max leaves, min leaf days) with ModelTreeRegressor ridge leaves
  2. each model family's model + penalty grid, with that grouping fixed
  3. compare families; pick the simplest within one standard error of the best
full_grid=True evaluates every grouping x model configuration jointly instead.
Regime fits and groupings are cached per (fold, config).
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .assembly import project_predictions
from .evaluation import relative_r2
from .inputs import Inputs
from .models import FAMILIES, HARModel, ModelTreeRegressor, make_model
from .regime import RegimeModel


def default_grouping_grid() -> list[dict]:
    return [dict(n_states=S, max_leaves=L, min_leaf_days=m)
            for S in (2, 3, 4) for L in (1, 2, 4, 8, 16) for m in (120, 250)]


def default_family_grids() -> dict[str, list[dict]]:
    alphas = list(np.logspace(-3, 3, 13))
    ts = ("raw", "fisher_z")
    grids = {
        "har": [dict(target_space=t) for t in ts],
        "pooled_linear": (
            [dict(variant="ridge", pooling="augmented", alpha=a, multipliers=(m, m, m), target_space=t)
             for a in alphas for m in (1, 4, 16) for t in ts]
            + [dict(variant="lasso", pooling="augmented", alpha=a, multipliers=(m, m, m))
               for a in alphas[:7] for m in (1, 4, 16)]
            + [dict(variant="enet", pooling="augmented", alpha=a, l1_ratio=r)
               for a in alphas[:7] for r in (0.2, 0.5, 0.8)]
            + [dict(variant="ridge", pooling="credibility", alpha=a, kappa=k)
               for a in alphas[::3] for k in (60, 250, 1000)]
        ),
        "model_tree": [dict(alpha=a, target_space=t) for a in alphas for t in ts],
        "spline_vc": [dict(n_knots=k, alpha=a) for k in (4, 6) for a in alphas[::3]],
        "gbt": [dict(learning_rate=lr, num_leaves=nl, min_child_samples=mc, pooling=p)
                for lr in (0.03, 0.1) for nl in (15, 31) for mc in (500, 2000) for p in ("none", "residual_boost")],
        "rf": [dict(min_samples_leaf=m) for m in (50, 200)],
        "hybrid": [dict(learning_rate=lr, num_leaves=nl) for lr in (0.03, 0.1) for nl in (15, 31)],
    }
    return grids


def _key(d: dict) -> str:
    return json.dumps(d, sort_keys=True, default=str)


@dataclass
class SearchResult:
    table: pd.DataFrame           # one row per (stage, family, params): fold scores, mean, se
    grouping: dict                # chosen grouping config
    family: str                   # chosen family
    params: dict                  # chosen model params


class GridSearch:
    def __init__(self, inp: Inputs, grouping_grid: list[dict] | None = None,
                 family_grids: dict[str, list[dict]] | None = None, full_grid: bool = False,
                 stage1_alpha: float = 1.0, max_train_pairs: int | None = None,
                 chunk_days: int = 50, eig_floor: float = 1e-6, verbose: bool = False):
        self.inp = inp
        self.grouping_grid = grouping_grid or default_grouping_grid()
        self.family_grids = family_grids or default_family_grids()
        self.full_grid, self.stage1_alpha = full_grid, stage1_alpha
        self.max_train_pairs, self.chunk_days, self.eig_floor, self.verbose = (
            max_train_pairs, chunk_days, eig_floor, verbose)
        self._regimes: dict = {}
        self._groupings: dict = {}
        self._har: dict = {}

    # -- caches
    def regime(self, fold: int, n_states: int) -> RegimeModel:
        k = (fold, n_states)
        if k not in self._regimes:
            tr, _ = self.inp.folds[fold]
            self._regimes[k] = RegimeModel(n_states, sort_col=self.inp.sort_col).fit(self.inp.M.loc[np.unique(tr)])
        return self._regimes[k]

    def grouping(self, fold: int, cfg: dict) -> ModelTreeRegressor:
        k = (fold, _key(cfg))
        if k not in self._groupings:
            tr, _ = self.inp.folds[fold]
            g = ModelTreeRegressor(alpha=self.stage1_alpha, regime=self.regime(fold, cfg["n_states"]), **cfg)
            self._groupings[k] = g.fit(self.inp, tr)
        return self._groupings[k]

    def _project(self, pred):
        return project_predictions(pred, "raw", self.eig_floor, self.chunk_days)

    def har(self, fold: int):
        if fold not in self._har:
            tr, va = self.inp.folds[fold]
            self._har[fold] = self._project(HARModel().fit(self.inp, tr).predict(self.inp, va))
        return self._har[fold]

    # -- scoring
    def score(self, model, fold: int) -> float:
        tr, va = self.inp.folds[fold]
        pred = self._project(model.fit(self.inp, tr).predict(self.inp, va))
        return relative_r2(pred, self.har(fold), self.inp.y.loc[pred.index])

    def _evaluate(self, stage, family, params, gcfg, rows):
        scores = []
        for f in range(len(self.inp.folds)):
            g = self.grouping(f, gcfg)
            if family == "model_tree" and stage == "grouping":
                model = g
                tr, va = self.inp.folds[f]
                pred = self._project(model.predict(self.inp, va))
                scores.append(relative_r2(pred, self.har(f), self.inp.y.loc[pred.index]))
                continue
            p = dict(params)
            if family in ("gbt", "rf", "hybrid") and self.max_train_pairs:
                p.setdefault("max_train_pairs", self.max_train_pairs)
            scores.append(self.score(make_model(family, p, g), f))
        s = np.array(scores)
        se = s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else 0.0
        rows.append(dict(stage=stage, family=family, grouping=_key(gcfg), params=_key(params),
                         **{f"fold_{k}": v for k, v in enumerate(s)}, mean=s.mean(), se=se,
                         complexity=FAMILIES[family].complexity))
        if self.verbose:
            print(f"[{stage}] {family} {gcfg} {params}: {s.mean():.4f}")

    def run(self) -> SearchResult:
        rows: list[dict] = []
        if self.full_grid:
            for gcfg in self.grouping_grid:
                for fam, grid in self.family_grids.items():
                    for params in grid:
                        self._evaluate("full", fam, params, gcfg, rows)
            table = pd.DataFrame(rows)
        else:
            for gcfg in self.grouping_grid:
                self._evaluate("grouping", "model_tree", {"alpha": self.stage1_alpha}, gcfg, rows)
            stage1 = pd.DataFrame(rows)
            best_g = json.loads(stage1.loc[stage1["mean"].idxmax(), "grouping"])
            for fam, grid in self.family_grids.items():
                for params in grid:
                    self._evaluate("model", fam, params, best_g, rows)
            table = pd.DataFrame(rows)
        cand = table[table["stage"] != "grouping"]
        best = cand.loc[cand["mean"].idxmax()]
        within = cand[cand["mean"] >= best["mean"] - best["se"]]
        pick = within.sort_values(["complexity", "mean"], ascending=[True, False]).iloc[0]
        return SearchResult(table, json.loads(pick["grouping"]), pick["family"], json.loads(pick["params"]))

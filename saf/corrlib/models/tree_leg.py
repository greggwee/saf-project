"""Leg 1: a LightGBM model or random forest per state, on X and the split variables.

Within each state s the tree model is trained on that state's time cluster
D_s (hard clusters: the rows of its months; soft: every row, weighted by
pi-tilde as `sample_weight`). Prediction: Σ_s w_s(t) f_s(x, z), clipped to
±0.999. With S = 1 it is one global tree model.
GBT early stopping uses the last 12 train target months, never validation;
fitting rows are purged against them with the label intervals.
RF out-of-bag scores are not used.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from ..grouping import build_split_vars, split_var_names
from ..inputs.windows import purge_months
from ..regime.context import RegimeContext
from ..sampling import subsample_pairs
from .base import clip, month_chunks, origin_ordinals, pair_codes

KINDS = ("gbt", "rf")
ES_MONTHS = 12


def es_split(target: np.ndarray, ctx: RegimeContext | None, es_months: int = ES_MONTHS):
    """(fit_mask, es_mask) by target month: the window's last `es_months` train months for early
    stopping, earlier months purged against the first of them. None if too few months."""
    months = ctx.train_months if ctx is not None and ctx.train_months is not None else np.unique(target)
    months = np.unique(months)
    if len(months) < es_months + 12:
        return None
    es = months[-es_months:]
    fit = months[:-es_months]
    if ctx is not None and ctx.labels is not None:
        fit = fit[purge_months(fit, int(es[0]), ctx.labels, ctx.embargo)]
    return np.isin(target, fit), np.isin(target, es)


def fit_lgbm(Xf, y, w, target, params, ctx=None, n_estimators=2000, seed=0):
    """LightGBM with early stopping on the last 12 train months (the same rule for every use)."""
    split = es_split(target, ctx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if split is None or split[1].sum() < 50 or split[0].sum() < 100:
            m = lgb.LGBMRegressor(n_estimators=200, random_state=seed, verbose=-1, n_jobs=1, **params)
            return m.fit(Xf, y, sample_weight=w)
        fm, em = split
        m = lgb.LGBMRegressor(n_estimators=n_estimators, random_state=seed, verbose=-1, n_jobs=1, **params)
        m.fit(Xf[fm], y[fm], sample_weight=w[fm], eval_set=[(Xf[em], y[em])], eval_sample_weight=[w[em]],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


class TreeLeg:
    """Leg 1. `fit(X, y, Z, ctx)` on train rows; `predict(X, Z, ctx)` (y not used)."""

    def __init__(self, kind: str = "gbt", learning_rate: float = 0.1, num_leaves: int = 15,
                 min_child_samples: int = 500, min_samples_leaf: int = 50, max_features: float = 0.3,
                 n_estimators: int | None = None, max_train_pairs: int | None = None,
                 chunk_months: int = 12, seed: int = 0):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind, self.learning_rate, self.num_leaves = kind, learning_rate, num_leaves
        self.min_child_samples, self.min_samples_leaf, self.max_features = min_child_samples, min_samples_leaf, max_features
        self.n_estimators, self.max_train_pairs = n_estimators, max_train_pairs
        self.chunk_months, self.seed = chunk_months, seed

    def gbt_params(self) -> dict:
        return dict(learning_rate=self.learning_rate, num_leaves=self.num_leaves,
                    min_child_samples=self.min_child_samples)

    def _features(self, X: pd.DataFrame, Z: pd.DataFrame) -> np.ndarray:
        return np.column_stack([X.to_numpy(np.float64), build_split_vars(Z, self.split_names_)])

    def fit(self, X: pd.DataFrame, y: pd.Series, Z: pd.DataFrame, ctx: RegimeContext) -> "TreeLeg":
        self.split_names_ = split_var_names(list(Z.columns))
        Xf = self._features(X, Z)
        yv = y.to_numpy(np.float64)
        origin = origin_ordinals(X.index)
        target = origin + 1
        W = ctx.clusters.fit_weights(origin)
        keep = subsample_pairs(pair_codes(X.index), np.zeros(len(yv), int), self.max_train_pairs, 0, self.seed)
        self.models_ = []
        for s in range(ctx.n_states):
            m = (W[:, s] > 0) & keep
            if self.kind == "gbt":
                model = fit_lgbm(Xf[m], yv[m], W[m, s], target[m], self.gbt_params(), ctx,
                                 self.n_estimators or 2000, self.seed)
            else:
                model = RandomForestRegressor(n_estimators=self.n_estimators or 100,
                                              min_samples_leaf=self.min_samples_leaf,
                                              max_features=self.max_features, n_jobs=-1,
                                              random_state=self.seed).fit(Xf[m], yv[m], sample_weight=W[m, s])
            self.models_.append(model)
        return self

    def _predict_state(self, s: int, Xf: np.ndarray) -> np.ndarray:
        m = self.models_[s]
        if self.kind == "gbt":
            it = getattr(m, "best_iteration_", None) or None
            return m.predict(Xf, num_iteration=it)
        return m.predict(Xf)

    def predict(self, X: pd.DataFrame, Z: pd.DataFrame, ctx: RegimeContext) -> pd.Series:
        origin = origin_ordinals(X.index)
        Xf_all = self._features(X, Z)
        out = np.zeros(len(X))
        for mask in month_chunks(origin, self.chunk_months):
            Wp = ctx.clusters.predict_weights(origin[mask])
            Xf = Xf_all[mask]
            acc = np.zeros(mask.sum())
            for s in range(len(self.models_)):
                on = Wp[:, s] > 0
                if on.any():
                    acc[on] += Wp[on, s] * self._predict_state(s, Xf[on])
            out[mask] = acc
        return pd.Series(clip(out), index=X.index, name="leg1")

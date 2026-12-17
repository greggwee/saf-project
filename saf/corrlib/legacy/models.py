"""Candidate forecasters.

Every model implements
    fit(inp, days)              train on the labelled rows of `days`
    predict(inp, days)          pd.Series on the correlation scale (clipped, not yet projected)
    predict_target(inp, days)   raw model output in the target space
Models never read y when predicting.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.preprocessing import SplineTransformer

from .grouping import GAP_DAYS, ModelTree, Partition, ridge_solve, suff_stats
from .inputs import Inputs, from_target, to_target
from .pooling import (augmented_design, block_index, credibility_weight, group_lasso,
                      level_scale)
from .regime import RegimeModel
from .sampling import subsample_pairs


def design(X: pd.DataFrame) -> np.ndarray:
    """Leaf / linear design: intercept + all columns of X."""
    return np.column_stack([np.ones(len(X)), X.to_numpy(float)])


class BaseModel:
    family = "base"
    complexity = 0

    def __init__(self, target_space: str = "raw"):
        self.target_space = target_space

    def fit(self, inp: Inputs, days) -> "BaseModel":
        raise NotImplementedError

    def predict_target(self, inp: Inputs, days) -> np.ndarray:
        raise NotImplementedError

    def predict(self, inp: Inputs, days) -> pd.Series:
        rows = inp.rows(days, require_y=False)
        v = from_target(self.predict_target(inp, days), self.target_space)
        return pd.Series(v, index=inp.X.index[rows], name="pred")

    def _train(self, inp: Inputs, days):
        rows = inp.rows(days, require_y=True)
        return rows, to_target(inp.y.to_numpy()[rows], self.target_space)


# ------------------------------------------------------------------ HAR benchmark
class HARModel(BaseModel):
    """Global pooled OLS on the HAR columns. Benchmark and baseline."""
    family, complexity = "har", 0

    def fit(self, inp, days):
        rows, yt = self._train(inp, days)
        F = design(inp.X.loc[rows, inp.har_cols])
        self.coef_, *_ = np.linalg.lstsq(F, yt, rcond=None)
        return self

    def predict_target(self, inp, days):
        rows = inp.rows(days, require_y=False)
        return design(inp.X.loc[rows, inp.har_cols]) @ self.coef_


# ------------------------------------------------------------------ regime + model tree
class ModelTreeRegressor(BaseModel):
    """HMM state -> model tree leaves -> ridge in each leaf (shrunk toward its
    parent, the state root toward a global ridge); states blended by pi-tilde.

    Also serves as the grouping: `assign` gives hard pool labels and paths.
    """
    family, complexity = "model_tree", 2

    def __init__(self, n_states: int = 2, max_leaves: int = 4, min_leaf_days: int = 120,
                 alpha: float = 1.0, target_space: str = "raw", sticky: float = 10.0,
                 regime: RegimeModel | None = None, min_weight: float = 0.05, n_bins: int = 32,
                 random_state: int = 0):
        super().__init__(target_space)
        self.n_states, self.max_leaves, self.min_leaf_days = n_states, max_leaves, min_leaf_days
        self.alpha, self.sticky, self.regime = alpha, sticky, regime
        self.min_weight, self.n_bins, self.random_state = min_weight, n_bins, random_state

    def _fit_regime(self, inp, days):
        if self.regime is not None:
            self.regime_ = self.regime
        else:
            tr = np.unique(inp.days[inp.rows(days, require_y=False)])
            self.regime_ = RegimeModel(self.n_states, self.sticky, inp.sort_col,
                                       random_state=self.random_state).fit(inp.M.loc[tr])
        self.pit_ = self.regime_.regime_mix(inp.M)

    def pi_rows(self, inp, rows) -> np.ndarray:
        return self.pit_.reindex(inp.days[rows]).to_numpy()

    def fit(self, inp, days):
        self._fit_regime(inp, days)
        rows, yt = self._train(inp, days)
        F = design(inp.X[rows])
        Zs = inp.Z[rows].to_numpy(float)
        d = inp.days[rows]
        Pi = self.pi_rows(inp, rows)
        A, b, _, _ = suff_stats(F, yt)
        self.theta_global_ = ridge_solve(A, b, self.alpha)
        self.trees_ = []
        for s in range(self.regime_.n_states):
            w = Pi[:, s]
            m = w > self.min_weight
            tree = ModelTree(self.max_leaves, self.min_leaf_days, self.alpha, self.n_bins)
            if len(np.unique(d[m])) >= 2 * GAP_DAYS + 20:
                tree.fit(F[m], yt[m], Zs[m], d[m], w[m], prior=self.theta_global_)
            else:                              # too little data in this state: single leaf = global
                tree = _single_leaf(self.theta_global_)
            self.trees_.append(tree)
        self.z_names_ = list(inp.Z.columns)
        return self

    def predict_target(self, inp, days):
        rows = inp.rows(days, require_y=False)
        F = design(inp.X[rows]); Zs = inp.Z[rows].to_numpy(float)
        Pi = self.pi_rows(inp, rows)
        out = np.zeros(len(F))
        for s, tree in enumerate(self.trees_):
            out += Pi[:, s] * (F * tree.thetas(tree.apply(Zs))).sum(1)
        return out

    # -- grouping interface
    @staticmethod
    def _label(s, leaf):
        return f"s{s}" if leaf == 0 else f"s{s}/n{leaf}"

    def all_paths(self) -> dict[str, list[str]]:
        paths = {}
        for s, tree in enumerate(self.trees_):
            for nid, node in tree.nodes_.items():
                if node.is_leaf:
                    chain = tree.path(nid)
                    paths[self._label(s, nid)] = ["global", f"s{s}"] + [f"s{s}/n{k}" for k in chain[1:]]
        return paths

    def assign(self, inp, days, require_y: bool = True) -> Partition:
        rows = inp.rows(days, require_y=require_y)
        Zs = inp.Z[rows].to_numpy(float)
        state = self.pi_rows(inp, rows).argmax(1)
        labels = np.empty(len(state), dtype=object)
        for s, tree in enumerate(self.trees_):
            m = state == s
            if m.any():
                labels[m] = [self._label(s, l) for l in tree.apply(Zs[m])]
        return Partition(labels.astype(str), self.all_paths())

    def n_pools(self) -> int:
        return sum(t.n_leaves for t in self.trees_)


class _single_leaf(ModelTree):
    """A one-leaf tree holding a fixed theta (used when a state has too little data)."""

    def __init__(self, theta):
        super().__init__(max_leaves=1)
        from .grouping import Node
        self.nodes_ = {0: Node(0, None, 0, np.array([], int), theta, [], 0.0, 0)}


# ------------------------------------------------------------------ pooled linear
class PooledLinear(BaseModel):
    """Linear regression per pool with information shared across pools.

    variant: 'ols' (separate per pool, no pooling), 'ridge', 'lasso', 'enet',
             'group_lasso' (whole deviation blocks in or out).
    pooling: 'augmented' or 'credibility'.
    Lasso on the augmented design is a fused lasso along the pool hierarchy.
    """
    family, complexity = "pooled_linear", 1

    def __init__(self, grouping: ModelTreeRegressor, variant: str = "ridge", pooling: str = "augmented",
                 alpha: float = 1.0, l1_ratio: float = 0.5, multipliers=(4.0, 4.0, 4.0),
                 kappa: float = 250.0, target_space: str = "raw"):
        super().__init__(target_space)
        self.grouping, self.variant, self.pooling = grouping, variant, pooling
        self.alpha, self.l1_ratio, self.multipliers, self.kappa = alpha, l1_ratio, tuple(multipliers), kappa

    def fit(self, inp, days):
        rows, yt = self._train(inp, days)
        F = design(inp.X[rows])
        part = self.grouping.assign(inp, days)
        self.paths_ = part.paths
        labels = part.labels
        if self.variant == "ols":
            self._fit_separate(F, yt, labels)
        elif self.pooling == "augmented":
            self.blocks_ = block_index(self.paths_)
            D = augmented_design(F, labels, self.paths_, self.blocks_, self.multipliers)
            self.coef_ = self._solve(D, yt, F.shape[1])
        elif self.pooling == "credibility":
            self._fit_credibility(F, yt, labels, inp.days[rows])
        else:
            raise ValueError(f"unknown pooling {self.pooling!r}")
        return self

    def _solve(self, D, y, p):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.variant == "ridge":
                if D.shape[1] <= 4000:            # exact normal equations (sparse D'D is small)
                    A = (D.T @ D).toarray() + self.alpha * np.eye(D.shape[1])
                    return np.linalg.solve(A, D.T @ y)
                return Ridge(alpha=self.alpha, fit_intercept=False).fit(D, y).coef_
            if self.variant == "lasso":
                return Lasso(alpha=self.alpha, fit_intercept=False, max_iter=5000).fit(D, y).coef_
            if self.variant == "enet":
                return ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, fit_intercept=False,
                                  max_iter=5000).fit(D, y).coef_
            if self.variant == "group_lasso":
                g0 = self.blocks_["global"]
                groups = [np.arange(b * p, (b + 1) * p) for b in self.blocks_.values() if b != g0]
                return group_lasso(D, y, groups, self.alpha)
        raise ValueError(f"unknown variant {self.variant!r}")

    def _fit_separate(self, F, y, labels):
        self.coef_global_, *_ = np.linalg.lstsq(F, y, rcond=None)
        self.sep_ = {}
        for lab in np.unique(labels):
            m = labels == lab
            if m.sum() > 2 * F.shape[1]:
                self.sep_[lab], *_ = np.linalg.lstsq(F[m], y[m], rcond=None)

    def _fit_credibility(self, F, y, labels, d):
        self.cred_ = {}
        for lvl in {l for p in self.paths_.values() for l in p}:
            under = np.array([lvl in self.paths_[lab] for lab in labels])
            if under.sum() <= F.shape[1]:
                continue
            A, b, _, _ = suff_stats(F[under], y[under])
            self.cred_[lvl] = (ridge_solve(A, b, self.alpha), len(np.unique(d[under])))

    def predict_target(self, inp, days):
        rows = inp.rows(days, require_y=False)
        F = design(inp.X[rows])
        labels = self.grouping.assign(inp, days, require_y=False).labels
        if self.variant == "ols":
            out = F @ self.coef_global_
            for lab, th in self.sep_.items():
                m = labels == lab
                out[m] = F[m] @ th
            return out
        if self.pooling == "augmented":
            return np.asarray(augmented_design(F, labels, self.paths_, self.blocks_, self.multipliers) @ self.coef_)
        out = np.zeros(len(F))
        for lab in np.unique(labels):
            m = labels == lab
            th, _ = self.cred_["global"]
            pred = F[m] @ th
            for lvl in self.paths_[lab][1:]:
                if lvl in self.cred_:
                    th, n_days = self.cred_[lvl]
                    a = credibility_weight(n_days, self.kappa)
                    pred = a * (F[m] @ th) + (1 - a) * pred
            out[m] = pred
        return out


# ------------------------------------------------------------------ varying-coefficient splines
class SplineVC(BaseModel):
    """Within each state, theta(z) = smooth spline function of 1-2 continuous Z columns.

    y = x . theta_global(z) + sum_s pit_s * x . delta_s(z) + sector dummies.
    Penalties: ridge alpha, second-difference smoothness, state blocks scaled by 1/state_mult.
    """
    family, complexity = "spline_vc", 3

    def __init__(self, grouping: ModelTreeRegressor, spline_cols=None, cat_cols=(), n_knots: int = 6,
                 alpha: float = 1e-3, diff_penalty: float = 1.0, state_mult: float = 4.0,
                 target_space: str = "raw"):
        super().__init__(target_space)
        self.grouping, self.spline_cols, self.cat_cols = grouping, spline_cols, tuple(cat_cols)
        self.n_knots, self.alpha, self.diff_penalty, self.state_mult = n_knots, alpha, diff_penalty, state_mult

    def _design(self, inp, rows, fit=False):
        Zr = inp.Z[rows]
        if fit:
            cols = self.spline_cols or [c for c in inp.Z.columns if Zr[c].nunique() > 10][:1]
            if not cols:
                raise ValueError("SplineVC needs at least one continuous Z column")
            self.cols_ = list(cols)[:2]
            self.st_ = [SplineTransformer(n_knots=self.n_knots, degree=3, include_bias=False,
                                          extrapolation="linear").fit(Zr[[c]]) for c in self.cols_]
            self.cats_ = {c: np.unique(Zr[c])[1:] for c in self.cat_cols}
        Bz = np.column_stack([np.ones(len(Zr))] + [st.transform(Zr[[c]]) for st, c in zip(self.st_, self.cols_)])
        F = design(inp.X[rows])
        G = (F[:, :, None] * Bz[:, None, :]).reshape(len(F), -1)
        Pi = self.grouping.pi_rows(inp, rows)
        blocks = [G] + [G * Pi[:, [s]] / self.state_mult for s in range(Pi.shape[1])]
        dummies = [(Zr[c].to_numpy()[:, None] == lv[None, :]).astype(float) for c, lv in self.cats_.items()]
        if fit:
            self.p_, self.m_, self.nblk_ = F.shape[1], Bz.shape[1], len(blocks)
        return np.column_stack(blocks + dummies)

    def _penalty(self, n_cols):
        rows = []
        sizes = [st.n_features_out_ for st in self.st_]
        for blk in range(self.nblk_):
            for f in range(self.p_):
                base = blk * self.p_ * self.m_ + f * self.m_ + 1   # skip the constant basis column
                for sz in sizes:
                    for k in range(sz - 2):
                        r = np.zeros(n_cols)
                        r[base + k: base + k + 3] = [1.0, -2.0, 1.0]
                        rows.append(r)
                    base += sz
        return np.array(rows) if rows else np.zeros((0, n_cols))

    def fit(self, inp, days):
        rows, yt = self._train(inp, days)
        D = self._design(inp, rows, fit=True)
        P = self._penalty(D.shape[1])
        A = D.T @ D + self.diff_penalty * (P.T @ P) + self.alpha * np.eye(D.shape[1])
        self.coef_ = np.linalg.solve(A, D.T @ yt)
        return self

    def predict_target(self, inp, days):
        rows = inp.rows(days, require_y=False)
        return self._design(inp, rows) @ self.coef_


# ------------------------------------------------------------------ tree ensembles
def _features(inp, rows, grouping):
    parts = [inp.X[rows].to_numpy(float), inp.Z[rows].to_numpy(float)]
    if grouping is not None:
        parts.append(grouping.pi_rows(inp, rows))
    return np.column_stack(parts)


def _es_split(d: np.ndarray, frac: float = 0.2, gap: int = GAP_DAYS):
    """Early-stopping split by day: last `frac` of days, with a gap before it."""
    uniq = np.unique(d)
    n_es = max(int(len(uniq) * frac), 1)
    if len(uniq) - n_es - gap < 20:
        return None
    es_days = uniq[-n_es:]
    fit_days = uniq[: len(uniq) - n_es - gap]
    return np.isin(d, fit_days), np.isin(d, es_days)


def _fit_lgb(Xf, y, d, params, init=None, n_estimators=2000, seed=0):
    split = _es_split(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if split is None:
            m = lgb.LGBMRegressor(n_estimators=200, random_state=seed, verbose=-1, **params)
            m.fit(Xf, y, init_score=init)
            return m
        fm, em = split
        m = lgb.LGBMRegressor(n_estimators=n_estimators, random_state=seed, verbose=-1, **params)
        m.fit(Xf[fm], y[fm], init_score=None if init is None else init[fm],
              eval_set=[(Xf[em], y[em])],
              eval_init_score=None if init is None else [init[em]],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def _raw(m, Xf):
    it = m.best_iteration_ if getattr(m, "best_iteration_", None) else None
    return m.predict(Xf, raw_score=True, num_iteration=it)


class GBTModel(BaseModel):
    """LightGBM on X, Z and pi-tilde.

    pooling='none': one global model.
    pooling='residual_boost': global model, then one model per pool level along the
    partition, each fitted on its parent's predictions (init_score) with early stopping.
    """
    family, complexity = "gbt", 5

    def __init__(self, grouping: ModelTreeRegressor | None = None, learning_rate: float = 0.05,
                 num_leaves: int = 15, min_child_samples: int = 500, pooling: str = "none",
                 target_space: str = "raw", max_train_pairs: int | None = None,
                 min_pairs_per_pool: int = 500, min_level_rows: int = 500, seed: int = 0):
        super().__init__(target_space)
        self.grouping, self.pooling = grouping, pooling
        self.params = dict(learning_rate=learning_rate, num_leaves=num_leaves,
                           min_child_samples=min_child_samples)
        self.max_train_pairs, self.min_pairs_per_pool = max_train_pairs, min_pairs_per_pool
        self.min_level_rows, self.seed = min_level_rows, seed

    def _sample(self, inp, rows, days):
        if not self.max_train_pairs:
            return np.ones(rows.sum(), bool)
        labels = (self.grouping.assign(inp, days).labels if self.grouping is not None
                  else np.zeros(rows.sum(), int))
        return subsample_pairs(inp.X.index[rows], labels, self.max_train_pairs,
                               self.min_pairs_per_pool, self.seed)

    def fit(self, inp, days):
        rows, yt = self._train(inp, days)
        keep = self._sample(inp, rows, days)
        Xf = _features(inp, rows, self.grouping)[keep]; yt = yt[keep]
        d = inp.days[rows][keep]
        self.root_ = _fit_lgb(Xf, yt, d, self.params, seed=self.seed)
        self.levels_ = {}
        if self.pooling == "residual_boost":
            if self.grouping is None:
                raise ValueError("residual_boost needs a grouping")
            part = self.grouping.assign(inp, days)
            labels = part.labels[keep]
            self.paths_ = part.paths
            pred = _raw(self.root_, Xf)
            depth = max(len(p) for p in self.paths_.values())
            for k in range(1, depth):
                for lvl in sorted({p[k] for p in self.paths_.values() if len(p) > k}):
                    m = np.array([len(self.paths_[l]) > k and self.paths_[l][k] == lvl for l in labels])
                    if m.sum() < self.min_level_rows:
                        continue
                    booster = _fit_lgb(Xf[m], yt[m], d[m], self.params, init=pred[m],
                                       n_estimators=300, seed=self.seed)
                    pred[m] += _raw(booster, Xf[m])
                    self.levels_[lvl] = booster
        return self

    def predict_target(self, inp, days):
        rows = inp.rows(days, require_y=False)
        Xf = _features(inp, rows, self.grouping)
        out = _raw(self.root_, Xf)
        if self.levels_:
            labels = self.grouping.assign(inp, days, require_y=False).labels
            for lab in np.unique(labels):
                m = labels == lab
                for lvl in self.paths_[lab][1:]:
                    if lvl in self.levels_:
                        out[m] += _raw(self.levels_[lvl], Xf[m])
        return out


class RFModel(BaseModel):
    """Global random forest on X, Z and pi-tilde. Out-of-bag scores are not used."""
    family, complexity = "rf", 4

    def __init__(self, grouping: ModelTreeRegressor | None = None, n_estimators: int = 200,
                 min_samples_leaf: int = 50, max_features: float = 0.5, target_space: str = "raw",
                 max_train_pairs: int | None = None, min_pairs_per_pool: int = 500, seed: int = 0):
        super().__init__(target_space)
        self.grouping, self.n_estimators, self.min_samples_leaf = grouping, n_estimators, min_samples_leaf
        self.max_features, self.max_train_pairs, self.min_pairs_per_pool, self.seed = (
            max_features, max_train_pairs, min_pairs_per_pool, seed)

    def fit(self, inp, days):
        rows, yt = self._train(inp, days)
        keep = GBTModel._sample(self, inp, rows, days)
        Xf = _features(inp, rows, self.grouping)[keep]
        self.rf_ = RandomForestRegressor(n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
                                         max_features=self.max_features, n_jobs=-1,
                                         random_state=self.seed).fit(Xf, yt[keep])
        return self

    def predict_target(self, inp, days):
        rows = inp.rows(days, require_y=False)
        return self.rf_.predict(_features(inp, rows, self.grouping))


class HybridModel(BaseModel):
    """ModelTreeRegressor plus a global GBT fitted on its residuals."""
    family, complexity = "hybrid", 6

    def __init__(self, grouping: ModelTreeRegressor, alpha: float = 1.0, learning_rate: float = 0.05,
                 num_leaves: int = 15, min_child_samples: int = 500, target_space: str = "raw",
                 max_train_pairs: int | None = None, min_pairs_per_pool: int = 500, seed: int = 0):
        super().__init__(target_space)
        self.grouping, self.alpha = grouping, alpha
        self.params = dict(learning_rate=learning_rate, num_leaves=num_leaves,
                           min_child_samples=min_child_samples)
        self.max_train_pairs, self.min_pairs_per_pool, self.seed = max_train_pairs, min_pairs_per_pool, seed

    def fit(self, inp, days):
        g = self.grouping
        self.base_ = ModelTreeRegressor(g.n_states, g.max_leaves, g.min_leaf_days, self.alpha,
                                        self.target_space, regime=g.regime_).fit(inp, days)
        rows, yt = self._train(inp, days)
        keep = GBTModel._sample(self, inp, rows, days)
        base = self.base_.predict_target(inp, days)
        base = base[inp.rows(days, require_y=True)[inp.rows(days, require_y=False)]]
        Xf = _features(inp, rows, g)[keep]
        self.gbt_ = _fit_lgb(Xf, yt[keep], inp.days[rows][keep], self.params, init=base[keep], seed=self.seed)
        return self

    def predict_target(self, inp, days):
        rows = inp.rows(days, require_y=False)
        return self.base_.predict_target(inp, days) + _raw(self.gbt_, _features(inp, rows, self.grouping))


# ------------------------------------------------------------------ registry
FAMILIES = {
    "har": HARModel,
    "pooled_linear": PooledLinear,
    "model_tree": ModelTreeRegressor,
    "spline_vc": SplineVC,
    "gbt": GBTModel,
    "rf": RFModel,
    "hybrid": HybridModel,
}
NEEDS_GROUPING = {"pooled_linear", "spline_vc", "gbt", "rf", "hybrid"}


def make_model(family: str, params: dict, grouping: ModelTreeRegressor | None) -> BaseModel:
    cls = FAMILIES[family]
    params = dict(params)
    if family in NEEDS_GROUPING:
        params["grouping"] = grouping
    if family == "model_tree" and grouping is not None:
        for k in ("n_states", "max_leaves", "min_leaf_days"):
            params.setdefault(k, getattr(grouping, k))
        params["regime"] = grouping.regime_
    return cls(**params)

"""Leg 2: per-state model tree on the feature space, then penalized tanh-link regressions per leaf.

Within each state s (time cluster D_s): a `ModelTree` partition of the 25 features x
(raw values; `split_on="characteristics"` splits on the pair characteristics Z instead,
the v3 design), then f_l(x) = tanh(θ_l · [1, x̃]) fitted jointly across the leaves
under P(λ; θ) (cross-leaf variance + per-leaf elastic net), optionally subject to the
PSD constraint on every training month's predicted correlation matrix (`psd=True`,
augmented Lagrangian, `penalty.psd`). x̃ are the 25 features standardised with
train-window moments shared by every state.
`penalized_splits=True`: the tree's split search optimises the same penalized objective on the
correlation scale (IRLS surrogate for tanh, `grouping/tree.py`) and its size is picked on the
nested path of subtrees by the inner-fold loss of `fit_leaves` (no PSD there), the fewest leaves
within `cv_tol` of the best. Default: ridge on Fisher-z and bottom-up pruning.
Per-leaf (λ_l, ρ_l) are tuned in one coordinate pass on the inner walk-forward
folds (HMM refitted per fold), within a time budget; leaves not reached keep
the shared values.
"""
from __future__ import annotations

import itertools
import logging
import time

import numpy as np
import pandas as pd

from ..grouping import ModelTree, Partition, SingleLeaf, build_split_vars, split_var_names
from ..names import CLIP
from ..penalty import Penalty, theta_bar
from ..penalty.psd import PSDConstraint, psd_months
from ..regime.context import RegimeContext
from ..sampling import subsample_pairs
from .base import Standardizer, clip, month_chunks, origin_ordinals, pair_codes
from .nls import LeafData, LeafProblem, _f, fit_leaves

log = logging.getLogger(__name__)

LAM_GRID = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
SPLIT_ON = ("features", "characteristics")
RHO_GRID = (0.0, 0.2, 0.5, 0.8, 1.0)


def penalty_grid(lams=LAM_GRID, rhos=RHO_GRID) -> list[tuple[float, float]]:
    """(λ, ρ) pairs; λ = 0 appears once (ρ is irrelevant there)."""
    out = [(0.0, 0.0)] if 0.0 in lams else []
    return out + [(l, r) for l, r in itertools.product(lams, rhos) if l > 0]


class LocalLinearTree:
    """Leg 2. `fit(X, y, Z, ctx)` on train rows; `predict(X, Z, ctx)` on any rows (y not used)."""

    def __init__(self, max_leaves: int = 1, min_leaf_pairs: int = 1000, min_leaf_months: int = 12,
                 lam_var: float = 0.0, lam: float = 1e-2, rho: float = 0.5, link: str = "tanh",
                 per_leaf_penalty: bool = False, per_leaf_budget_s: float | None = None,
                 lam_grid=LAM_GRID, rho_grid=RHO_GRID, split_alpha: float = 1e-3, n_bins: int = 32,
                 max_train_pairs: int | None = None, min_pairs_per_pool: int = 500,
                 chunk_months: int = 12, seed: int = 0, max_iter: int = 100, prune: bool = True,
                 min_rel_gain: float = 1e-4, split_on: str = "features", psd: bool = False,
                 psd_max_assets: int | None = 150, psd_eps: float = 1e-6, psd_mu: float = 10.0,
                 psd_outer: int = 10, psd_tol: float = 1e-4, penalized_splits: bool = False,
                 cv_tol: float = 0.0, enet_shortlist: int = 5, max_path_evals: int | None = None,
                 split_lam_var: float | None = None, refresh_growth: float = 1.0,
                 split_lam: float | None = None):
        if split_on not in SPLIT_ON:
            raise ValueError(f"split_on must be one of {SPLIT_ON}")
        self.max_leaves, self.min_leaf_pairs, self.min_leaf_months = max_leaves, min_leaf_pairs, min_leaf_months
        self.lam_var, self.lam, self.rho, self.link = lam_var, lam, rho, link
        self.per_leaf_penalty, self.per_leaf_budget_s = per_leaf_penalty, per_leaf_budget_s
        self.lam_grid, self.rho_grid = tuple(lam_grid), tuple(rho_grid)
        self.split_alpha, self.n_bins = split_alpha, n_bins
        self.max_train_pairs, self.min_pairs_per_pool = max_train_pairs, min_pairs_per_pool
        self.chunk_months, self.seed, self.max_iter = chunk_months, seed, max_iter
        self.prune, self.min_rel_gain = prune, min_rel_gain      # prune=False forces growth (tests)
        self.split_on, self.psd, self.psd_max_assets, self.psd_eps = split_on, psd, psd_max_assets, psd_eps
        self.psd_mu, self.psd_outer, self.psd_tol = psd_mu, psd_outer, psd_tol
        self.penalized_splits, self.cv_tol, self.enet_shortlist = penalized_splits, cv_tol, enet_shortlist
        self.max_path_evals = max_path_evals
        self.split_lam_var = split_lam_var      # λ_var of the split search (None: lam_var)
        self.refresh_growth = refresh_growth
        self.split_lam = split_lam              # elastic-net λ of the split search (None: lam)

    @property
    def growth_lam_var(self) -> float:
        """λ_var of the penalized split search and of the size scorer (`split_lam_var`, else lam_var)."""
        return self.lam_var if self.split_lam_var is None else self.split_lam_var

    @property
    def convex(self) -> bool:
        """Identity link without the PSD constraint: the leaf fit is a convex problem solved to
        its unique optimum, so cross-window warm starts are allowed. (With `psd=True` the
        identity-link problem is still convex, but the augmented-Lagrangian iterates depend on
        the start, so it never warm-starts.)"""
        return self.link == "identity" and not self.psd

    def split_matrix(self, X: pd.DataFrame, Z: pd.DataFrame) -> np.ndarray:
        """The variables the tree splits on, in the order of `split_names_`: the raw features
        (default) or the symmetric pair characteristics built from Z."""
        if self.split_on == "features":
            return X[self.split_names_].to_numpy(np.float64)
        return build_split_vars(Z, self.split_names_)

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y: pd.Series, Z: pd.DataFrame, ctx: RegimeContext,
            warm_start: list | None = None, partition: Partition | None = None) -> "LocalLinearTree":
        if warm_start is not None and not self.convex:
            raise ValueError("non-convex (tanh) fits never warm-start across windows")
        t0 = time.perf_counter()
        origin = origin_ordinals(X.index)
        target = origin + 1
        pairs = pair_codes(X.index)
        yv = y.to_numpy(np.float64)
        self.std_ = Standardizer().fit(X.to_numpy(np.float64))
        F = self.std_.design(X.to_numpy(np.float64))
        self.split_names_ = list(X.columns) if self.split_on == "features" else split_var_names(list(Z.columns))
        S = self.split_matrix(X, Z)
        W = ctx.clusters.fit_weights(origin)
        zt = np.arctanh(np.clip(yv, -CLIP, CLIP))
        trees, self.theta_, self.leaf_sizes_, self.lam_l_, self.rho_l_ = [], [], [], [], []
        self.per_leaf_status_ = []
        self.psd_report_ = []
        deadline = None if self.per_leaf_budget_s is None else t0 + self.per_leaf_budget_s
        self.tree_report_ = []
        for s in range(ctx.n_states):
            t_state = time.perf_counter()
            ws = W[:, s]
            fw = [fc.weights(origin, target, s) for fc in ctx.folds]
            if partition is not None:
                tree = partition.trees[s]
            elif self.max_leaves > 1:
                use = ws > 0
                for wf, wc in fw:
                    use |= (wf > 0) | (wc > 0)
                fwu = [(wf[use], wc[use]) for wf, wc in fw]
                if self.penalized_splits:
                    tree = ModelTree(self.max_leaves, self.min_leaf_pairs, self.min_leaf_months,
                                     self.split_alpha, self.n_bins, self.min_rel_gain, self.prune,
                                     penalty=Penalty(self.growth_lam_var,
                                                     self.lam if self.split_lam is None else self.split_lam,
                                                     self.rho), link=self.link,
                                     enet_shortlist=self.enet_shortlist, cv_tol=self.cv_tol,
                                     max_path_evals=self.max_path_evals,
                                     refresh_growth=self.refresh_growth).fit(
                        F[use], zt[use], S[use], target[use], pairs[use], ws[use], fwu, y=yv[use],
                        scorer=self._path_scorer(F[use], yv[use], pairs[use], fwu, s))
                else:
                    tree = ModelTree(self.max_leaves, self.min_leaf_pairs, self.min_leaf_months,
                                     self.split_alpha, self.n_bins, self.min_rel_gain, self.prune).fit(
                        F[use], zt[use], S[use], target[use], pairs[use], ws[use], fwu)
            else:
                tree = SingleLeaf()
            trees.append(tree)
            rep = {"state": s, **tree.report(), "reused": partition is not None}
            self.tree_report_.append(rep)
            if self.max_leaves > 1 and partition is None:
                t_grow = time.perf_counter() - t_state
                log.info("tree state %d (%s, max %d leaves): grown %d, kept %d%s in %.0f s", s, rep["split_rule"],
                         self.max_leaves, rep["grown_leaves"], rep["leaves"],
                         f"; path best k {rep['path_best_k']}, loss k=1 {rep['path_loss_1']:.6g}, "
                         f"min {rep['path_loss_min']:.6g}" if "path_best_k" in rep else "", t_grow)
            L = tree.n_leaves
            leaf_all = tree.apply(S)
            rows = ws > 0
            if self.max_train_pairs:
                rows &= subsample_pairs(pairs, leaf_all, self.max_train_pairs, self.min_pairs_per_pool,
                                        self.seed + s)
            pen = Penalty(self.lam_var, self.lam, self.rho)
            lam_l, rho_l = pen.per_leaf(L)
            status = "off"
            if self.per_leaf_penalty and ctx.folds and len(self.lam_grid):
                lam_l, rho_l, status = self._tune_per_leaf(F, yv, leaf_all, L, fw, lam_l, rho_l, deadline)
            init = None
            if warm_start is not None and s < len(warm_start) and np.shape(warm_start[s]) == (L, F.shape[1]):
                init = warm_start[s]
            psd = None
            if self.psd:
                months = psd_months(F, leaf_all, X.index, ws > 0, self.psd_max_assets, self.seed + s)
                psd = PSDConstraint(months, mu=self.psd_mu, eps=self.psd_eps, max_outer=self.psd_outer,
                                    tol=self.psd_tol)
            theta, prob = fit_leaves(F[rows], yv[rows], leaf_all[rows], L,
                                     Penalty(self.lam_var, lam_l, rho_l), self.link, w=ws[rows], init=init,
                                     max_iter=self.max_iter, psd=psd)
            if psd is not None:
                self.psd_report_.append({"state": s, **psd.report_})
            self.theta_.append(theta)
            self.leaf_sizes_.append(prob.n_l)
            self.lam_l_.append(lam_l); self.rho_l_.append(rho_l)
            self.per_leaf_status_.append(status)
        self.partition_ = Partition(trees, self.split_names_)
        self.fit_seconds_ = time.perf_counter() - t0
        return self

    def _path_scorer(self, F, y, pairs, fw, seed_offset: int = 0):
        """scorer(leaf, k) for `ModelTree._prune_by_scorer`: Σ over inner folds of the check-row
        squared error Σ wc (y − f(Fθ))² of `fit_leaves` refitted on the fold's fitting rows with
        the shared penalty at the growth λ_var and the true link (no PSD). Rows are subsampled by pair as in the final
        fit (`max_train_pairs`, strata = the k leaves). Only fold weights are read, never later data."""
        def scorer(leaf, k):
            keep = np.ones(len(y), bool)
            if self.max_train_pairs:
                keep = subsample_pairs(pairs, leaf, self.max_train_pairs, self.min_pairs_per_pool,
                                       self.seed + seed_offset)
            tot = 0.0
            for wf, wc in fw:
                fit, chk = keep & (wf > 0), keep & (wc > 0)
                if not fit.any() or not chk.any():
                    continue
                theta = self._fold_theta(F[fit], y[fit], leaf[fit], k, wf[fit])
                u = (F[chk] * theta[leaf[chk]]).sum(1)
                pred = np.clip(_f(u, self.link)[0], -CLIP, CLIP)
                tot += float(wc[chk] @ (y[chk] - pred) ** 2)
            return tot
        return scorer

    def _fold_theta(self, F, y, leaf, k, w) -> np.ndarray:
        """θ (k, p) of `fit_leaves` on one fold's fitting rows. A leaf without fitting rows in the
        fold (a feature split can leave a leaf empty in an early fold) gets the size-weighted θ̄ of
        the others instead of an unidentified solution."""
        present = np.flatnonzero(np.bincount(leaf, minlength=k) > 0)
        remap = np.full(k, -1); remap[present] = np.arange(len(present))
        th, prob = fit_leaves(F, y, remap[leaf], len(present), Penalty(self.growth_lam_var, self.lam, self.rho),
                              self.link, w=w, max_iter=self.max_iter)
        out = np.repeat(theta_bar(th, prob.n_l)[None], k, axis=0)
        out[present] = th
        return out

    def _fold_data(self, F, y, leaf, L, fw):
        """Per inner fold: sorted fitting data and checking rows (built once per state)."""
        out = []
        for wf, wc in fw:
            fit, chk = wf > 0, wc > 0
            if fit.any() and chk.any():
                out.append((LeafData.build(F[fit], y[fit], leaf[fit], L, wf[fit]),
                            F[chk], y[chk], leaf[chk], wc[chk]))
        return out

    def _cv_loss(self, F, y, leaf, L, fw, lam_l, rho_l, folds=None, starts=None) -> float:
        """Check-fold squared error of the leaf fits refitted on each fold's fitting rows.

        `starts` (one θ per fold, from the same fold's shared-penalty fit) only speeds up the
        solver; the fits never use another window's solution.
        """
        folds = self._fold_data(F, y, leaf, L, fw) if folds is None else folds
        tot = 0.0
        for k, (data, Fc, yc, lc, wc) in enumerate(folds):
            prob = LeafProblem(data, Penalty(self.lam_var, lam_l, rho_l), self.link)
            th = prob.solve(None if starts is None else starts[k], max_iter=self.max_iter, tol=1e-10)
            if prob.shared:
                th = np.repeat(th, L, axis=0)
            u = (Fc * th[lc]).sum(1)
            tot += float(wc @ (yc - _f(u, self.link)[0]) ** 2)
        return tot

    def _tune_per_leaf(self, F, y, leaf, L, fw, lam_l, rho_l, deadline):
        """One coordinate pass over leaves on the inner folds; never worse than the start."""
        grid = penalty_grid(self.lam_grid, self.rho_grid)
        folds = self._fold_data(F, y, leaf, L, fw)
        starts = []
        for data, *_ in folds:
            prob = LeafProblem(data, Penalty(self.lam_var, lam_l, rho_l), self.link)
            starts.append(prob.solve(max_iter=self.max_iter, tol=1e-10))
        best = self._cv_loss(F, y, leaf, L, fw, lam_l, rho_l, folds, starts)
        visited = 0
        for l in range(L):
            for lam, rho in grid:
                if deadline is not None and time.perf_counter() > deadline:
                    status = "fallback" if visited == 0 else "partial"
                    log.info("per-leaf tuning stopped by its budget after %d of %d leaves", visited, L)
                    return lam_l, rho_l, status
                if lam == lam_l[l] and rho == rho_l[l]:
                    continue
                tl, tr = lam_l.copy(), rho_l.copy()
                tl[l], tr[l] = lam, rho
                c = self._cv_loss(F, y, leaf, L, fw, tl, tr, folds, starts)
                if c < best:
                    best, lam_l, rho_l = c, tl, tr
            visited += 1
        self.per_leaf_cv_loss_ = best
        return lam_l, rho_l, "done"

    # ------------------------------------------------------------------ predict
    def predict(self, X: pd.DataFrame, Z: pd.DataFrame, ctx: RegimeContext) -> pd.Series:
        """ŷ = Σ_s w_s(t) f_s(x, z): w one-hot on ŝ_t (hard) or π̃_t (soft). Never reads y."""
        origin = origin_ordinals(X.index)
        out = np.zeros(len(X))
        Xv = X.to_numpy(np.float64)
        S_all = self.split_matrix(X, Z)
        for m in month_chunks(origin, self.chunk_months):
            F = self.std_.design(Xv[m])
            S = S_all[m]
            Wp = ctx.clusters.predict_weights(origin[m])
            acc = np.zeros(m.sum())
            for s, tree in enumerate(self.partition_.trees):
                on = Wp[:, s] > 0
                if not on.any():
                    continue
                leaf = tree.apply(S[on])
                u = (F[on] * self.theta_[s][leaf]).sum(1)
                acc[on] += Wp[on, s] * _f(u, self.link)[0]
            out[m] = acc
        return pd.Series(clip(out), index=X.index, name="leg2")

    def leaves(self, X: pd.DataFrame, Z: pd.DataFrame, ctx: RegimeContext) -> np.ndarray:
        """Leaf of every row (within its month's state)."""
        state = ctx.clusters.state.reindex(origin_ordinals(X.index)).to_numpy()
        return self.partition_.leaves(self.split_matrix(X, Z), state)

    # ------------------------------------------------------------------ reporting
    def coef_table(self, feature_names) -> pd.DataFrame:
        """Leaf coefficients on the standardised and original scales."""
        rows = []
        names = ["intercept", *feature_names]
        for s, th in enumerate(self.theta_):
            orig = self.std_.to_original(th)
            for l in range(th.shape[0]):
                for k, n in enumerate(names):
                    rows.append({"state": s, "leaf": l, "feature": n, "coef_std": th[l, k],
                                 "coef": orig[l, k], "n_l": self.leaf_sizes_[s][l]})
        return pd.DataFrame(rows)

"""Supervised grouping: a model tree whose splits are chosen by the
cross-validated error of ridge regressions fitted in each leaf.

Everything is computed from sufficient statistics (X'WX, X'Wy, y'Wy), so a
candidate split costs one small linear solve per fold.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import TimeSeriesSplit

GAP_DAYS = 21


# ---------------------------------------------------------------- ridge utilities
def suff_stats(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None):
    """Return (A, b, yy, n) = (X'WX, X'Wy, y'Wy, sum w)."""
    if w is None:
        w = np.ones(len(y))
    Xw = X * w[:, None]
    return X.T @ Xw, Xw.T @ y, float(np.dot(w * y, y)), float(w.sum())


def ridge_solve(A: np.ndarray, b: np.ndarray, alpha: float, prior: np.ndarray | None = None) -> np.ndarray:
    """argmin ||y - X theta||^2_W + alpha ||theta - prior||^2."""
    p = A.shape[0]
    rhs = b if prior is None else b + alpha * prior
    return np.linalg.solve(A + alpha * np.eye(p), rhs)


def sse_from_stats(theta: np.ndarray, A: np.ndarray, b: np.ndarray, yy: float) -> float:
    return float(yy - 2.0 * theta @ b + theta @ A @ theta)


def inner_folds(days, n_splits: int = 4, gap: int = GAP_DAYS):
    """Walk-forward inner folds over the sorted unique days, with a `gap`-day
    gap before each checking block (TimeSeriesSplit(n_splits, gap))."""
    uniq = np.unique(np.asarray(days))
    n = len(uniq)
    k = n_splits
    while k >= 1:
        test_size = (n - gap) // (k + 1)
        if test_size >= 5:
            break
        k -= 1
    if k < 1:
        raise ValueError(f"too few days ({n}) for inner folds with a {gap}-day gap")
    tss = TimeSeriesSplit(n_splits=k, gap=gap)
    return [(uniq[a], uniq[b]) for a, b in tss.split(uniq)]


# ---------------------------------------------------------------- model tree
@dataclass
class Node:
    id: int
    parent: int | None
    depth: int
    rows: np.ndarray
    theta: np.ndarray
    theta_cv: list
    cv_loss: float
    n_days: int
    var: int | None = None
    thr: float | None = None
    left: int | None = None
    right: int | None = None
    best: tuple | None = field(default=None, repr=False)

    @property
    def is_leaf(self) -> bool:
        return self.left is None


class ModelTree:
    """Best-first model tree with ridge leaves, shrunk toward the parent.

    A split is kept only if it lowers the summed check-fold loss of the leaf
    regressions on walk-forward inner folds with a 21-day gap.
    """

    def __init__(self, max_leaves: int = 4, min_leaf_days: int = 120, alpha: float = 1.0,
                 n_bins: int = 32, n_splits: int = 4, gap: int = GAP_DAYS, min_rel_gain: float = 1e-4):
        self.max_leaves = max_leaves
        self.min_leaf_days = min_leaf_days
        self.alpha = alpha
        self.n_bins = n_bins
        self.n_splits = n_splits
        self.gap = gap
        self.min_rel_gain = min_rel_gain

    # -- setup
    def _prepare(self, X, y, Zs, days, w):
        self.X_, self.y_, self.w_ = X, y, w
        self.days_ = np.asarray(days)
        uniq, self.day_code_ = np.unique(self.days_, return_inverse=True)
        self.n_days_total_ = len(uniq)
        self.folds_ = inner_folds(uniq, self.n_splits, self.gap)
        self.fit_masks_ = [np.isin(self.days_, f) for f, _ in self.folds_]
        self.chk_masks_ = [np.isin(self.days_, c) for _, c in self.folds_]
        self.edges_, bins = [], []
        for j in range(Zs.shape[1]):
            qs = np.unique(np.quantile(Zs[:, j], np.linspace(0, 1, self.n_bins + 1)[1:-1]))
            self.edges_.append(qs)
            bins.append(np.searchsorted(qs, Zs[:, j], side="right"))
        self.bins_ = np.column_stack(bins) if bins else np.zeros((len(y), 0), int)

    def _stats(self, rows, mask=None):
        r = rows if mask is None else rows[mask[rows]]
        return suff_stats(self.X_[r], self.y_[r], self.w_[r])

    def _make_node(self, nid, parent, depth, rows, prior, prior_cv):
        A, b, _, _ = self._stats(rows)
        theta = ridge_solve(A, b, self.alpha, prior)
        theta_cv, loss = [], 0.0
        for f in range(len(self.folds_)):
            Af, bf, _, _ = self._stats(rows, self.fit_masks_[f])
            th = ridge_solve(Af, bf, self.alpha, prior_cv[f])
            Ac, bc, yc, _ = self._stats(rows, self.chk_masks_[f])
            loss += sse_from_stats(th, Ac, bc, yc)
            theta_cv.append(th)
        n_days = len(np.unique(self.day_code_[rows]))
        node = Node(nid, parent, depth, rows, theta, theta_cv, loss, n_days)
        node.best = self._best_split(node)
        return node

    def _bin_stats(self, rows, j, mask):
        """Per-bin sufficient stats for split variable j on rows[mask]."""
        r = rows if mask is None else rows[mask[rows]]
        B = len(self.edges_[j]) + 1
        p = self.X_.shape[1]
        A = np.zeros((B, p, p)); b = np.zeros((B, p)); yy = np.zeros(B)
        if len(r) == 0:
            return A, b, yy
        bins = self.bins_[r, j]
        order = np.argsort(bins, kind="stable")
        r, bins = r[order], bins[order]
        cuts = np.flatnonzero(np.diff(bins)) + 1
        for seg in np.split(np.arange(len(r)), cuts):
            k = bins[seg[0]]
            A[k], b[k], yy[k], _ = suff_stats(self.X_[r[seg]], self.y_[r[seg]], self.w_[r[seg]])
        return A, b, yy

    def _best_split(self, node: Node):
        if node.n_days < 2 * self.min_leaf_days:
            return None
        rows = node.rows
        best = None
        codes = self.day_code_[rows]
        for j in range(self.bins_.shape[1]):
            B = len(self.edges_[j]) + 1
            if B < 2:
                continue
            bins = self.bins_[rows, j]
            # distinct days on each side of every threshold k (left = bin <= k)
            dmin = np.full(self.n_days_total_, B); dmax = np.full(self.n_days_total_, -1)
            np.minimum.at(dmin, codes, bins); np.maximum.at(dmax, codes, bins)
            present = dmax >= 0
            ks = np.arange(B - 1)
            n_left = (dmin[present][None, :] <= ks[:, None]).sum(1)
            n_right = (dmax[present][None, :] > ks[:, None]).sum(1)
            ok = (n_left >= self.min_leaf_days) & (n_right >= self.min_leaf_days)
            if not ok.any():
                continue
            loss = np.zeros(B - 1)
            for f in range(len(self.folds_)):
                Af, bf, _ = self._bin_stats(rows, j, self.fit_masks_[f])
                Ac, bc, yc = self._bin_stats(rows, j, self.chk_masks_[f])
                cAf, cbf = np.cumsum(Af, 0), np.cumsum(bf, 0)
                cAc, cbc, cyc = np.cumsum(Ac, 0), np.cumsum(bc, 0), np.cumsum(yc)
                prior = node.theta_cv[f]
                for k in np.flatnonzero(ok):
                    tl = ridge_solve(cAf[k], cbf[k], self.alpha, prior)
                    tr = ridge_solve(cAf[-1] - cAf[k], cbf[-1] - cbf[k], self.alpha, prior)
                    loss[k] += sse_from_stats(tl, cAc[k], cbc[k], cyc[k])
                    loss[k] += sse_from_stats(tr, cAc[-1] - cAc[k], cbc[-1] - cbc[k], cyc[-1] - cyc[k])
            loss[~ok] = np.inf
            k = int(np.argmin(loss))
            gain = node.cv_loss - loss[k]
            if gain > self.min_rel_gain * abs(node.cv_loss) and (best is None or gain > best[0]):
                best = (gain, j, float(self.edges_[j][k]))
        return best

    # -- public API
    def fit(self, X, y, Zs, days, w=None, prior=None) -> "ModelTree":
        """X: (n, p) leaf design (include an intercept column); Zs: (n, q) split variables."""
        X = np.asarray(X, float); y = np.asarray(y, float); Zs = np.asarray(Zs, float)
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        self._prepare(X, y, Zs, days, w)
        p = X.shape[1]
        prior = np.zeros(p) if prior is None else np.asarray(prior, float)
        prior_cv = [np.zeros(p)] * len(self.folds_)   # CV path never sees full-fold fits
        self.nodes_ = {0: self._make_node(0, None, 0, np.arange(len(y)), prior, prior_cv)}
        leaves = [0]
        while len(leaves) < self.max_leaves:
            cands = [n for n in leaves if self.nodes_[n].best is not None]
            if not cands:
                break
            nid = max(cands, key=lambda n: self.nodes_[n].best[0])
            node = self.nodes_[nid]
            _, j, thr = node.best
            go_left = Zs[node.rows, j] < thr
            lid, rid = len(self.nodes_), len(self.nodes_) + 1
            for cid, rows in ((lid, node.rows[go_left]), (rid, node.rows[~go_left])):
                self.nodes_[cid] = self._make_node(cid, nid, node.depth + 1, rows, node.theta, node.theta_cv)
            node.var, node.thr, node.left, node.right = j, thr, lid, rid
            leaves.remove(nid); leaves += [lid, rid]
        for n in self.nodes_.values():          # free memory
            n.rows = np.array([], int)
        del self.X_, self.y_, self.w_, self.bins_, self.fit_masks_, self.chk_masks_
        return self

    @property
    def n_leaves(self) -> int:
        return sum(n.is_leaf for n in self.nodes_.values())

    def apply(self, Zs) -> np.ndarray:
        """Leaf id for every row."""
        Zs = np.asarray(Zs, float)
        node = np.zeros(len(Zs), int)
        while True:
            moved = False
            for nid, n in self.nodes_.items():
                if n.is_leaf:
                    continue
                at = node == nid
                if at.any():
                    node[at] = np.where(Zs[at, n.var] < n.thr, n.left, n.right)
                    moved = True
            if not moved:
                return node

    def path(self, leaf: int) -> list[int]:
        """Node ids from the root to `leaf`, inclusive."""
        out = [leaf]
        while self.nodes_[out[-1]].parent is not None:
            out.append(self.nodes_[out[-1]].parent)
        return out[::-1]

    def thetas(self, leaves: np.ndarray) -> np.ndarray:
        table = {nid: n.theta for nid, n in self.nodes_.items()}
        return np.stack([table[l] for l in leaves])

    def rules(self, names=None) -> list[str]:
        """Human-readable split rules, one per internal node."""
        out = []
        for nid, n in self.nodes_.items():
            if not n.is_leaf:
                v = names[n.var] if names is not None else f"z{n.var}"
                out.append(f"node {nid}: {v} < {n.thr:.4g} -> {n.left} else {n.right}")
        return out


@dataclass
class Partition:
    """Hard pool labels for rows plus the hierarchy above each label.

    paths[label] lists the pool levels from the top: ['global', 's1', 's1/n0', ..., label].
    """

    labels: np.ndarray
    paths: dict[str, list[str]]

    def levels(self) -> list[str]:
        seen = []
        for p in self.paths.values():
            for lvl in p:
                if lvl not in seen:
                    seen.append(lvl)
        return seen

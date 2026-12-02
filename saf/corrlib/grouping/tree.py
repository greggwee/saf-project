"""Model tree on the split variables, chosen by leaf-regression loss (SPEC grouping/).

Leg 2 passes the 25 features x as split variables (the tree partitions the feature space);
`split_on="characteristics"` passes the pair characteristics instead.

CART criterion: a candidate split is scored by the reduction in the leaves'
penalized ridge loss on the Fisher-z target, computed from running sums of
XᵀWX and XᵀWy over the sorted (binned) values of each split variable.
The tree grows best-first to `max_leaves`; then it is pruned bottom-up by the
loss of the leaf ridges on the inner walk-forward folds: a split is kept only
if its children's check-fold loss is lower than their parent's.
Minimum leaf size: `min_leaf_pairs` distinct pairs, `min_leaf_months`
distinct target months, and `min_leaf_pairs × min_leaf_months` rows (weighted). The row floor
matters when splitting on time-varying features: a feature split can put rows of almost every
pair in a leaf while the leaf holds few of their months.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ridge import ridge_loss, sse, suff_stats


@dataclass
class TreeNode:
    id: int
    parent: int | None
    depth: int
    rows: np.ndarray = field(repr=False)
    loss: float = 0.0
    n_pairs: int = 0
    n_months: int = 0
    var: int | None = None
    thr: float | None = None
    left: int | None = None
    right: int | None = None
    leaf: int | None = None
    cv_loss: float | None = None
    best: tuple | None = field(default=None, repr=False)

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def _bin_stats(F, z, w, bins, B):
    p = F.shape[1]
    A = np.zeros((B, p, p)); b = np.zeros((B, p)); yy = np.zeros(B)
    keep = w > 0
    if not keep.any():
        return A, b, yy
    Fk, zk, wk, bk = F[keep], z[keep], w[keep], bins[keep]
    order = np.argsort(bk, kind="stable")
    Fk, zk, wk, bk = Fk[order], zk[order], wk[order], bk[order]
    cuts = np.flatnonzero(np.diff(bk)) + 1
    for seg in np.split(np.arange(len(bk)), cuts):
        k = bk[seg[0]]
        A[k], b[k], yy[k], _ = suff_stats(Fk[seg], zk[seg], wk[seg])
    return A, b, yy


def _distinct_split_counts(codes, bins, B, n_codes):
    """For thresholds k = 0..B-2: distinct codes with any row left (bin <= k) / right (bin > k)."""
    dmin = np.full(n_codes, B); dmax = np.full(n_codes, -1)
    np.minimum.at(dmin, codes, bins); np.maximum.at(dmax, codes, bins)
    present = dmax >= 0
    ks = np.arange(B - 1)
    left = (dmin[present][None, :] <= ks[:, None]).sum(1)
    right = (dmax[present][None, :] > ks[:, None]).sum(1)
    return left, right


class ModelTree:
    """Best-first model tree with ridge leaves on the Fisher-z target, pruned on inner folds."""

    def __init__(self, max_leaves: int = 4, min_leaf_pairs: int = 1000, min_leaf_months: int = 12,
                 alpha: float = 1e-3, n_bins: int = 32, min_rel_gain: float = 1e-4, prune: bool = True):
        self.max_leaves, self.min_leaf_pairs, self.min_leaf_months = max_leaves, min_leaf_pairs, min_leaf_months
        self.alpha, self.n_bins, self.min_rel_gain, self.prune = alpha, n_bins, min_rel_gain, prune

    # -------------------------------------------------------------- fit
    def fit(self, F, z, S, months, pairs, w, fold_weights=None) -> "ModelTree":
        """F: (n, p) leaf design (intercept first); z: Fisher-z target; S: (n, q) split variables;
        months, pairs: row codes; w: state weights of the full train fit;
        fold_weights: list of (w_fit, w_check) row weights per inner fold (state-specific,
        from the HMM refitted on that fold's fitting days)."""
        self.F_, self.z_, self.w_ = np.asarray(F, float), np.asarray(z, float), np.asarray(w, float)
        S = np.asarray(S, float)
        self.folds_ = fold_weights or []
        _, self.mcode_ = np.unique(months, return_inverse=True)
        _, self.pcode_ = np.unique(pairs, return_inverse=True)
        self.nm_, self.np_ = int(self.mcode_.max()) + 1, int(self.pcode_.max()) + 1
        on = self.w_ > 0
        self.edges_, bins = [], []
        for j in range(S.shape[1]):
            qs = np.unique(np.quantile(S[on, j], np.linspace(0, 1, self.n_bins + 1)[1:-1])) if on.any() \
                else np.array([])
            self.edges_.append(qs)
            bins.append(np.searchsorted(qs, S[:, j], side="right"))
        self.bins_ = np.column_stack(bins) if bins else np.zeros((len(z), 0), int)
        self.nodes_ = {0: self._make_node(0, None, 0, np.arange(len(z)))}
        leaves = [0]
        while len(leaves) < self.max_leaves:
            cands = [n for n in leaves if self.nodes_[n].best is not None]
            if not cands:
                break
            nid = max(cands, key=lambda n: self.nodes_[n].best[0])
            node = self.nodes_[nid]
            _, j, k = node.best
            go_left = self.bins_[node.rows, j] <= k
            lid, rid = len(self.nodes_), len(self.nodes_) + 1
            for cid, rows in ((lid, node.rows[go_left]), (rid, node.rows[~go_left])):
                self.nodes_[cid] = self._make_node(cid, nid, node.depth + 1, rows)
            node.var, node.thr, node.left, node.right = j, float(self.edges_[j][k]), lid, rid
            leaves.remove(nid); leaves += [lid, rid]
        self.grown_leaves_ = len(leaves)
        if self.folds_ and self.prune:
            self._prune()
        self._index_leaves()
        for n in self.nodes_.values():
            n.rows = np.array([], int)
        del self.F_, self.z_, self.w_, self.bins_, self.folds_
        return self

    def _make_node(self, nid, parent, depth, rows) -> TreeNode:
        w = self.w_[rows]
        A, b, yy, n = suff_stats(self.F_[rows], self.z_[rows], w)
        loss, _ = ridge_loss(A, b, yy, self.alpha * max(n, 1.0))
        on = rows[w > 0]
        node = TreeNode(nid, parent, depth, rows, loss, len(np.unique(self.pcode_[on])),
                        len(np.unique(self.mcode_[on])))
        node.best = self._best_split(node)
        return node

    def _best_split(self, node: TreeNode):
        # both sides need min_leaf_pairs distinct pairs; months are checked per side (a split on
        # cross-sectional Z usually leaves every month of the state on both sides)
        if node.n_pairs < 2 * self.min_leaf_pairs or node.n_months < self.min_leaf_months:
            return None
        rows = node.rows
        w = self.w_[rows]
        on = w > 0
        best = None
        for j in range(self.bins_.shape[1]):
            B = len(self.edges_[j]) + 1
            if B < 2:
                continue
            bins = self.bins_[rows, j]
            pl, pr = _distinct_split_counts(self.pcode_[rows][on], bins[on], B, self.np_)
            ml, mr = _distinct_split_counts(self.mcode_[rows][on], bins[on], B, self.nm_)
            ok = (pl >= self.min_leaf_pairs) & (pr >= self.min_leaf_pairs) & \
                 (ml >= self.min_leaf_months) & (mr >= self.min_leaf_months)
            if not ok.any():
                continue
            nb = np.bincount(bins, weights=w, minlength=B)
            cn = np.cumsum(nb)
            min_rows = self.min_leaf_pairs * self.min_leaf_months
            ok &= (cn[:-1] >= min_rows) & (cn[-1] - cn[:-1] >= min_rows)
            if not ok.any():
                continue
            A, b, yy = _bin_stats(self.F_[rows], self.z_[rows], w, bins, B)
            cA, cb, cy = np.cumsum(A, 0), np.cumsum(b, 0), np.cumsum(yy)
            for k in np.flatnonzero(ok):
                ll, _ = ridge_loss(cA[k], cb[k], cy[k], self.alpha * max(cn[k], 1.0))
                lr, _ = ridge_loss(cA[-1] - cA[k], cb[-1] - cb[k], cy[-1] - cy[k],
                                   self.alpha * max(cn[-1] - cn[k], 1.0))
                gain = node.loss - ll - lr
                if gain > self.min_rel_gain * abs(node.loss) and (best is None or gain > best[0]):
                    best = (gain, j, int(k))
        return best

    # -------------------------------------------------------------- pruning
    def _cv_loss(self, rows) -> float:
        tot = 0.0
        for wf, wc in self.folds_:
            A, b, yy, n = suff_stats(self.F_[rows], self.z_[rows], wf[rows])
            if n <= 0:
                continue
            reg = self.alpha * n * np.eye(A.shape[0]); reg[0, 0] = 1e-10 * max(n, 1.0)
            th = np.linalg.solve(A + reg, b)
            Ac, bc, yc, nc = suff_stats(self.F_[rows], self.z_[rows], wc[rows])
            if nc > 0:
                tot += sse(th, Ac, bc, yc)
        return tot

    def _prune(self) -> None:
        for n in self.nodes_.values():
            n.cv_loss = self._cv_loss(n.rows)
        changed = True
        while changed:
            changed = False
            for n in list(self.nodes_.values()):
                if n.is_leaf or n.id not in self.nodes_:
                    continue
                l, r = self.nodes_[n.left], self.nodes_[n.right]
                if l.is_leaf and r.is_leaf and l.cv_loss + r.cv_loss >= n.cv_loss * (1 - self.min_rel_gain):
                    del self.nodes_[l.id], self.nodes_[r.id]
                    n.var = n.thr = n.left = n.right = None
                    changed = True

    def _index_leaves(self) -> None:
        k = 0
        for nid in sorted(self.nodes_):
            if self.nodes_[nid].is_leaf:
                self.nodes_[nid].leaf = k
                k += 1

    # -------------------------------------------------------------- use
    @property
    def n_leaves(self) -> int:
        return sum(n.is_leaf for n in self.nodes_.values())

    def apply(self, S) -> np.ndarray:
        """Leaf index (0..L-1) of every row, from the split variables only."""
        S = np.asarray(S, float)
        node = np.zeros(len(S), int)
        for nid in sorted(self.nodes_):
            n = self.nodes_[nid]
            if n.is_leaf:
                continue
            at = node == nid
            if at.any():
                node[at] = np.where(S[at, n.var] < n.thr, n.left, n.right)
        lut = np.full(max(self.nodes_) + 1, -1)
        for nid, n in self.nodes_.items():
            if n.is_leaf:
                lut[nid] = n.leaf
        return lut[node]

    def rules(self, names=None) -> list[str]:
        out = []
        for nid in sorted(self.nodes_):
            n = self.nodes_[nid]
            if not n.is_leaf:
                v = names[n.var] if names is not None else f"z{n.var}"
                out.append(f"node {nid}: {v} < {n.thr:.4g} -> {n.left} else {n.right}")
        return out

    def splits(self) -> list[tuple[int, float]]:
        return [(n.var, n.thr) for _, n in sorted(self.nodes_.items()) if not n.is_leaf]


class SingleLeaf:
    """The `max_leaves = 1` tree: every row in leaf 0."""

    n_leaves = 1
    nodes_: dict = {}
    grown_leaves_ = 1

    def apply(self, S) -> np.ndarray:
        return np.zeros(len(S), int)

    def rules(self, names=None) -> list[str]:
        return []

    def splits(self) -> list:
        return []

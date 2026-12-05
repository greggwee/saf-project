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

Penalized splits (`penalty=` a `Penalty`, `LocalLinearTree(penalized_splits=True)`): a split is
scored by the same penalized objective as the final leaf fit (nls.py), on the correlation scale,
2N·[(1/2N) Σ w (y − f(Fθ))² + P(λ; θ)], one leaf at a time with the other leaves frozen:

    value(θ) = SSE(θ) + μ‖θ − c‖² + N·λ(1−ρ)‖θ[1:]‖² + 2N·λρ‖θ[1:]‖₁,   μ = 2N·λ_var / L′

N = the state's total fit weight, c = θ̄ of the current leaves (`penalty.theta_bar`, leaf-size
weights), L′ = current leaves + 1. gain = value(parent θ*) − value(left θ*) − value(right θ*).
For tanh, SSE is the IRLS surrogate at the node's current θ₀: working response
ũ = u + (y − tanh u)/f′, weights w·f′² (f′ = 1 − tanh²u, floored at 1e-3), u = Fθ₀; the identity
link is exact. Approximations: the other leaves and the centre are frozen while a leaf is split
(the final joint `fit_leaves` corrects it); for ρ > 0 every threshold is scored by the ρ = 0
closed form and only the best `enet_shortlist` per node are re-scored by coordinate descent; the
penalties are held fixed during growth. After every accepted split c and L′ change, so every
leaf's best split is recomputed (from cached per-bin statistics); with `refresh_growth` > 1 only
when the number of leaves has grown by that factor since the last full re-scoring (the two new
children are always scored), which makes growth to hundreds of leaves affordable. The size is then chosen on the
nested path T₁ ⊂ … ⊂ T_max (`_prune_by_scorer`): the fewest leaves whose inner-fold loss is
within `cv_tol` of the minimum. No PSD constraint in the tree.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..penalty import theta_bar
from .ridge import penalized_fit, penalized_value, ridge_loss, sse, suff_stats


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
    step: int | None = None                  # index of the accepted split that created its children
    theta: np.ndarray | None = field(default=None, repr=False)   # penalized splits: current leaf θ
    n_w: float = 0.0                         # penalized splits: Σ w of the node's rows (n_l)
    stats: tuple | None = field(default=None, repr=False)        # penalized splits: (A, b, yy)
    cache: list | None = field(default=None, repr=False)         # penalized splits: per-variable bin sums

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


F_PRIME_FLOOR = 1e-3                          # IRLS: floor of f′ = 1 − tanh²u


def working_response(F, y, w, theta0, link):
    """IRLS working data (ũ, w̃) of the correlation-scale squared loss around θ₀.

    tanh: u = Fθ₀, f′ = max(1 − tanh²u, 1e-3), ũ = u + (y − tanh u)/f′, w̃ = w·f′², so that
    Σ w̃ (ũ − Fθ)² ≈ Σ w (y − tanh(Fθ))² near θ₀. identity: (y, w), exact.
    """
    if link == "identity":
        return np.asarray(y, float), np.asarray(w, float)
    u = F @ theta0
    t = np.tanh(u)
    fp = np.maximum(1.0 - t * t, F_PRIME_FLOOR)
    return u + (y - t) / fp, w * fp * fp


def _batch_ridge_value(A, b, yy, N, center, mu, lam):
    """`penalized_value` at the ρ = 0 optimum for a stack of statistics A (K, p, p), b (K, p), yy (K,).
    Returns (values (K,), θ (K, p))."""
    p = b.shape[1]
    d = np.full(p, mu + N * lam); d[0] = mu
    d = d + 1e-10 * np.maximum(A[:, 0, 0], 1.0)[:, None]
    M = A + d[:, :, None] * np.eye(p)[None]
    rhs = b + mu * center[None, :]
    th = np.linalg.solve(M, rhs[..., None])[..., 0]
    val = yy - 2 * (th * b).sum(1) + np.einsum("kp,kpq,kq->k", th, A, th)
    if mu:
        val = val + mu * ((th - center) ** 2).sum(1)
    if lam:
        val = val + N * lam * (th[:, 1:] ** 2).sum(1)
    return val, th


class ModelTree:
    """Best-first model tree, pruned on inner folds.

    Default (`penalty=None`): ridge leaves on the Fisher-z target, bottom-up pruning (unchanged).
    `penalty=Penalty(...)`: the penalized local objective on the correlation scale (module doc).
    """

    def __init__(self, max_leaves: int = 4, min_leaf_pairs: int = 1000, min_leaf_months: int = 12,
                 alpha: float = 1e-3, n_bins: int = 32, min_rel_gain: float = 1e-4, prune: bool = True,
                 penalty=None, link: str = "tanh", enet_shortlist: int = 5, cv_tol: float = 0.0,
                 max_path_evals: int | None = None, refresh_growth: float = 1.0):
        self.max_leaves, self.min_leaf_pairs, self.min_leaf_months = max_leaves, min_leaf_pairs, min_leaf_months
        self.alpha, self.n_bins, self.min_rel_gain, self.prune = alpha, n_bins, min_rel_gain, prune
        self.penalty, self.link, self.enet_shortlist, self.cv_tol = penalty, link, enet_shortlist, cv_tol
        self.max_path_evals = max_path_evals
        self.refresh_growth = refresh_growth    # λ_var > 0: re-score every leaf when L grew by this factor

    # -------------------------------------------------------------- fit
    def fit(self, F, z, S, months, pairs, w, fold_weights=None, y=None, scorer=None) -> "ModelTree":
        """F: (n, p) leaf design (intercept first); z: Fisher-z target; S: (n, q) split variables;
        months, pairs: row codes; w: state weights of the full train fit;
        fold_weights: list of (w_fit, w_check) row weights per inner fold (state-specific,
        from the HMM refitted on that fold's fitting days).
        Penalized splits only (`penalty` set): y, the correlation-scale target (required); F must be
        the standardised design (`Standardizer.design`) so every coefficient counts equally in the
        variance term; scorer(leaf, k) -> inner-fold loss of the k-leaf subtree (`leaf`: row -> leaf
        id in 0..k−1), which picks the size on the nested path instead of bottom-up pruning."""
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
        if self.penalty is not None:
            if y is None:
                raise ValueError("penalized splits need the correlation-scale target y")
            self._grow_penalized(np.asarray(y, float))
            if scorer is not None and self.folds_ and self.prune:
                self._prune_by_scorer(scorer, self.cv_tol)
            elif self.folds_ and self.prune:
                self._prune()
            self._index_leaves()
            for n in self.nodes_.values():
                n.rows, n.stats, n.cache = np.array([], int), None, None
            del self.F_, self.z_, self.w_, self.bins_, self.folds_, self.y_
            return self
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
            node.step = len(leaves) - 1
            leaves.remove(nid); leaves += [lid, rid]
        self.grown_leaves_ = len(leaves)
        if scorer is not None and self.folds_ and self.prune:
            self._prune_by_scorer(scorer, self.cv_tol)
        elif self.folds_ and self.prune:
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

    # -------------------------------------------------------------- penalized splits
    def _splittable(self, node: TreeNode) -> bool:
        return node.n_pairs >= 2 * self.min_leaf_pairs and node.n_months >= self.min_leaf_months

    def _grow_penalized(self, y) -> None:
        """Best-first growth on the penalized local objective (module doc)."""
        pen = self.penalty
        self.y_ = y
        self.N_ = float(self.w_.sum())
        lam, rho = float(np.mean(pen.lam)), float(np.mean(pen.rho))     # shared values during growth
        self.lam_, self.rho_ = lam, rho
        rows = np.arange(len(y))
        A, b, yy, _ = suff_stats(self.F_, self.z_, self.w_)              # root θ₀: Fisher-z fit, μ = 0
        _, th0 = penalized_fit(A, b, yy, self.N_, None, 0.0, lam, rho)
        root = self._make_pnode(0, None, 0, rows, th0)
        root.theta = penalized_fit(*root.stats, self.N_, None, 0.0, lam, rho, theta0=th0)[1]
        self.nodes_ = {0: root}
        leaves = [0]
        self._refresh(leaves, leaves)
        last_full = 1
        while len(leaves) < self.max_leaves:
            cands = [n for n in leaves if self.nodes_[n].best is not None]
            if not cands:
                break
            nid = max(cands, key=lambda n: self.nodes_[n].best[0])
            node = self.nodes_[nid]
            _, j, k, th_l, th_r = node.best
            go_left = self.bins_[node.rows, j] <= k
            lid, rid = len(self.nodes_), len(self.nodes_) + 1
            for cid, r, th in ((lid, node.rows[go_left], th_l), (rid, node.rows[~go_left], th_r)):
                self.nodes_[cid] = self._make_pnode(cid, nid, node.depth + 1, r, th)
            node.var, node.thr, node.left, node.right = j, float(self.edges_[j][k]), lid, rid
            node.step = len(leaves) - 1
            node.best, node.stats, node.cache = None, None, None
            leaves.remove(nid); leaves += [lid, rid]
            if pen.lam_var and len(leaves) >= self.refresh_growth * last_full:
                self._refresh(leaves, leaves)           # c and L′ changed: every candidate is stale
                last_full = len(leaves)
            else:                                       # μ = 0: other gains do not change; λ_var > 0:
                self._refresh([lid, rid], leaves)       # the others are re-scored on the next full refresh
        self.grown_leaves_ = len(leaves)

    def _center(self, leaves) -> np.ndarray:
        th = np.array([self.nodes_[n].theta for n in leaves])
        return theta_bar(th, [max(self.nodes_[n].n_w, 1e-12) for n in leaves])

    def _refresh(self, targets, leaves) -> None:
        """Best split of each node in `targets` under the centre and L′ of the current `leaves`."""
        if len(leaves) >= self.max_leaves:
            return
        c, Lp = self._center(leaves), len(leaves) + 1
        for n in targets:
            node = self.nodes_[n]
            node.best = self._best_penalized(node, c, Lp)

    def _make_pnode(self, nid, parent, depth, rows, theta) -> TreeNode:
        """Node with IRLS working statistics at θ₀ = `theta` and, if splittable, cached bin sums."""
        w = self.w_[rows]
        on = rows[w > 0]
        node = TreeNode(nid, parent, depth, rows, 0.0, len(np.unique(self.pcode_[on])),
                        len(np.unique(self.mcode_[on])))
        node.theta, node.n_w = np.asarray(theta, float), float(w.sum())
        F = self.F_[rows]
        u, ww = working_response(F, self.y_[rows], w, node.theta, self.link)
        A, b, yy, _ = suff_stats(F, u, ww)
        node.stats = (A, b, yy)
        if not self._splittable(node):
            return node
        node.cache = []
        min_rows = self.min_leaf_pairs * self.min_leaf_months
        live = w > 0
        for j in range(self.bins_.shape[1]):
            B = len(self.edges_[j]) + 1
            if B < 2:
                continue
            bins = self.bins_[rows, j]
            pl, pr = _distinct_split_counts(self.pcode_[rows][live], bins[live], B, self.np_)
            ml, mr = _distinct_split_counts(self.mcode_[rows][live], bins[live], B, self.nm_)
            ok = (pl >= self.min_leaf_pairs) & (pr >= self.min_leaf_pairs) & \
                 (ml >= self.min_leaf_months) & (mr >= self.min_leaf_months)
            cn = np.cumsum(np.bincount(bins, weights=w, minlength=B))
            ok &= (cn[:-1] >= min_rows) & (cn[-1] - cn[:-1] >= min_rows)
            if not ok.any():
                continue
            Ab, bb, yb = _bin_stats(F, u, ww, bins, B)
            ks = np.flatnonzero(ok)
            node.cache.append((j, ks, np.cumsum(Ab, 0)[ks], np.cumsum(bb, 0)[ks], np.cumsum(yb)[ks]))
        return node

    def _best_penalized(self, node: TreeNode, center, Lp):
        """(gain, var, bin, θ_left, θ_right) of the node's best split under (c, L′), or None."""
        if not node.cache:
            return None
        N, lam, rho = self.N_, self.lam_, self.rho_
        mu = 2.0 * N * float(self.penalty.lam_var) / Lp
        A, b, yy = node.stats
        pval, pth = penalized_fit(A, b, yy, N, center, mu, lam, rho, theta0=node.theta)
        exact = not lam or rho == 0
        if not exact:      # ρ = 0 surrogate of the parent, for the shortlist
            sval, _ = penalized_fit(A, b, yy, N, center, mu, lam, 0.0)
        cands = []
        for j, ks, cA, cb, cy in node.cache:
            vl, tl = _batch_ridge_value(cA, cb, cy, N, center, mu, lam)
            vr, tr = _batch_ridge_value(A[None] - cA, b[None] - cb, yy - cy, N, center, mu, lam)
            g = (pval if exact else sval) - vl - vr
            for i in range(len(ks)):
                cands.append((float(g[i]), j, int(ks[i]), tl[i], tr[i]))
        if not cands:
            return None
        if not exact:      # re-score the shortlist by coordinate descent
            cands.sort(key=lambda t: -t[0])
            out = []
            for _, j, k, tl0, tr0 in cands[:max(self.enet_shortlist, 1)]:
                cj = next(c for c in node.cache if c[0] == j)
                i = int(np.searchsorted(cj[1], k))
                Al, bl, yl = cj[2][i], cj[3][i], cj[4][i]
                vl, tl = penalized_fit(Al, bl, yl, N, center, mu, lam, rho, theta0=pth)
                vr, tr = penalized_fit(A - Al, b - bl, yy - yl, N, center, mu, lam, rho, theta0=pth)
                out.append((pval - vl - vr, j, k, tl, tr))
            cands = out
        best = max(cands, key=lambda t: t[0])
        if best[0] > self.min_rel_gain * abs(pval):
            return best
        return None

    # -------------------------------------------------------------- nested-path size selection
    def _in_subtree(self, n: TreeNode, k: int) -> bool:
        return n.parent is None or (self.nodes_[n.parent].step is not None and self.nodes_[n.parent].step < k - 1)

    def _leaf_map(self, k: int, n: int | None = None) -> np.ndarray:
        """Row -> leaf id (0..k′−1, k′ = min(k, grown leaves)) of the subtree after the first k − 1 splits.

        A node is in T_k if it is the root or its parent's `step` < k − 1; it is a leaf of T_k if it
        is in T_k and it was not split in the first k − 1 splits (`step` None or >= k − 1).
        Needs the rows of the nodes (during `fit`)."""
        n = len(self.z_) if n is None else n
        out = np.full(n, -1)
        lid = 0
        for nid in sorted(self.nodes_):
            node = self.nodes_[nid]
            if self._in_subtree(node, k) and (node.step is None or node.step >= k - 1):
                out[node.rows] = lid
                lid += 1
        return out

    def path_sizes(self) -> np.ndarray:
        """Subtree sizes k scored on the nested path: every k up to the grown size, or, above
        `max_path_evals` sizes, every k up to half of that budget and log-spaced sizes beyond."""
        K = self.grown_leaves_
        m = self.max_path_evals
        if m is None or K <= m:
            return np.arange(1, K + 1)
        head = max(m // 2, 1)
        tail = np.geomspace(head + 1, K, m - head).round().astype(int)
        return np.unique(np.r_[np.arange(1, head + 1), tail, K])

    def _prune_by_scorer(self, scorer, tol: float = 0.0) -> None:
        """loss[k] = scorer(leaf map of T_k, k) for the sizes of `path_sizes` (NaN for sizes not
        scored); keep T_k* with k* = min{k : loss[k] <= (1 + tol) · min loss} (fewest leaves within tol)."""
        K = self.grown_leaves_
        loss = np.full(K, np.nan)
        for k in self.path_sizes():
            loss[k - 1] = scorer(self._leaf_map(k), int(k))
        self.cv_path_ = loss
        best = np.nanmin(loss)
        k_star = int(np.flatnonzero(loss <= (1.0 + tol) * best + 1e-12 * abs(best))[0]) + 1
        self.selected_leaves_ = k_star
        for nid in sorted(self.nodes_):
            node = self.nodes_.get(nid)
            if node is not None and node.step is not None and node.step >= k_star - 1:
                self._collapse(node)

    def _collapse(self, node: TreeNode) -> None:
        for cid in (node.left, node.right):
            child = self.nodes_.pop(cid, None)
            if child is not None and not child.is_leaf:
                self._collapse(child)
        node.var = node.thr = node.left = node.right = node.step = None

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

    def report(self) -> dict:
        """Size diagnostics: grown leaves, kept leaves, split rule, and the inner-fold path
        (sizes scored, their losses, the best size) when the size was chosen on the path."""
        out = {"split_rule": "ridge-z" if self.penalty is None else "penalized", "max_leaves": self.max_leaves,
               "grown_leaves": int(getattr(self, "grown_leaves_", self.n_leaves)), "leaves": self.n_leaves}
        path = getattr(self, "cv_path_", None)
        if path is not None:
            ok = np.flatnonzero(np.isfinite(path))
            out.update({"path_k": " ".join(str(k + 1) for k in ok),
                        "path_loss": " ".join(f"{path[k]:.6g}" for k in ok),
                        "path_best_k": int(ok[np.argmin(path[ok])]) + 1,
                        "path_loss_1": float(path[0]), "path_loss_min": float(np.nanmin(path))})
        return out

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

    def report(self) -> dict:
        return {"split_rule": "none", "max_leaves": 1, "grown_leaves": 1, "leaves": 1}

    def apply(self, S) -> np.ndarray:
        return np.zeros(len(S), int)

    def rules(self, names=None) -> list[str]:
        return []

    def splits(self) -> list:
        return []

"""Penalized least squares for the leaf regressions of one state, on the correlation scale.

minimise  (1/(2N)) Σ_r w_r (y_r − f(x_r · θ_{leaf(r)}))²  +  P(λ; θ)
          [ subject to Ŷ_t(θ) ⪰ εI for every training month t, when a `PSDConstraint` is given ]

f = tanh (default) or identity. Solver: proximal Gauss–Newton (Levenberg–
Marquardt damping, the IRLS approach of glmnet): each outer step builds the
Gauss–Newton quadratic of the data term, adds the exact quadratic part of the
penalty (ridge and cross-leaf variance) and minimises it plus the L1 term by
FISTA (proximal gradient with adaptive restart); a step is accepted only if the true objective falls. With
the identity link and no L1 term one step is the closed-form solution. The PSD
constraint adds its augmented-Lagrangian term to the smooth part (gradient and Gauss–Newton
curvature) and an outer multiplier loop (`penalty.psd`).
Data sums are accumulated in row chunks, so memory stays bounded.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..penalty import Penalty, variance_matrix

LINKS = ("tanh", "identity")
CHUNK = 200_000


def _f(u, link):
    if link == "tanh":
        t = np.tanh(u)
        return t, 1.0 - t * t
    return u, np.ones_like(u)


@dataclass
class LeafData:
    """Rows of one state sorted by leaf: design F (intercept first), y, weights w."""

    F: np.ndarray
    y: np.ndarray
    w: np.ndarray
    starts: np.ndarray      # leaf l occupies rows starts[l]:starts[l+1]

    @classmethod
    def build(cls, F, y, leaf, L, w=None):
        order = np.argsort(leaf, kind="stable")
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        counts = np.bincount(leaf, minlength=L)
        starts = np.concatenate([[0], np.cumsum(counts)])
        return cls(np.ascontiguousarray(F[order]), np.asarray(y, float)[order], w[order], starts)

    @property
    def L(self) -> int:
        return len(self.starts) - 1

    @property
    def p(self) -> int:
        return self.F.shape[1]

    @property
    def N(self) -> float:
        return float(self.w.sum())

    def leaf_sizes(self) -> np.ndarray:
        """n_l: (weighted) training rows per leaf."""
        return np.array([self.w[a:b].sum() for a, b in zip(self.starts[:-1], self.starts[1:])])

    def segments(self, l):
        a, b = self.starts[l], self.starts[l + 1]
        for c in range(a, b, CHUNK):
            e = min(c + CHUNK, b)
            yield self.F[c:e], self.y[c:e], self.w[c:e]


class LeafProblem:
    """Objective, gradient and solver for one state's leaves under a `Penalty`."""

    def __init__(self, data: LeafData, penalty: Penalty, link: str = "tanh", n_l=None, psd=None):
        if link not in LINKS:
            raise ValueError(f"link must be one of {LINKS}")
        self.d, self.link = data, link
        L, p = data.L, data.p
        self.n_l = data.leaf_sizes() if n_l is None else np.asarray(n_l, float)
        lam, rho = penalty.per_leaf(L)
        self.shared = np.isinf(penalty.lam_var) and L > 1
        if self.shared:                        # λ_var = ∞: one θ for all leaves
            lam, rho = np.array([lam.sum()]), np.array([(lam * rho).sum() / max(lam.sum(), 1e-300)])
            self.L = 1
        else:
            self.L = L
        self.p = p
        mask = np.ones(p); mask[0] = 0.0                       # intercept not in the elastic net
        self.l1 = np.concatenate([lam[l] * rho[l] * mask for l in range(self.L)])
        l2 = np.concatenate([lam[l] * (1 - rho[l]) * mask for l in range(self.L)])
        H = np.diag(l2)
        if not self.shared and self.L > 1 and penalty.lam_var > 0:
            H = H + 2.0 * penalty.lam_var * np.kron(variance_matrix(self.n_l), np.eye(p))
        self.Hpen = H
        self.N = data.N
        self.psd = psd

    # ---------------------------------------------------------- pieces
    def _leaf_theta(self, theta, l):
        return theta[0] if self.shared else theta[l]

    def data_loss(self, theta: np.ndarray) -> float:
        tot = 0.0
        for l in range(self.d.L):
            th = self._leaf_theta(theta, l)
            for F, y, w in self.d.segments(l):
                r = y - _f(F @ th, self.link)[0]
                tot += float(w @ (r * r))
        return tot / (2 * self.N)

    def smooth(self, theta: np.ndarray) -> float:
        """Data loss + quadratic penalty part (ridge and variance) + the PSD term if any."""
        v = theta.ravel()
        out = self.data_loss(theta) + 0.5 * float(v @ self.Hpen @ v)
        if self.psd is not None:
            out += self.psd.value(theta, self.link, self.shared)
        return out

    def objective(self, theta: np.ndarray) -> float:
        return self.smooth(theta) + float(self.l1 @ np.abs(theta.ravel()))

    def gradient(self, theta: np.ndarray) -> np.ndarray:
        """Gradient of `smooth` (data + quadratic penalty), shape like theta."""
        g, _ = self._grad_hess(theta, hess=False)
        if self.psd is not None:
            g = g + self.psd.grad_hess(theta, self.link, self.shared, hess=False)[0]
        return (g + self.Hpen @ theta.ravel()).reshape(theta.shape)

    def _grad_hess(self, theta, hess=True):
        L, p = self.L, self.p
        g = np.zeros(L * p)
        H = np.zeros((L * p, L * p)) if hess else None
        for l in range(self.d.L):
            k = 0 if self.shared else l
            th = self._leaf_theta(theta, l)
            sl = slice(k * p, (k + 1) * p)
            for F, y, w in self.d.segments(l):
                fu, df = _f(F @ th, self.link)
                g[sl] += F.T @ (w * (fu - y) * df)
                if hess:
                    H[sl, sl] += (F * (w * df * df)[:, None]).T @ F
        return g / self.N, (H / self.N if hess else None)

    # ---------------------------------------------------------- init
    def fisher_ridge(self, alpha: float = 1e-6) -> np.ndarray:
        """Per-leaf ridge on atanh(clip(y)) (identity: on y): the tanh warm start."""
        p = self.p
        out = np.zeros((self.L, p))
        A = np.zeros((self.L, p, p)); b = np.zeros((self.L, p))
        for l in range(self.d.L):
            k = 0 if self.shared else l
            for F, y, w in self.d.segments(l):
                z = np.arctanh(np.clip(y, -0.999, 0.999)) if self.link == "tanh" else y
                A[k] += (F * w[:, None]).T @ F
                b[k] += F.T @ (w * z)
        reg = alpha * np.eye(p); reg[0, 0] = 1e-12
        for k in range(self.L):
            out[k] = np.linalg.solve(A[k] / self.N + reg + np.diag(self.Hpen.diagonal()[k * p:(k + 1) * p]),
                                     b[k] / self.N)
        return out

    # ---------------------------------------------------------- solver
    def solve(self, init: np.ndarray | None = None, max_iter: int = 100, tol: float = 1e-12) -> np.ndarray:
        if self.psd is None:
            return self._solve(init, max_iter, tol)
        psd, self.psd = self.psd, None             # unconstrained first: if it is already PSD, done
        try:
            theta = self._solve(init, max_iter, tol)
        finally:
            self.psd = psd
        return psd.run(self, theta, max_iter, tol)

    def _solve(self, init: np.ndarray | None = None, max_iter: int = 100, tol: float = 1e-12) -> np.ndarray:
        """Minimise the objective at the current PSD multipliers (if any)."""
        if init is None:
            theta = self.fisher_ridge()
        else:
            theta = np.array(init, float).reshape(-1, self.p)
            if theta.shape[0] != self.L:                  # e.g. λ_var = ∞: start from the size-weighted mean
                theta = (self.n_l / self.n_l.sum()) @ theta if theta.shape[0] == len(self.n_l) else theta[:1]
                theta = theta.reshape(self.L, self.p)
        obj = self.objective(theta)
        mu = 0.0 if self.link == "identity" else 1e-6
        it = 0
        for it in range(1, max_iter + 1):
            g, Hd = self._grad_hess(theta)
            if self.psd is not None:
                gp, Hp = self.psd.grad_hess(theta, self.link, self.shared)
                g, Hd = g + gp, Hd + Hp
            G = g + self.Hpen @ theta.ravel()
            H = Hd + self.Hpen
            accepted = False
            for _try in range(30):
                v = self._subproblem(H + mu * np.eye(len(G)), G, theta.ravel())
                new = v.reshape(theta.shape)
                new_obj = self.objective(new)
                if new_obj <= obj + 1e-15 * max(1.0, abs(obj)):
                    accepted = True
                    break
                mu = max(10 * mu, 1e-8)
            if not accepted:
                break
            step = np.max(np.abs(new - theta))
            done = obj - new_obj <= tol * max(1.0, abs(obj)) and (step < 1e-9 or self.psd is not None)
            theta, obj = new, new_obj
            mu = mu / 10 if mu > 1e-12 else 0.0
            if done or (self.link == "identity" and not self.l1.any() and self.psd is None):
                break
        self.n_iter_ = it
        return theta

    def _subproblem(self, A: np.ndarray, G: np.ndarray, x0: np.ndarray) -> np.ndarray:
        """argmin_v ½(v−x0)ᵀA(v−x0) + Gᵀ(v−x0) + Σ l1_k |v_k|."""
        A = A + 1e-12 * np.eye(len(G))            # leaves without rows (inner folds) stay solvable
        if not self.l1.any():
            return x0 - np.linalg.solve(A, G)
        # L1 part: FISTA with adaptive restart on the (small, dense) quadratic model, after a
        # diagonal (Jacobi) rescaling v = s / d, d = sqrt(diag A): same minimiser, far better
        # conditioning when one block of A is large (e.g. the PSD term's curvature at high μ).
        d = np.sqrt(np.maximum(np.diag(A), 1e-300))
        As = A / np.outer(d, d)
        c = (G - A @ x0) / d
        Lip = float(np.linalg.eigvalsh(As)[-1])
        t = self.l1 / d / Lip
        x = x0 * d
        z, tk = x.copy(), 1.0
        # exact for the unconstrained problem; looser under the PSD term, whose curvature makes the
        # model ill-conditioned (the outer step is accepted only if the true objective falls anyway)
        sub_tol, sub_iter = (1e-13, 50_000) if self.psd is None else (1e-8, 2_000)
        for _ in range(sub_iter):
            u = z - (As @ z + c) / Lip
            xn = np.sign(u) * np.maximum(np.abs(u) - t, 0.0)
            tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
            if (z - xn) @ (xn - x) > 0:          # restart momentum when it points uphill
                tn, zn = 1.0, xn
            else:
                zn = xn + (tk - 1) / tn * (xn - x)
            if np.max(np.abs(xn - x) / d) <= sub_tol * max(1.0, np.max(np.abs(xn / d))):
                x = xn
                break
            x, z, tk = xn, zn, tn
        return x / d


def fit_leaves(F, y, leaf, L, penalty: Penalty, link: str = "tanh", w=None, init=None, psd=None,
               **solve_kw) -> tuple[np.ndarray, LeafProblem]:
    """Fit θ (L, p) jointly over the leaves of one state, optionally subject to the PSD
    constraint `psd` (a `penalty.psd.PSDConstraint`). Returns (θ, problem)."""
    data = LeafData.build(np.asarray(F, float), y, np.asarray(leaf, np.int64), L, w)
    prob = LeafProblem(data, penalty, link, psd=psd)
    theta = prob.solve(init, **solve_kw)
    if prob.shared:
        theta = np.repeat(theta, L, axis=0)
    return theta, prob

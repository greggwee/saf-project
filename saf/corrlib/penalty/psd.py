"""PSD constraint on the predicted training correlation matrices (SPEC "Objective, constraints").

For every training month t of a state, the predicted matrix Ŷ_t(θ) has unit diagonal and
off-diagonal entries Ŷ_ij = f(θ_{leaf(ij)} · x̃_ij). Training is subject to Ŷ_t ⪰ εI. The
constraint enters the Leg 2 objective through the augmented Lagrangian of a semidefinite
constraint (Hestenes–Powell–Rockafellar):

    L_μ(θ, Λ) = loss(θ) + P(λ; θ)
                + (1/S) Σ_t (1/(2μ)) (‖Π₊(Λ_t − μ(Ŷ_t(θ) − εI))‖²_F − ‖Λ_t‖²_F),

with multipliers Λ_t ⪰ 0, Π₊ the projection on the PSD cone (keep the positive eigenvalues)
and S the number of off-diagonal entries over all months, which puts the term on the scale of
the per-pair loss. With Λ = 0 the term is (μ/2S) Σ_t dist²_F(Ŷ_t, {A ⪰ εI}): a convex function
of Ŷ_t, so with the identity link (Ŷ_t affine in θ) the constrained problem is convex.

Outer loop (`run`): start from the unconstrained fit (returned as is if it is already PSD);
minimise L_μ in θ (the proximal Gauss–Newton solver of `models.nls`), then
Λ_t ← Π₊(Λ_t − μ(Ŷ_t − εI)); μ grows ×10 when the largest violation did not shrink by 4×.
At a fixed point Λ_t ⪰ 0, Ŷ_t ⪰ εI and ⟨Λ_t, Ŷ_t − εI⟩ = 0: the KKT conditions.

Gradient: ∂/∂Ŷ_t = −Π₊(M_t)/S with M_t = Λ_t − μ(Ŷ_t − εI); each pair enters Ŷ_t twice, so
∂/∂u_ij = −2 Π₊(M_t)_ij f′(u_ij) / S. Curvature (generalised Gauss–Newton): μ/S Σ_k J_k J_kᵀ
over the positive eigenvectors v_k of M_t, with J_k = ∂(v_kᵀ Ŷ_t v_k)/∂θ.

Scale: the matrices are built on at most `max_assets` stocks per month (a seeded random
subset; a principal submatrix of a PSD matrix is PSD, so this is a relaxation that keeps each
eigen-decomposition small). Pairs missing in a month get the month's mean prediction, held
fixed in the derivatives (as `assembly.to_matrix` fills them at prediction time).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def _f(u, link):
    if link == "tanh":
        t = np.tanh(u)
        return t, 1.0 - t * t
    return u, np.ones_like(u)


@dataclass
class PSDMonth:
    """One training month: the design of its pairs among the chosen assets, their leaves and
    positions, and the current multiplier Λ_t = V diag(w) Vᵀ (low rank, None = 0)."""

    F: np.ndarray
    leaf: np.ndarray
    ii: np.ndarray
    jj: np.ndarray
    n: int
    lam_V: np.ndarray | None = field(default=None, repr=False)
    lam_w: np.ndarray | None = None

    @property
    def complete(self) -> bool:
        return len(self.ii) == self.n * (self.n - 1) // 2


def psd_months(F: np.ndarray, leaf: np.ndarray, index: pd.MultiIndex, rows: np.ndarray,
               max_assets: int | None = 150, seed: int = 0) -> list[PSDMonth]:
    """Group the `rows` (boolean mask) of a design F by month t into `PSDMonth`s.

    F: (n, p) standardised design (intercept first); leaf: (n,) leaf of each row; index:
    (t, i, j). At most `max_assets` stocks per month (seeded random subset)."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(rows)
    t = index.get_level_values("t").to_numpy()[idx]
    i = index.get_level_values("i").to_numpy()[idx]
    j = index.get_level_values("j").to_numpy()[idx]
    out = []
    codes, months = pd.factorize(t, sort=True)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(months) + 1))
    for k in range(len(months)):
        pos = order[bounds[k]:bounds[k + 1]]
        ik, jk = i[pos], j[pos]
        assets = np.unique(np.concatenate([ik, jk]))
        if max_assets is not None and len(assets) > max_assets:
            assets = np.sort(rng.choice(assets, size=max_assets, replace=False))
            keep = np.isin(ik, assets) & np.isin(jk, assets)
            pos, ik, jk = pos[keep], ik[keep], jk[keep]
        if len(assets) < 2 or len(pos) == 0:
            continue
        r = idx[pos]
        out.append(PSDMonth(np.ascontiguousarray(F[r]), np.asarray(leaf[r], np.int64),
                            np.searchsorted(assets, ik), np.searchsorted(assets, jk), len(assets)))
    return out


class PSDConstraint:
    """The augmented-Lagrangian PSD term of one state's Leg 2 fit (see the module docstring)."""

    def __init__(self, months: list[PSDMonth], mu: float = 10.0, eps: float = 1e-6, max_outer: int = 10,
                 tol: float = 1e-4, max_curv: int = 20, inner_iter: int = 25):
        self.months, self.mu, self.eps = months, float(mu), float(eps)
        self.max_outer, self.tol, self.max_curv, self.inner_iter = max_outer, tol, max_curv, inner_iter
        self.S = float(sum(m.n * (m.n - 1) for m in months)) or 1.0
        self.history: list[dict] = []
        self.report_: dict = {}

    # ---------------------------------------------------------- matrices
    @staticmethod
    def _leaf(m: PSDMonth, shared: bool) -> np.ndarray:
        return np.zeros(len(m.leaf), np.int64) if shared else m.leaf

    def _matrix(self, m: PSDMonth, theta: np.ndarray, link: str, shared: bool):
        u = (m.F * theta[self._leaf(m, shared)]).sum(1)
        fu, df = _f(u, link)
        A = np.full((m.n, m.n), float(fu.mean())) if not m.complete else np.empty((m.n, m.n))
        A[m.ii, m.jj] = fu
        A[m.jj, m.ii] = fu
        np.fill_diagonal(A, 1.0)
        return A, df

    def _shifted(self, m: PSDMonth, A: np.ndarray) -> np.ndarray:
        """M_t = Λ_t − μ(Ŷ_t − εI)."""
        M = -self.mu * A
        M[np.diag_indices(m.n)] += self.mu * self.eps
        if m.lam_V is not None:
            M += (m.lam_V * m.lam_w) @ m.lam_V.T
        return M

    @staticmethod
    def _lam_sq(m: PSDMonth) -> float:
        return 0.0 if m.lam_w is None else float((m.lam_w ** 2).sum())

    # ---------------------------------------------------------- objective pieces
    def value(self, theta: np.ndarray, link: str, shared: bool = False) -> float:
        tot = 0.0
        for m in self.months:
            A, _ = self._matrix(m, theta, link, shared)
            w = np.linalg.eigvalsh(self._shifted(m, A))
            wp = w[w > 0]
            tot += (float(wp @ wp) - self._lam_sq(m)) / (2 * self.mu)
        return tot / self.S

    def grad_hess(self, theta: np.ndarray, link: str, shared: bool = False, hess: bool = True):
        """Gradient (L·p,) and generalised Gauss–Newton curvature (L·p, L·p) of `value`."""
        L, p = theta.shape
        g = np.zeros((L, p))
        H = np.zeros((L * p, L * p)) if hess else None
        for m in self.months:
            A, df = self._matrix(m, theta, link, shared)
            w, V = np.linalg.eigh(self._shifted(m, A))
            pos = w > 0
            if not pos.any():
                continue
            Vp, wp = V[:, pos], w[pos]
            G = (Vp * wp) @ Vp.T                                   # Π₊(M_t)
            coef = -2.0 * G[m.ii, m.jj] * df
            leaf = self._leaf(m, shared)
            np.add.at(g, leaf, m.F * coef[:, None])
            if hess:
                top = np.argsort(-wp)[: self.max_curv]
                Jp = 2.0 * Vp[m.ii][:, top] * Vp[m.jj][:, top] * df[:, None]      # (P, k)
                J = np.zeros((L, p, len(top)))
                for l in np.unique(leaf):
                    s = leaf == l
                    J[l] = m.F[s].T @ Jp[s]
                J = J.reshape(L * p, len(top))
                H += self.mu * (J @ J.T)
        return g.ravel() / self.S, (H / self.S if hess else None)

    # ---------------------------------------------------------- constraint and multipliers
    def min_eigs(self, theta: np.ndarray, link: str, shared: bool = False) -> np.ndarray:
        return np.array([np.linalg.eigvalsh(self._matrix(m, theta, link, shared)[0])[0] for m in self.months])

    def violation(self, theta: np.ndarray, link: str, shared: bool = False) -> float:
        """max_t max(0, ε − λ_min(Ŷ_t))."""
        if not self.months:
            return 0.0
        return float(np.maximum(self.eps - self.min_eigs(theta, link, shared), 0.0).max())

    def update(self, theta: np.ndarray, link: str, shared: bool = False) -> None:
        """Λ_t ← Π₊(Λ_t − μ(Ŷ_t − εI)), stored by its positive eigenpairs."""
        for m in self.months:
            A, _ = self._matrix(m, theta, link, shared)
            w, V = np.linalg.eigh(self._shifted(m, A))
            pos = w > 1e-14
            m.lam_V, m.lam_w = (V[:, pos], w[pos]) if pos.any() else (None, None)

    def run(self, problem, theta: np.ndarray, max_iter: int, tol: float) -> np.ndarray:
        """Outer augmented-Lagrangian loop around `problem._solve`, starting from the unconstrained
        minimiser θ. If θ already satisfies the constraint it is returned unchanged; otherwise
        each round minimises L_μ at the current multipliers (Λ = 0 first: the quadratic penalty),
        then updates Λ (and μ)."""
        link, shared = problem.link, problem.shared
        prev = np.inf
        v = self.violation(theta, link, shared)
        self.violation_unconstrained_ = v
        inner_tol = max(tol, 1e-10)
        for k in range(self.max_outer):
            self.history.append({"outer": k, "mu": self.mu, "violation": v})
            if v <= self.tol:
                break
            if k > 0:
                self.update(theta, link, shared)
                if v > 0.25 * prev:
                    self.mu *= 10.0
            prev = v
            theta = problem._solve(theta, min(max_iter, self.inner_iter), inner_tol)   # warm start
            v = self.violation(theta, link, shared)
        else:
            self.history.append({"outer": self.max_outer, "mu": self.mu, "violation": v})
        eig = self.min_eigs(theta, link, shared) if self.months else np.array([np.nan])
        self.report_ = {"n_months": len(self.months), "outer_iterations": len(self.history) - 1,
                        "violation_unconstrained": self.violation_unconstrained_,
                        "mu": self.mu, "max_violation": v, "min_eig": float(eig.min()),
                        "months_violating": int((eig < self.eps - self.tol).sum()),
                        "active_multipliers": int(sum(m.lam_w is not None for m in self.months))}
        return theta


__all__ = ["PSDConstraint", "PSDMonth", "psd_months"]

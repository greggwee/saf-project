"""Daily Markowitz book under hedge-fund constraints with an in-optimizer vol target.

Writeup §4 (eq. 13-17), SPEC §5:

    max_w  alpha' w - (lam / 2) w' S_d w - tc ||w - w_prev||_1
    s.t.   1' w = 0  (dollar neutral),  B' w = 0  (factor neutral),
           ||w||_1 <= L  (gross leverage),  w' S_m w <= sigma_target^2  (monthly vol target),

with S_m = 21 S_d. Solved by ADMM (DECISIONS 11) on the splitting w = z1, G w = z2, G'G = S_m / s:

* w-step: equality-constrained quadratic. With P = S_m / s = V diag(l) V', its matrix
  (1 + rho) P + rho I is diagonal in V, so a change of rho costs no refactorization;
* z1-step: exact prox of tc |z - w_prev| + the leverage ball, per coordinate over every kink,
  with bisection on the ball's multiplier;
* z2-step: projection onto the Euclidean ball of radius sigma_target / sqrt(s).

The returned weights come from the w-step (equalities hold to machine precision) and are scaled by
min(1, L / ||w||_1, sigma_target / vol(w)), which keeps neutrality and makes leverage and the vol
target hold exactly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .constants import (DAYS_PER_MONTH, DEFAULT_LEVERAGE, DEFAULT_RISK_AVERSION, DEFAULT_TC,
                        VOL_TARGET_MONTHLY)


@dataclass(frozen=True)
class RiskConfig:
    """Optimizer settings. Units: tc per unit of notional traded (2e-4 = 2 bp), vol target as a
    monthly sd (decimal), leverage as a multiple of NAV."""

    risk_aversion: float = DEFAULT_RISK_AVERSION
    tc: float = DEFAULT_TC
    leverage: float = DEFAULT_LEVERAGE
    vol_target_monthly: float = VOL_TARGET_MONTHLY
    dollar_neutral: bool = True
    factor_neutral: bool = True
    days: int = DAYS_PER_MONTH
    eps_abs: float = 1e-8
    eps_rel: float = 1e-6
    max_iter: int = 5000
    over_relaxation: float = 1.6

    def __post_init__(self):
        if self.risk_aversion <= 0 or self.tc < 0 or self.leverage <= 0 or self.vol_target_monthly <= 0:
            raise ValueError("need risk_aversion > 0, tc >= 0, leverage > 0, vol_target_monthly > 0")
        if not 0 < self.over_relaxation < 2:
            raise ValueError("over_relaxation must be in (0, 2)")


@dataclass
class OptimizeResult:
    """Weights (N,) and diagnostics. vol_month is the ex-ante monthly vol sqrt(w' S_m w)."""

    weights: np.ndarray
    objective: float
    iterations: int
    converged: bool
    gross: float
    vol_month: float
    leverage_binding: bool
    vol_binding: bool
    primal_residual: float
    dual_residual: float
    scale_applied: float
    info: dict = field(default_factory=dict)


def equality_matrix(n_assets: int, loadings: np.ndarray | None, config: RiskConfig) -> np.ndarray:
    """(m, N) matrix A of the neutrality constraints A w = 0 (rows: 1', then B')."""
    rows = []
    if config.dollar_neutral:
        rows.append(np.ones((1, n_assets)))
    if config.factor_neutral and loadings is not None:
        b = np.asarray(loadings, float)
        if b.ndim != 2 or b.shape[0] != n_assets:
            raise ValueError("loadings must be (N, K)")
        rows.append(b.T)
    return np.vstack(rows) if rows else np.zeros((0, n_assets))


def _orthonormal_rows(a: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis (r, N) of the row space of A (drops dependent rows)."""
    if a.size == 0:
        return np.zeros((0, a.shape[1]))
    _, s, vt = np.linalg.svd(a, full_matrices=False)
    rank = int((s > tol * max(s[0], 1.0)).sum())
    return vt[:rank]


def _prox_cost_and_abs(v: np.ndarray, c: np.ndarray, a: float, mu: float) -> np.ndarray:
    """argmin_z 0.5 (z - v)^2 + a |z - c| + mu |z|, per coordinate, exactly.

    Kinks at p = min(0, c) and q = max(0, c) with weights w_p, w_q. The 1-D problem is convex:
    right of q the solution is v - w_p - w_q, left of p it is v + w_p + w_q, otherwise the middle
    piece's stationary point v - w_p + w_q clipped to [p, q].
    """
    c_low = c <= 0
    p = np.where(c_low, c, 0.0)
    q = np.where(c_low, 0.0, c)
    w_p = np.where(c_low, a, mu)
    w_q = np.where(c_low, mu, a)
    right = v - w_p - w_q
    left = v + w_p + w_q
    mid = np.clip(v - w_p + w_q, p, q)
    return np.where(right > q, right, np.where(left < p, left, mid))


def prox_cost_leverage(v: np.ndarray, c: np.ndarray, a: float, leverage: float,
                       mu0: float = 0.0, iters: int = 100) -> tuple[np.ndarray, float]:
    """argmin_z 0.5 ||z - v||^2 + a ||z - c||_1  s.t. ||z||_1 <= leverage. Returns (z, mu).

    The ball adds mu |z| with the smallest mu >= 0 that makes z feasible. phi(mu) = ||z(mu)||_1 - L
    is non-increasing and piecewise linear with slope -(number of coordinates off the kinks), so a
    Newton step is exact on the right piece; it is safeguarded by a bracket and started at mu0
    (the previous ADMM iteration's multiplier). The feasible end of the bracket is returned.
    """
    z = _prox_cost_and_abs(v, c, a, 0.0)
    if np.abs(z).sum() <= leverage:
        return z, 0.0
    lo, hi = 0.0, float(np.abs(v).max() + a)
    z_hi = np.zeros_like(v)
    mu = min(max(mu0, 0.0), hi)
    tol = 1e-12 * leverage
    for _ in range(iters):
        zm = _prox_cost_and_abs(v, c, a, mu)
        fm = np.abs(zm).sum() - leverage
        if abs(fm) <= tol and fm <= 0:
            return zm, mu
        if fm > 0:
            lo = mu
        else:
            hi, z_hi = mu, zm
        free = int(np.count_nonzero((np.abs(zm) > 1e-15) & (np.abs(zm - c) > 1e-15)))
        step = mu + fm / free if free else -1.0
        mu = step if lo < step < hi else 0.5 * (lo + hi)
        if hi - lo <= 1e-15 * max(hi, 1e-300):
            break
    return z_hi, hi


class _Factor:
    """The w-step solve for one rho: w = M^-1 (r - A'y), with A w = 0."""

    def __init__(self, vecs: np.ndarray, lam: np.ndarray, aorth: np.ndarray, rho: float):
        self.vecs, self.rho = vecs, rho
        self.dinv = 1.0 / ((1 + rho) * lam + rho)
        self.aorth = aorth
        if len(aorth):
            self.minv_at = self._minv(aorth.T)
            s = aorth @ self.minv_at
            self.s_inv = np.linalg.inv(s)

    def _minv(self, x: np.ndarray) -> np.ndarray:
        vt_x = self.vecs.T @ x
        return self.vecs @ (self.dinv[:, None] * vt_x if vt_x.ndim == 2 else self.dinv * vt_x)

    def solve(self, r: np.ndarray) -> np.ndarray:
        w = self._minv(r)
        if len(self.aorth):
            w = w - self.minv_at @ (self.s_inv @ (self.aorth @ w))
        return w


def objective_value(w: np.ndarray, alpha: np.ndarray, cov_daily: np.ndarray, w_prev: np.ndarray,
                    config: RiskConfig) -> float:
    """Eq. 13 in original units (decimal return per day)."""
    return float(alpha @ w - 0.5 * config.risk_aversion * w @ cov_daily @ w
                 - config.tc * np.abs(w - w_prev).sum())


def optimize_book(alpha: np.ndarray, cov_daily: np.ndarray, w_prev: np.ndarray | None = None,
                  loadings: np.ndarray | None = None, config: RiskConfig = RiskConfig()) -> OptimizeResult:
    """Solve eq. 13-17 for one day.

    alpha: (N,) expected residual returns over t -> t+1 (eq. 9), decimal/day.
    cov_daily: (N, N) Sigma_daily (eq. 18); the vol constraint uses days * cov_daily.
    w_prev: (N,) yesterday's weights (zeros if None); loadings: (N, K) B_hat for factor neutrality.
    """
    alpha = np.asarray(alpha, float)
    n = len(alpha)
    cov_d = np.asarray(cov_daily, float)
    if cov_d.shape != (n, n) or not np.isfinite(cov_d).all() or not np.isfinite(alpha).all():
        raise ValueError("alpha (N,) and cov_daily (N, N) must be finite and agree")
    w_prev = np.zeros(n) if w_prev is None else np.asarray(w_prev, float)
    cov_m = config.days * (cov_d + cov_d.T) / 2

    s = float(np.trace(cov_m) / n)
    if s <= 0:
        raise ValueError("covariance has no variance")
    p = cov_m / s
    lam, vecs = np.linalg.eigh(p)
    if lam[0] < -1e-8 * lam[-1]:
        raise ValueError("covariance is not positive semi-definite")
    lam = np.maximum(lam, 0.0)
    g = np.sqrt(lam)[:, None] * vecs.T  # G'G = P
    radius = config.vol_target_monthly / math.sqrt(s)
    kappa = config.risk_aversion * s / config.days  # objective / kappa: 0.5 w'Pw - q'w + tc'|.|
    q = alpha / kappa
    tcs = config.tc / kappa
    aorth = _orthonormal_rows(equality_matrix(n, loadings, config))

    rho = 1.0
    fac = _Factor(vecs, lam, aorth, rho)
    w = w_prev - aorth.T @ (aorth @ w_prev) if len(aorth) else w_prev.copy()
    z1, z2 = w.copy(), g @ w
    u1, u2 = np.zeros(n), np.zeros(n)
    ar = config.over_relaxation
    converged, r_pri, r_dual, it, mu_lev = False, np.inf, np.inf, 0, 0.0
    for it in range(1, config.max_iter + 1):
        w = fac.solve(q + rho * (z1 - u1) + rho * (g.T @ (z2 - u2)))
        gw = g @ w
        w_rel = ar * w + (1 - ar) * z1
        gw_rel = ar * gw + (1 - ar) * z2
        z1_old, z2_old = z1, z2
        z1, mu_lev = prox_cost_leverage(w_rel + u1, w_prev, tcs / rho, config.leverage, mu_lev)
        v2 = gw_rel + u2
        nv = np.linalg.norm(v2)
        z2 = v2 * min(1.0, radius / nv) if nv > 0 else v2
        u1 += w_rel - z1
        u2 += gw_rel - z2

        r_pri = math.sqrt(np.sum((w - z1) ** 2) + np.sum((gw - z2) ** 2))
        r_dual = rho * float(np.linalg.norm((z1 - z1_old) + g.T @ (z2 - z2_old)))
        eps_pri = math.sqrt(2 * n) * config.eps_abs + config.eps_rel * max(
            math.sqrt(w @ w + gw @ gw), math.sqrt(z1 @ z1 + z2 @ z2))
        eps_dual = math.sqrt(n) * config.eps_abs + config.eps_rel * rho * float(np.linalg.norm(u1 + g.T @ u2))
        if r_pri <= eps_pri and r_dual <= eps_dual:
            converged = True
            break
        if it % 10 == 0:
            if r_pri > 10 * r_dual:
                rho, u1, u2 = rho * 2, u1 / 2, u2 / 2
                fac = _Factor(vecs, lam, aorth, rho)
            elif r_dual > 10 * r_pri:
                rho, u1, u2 = rho / 2, u1 * 2, u2 * 2
                fac = _Factor(vecs, lam, aorth, rho)

    gross = float(np.abs(w).sum())
    vol = math.sqrt(max(float(w @ cov_m @ w), 0.0))
    scale = min(1.0, config.leverage / gross if gross > 0 else 1.0,
                config.vol_target_monthly / vol if vol > 0 else 1.0)
    w = w * scale
    gross *= scale
    vol *= scale
    return OptimizeResult(
        weights=w, objective=objective_value(w, alpha, cov_d, w_prev, config), iterations=it,
        converged=converged, gross=gross, vol_month=vol,
        leverage_binding=gross >= config.leverage * (1 - 1e-4),
        vol_binding=vol >= config.vol_target_monthly * (1 - 1e-4),
        primal_residual=r_pri, dual_residual=r_dual, scale_applied=scale, info={"rho": rho},
    )


def unconstrained_solution(alpha: np.ndarray, cov_daily: np.ndarray, loadings: np.ndarray | None,
                           config: RiskConfig) -> np.ndarray:
    """Closed form with tc = 0 and no leverage or vol constraint: w = S_d^-1 (alpha - A'y) / lam.

    Reference for tests and diagnostics; cov_daily must be positive definite.
    """
    alpha = np.asarray(alpha, float)
    a = equality_matrix(len(alpha), loadings, config)
    s_inv_alpha = np.linalg.solve(cov_daily, alpha)
    if len(a):
        s_inv_at = np.linalg.solve(cov_daily, a.T)
        y = np.linalg.lstsq(a @ s_inv_at, a @ s_inv_alpha, rcond=None)[0]
        s_inv_alpha = s_inv_alpha - s_inv_at @ y
    return s_inv_alpha / config.risk_aversion

"""Concentration-controlled and risk-budgeted long-only allocations.

Inputs are covariance matrices in any common positive variance units. The
functions consume no return history, dates, expected returns or future outcomes.
They preserve the supplied covariance and return capital weights summing to one.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear, minimize


def _covariance(covariance: np.ndarray, max_weight: float) -> np.ndarray:
    cov = np.asarray(covariance, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or len(cov) < 2:
        raise ValueError("Need a square covariance for at least two assets.")
    n = len(cov)
    if not np.isfinite(cov).all() or (np.diag(cov) <= 0).any():
        raise ValueError("Covariance must be finite with positive stock variances.")
    scale = float(np.trace(cov) / n)
    if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-12 * scale):
        raise ValueError("Covariance must be symmetric.")
    cov = (cov + cov.T) / (2 * scale)
    if np.linalg.eigvalsh(cov).min() < -1e-10:
        raise ValueError("Covariance must be positive semidefinite.")
    if not np.isfinite(max_weight) or not 1 / n - 1e-12 <= max_weight <= 1:
        raise ValueError("Maximum stock weight is infeasible for this asset count.")
    return cov


def _capital_weights(values: np.ndarray, max_weight: float) -> np.ndarray:
    weights = np.asarray(values, dtype=float)
    if not np.isfinite(weights).all() or weights.min() < -1e-8 or weights.sum() <= 0:
        raise RuntimeError("Optimizer returned invalid capital weights.")
    weights = np.maximum(weights, 0)
    weights /= weights.sum()
    if weights.max() > max_weight + 1e-7:
        raise RuntimeError("Optimizer violated the maximum stock weight.")
    return weights


def _stationarity(gradient, columns, *, equality=False):
    """Check convex first-order stationarity with nonnegative active multipliers."""
    g = np.asarray(gradient, dtype=float)
    if not columns:
        residual = g
    else:
        matrix = np.column_stack(columns)
        lower = np.zeros(matrix.shape[1])
        if equality:
            lower[0] = -np.inf
        fit = lsq_linear(matrix, -g, bounds=(lower, np.full(matrix.shape[1], np.inf)), tol=1e-12)
        residual = matrix @ fit.x + g
    if not np.isfinite(residual).all() or np.max(np.abs(residual)) > 2e-5 * max(
        1, np.max(np.abs(g))
    ):
        raise RuntimeError("Optimizer failed the convex stationarity check.")


def solve_norm_gmv(
    covariance: np.ndarray, max_weight: float = 0.25, effective_fraction: float = 0.5
) -> np.ndarray:
    """Minimize variance with an explicit effective-number-of-holdings floor.

    Constraints: sum(w)=1, 0<=w<=max_weight, sum(w**2)<=1/(fraction*N).
    Default fraction=0.5 requires at least N/2 effective holdings. This is a
    fixed concentration rule, not a parameter chosen using test performance.
    fraction=1 forces equal weight. The problem is a convex quadratic program
    with a convex quadratic constraint and a feasible equal-weight start.
    """
    cov = _covariance(covariance, max_weight)
    n = len(cov)
    if not np.isfinite(effective_fraction) or not 0 < effective_fraction <= 1:
        raise ValueError("Effective holding fraction must be in (0,1].")
    equal = np.full(n, 1 / n)
    if effective_fraction >= 1 - 1e-12 or max_weight <= 1 / n + 1e-12:
        return equal
    limit = 1 / (effective_fraction * n)
    result = minimize(
        lambda w: float(w @ cov @ w),
        equal,
        jac=lambda w: 2 * cov @ w,
        method="SLSQP",
        bounds=[(0, max_weight)] * n,
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
            {"type": "ineq", "fun": lambda w: limit - w @ w, "jac": lambda w: -2 * w},
        ],
        options={"ftol": 1e-12, "maxiter": 1500},
    )
    if not result.success:
        raise RuntimeError(f"Norm-constrained GMV optimization failed: {result.message}")
    if abs(result.x.sum() - 1) > 1e-8:
        raise RuntimeError("Norm-constrained GMV violated full investment.")
    weights = _capital_weights(result.x, max_weight)
    if weights @ weights > limit + 1e-8 or weights @ cov @ weights > equal @ cov @ equal + 1e-8:
        raise RuntimeError("Norm-constrained GMV violated concentration or objective checks.")
    basis = np.eye(n)
    active = [np.ones(n)]
    active.extend(-basis[i] for i in range(n) if weights[i] <= 1e-7)
    active.extend(basis[i] for i in range(n) if weights[i] >= max_weight - 1e-7)
    if limit - weights @ weights <= 1e-7:
        active.append(2 * weights)
    _stationarity(2 * cov @ weights, active, equality=True)
    return weights


def solve_equal_risk(covariance: np.ndarray, max_weight: float = 0.25) -> np.ndarray:
    """Solve a convex equal-risk-budget problem with capital-weight caps.

    Minimize .5*x'Cov*x - mean(log(x)), x>0, x_i<=cap*sum(x), then
    normalize x to capital weights. Internally use volatility-normalized
    variables to improve conditioning. If the cap binds, exact equal risk
    contributions may be infeasible: call that output capped risk budgeting.
    No covariance inverse or return forecast is needed.
    """
    cov = _covariance(covariance, max_weight)
    n = len(cov)
    if max_weight <= 1 / n + 1e-12:
        return np.full(n, 1 / n)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    # A spectral square root evaluates almost hedged quadratic forms without
    # subtracting large positive/negative covariance terms. Do not add a ridge.
    root = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))
    inverse = (1 / sd) / np.mean(1 / sd)
    constraint = max_weight * np.tile(inverse, (n, 1)) - np.diag(inverse)
    initial = sd / sd.sum()
    variance = float(np.sum((root.T @ initial) ** 2))
    if variance <= 1e-14:
        raise ValueError("Risk budgeting requires positive risk along the feasible capital ray.")
    initial /= np.sqrt(variance)

    def objective(z):
        return float(0.5 * np.sum((root.T @ z) ** 2) - np.log(z).mean())

    def gradient(z):
        return root @ (root.T @ z) - 1 / (n * z)

    result = minimize(
        objective,
        initial,
        jac=gradient,
        method="SLSQP",
        bounds=[(1e-12, None)] * n,
        constraints={"type": "ineq", "fun": lambda z: constraint @ z, "jac": lambda z: constraint},
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    if not result.success:
        raise RuntimeError(f"Equal-risk-budget optimization failed: {result.message}")
    z = result.x
    radial_variance = float(np.sum((root.T @ z) ** 2))
    if not np.isfinite(radial_variance) or radial_variance <= 0:
        raise RuntimeError("Risk-budget optimizer returned invalid radial variance.")
    # All cap constraints are homogeneous. The exact optimum along any feasible
    # ray has quadratic variance one, so this rescaling preserves capital weights.
    z /= np.sqrt(radial_variance)

    def capital(y):
        values = np.exp(y) / sd
        return values / values.sum()

    def capital_cap_jacobian(y):
        weights = capital(y)
        return np.outer(weights, weights) - np.diag(weights)

    def log_gradient(y):
        values = np.exp(y)
        return values * gradient(values)

    def certificate(y):
        weights = capital(y)
        jacobian = capital_cap_jacobian(y)
        active = [-jacobian[i] for i in range(n) if weights[i] >= max_weight - 1e-7]
        _stationarity(log_gradient(y), active)

    y = np.log(z)
    try:
        certificate(y)
    except RuntimeError:
        # Near-zero risk can make absolute gradients in the convex z variables
        # deceptively small. Refine in log coordinates and require the original
        # convex problem's dimensionless KKT certificate before accepting it.
        refinement = minimize(
            lambda values: objective(np.exp(values)),
            y,
            jac=log_gradient,
            method="SLSQP",
            bounds=[(-27, 30)] * n,
            constraints={
                "type": "ineq",
                "fun": lambda values: max_weight - capital(values),
                "jac": capital_cap_jacobian,
            },
            options={"ftol": 1e-12, "maxiter": 2000},
        )
        if not refinement.success:
            raise RuntimeError(f"Risk-budget numerical refinement failed: {refinement.message}")
        y = refinement.x
        z = np.exp(y)
        z /= np.sqrt(np.sum((root.T @ z) ** 2))
        y = np.log(z)
        certificate(y)
    weights = _capital_weights(np.exp(y) / sd, max_weight)
    return weights

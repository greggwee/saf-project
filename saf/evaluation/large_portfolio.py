"""Certified capped minimum-variance allocations for the full forecast universe.

The economic problem is identical to :func:`saf.evaluation.gmv.solve_gmv`:
minimise ``w.T @ covariance @ w``, with full investment and ``0 <= w <= cap``.
Only the numerical method changes. Exact two-coordinate transfers identify the
active bounds, and Cholesky solves polish each free face. No ridge, asset
selection, volatility substitution, or factor approximation is introduced.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lstsq
from scipy.linalg.lapack import dpocon


def _product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Some Apple Accelerate builds set stale floating-point flags on finite BLAS
    # products. Check their actual result rather than hiding nonfinite results.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        result = a @ b
    if not np.isfinite(result).all():
        raise FloatingPointError("GMV matrix multiplication produced nonfinite values.")
    return result


def _balance(weights: np.ndarray, cap: float) -> np.ndarray:
    """Remove floating-point bound/full-investment residuals, never a large error."""
    result = np.clip(weights, 0.0, cap)
    residual = 1.0 - float(result.sum())
    if abs(residual) > 1e-9:
        raise RuntimeError("GMV active-face solve lost full investment.")
    if residual:
        slack = cap - result if residual > 0 else result
        index = int(np.argmax(slack))
        if slack[index] + 1e-15 < abs(residual):
            raise RuntimeError("GMV active-face solve cannot restore feasibility.")
        result[index] += residual
    return result


def _polish_face(a: np.ndarray, weights: np.ndarray, cap: float) -> np.ndarray:
    """Minimise over the current free face, stopping at its first binding bound."""
    bound_epsilon = 32 * np.finfo(float).eps
    free = np.flatnonzero((weights > bound_epsilon) & (weights < cap - bound_epsilon))
    upper = np.flatnonzero(weights >= cap - bound_epsilon)
    if free.size < 2:
        return weights
    block = a[np.ix_(free, free)]
    fixed_gradient = (
        _product(a[np.ix_(free, upper)], weights[upper])
        if upper.size
        else np.zeros(free.size)
    )
    remaining = 1.0 - float(weights[upper].sum())
    try:
        factor = cho_factor(block, check_finite=False)
        reciprocal_condition, status = dpocon(
            factor[0], float(np.linalg.norm(block, 1)), uplo="U"
        )
        if status or reciprocal_condition < 1e-13:
            raise np.linalg.LinAlgError("Numerically singular covariance face.")
        solutions = cho_solve(
            factor,
            np.column_stack((np.ones(free.size), fixed_gradient)),
            check_finite=False,
        )
        denominator = float(solutions[:, 0].sum())
        if not np.isfinite(solutions).all() or denominator <= 0:
            return weights
        level = (remaining + float(solutions[:, 1].sum())) / denominator
        optimum = -solutions[:, 1] + level * solutions[:, 0]
    except np.linalg.LinAlgError:
        # A^+1/(1'A^+1) is NOT the equality-constrained solution if 1 has
        # covariance-nullspace components. Solve the complete stationarity and
        # full-investment system instead, retaining those zero-risk directions.
        kkt = np.zeros((free.size + 1, free.size + 1))
        kkt[:-1, :-1] = block
        kkt[:-1, -1] = kkt[-1, :-1] = 1.0
        rhs = np.r_[-fixed_gradient, remaining]
        solution = lstsq(
            kkt, rhs, cond=1e-13, check_finite=False, lapack_driver="gelsy"
        )[0]
        if not np.isfinite(solution).all():
            return weights
        optimum = solution[:-1]
    direction = optimum - weights[free]
    step = 1.0
    decreasing, increasing = direction < 0, direction > 0
    if decreasing.any():
        step = min(
            step, float(np.min(-weights[free][decreasing] / direction[decreasing]))
        )
    if increasing.any():
        step = min(
            step,
            float(np.min((cap - weights[free][increasing]) / direction[increasing])),
        )
    if not np.isfinite(step) or step <= 0:
        return weights
    candidate = weights.copy()
    candidate[free] += step * direction
    candidate[np.abs(candidate) <= bound_epsilon] = 0.0
    candidate[np.abs(candidate - cap) <= bound_epsilon] = cap
    candidate = _balance(candidate, cap)
    # An ill-conditioned/singular face solve must never increase the objective.
    difference = candidate - weights
    change = 2 * float(_product(a, weights) @ difference) + float(
        difference @ _product(a, difference)
    )
    return candidate if change <= 1e-14 else weights


def _certificate(
    a: np.ndarray, weights: np.ndarray, cap: float
) -> tuple[np.ndarray, float, float]:
    """Gradient, simplex-box KKT gap and global first-order objective gap.

    The linear minimiser fills the lowest-gradient assets to their cap. Convexity
    gives ``objective(weights) - optimum <= gradient @ (weights - linear_min)``.
    This duality bound includes every coordinate, including tiny weights.
    """
    gradient = 2 * _product(a, weights)
    epsilon = 32 * np.finfo(float).eps
    receivers = weights < cap - epsilon
    donors = weights > epsilon
    kkt_gap = (
        max(0.0, float(gradient[donors].max() - gradient[receivers].min()))
        if receivers.any() and donors.any()
        else 0.0
    )
    remaining, linear_minimum = 1.0, 0.0
    for index in np.argsort(gradient):
        allocated = min(cap, remaining)
        linear_minimum += allocated * float(gradient[index])
        remaining -= allocated
        if remaining <= 1e-15:
            break
    duality_gap = max(0.0, float(gradient @ weights) - linear_minimum)
    return gradient / 2, kkt_gap, duality_gap


def solve_large_gmv(
    covariance: np.ndarray,
    max_weight: float = 0.25,
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 100_000,
    initial_weights: np.ndarray | None = None,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float | int | str]]:
    """Solve a long-only, fully invested capped GMV quadratic programme.

    ``covariance`` is a finite PSD N-by-N covariance in any consistent variance
    units and in the required asset order. Its symmetric part is used. The
    covariance is scaled by its mean diagonal for numerical conditioning only.
    ``tolerance`` bounds BOTH the KKT gap and the global objective-suboptimality
    certificate in these normalised units. Defaults preserve the existing 25%
    cap, including for 500 assets. Optional initial weights must already obey
    the same constraints; no information about future returns enters the solve.

    Returns weights in input order, or ``(weights, diagnostics)`` when requested.
    Diagnostics report objective and certified objective gap in original input
    variance units, normalised KKT/duality gaps, iterations and primal residuals.
    Failure to meet the certificate raises instead of returning an approximation.
    """
    cov = np.asarray(covariance, dtype=float)
    if (
        cov.ndim != 2
        or cov.shape[0] != cov.shape[1]
        or len(cov) < 2
        or not np.isfinite(cov).all()
    ):
        raise ValueError(
            "GMV requires a finite square covariance matrix of at least two assets."
        )
    n = len(cov)
    if not np.isfinite(max_weight) or not 1 / n - 1e-14 <= max_weight <= 1:
        raise ValueError(
            "The maximum weight is infeasible for this month's asset count."
        )
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("GMV tolerance must be positive and finite.")
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError("GMV max_iterations must be a positive integer.")
    cov = (cov + cov.T) / 2
    scale = float(np.trace(cov) / n)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("GMV covariance must have positive variance.")
    a = cov / scale
    eigenvalues = np.linalg.eigvalsh(a)
    if eigenvalues[0] < -1e-10 * max(1.0, float(eigenvalues[-1])):
        raise ValueError("GMV covariance must be positive semidefinite.")
    if initial_weights is None:
        weights = np.full(n, 1 / n)
    else:
        weights = np.asarray(initial_weights, dtype=float).copy()
        if (
            weights.shape != (n,)
            or not np.isfinite(weights).all()
            or weights.min() < -1e-14
            or weights.max() > max_weight + 1e-14
            or abs(float(weights.sum()) - 1) > 1e-10
        ):
            raise ValueError(
                "GMV initial weights must be feasible in covariance asset order."
            )
        weights = _balance(weights, max_weight)
    if max_weight <= 1 / n + 1e-14:
        weights = np.full(n, 1 / n)
    gradient = _product(a, weights)
    diagonal = np.diag(a)
    polishes = 0
    polish_again = False
    bound_epsilon = 32 * np.finfo(float).eps
    for iteration in range(max_iterations + 1):
        receivers = weights < max_weight - bound_epsilon
        donors = weights > bound_epsilon
        receive = int(np.argmin(np.where(receivers, gradient, np.inf)))
        donate = int(np.argmax(np.where(donors, gradient, -np.inf)))
        pair_gap = float(gradient[donate] - gradient[receive])
        if not receivers.any() or pair_gap <= tolerance / 2:
            gradient, kkt_gap, duality_gap = _certificate(a, weights, max_weight)
            if kkt_gap <= tolerance and duality_gap <= tolerance:
                break
            # Accumulated rank-one gradient roundoff never establishes success.
            continue
        if iteration == max_iterations:
            raise RuntimeError(
                "GMV optimisation did not meet its KKT/duality certificate "
                f"within {max_iterations} iterations."
            )
        if polish_again or iteration % 64 == 0:
            candidate = _polish_face(a, weights, max_weight)
            polish_again = False
            if np.max(np.abs(candidate - weights)) > bound_epsilon:
                weights = candidate
                gradient = _product(a, weights)
                polishes += 1
                # Finish identifying this face before more pair transfers. In
                # nearly singular problems, tiny entering weights can otherwise
                # keep unrelated boundary coordinates spuriously active.
                polish_again = True
                continue
        curvature = float(diagonal[donate] + diagonal[receive] - 2 * a[donate, receive])
        transferable = min(float(weights[donate]), float(max_weight - weights[receive]))
        transfer = (
            min(transferable, pair_gap / curvature) if curvature > 0 else transferable
        )
        weights[donate] -= transfer
        weights[receive] += transfer
        # When a bound limits the step, represent that bound exactly.
        if weights[donate] <= bound_epsilon:
            weights[receive] += weights[donate]
            weights[donate] = 0.0
        if max_weight - weights[receive] <= bound_epsilon:
            weights[donate] += weights[receive] - max_weight
            weights[receive] = max_weight
        gradient += transfer * (a[:, receive] - a[:, donate])
        if iteration % 256 == 255:
            gradient = _product(a, weights)
    else:
        raise RuntimeError("GMV optimisation did not meet its KKT/duality certificate.")
    weights = _balance(weights, max_weight)
    _, kkt_gap, duality_gap = _certificate(a, weights, max_weight)
    if kkt_gap > tolerance * 1.01 or duality_gap > tolerance * 1.01:
        raise RuntimeError("GMV final weights failed their KKT/duality certificate.")
    diagnostics: dict[str, float | int | str] = {
        "solver": "pairwise_coordinate_active_face",
        "iterations": iteration,
        "active_face_polishes": polishes,
        "n_assets": n,
        "variance_scale": scale,
        "objective": float(weights @ _product(cov, weights)),
        "objective_gap_bound": duality_gap * scale,
        "normalized_kkt_gap": kkt_gap,
        "normalized_duality_gap": duality_gap,
        "certificate_tolerance": tolerance,
        "full_investment_residual": abs(float(weights.sum()) - 1),
        "bound_violation": max(
            0.0, -float(weights.min()), float(weights.max()) - max_weight
        ),
    }
    return (weights, diagnostics) if return_diagnostics else weights

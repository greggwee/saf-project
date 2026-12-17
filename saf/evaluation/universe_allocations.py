"""Scalable capped diversification and risk-budget allocations.

Inputs are finite positive-semidefinite covariance matrices in a fixed stock
order and consistent variance units. The routines see no dates, return forecasts
or realized outcomes. Caps apply to actual capital weights, not transformed
optimization variables. No covariance ridge or weight clipping is introduced.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog, minimize, nnls

from saf.evaluation.large_portfolio import solve_large_gmv


def _product(a, b):
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        result = a @ b
    if not np.isfinite(result).all():
        raise FloatingPointError("Risk allocation produced a nonfinite matrix product.")
    return result


def _inputs(covariance, max_weight):
    cov = np.asarray(covariance, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or len(cov) < 2:
        raise ValueError(
            "Risk allocation needs a square covariance for at least two stocks."
        )
    if not np.isfinite(cov).all() or (np.diag(cov) <= 0).any():
        raise ValueError("Covariance must be finite with positive stock variances.")
    scale = float(np.trace(cov) / len(cov))
    if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-12 * scale):
        raise ValueError("Covariance must be symmetric.")
    if not np.isfinite(max_weight) or not 1 / len(cov) - 1e-14 <= max_weight <= 1:
        raise ValueError("The capital-weight cap is infeasible.")
    cov = (cov + cov.T) / 2
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    eigenvalues = np.linalg.eigvalsh(corr)
    if eigenvalues[0] < -1e-10 * max(1, eigenvalues[-1]):
        raise ValueError("Covariance must be positive semidefinite.")
    return cov, sd, corr, eigenvalues


def _capital(z, sd, cap):
    values = z / sd
    weights = values / values.sum()
    if (
        not np.isfinite(weights).all()
        or weights.min() < -1e-12
        or weights.max() > cap + 1e-9
        or abs(float(weights.sum()) - 1) > 1e-12
    ):
        raise RuntimeError(
            "Risk allocation violates actual capital-weight constraints."
        )
    return weights


def _cap_matrix(sd, cap):
    inverse = (1 / sd) / np.mean(1 / sd)
    return cap * np.tile(inverse, (len(sd), 1)) - np.diag(inverse)


def _capped_diversification(corr, sd, cap, unrestricted):
    """Solve homogeneous capital caps with a full-universe gap certificate.

    Optimize on a numerical working set, then solve the first-order linear
    minimization oracle over EVERY supplied asset. Add entering assets from that
    oracle until its global convex objective-gap bound meets the original 2e-7
    acceptance threshold. This is a column-generation acceleration, not stock
    screening: assets outside the current working set remain eligible at every
    certification step. No covariance or capital constraints are approximated.
    """
    n = len(sd)
    constraints = _cap_matrix(sd, cap)
    support = np.flatnonzero(unrestricted > 1e-12)
    # One extra name beyond the minimum permits a strictly feasible capital
    # start when possible, avoiding an artificial equality-only capped face.
    minimum = min(n, int(np.ceil(1 / cap)) + 1)
    if len(support) < minimum:
        support = np.union1d(support, np.argsort(unrestricted)[-minimum:])
    z, iterations = np.zeros(n), 0
    for round_number in range(1, n + 1):
        small_corr = corr[np.ix_(support, support)]
        small_constraints = constraints[np.ix_(support, support)]
        initial = sd[support] / sd[support].sum() if round_number == 1 else z[support]
        result = minimize(
            lambda x, a=small_corr: float(x @ _product(a, x)),
            initial,
            jac=lambda x, a=small_corr: 2 * _product(a, x),
            method="SLSQP",
            bounds=[(0, 1)] * len(support),
            constraints=[
                {
                    "type": "eq",
                    "fun": lambda x: x.sum() - 1,
                    "jac": lambda x: np.ones(len(x)),
                },
                {
                    "type": "ineq",
                    "fun": lambda x, a=small_constraints: _product(a, x),
                    "jac": lambda x, a=small_constraints: a,
                },
            ],
            options={"ftol": 1e-14, "maxiter": 2500},
        )
        if not result.success:
            raise RuntimeError(
                f"Capped diversification working-set solve failed: {result.message}"
            )
        iterations += result.nit
        z = np.zeros(n)
        z[support] = result.x
        if abs(float(z.sum()) - 1) > 1e-9:
            raise RuntimeError("Capped diversification lost full investment.")
        _capital(z, sd, cap)
        gradient = 2 * _product(corr, z)
        linear = linprog(
            gradient,
            A_ub=-constraints,
            b_ub=np.zeros(n),
            A_eq=np.ones((1, n)),
            b_eq=np.ones(1),
            bounds=(0, None),
            method="highs",
        )
        if not linear.success:
            raise RuntimeError(
                "Capped diversification's full-universe gap oracle failed."
            )
        gap = max(0.0, float(gradient @ z - linear.fun))
        if gap <= 2e-7:
            return z, {
                "normalized_kkt_gap": gap,
                "objective_gap_bound": gap,
                "iterations": iterations,
                "working_set_rounds": round_number,
                "final_working_set_size": len(support),
                "full_universe_lp_variables": n,
            }
        entering = np.setdiff1d(np.flatnonzero(linear.x > 1e-12), support)
        if not len(entering):
            raise RuntimeError(
                "Capped diversification could not certify its restricted optimum: "
                f"global gap {gap}, no new entering assets."
            )
        support = np.union1d(support, entering)
    raise RuntimeError("Capped diversification exhausted its expanding working sets.")


def solve_universe_maxdiv(
    covariance: np.ndarray,
    max_weight: float = 0.25,
    *,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Maximize ``(w'asset_vol)/sqrt(w'Cov*w)`` with full investment and a cap.

    The equivalent convex problem minimizes z'Corr*z on the unit simplex, with
    homogeneous linear constraints z_i/sd_i <= cap*sum(z/sd). First solve the
    unrestricted simplex QP. If the recovered capital weights meet the cap,
    its global optimality certificate also certifies the constrained optimum.
    Otherwise solve the actual constrained QP on expanding numerical working
    sets, requiring a global Frank-Wolfe gap from a full-universe independent
    linear-programming oracle. A cap is never applied by clipping/renormalizing
    an otherwise optimal portfolio.
    """
    started = perf_counter()
    cov, sd, corr, eig = _inputs(covariance, max_weight)
    n = len(sd)
    if max_weight <= 1 / n + 1e-14:
        weights = np.full(n, 1 / n)
        certificate = {
            "normalized_kkt_gap": 0.0,
            "objective_gap_bound": 0.0,
            "iterations": 0,
        }
        solver = "equal_weight_forced_by_cap"
    else:
        z, info = solve_large_gmv(corr, max_weight=1.0, return_diagnostics=True)
        capital = (z / sd) / np.sum(z / sd)
        if capital.max() <= max_weight + 1e-12:
            weights = _capital(z, sd, max_weight)
            certificate = {
                "normalized_kkt_gap": info["normalized_kkt_gap"],
                "objective_gap_bound": info["objective_gap_bound"],
                "iterations": info["iterations"],
            }
            solver = "certified_transformed_simplex_qp"
        else:
            z, certificate = _capped_diversification(corr, sd, max_weight, z)
            weights = _capital(z, sd, max_weight)
            solver = "homogeneous_cap_working_set_qp_with_full_lp_gap"
    variance = float(weights @ _product(cov, weights))
    if variance <= 0:
        raise ValueError("Diversification ratio requires positive portfolio variance.")
    diagnostics = {
        "family": "max_diversification",
        "solver": solver,
        "n_assets": n,
        "cap_binding": bool(weights.max() >= max_weight - 1e-8),
        "forecast_variance": variance,
        "diversification_ratio": float(weights @ sd / np.sqrt(variance)),
        "min_correlation_eigenvalue": float(eig[0]),
        "correlation_condition_number": float(eig[-1] / eig[0])
        if eig[0] > 0
        else np.inf,
        "elapsed_seconds": perf_counter() - started,
        **certificate,
    }
    return (weights, diagnostics) if return_diagnostics else weights


def _budget_objective(z, corr):
    return float(0.5 * z @ _product(corr, z) - np.log(z).mean())


def _budget_certificate(z, corr, constraints, active):
    gradient = _product(corr, z) - 1 / (len(z) * z)
    if active:
        multipliers = nnls(constraints[active].T, gradient)[0]
        residual = gradient - _product(constraints[active].T, multipliers)
        complementarity = float(
            multipliers @ np.maximum(_product(constraints[active], z), 0)
        )
    else:
        multipliers, residual, complementarity = np.zeros(0), gradient, 0.0
    stationarity = float(len(z) * np.max(np.abs(z * residual)))
    return stationarity, residual, complementarity, multipliers


def solve_universe_erc(
    covariance: np.ndarray,
    max_weight: float = 0.25,
    *,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Solve equal-risk budgeting, with exact homogeneous capital-weight caps.

    Minimize .5*z'Corr*z - mean(log(z)), z>0, with
    z_i/sd_i <= cap*sum(z/sd). Damped Newton steps use a small active-set Schur
    complement for binding caps. The radial optimum has z'Corr*z=1; normalize
    z/sd into capital weights only after the original convex KKT check passes.
    If caps bind, the economically correct label is capped risk budgeting:
    exact equality of all risk contributions can then be infeasible.
    """
    started = perf_counter()
    cov, sd, corr, eig = _inputs(covariance, max_weight)
    n = len(sd)
    if max_weight <= 1 / n + 1e-14:
        weights = np.full(n, 1 / n)
        variance = float(weights @ _product(cov, weights))
        info = {
            "family": "equal_risk_contribution",
            "solver": "equal_weight_forced_by_cap",
            "n_assets": n,
            "iterations": 0,
            "normalized_kkt_gap": 0.0,
            "cap_binding": True,
            "forecast_variance": variance,
            "max_relative_risk_budget_error": np.nan,
            "elapsed_seconds": perf_counter() - started,
        }
        return (weights, info) if return_diagnostics else weights
    constraints = _cap_matrix(sd, max_weight)
    z = sd / sd.sum()  # Feasible equal capital allocation, not inverse volatility.
    radial = float(z @ _product(corr, z))
    if radial <= 1e-15:
        raise ValueError(
            "Risk budgeting requires positive risk on the feasible capital ray."
        )
    z /= np.sqrt(radial)
    active: list[int] = []
    tolerance = 2e-7
    for iteration in range(250):
        gradient = _product(corr, z) - 1 / (n * z)
        hessian = corr + np.diag(1 / (n * z**2))
        factor = cho_factor(hessian, check_finite=False)
        inverse_gradient = cho_solve(factor, gradient, check_finite=False)
        if active:
            active_rows = constraints[active]
            inverse_rows = cho_solve(factor, active_rows.T, check_finite=False)
            schur = _product(active_rows, inverse_rows)
            dual = np.linalg.lstsq(
                schur, _product(active_rows, inverse_gradient), rcond=1e-13
            )[0]
            direction = -inverse_gradient + _product(inverse_rows, dual)
        else:
            dual = np.zeros(0)
            direction = -inverse_gradient
        gap, residual, complementarity, _ = _budget_certificate(
            z, corr, constraints, active
        )
        if gap <= tolerance:
            break
        if (
            active
            and np.max(np.abs(direction) / np.maximum(z, 1e-12)) < 1e-7
            and dual.min() < -1e-10
        ):
            active.pop(int(np.argmin(dual)))
            continue
        slack = _product(constraints, z)
        change = _product(constraints, direction)
        inactive = np.ones(n, dtype=bool)
        inactive[active] = False
        blocking = np.flatnonzero(inactive & (change < -1e-15))
        step, entering = 1.0, None
        if len(blocking):
            ratios = np.maximum(slack[blocking], 0) / -change[blocking]
            position = int(np.argmin(ratios))
            if ratios[position] < step:
                step, entering = float(ratios[position]), int(blocking[position])
        negative = direction < 0
        if negative.any():
            positive_step = float(np.min(-z[negative] / direction[negative])) * 0.99
            if positive_step < step:
                step, entering = positive_step, None
        value = _budget_objective(z, corr)
        slope = float(gradient @ direction)
        if slope > 1e-12 or step < 1e-15:
            if entering is not None and entering not in active:
                active.append(entering)
                continue
            raise RuntimeError("Risk-budget Newton step lost feasible descent.")
        accepted = False
        for _ in range(60):
            candidate = z + step * direction
            if candidate.min() > 0:
                descent = (
                    _budget_objective(candidate, corr)
                    <= value + 1e-4 * step * slope + 1e-15
                )
                # At the numerical minimum the objective improvement can be
                # below quadratic-form roundoff. A tiny feasible Newton step
                # that strictly improves the original convex KKT residual is
                # still useful; the final tolerance is never relaxed.
                improved_certificate = False
                if not descent and np.max(np.abs(step * direction) / z) < 1e-5:
                    candidate_active = active + (
                        [entering] if entering is not None else []
                    )
                    improved_certificate = (
                        _budget_certificate(
                            candidate, corr, constraints, candidate_active
                        )[0]
                        < 0.8 * gap
                    )
                if descent or improved_certificate:
                    accepted = True
                    break
            step *= 0.5
            entering = None
        if not accepted:
            raise RuntimeError("Risk-budget line search failed.")
        z = candidate
        if entering is not None and entering not in active:
            active.append(entering)
    else:
        raise RuntimeError("Risk budgeting did not meet its convex KKT certificate.")
    radial = float(z @ _product(corr, z))
    z /= np.sqrt(radial)
    gap, residual, complementarity, _ = _budget_certificate(
        z, corr, constraints, active
    )
    if gap > tolerance * 1.1:
        raise RuntimeError(
            "Final risk-budget allocation failed its original convex KKT check."
        )
    weights = _capital(z, sd, max_weight)
    variance = float(weights @ _product(cov, weights))
    contributions = weights * _product(cov, weights) / variance
    info = {
        "family": "equal_risk_contribution",
        "solver": "active_set_damped_newton_log_budget",
        "n_assets": n,
        "iterations": iteration,
        "normalized_kkt_gap": gap,
        "objective_gap_bound": float(
            residual @ residual / (2 * eig[0]) + complementarity
        )
        if eig[0] > 1e-12
        else np.nan,
        "cap_binding": bool(weights.max() >= max_weight - 1e-8),
        "forecast_variance": variance,
        "max_relative_risk_budget_error": float(np.max(np.abs(n * contributions - 1))),
        "min_correlation_eigenvalue": float(eig[0]),
        "correlation_condition_number": float(eig[-1] / eig[0])
        if eig[0] > 0
        else np.inf,
        "elapsed_seconds": perf_counter() - started,
    }
    return (weights, info) if return_diagnostics else weights

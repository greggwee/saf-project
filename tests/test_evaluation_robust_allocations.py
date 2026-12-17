"""Independent economic, numerical and convex-feasibility allocation checks."""

import numpy as np
import pytest
from scipy.optimize import minimize

from saf.evaluation.gmv import solve_gmv
from saf.evaluation.robust_allocations import solve_equal_risk, solve_norm_gmv


def _covariance(seed=27, n=8):
    rng = np.random.default_rng(seed)
    loading = rng.normal(size=(n, n))
    cov = loading @ loading.T + 0.2 * np.eye(n)
    corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    vol = np.geomspace(0.06, 0.65, n)
    return corr * np.outer(vol, vol)


def test_norm_constraint_enforces_effective_holdings_and_improves_equal_weight_risk():
    cov = np.diag([0.001, 0.02, 0.06, 0.20, 0.40, 0.80])
    equal = np.full(6, 1 / 6)
    weights = solve_norm_gmv(cov, max_weight=1, effective_fraction=0.5)
    unconstrained = solve_gmv(cov, max_weight=1)
    assert weights.sum() == pytest.approx(1)
    assert weights.min() >= 0
    assert 1 / (weights @ weights) >= 3 - 1e-7
    assert unconstrained @ unconstrained > 1 / 3
    assert unconstrained @ cov @ unconstrained < weights @ cov @ weights < equal @ cov @ equal


def test_norm_fraction_one_or_binding_uniform_cap_forces_equal_weight():
    cov = _covariance()
    np.testing.assert_array_equal(solve_norm_gmv(cov, effective_fraction=1), np.full(8, 1 / 8))
    np.testing.assert_array_equal(solve_norm_gmv(cov, max_weight=1 / 8), np.full(8, 1 / 8))


def test_relaxed_norm_agrees_with_ordinary_gmv():
    cov = _covariance()
    np.testing.assert_allclose(
        solve_norm_gmv(cov, effective_fraction=0.1), solve_gmv(cov), atol=2e-6
    )


@pytest.mark.parametrize("solver", [solve_norm_gmv, solve_equal_risk])
def test_allocation_is_covariance_scale_and_asset_order_invariant(solver):
    cov = _covariance()
    before = cov.copy()
    weights = solver(cov)
    np.testing.assert_allclose(solver(1234 * cov), weights, atol=3e-6)
    order = np.array([7, 2, 0, 5, 1, 6, 4, 3])
    permuted = solver(cov[np.ix_(order, order)])
    np.testing.assert_allclose(permuted, weights[order], atol=3e-6)
    np.testing.assert_array_equal(cov, before)


@pytest.mark.parametrize("solver", [solve_norm_gmv, solve_equal_risk])
def test_uniform_volatility_and_correlation_has_symmetric_solution(solver):
    cov = np.full((8, 8), 0.025)
    np.fill_diagonal(cov, 0.09)
    np.testing.assert_allclose(solver(cov), np.full(8, 1 / 8), atol=1e-7)


def test_norm_solution_matches_independent_multiple_start_constrained_optimization():
    cov = _covariance(seed=191)
    n = len(cov)
    actual = solve_norm_gmv(cov)
    rng = np.random.default_rng(171)
    objectives = []
    for _ in range(4):
        start = 0.8 * np.full(n, 1 / n) + 0.2 * rng.dirichlet(np.ones(n))
        result = minimize(
            lambda w: w @ cov @ w,
            start,
            method="SLSQP",
            bounds=[(0, 0.25)] * n,
            constraints=[
                {"type": "eq", "fun": lambda w: w.sum() - 1},
                {"type": "ineq", "fun": lambda w: 2 / n - w @ w},
            ],
            options={"ftol": 1e-13, "maxiter": 1000},
        )
        assert result.success
        objectives.append(result.fun)
    assert actual @ cov @ actual == pytest.approx(min(objectives), rel=2e-6, abs=1e-10)


def test_diagonal_equal_risk_has_inverse_volatility_closed_form():
    volatility = np.array([0.10, 0.15, 0.25, 0.40])
    expected = (1 / volatility) / (1 / volatility).sum()
    actual = solve_equal_risk(np.diag(volatility**2), max_weight=1)
    np.testing.assert_allclose(actual, expected, atol=2e-7)


def test_uncapped_general_equal_risk_equalizes_variance_contributions():
    cov = _covariance()
    weights = solve_equal_risk(cov, max_weight=1)
    shares = weights * (cov @ weights) / (weights @ cov @ weights)
    np.testing.assert_allclose(shares, np.full(8, 1 / 8), atol=2e-6)


def test_capped_risk_budget_is_feasible_but_may_not_have_equal_contributions():
    cov = np.diag([0.005**2, 0.20**2, 0.40**2])
    weights = solve_equal_risk(cov, max_weight=0.5)
    assert weights[0] == pytest.approx(0.5, abs=2e-7)
    assert weights.min() > 0
    assert weights.sum() == pytest.approx(1)
    shares = weights * (cov @ weights) / (weights @ cov @ weights)
    assert np.ptp(shares) > 0.1


def test_equal_risk_matches_independent_original_variable_convex_objective():
    cov = _covariance(seed=183, n=5)
    weights = solve_equal_risk(cov, max_weight=0.4)
    # Optimal radial scale can be eliminated from the convex objective.
    actual_x = weights / np.sqrt(weights @ cov @ weights)
    n = len(cov)
    reference = minimize(
        lambda x: 0.5 * x @ cov @ x - np.log(x).mean(),
        np.ones(n),
        method="SLSQP",
        bounds=[(1e-8, None)] * n,
        constraints={"type": "ineq", "fun": lambda x: 0.4 * x.sum() - x},
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    assert reference.success
    actual = 0.5 * actual_x @ cov @ actual_x - np.log(actual_x).mean()
    assert actual == pytest.approx(reference.fun, abs=1e-9)


@pytest.mark.parametrize("fraction", [0, -1, 1.01, np.nan, np.inf])
def test_norm_rejects_invalid_effective_fractions(fraction):
    with pytest.raises(ValueError, match="fraction"):
        solve_norm_gmv(_covariance(), effective_fraction=fraction)


@pytest.mark.parametrize("solver", [solve_norm_gmv, solve_equal_risk])
@pytest.mark.parametrize(
    "covariance",
    [
        np.ones(3),
        np.eye(1),
        np.diag([1, 0, 2, 3]),
        np.eye(4) * np.nan,
        np.array([[1, 2], [2, 1]]),
        np.array([[1, 0.2], [0.3, 1]]),
    ],
)
def test_invalid_covariance_is_rejected(solver, covariance):
    with pytest.raises(ValueError):
        solver(covariance, max_weight=1)


@pytest.mark.parametrize("solver", [solve_norm_gmv, solve_equal_risk])
@pytest.mark.parametrize("cap", [0.1, -1, 1.01, np.nan])
def test_infeasible_or_invalid_cap_is_rejected(solver, cap):
    with pytest.raises(ValueError, match="weight"):
        solver(np.eye(5), max_weight=cap)


def test_zero_risk_positive_ray_has_no_finite_equal_risk_solution():
    with pytest.raises(ValueError, match="positive risk"):
        solve_equal_risk(np.array([[1.0, -1.0], [-1.0, 1.0]]), max_weight=1)

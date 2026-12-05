"""Numerical and economic invariants of full-universe capped GMV optimisation."""

import numpy as np
import pytest

from saf.evaluation.gmv import solve_gmv
from saf.evaluation.large_portfolio import _polish_face, solve_large_gmv


@pytest.mark.parametrize(
    "cap,expected", [(1.0, [0.8, 0.2]), (0.6, [0.6, 0.4]), (0.5, [0.5, 0.5])]
)
def test_diagonal_closed_form_and_binding_cap(cap, expected):
    weights, info = solve_large_gmv(np.diag([1.0, 4.0]), cap, return_diagnostics=True)
    np.testing.assert_allclose(weights, expected, atol=1e-11)
    assert info["normalized_duality_gap"] <= info["certificate_tolerance"]
    assert info["normalized_kkt_gap"] <= info["certificate_tolerance"]
    assert info["full_investment_residual"] < 1e-14
    assert info["bound_violation"] == 0


@pytest.mark.parametrize("seed", range(5))
def test_matches_independent_slsqp_on_small_positive_definite_matrices(seed):
    rng = np.random.default_rng(seed)
    loadings = rng.normal(size=(13, 6))
    covariance = loadings @ loadings.T + np.eye(13) * 0.3
    cap = 0.12
    expected = solve_gmv(covariance, cap)
    actual, info = solve_large_gmv(covariance, cap, return_diagnostics=True)
    np.testing.assert_allclose(actual, expected, atol=3e-6)
    actual_risk = actual @ covariance @ actual
    reference_risk = expected @ covariance @ expected
    assert actual_risk <= reference_risk + 1e-10
    assert reference_risk >= actual_risk - info["objective_gap_bound"] - 1e-10


def test_covariance_scale_asset_order_and_inputs_are_preserved():
    rng = np.random.default_rng(82)
    loadings = rng.normal(size=(25, 8))
    covariance = loadings @ loadings.T + np.eye(25) * 0.01
    original = covariance.copy()
    weights = solve_large_gmv(covariance, 0.15)
    for scale in (1e-10, 1e10):
        scaled = solve_large_gmv(covariance * scale, 0.15)
        np.testing.assert_allclose(scaled, weights, atol=2e-9)
    permutation = rng.permutation(25)
    permuted = solve_large_gmv(covariance[np.ix_(permutation, permutation)], 0.15)
    np.testing.assert_allclose(permuted, weights[permutation], atol=2e-9)
    np.testing.assert_array_equal(covariance, original)


@pytest.mark.parametrize(
    "covariance,cap,expected",
    [
        (np.ones((6, 6)), 0.25, np.full(6, 1 / 6)),
        (np.array([[1.0, -1.0], [-1.0, 1.0]]), 1.0, np.full(2, 0.5)),
        (np.eye(10), 0.1, np.full(10, 0.1)),
    ],
)
def test_singular_psd_and_uniquely_feasible_simplex(covariance, cap, expected):
    weights, info = solve_large_gmv(covariance, cap, return_diagnostics=True)
    np.testing.assert_allclose(weights, expected, atol=1e-12)
    assert info["normalized_duality_gap"] <= 1e-10


def test_full_500_asset_nearly_singular_covariance_has_global_certificate():
    rng = np.random.default_rng(4)
    loadings = rng.normal(size=(500, 20))
    covariance = loadings @ loadings.T / 20 + np.eye(500) * 1e-6
    weights, info = solve_large_gmv(covariance, return_diagnostics=True)
    assert len(weights) == 500
    assert weights.sum() == pytest.approx(1, abs=1e-13)
    assert weights.min() >= 0
    assert weights.max() <= 0.25
    assert info["normalized_kkt_gap"] <= 1e-10
    assert info["normalized_duality_gap"] <= 1e-10
    assert info["objective_gap_bound"] < 1e-10 * np.mean(np.diag(covariance))
    # Independently form the exact capped-simplex linear minimiser. Convexity
    # makes this gap an upper bound on the remaining objective improvement.
    # Apple Accelerate can set stale FP flags on otherwise finite BLAS output.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        gradient = 2 * covariance @ weights
    assert np.isfinite(gradient).all()
    linear_minimizer = np.zeros(500)
    linear_minimizer[np.argsort(gradient)[:4]] = 0.25
    duality_gap = max(0, float(gradient @ (weights - linear_minimizer)))
    assert duality_gap == pytest.approx(info["objective_gap_bound"], abs=1e-15)


def test_nearly_singular_face_identification_and_zero_weight_entries():
    # Reproduce a difficult deterministic problem with condition number ~1e11:
    # an optimal free-face step can cross several successive asset bounds.
    rng = np.random.default_rng(431)
    for case in range(22):
        n = int(rng.integers(5, 90))
        rank = int(rng.integers(2, n + 1))
        loadings = rng.normal((case % 3) * 0.5, 0.6, size=(n, rank))
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            covariance = (
                loadings @ loadings.T / rank
                + np.eye(n) * (0, 1e-8, 0.01, 0.1)[case % 4]
            )
        scales = rng.uniform(0.1, 2, n)
        covariance *= np.outer(scales, scales)
        cap = max(1 / n, float(rng.uniform(0.05, 0.5)))
    weights, info = solve_large_gmv(covariance, cap, return_diagnostics=True)
    assert info["iterations"] < 1000
    assert info["normalized_kkt_gap"] <= 1e-10
    assert info["normalized_duality_gap"] <= 1e-10
    assert weights.min() >= 0
    assert weights.max() <= cap


def test_singular_face_keeps_full_investment_nullspace_components():
    # The pseudoinverse expression A^+1/(1'A^+1) has negative weights here and
    # positive risk; the equality-constrained KKT solution has zero risk and is
    # strictly feasible. Dropping the covariance nullspace is mathematically
    # incorrect even when the final portfolio is long-only.
    loadings = np.array([1.0, 2.0, -1.0])
    covariance = np.outer(loadings, loadings)
    initial = np.full(3, 1 / 3)
    candidate = _polish_face(covariance, initial, 1.0)
    assert candidate.sum() == pytest.approx(1, abs=1e-13)
    assert candidate.min() > 0
    assert abs(float(candidate @ loadings)) < 1e-12
    assert float(initial @ covariance @ initial) > 0.1


def test_full_universe_exactly_singular_oracle_without_a_ridge():
    rng = np.random.default_rng(202405)
    n = 120
    feasible_null_weights = rng.uniform(0.5, 1.5, n)
    feasible_null_weights /= feasible_null_weights.sum()
    loadings = rng.normal(0.4, 1.0, (n, 8))
    loadings[-1] = (
        -(feasible_null_weights[:-1] @ loadings[:-1]) / feasible_null_weights[-1]
    )
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        covariance = loadings @ loadings.T
    weights, info = solve_large_gmv(covariance, return_diagnostics=True)
    assert weights.sum() == pytest.approx(1, abs=1e-13)
    assert weights.min() >= 0
    assert weights.max() <= 0.25
    assert abs(info["objective"]) < 1e-11
    assert info["normalized_kkt_gap"] <= 1e-10
    assert info["normalized_duality_gap"] <= 1e-10


def test_warm_start_is_feasible_certified_and_not_mutated():
    rng = np.random.default_rng(13)
    loadings = rng.normal(size=(20, 10))
    covariance = loadings @ loadings.T + np.eye(20)
    first = solve_large_gmv(covariance, 0.1)
    before = first.copy()
    second = solve_large_gmv(covariance, 0.1, initial_weights=first)
    np.testing.assert_allclose(second, first, atol=1e-11)
    np.testing.assert_array_equal(first, before)
    with pytest.raises(ValueError, match="initial weights"):
        solve_large_gmv(covariance, 0.1, initial_weights=np.ones(20))


@pytest.mark.parametrize(
    "covariance,cap,match",
    [
        (np.eye(1), 1, "finite square"),
        (np.ones((2, 3)), 1, "finite square"),
        (np.array([[1.0, np.nan], [0.0, 1.0]]), 1, "finite square"),
        (np.zeros((2, 2)), 1, "positive variance"),
        (np.array([[1.0, 2.0], [2.0, 1.0]]), 1, "positive semidefinite"),
        (np.eye(2), 0.4, "infeasible"),
        (np.eye(2), float("nan"), "infeasible"),
    ],
)
def test_invalid_covariance_and_constraints_are_rejected(covariance, cap, match):
    with pytest.raises(ValueError, match=match):
        solve_large_gmv(covariance, cap)


def test_unconverged_solution_and_invalid_solver_controls_raise():
    rng = np.random.default_rng(14)
    loadings = rng.normal(size=(30, 30))
    covariance = loadings @ loadings.T + np.eye(30) * 0.1
    with pytest.raises(RuntimeError, match="certificate"):
        solve_large_gmv(covariance, 0.1, max_iterations=1)
    with pytest.raises(ValueError, match="tolerance"):
        solve_large_gmv(covariance, tolerance=0)
    with pytest.raises(ValueError, match="max_iterations"):
        solve_large_gmv(covariance, max_iterations=0)

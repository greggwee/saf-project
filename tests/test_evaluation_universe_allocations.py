"""Economic optima, actual capital caps and full-size risk-allocation certificates."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import minimize

import saf.evaluation.universe_allocations as allocation_module
from saf.evaluation.universe_allocations import (
    solve_universe_erc,
    solve_universe_maxdiv,
)

SOLVERS = [solve_universe_erc, solve_universe_maxdiv]


def covariance(seed, n):
    rng = np.random.default_rng(seed)
    loadings = rng.normal(size=(n, min(5, n)))
    cov = loadings @ loadings.T + np.eye(n) * 0.2
    corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    sd = rng.uniform(0.05, 0.5, n)
    return corr * np.outer(sd, sd)


@pytest.mark.parametrize("solver", SOLVERS)
def test_diagonal_matches_inverse_volatility(solver):
    sd = np.array([0.10, 0.15, 0.20, 0.25, 0.30, 0.40])
    expected = (1 / sd) / np.sum(1 / sd)
    weights, info = solver(np.diag(sd**2), 1.0, return_diagnostics=True)
    np.testing.assert_allclose(weights, expected, atol=2e-8)
    assert info["normalized_kkt_gap"] < 1e-7


@pytest.mark.parametrize("solver", SOLVERS)
def test_equicorrelation_equal_volatility_is_equal_weight(solver):
    cov = np.full((12, 12), 0.03)
    np.fill_diagonal(cov, 0.05)
    weights = solver(cov, 0.25)
    np.testing.assert_allclose(weights, np.full(12, 1 / 12), atol=1e-10)


@pytest.mark.parametrize("solver", SOLVERS)
def test_cap_on_capital_and_unique_equal_weight_case(solver):
    sd = np.array([0.001, 0.2, 0.25, 0.3, 0.4, 0.5])
    cov = np.diag(sd**2)
    weights, info = solver(cov, 0.25, return_diagnostics=True)
    assert weights[0] == pytest.approx(0.25, abs=1e-9)
    assert weights.max() <= 0.25 + 1e-9
    assert weights.min() >= 0
    assert weights.sum() == pytest.approx(1, abs=1e-12)
    assert info["cap_binding"]
    np.testing.assert_allclose(solver(cov, 1 / 6), np.full(6, 1 / 6), atol=1e-13)


@pytest.mark.parametrize("solver", SOLVERS)
def test_scaling_order_and_input_not_mutated(solver):
    cov = covariance(31, 10)
    before = cov.copy()
    base = solver(cov)
    np.testing.assert_array_equal(cov, before)
    for scale in [1e-10, 1e10]:
        np.testing.assert_allclose(solver(cov * scale), base, atol=2e-7)
    permutation = np.random.default_rng(14).permutation(10)
    permuted = solver(cov[np.ix_(permutation, permutation)])
    np.testing.assert_allclose(permuted, base[permutation], atol=2e-7)


@pytest.mark.parametrize("seed", [6, 17, 30])
def test_erc_matches_independent_convex_slsqp(seed):
    cov = covariance(seed, 8)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    inverse = (1 / sd) / np.mean(1 / sd)
    cap_matrix = 0.25 * np.tile(inverse, (8, 1)) - np.diag(inverse)
    initial = sd / sd.sum()
    initial /= np.sqrt(initial @ corr @ initial)
    reference = minimize(
        lambda x: 0.5 * x @ corr @ x - np.log(x).mean(),
        initial,
        jac=lambda x: corr @ x - 1 / (8 * x),
        method="SLSQP",
        bounds=[(1e-12, None)] * 8,
        constraints={
            "type": "ineq",
            "fun": lambda x: cap_matrix @ x,
            "jac": lambda x: cap_matrix,
        },
        options={"ftol": 1e-13, "maxiter": 1500},
    )
    assert reference.success
    expected = (reference.x / sd) / np.sum(reference.x / sd)
    weights, info = solve_universe_erc(cov, return_diagnostics=True)
    np.testing.assert_allclose(weights, expected, atol=2e-6)
    assert info["normalized_kkt_gap"] < 2.2e-7
    assert info["objective_gap_bound"] < 1e-6
    if not info["cap_binding"]:
        assert info["max_relative_risk_budget_error"] < 2.2e-7


@pytest.mark.parametrize("seed", [6, 17, 30])
def test_maxdiv_matches_independent_capital_ratio_optimization(seed):
    cov = covariance(seed, 8)
    sd = np.sqrt(np.diag(cov))
    reference = minimize(
        lambda w: np.sqrt(w @ cov @ w) / (w @ sd),
        np.full(8, 1 / 8),
        method="SLSQP",
        bounds=[(0, 0.25)] * 8,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-13, "maxiter": 1500},
    )
    assert reference.success
    weights, info = solve_universe_maxdiv(cov, return_diagnostics=True)
    np.testing.assert_allclose(weights, reference.x, atol=2e-6)
    assert info["objective_gap_bound"] < 2e-7


def test_exact_risk_budget_and_full_universe():
    cov = covariance(2026, 500)
    weights, info = solve_universe_erc(cov, return_diagnostics=True)
    assert len(weights) == 500
    assert weights.min() > 0
    assert weights.max() < 0.25
    assert weights.sum() == pytest.approx(1, abs=1e-12)
    assert info["max_relative_risk_budget_error"] < 2.2e-7
    maximum, maximum_info = solve_universe_maxdiv(cov, return_diagnostics=True)
    assert len(maximum) == 500
    assert maximum.max() <= 0.25
    assert maximum_info["objective_gap_bound"] < 2e-7


def test_capped_nearly_hedged_budget_uses_kkt_when_objective_rounds():
    rng = np.random.default_rng(1001)
    for _ in range(69):
        n = int(rng.integers(4, 45))
        factors = rng.normal(0.1, 0.5, (n, int(rng.integers(1, n + 1))))
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            cov = factors @ factors.T + np.eye(n) * 10 ** rng.uniform(-4, 1)
        sd = np.exp(rng.normal(0, 1.5, n))
        cov = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov))) * np.outer(sd, sd)
        cap = max(1 / n, float(rng.choice([0.25, 0.4, 0.6, 1.0])))
    assert n == 42 and cap == 0.25
    weights, info = solve_universe_erc(cov, cap, return_diagnostics=True)
    assert info["cap_binding"]
    assert info["normalized_kkt_gap"] < 2e-7
    assert weights.max() <= cap + 1e-9


def _sparse_cap_case(n):
    rng = np.random.default_rng(9801)
    factors = rng.normal(0.8, 0.5, (n - 1, min(24, n - 1)))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        block = factors @ factors.T + np.eye(n - 1) * 1e-4
    block /= np.sqrt(np.outer(np.diag(block), np.diag(block)))
    corr = np.eye(n)
    corr[1:, 1:] = block
    sd = np.linspace(0.6, 1.6, n)
    sd[0] = 0.3
    return corr * np.outer(sd, sd)


def test_capped_working_set_matches_independent_full_capital_problem():
    cov = _sparse_cap_case(14)
    sd = np.sqrt(np.diag(cov))
    reference = minimize(
        lambda w: np.sqrt(w @ cov @ w) / (w @ sd),
        np.full(14, 1 / 14),
        method="SLSQP",
        bounds=[(0, 0.25)] * 14,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-13, "maxiter": 1500},
    )
    assert reference.success
    weights, info = solve_universe_maxdiv(cov, return_diagnostics=True)
    assert "working_set" in info["solver"]
    assert info["cap_binding"]
    assert info["full_universe_lp_variables"] == 14
    np.testing.assert_allclose(weights, reference.x, atol=3e-6)
    before = cov.copy()
    for scale in [1e-10, 1e10]:
        np.testing.assert_allclose(
            solve_universe_maxdiv(cov * scale), weights, atol=3e-6
        )
    permutation = np.random.default_rng(77).permutation(14)
    permuted = solve_universe_maxdiv(cov[np.ix_(permutation, permutation)])
    np.testing.assert_allclose(permuted, weights[permutation], atol=3e-6)
    np.testing.assert_array_equal(cov, before)


def test_capped_working_set_full500_certificate_adds_eligible_assets():
    # The uncapped solution has sparse support but violates the actual capital
    # cap. Full-universe LP pricing must admit additional assets before success.
    cov = _sparse_cap_case(500)
    weights, info = solve_universe_maxdiv(cov, return_diagnostics=True)
    assert len(weights) == 500
    assert info["full_universe_lp_variables"] == 500
    assert info["working_set_rounds"] > 1
    assert info["final_working_set_size"] < 50
    assert info["objective_gap_bound"] <= 2e-7
    assert weights.min() >= 0
    assert weights.max() <= 0.25 + 1e-9
    assert weights.sum() == pytest.approx(1, abs=1e-12)


def test_capped_working_set_rejects_stalled_optimizer_without_spinning(monkeypatch):
    def stalled(function, initial, **kwargs):
        return SimpleNamespace(success=True, x=initial.copy(), nit=1)

    monkeypatch.setattr(allocation_module, "minimize", stalled)
    with pytest.raises(RuntimeError, match="no new entering assets"):
        solve_universe_maxdiv(_sparse_cap_case(14))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(
    "cov,cap,match",
    [
        (np.eye(1), 1, "square"),
        (np.ones((2, 3)), 1, "square"),
        (np.array([[1.0, np.nan], [np.nan, 1.0]]), 1, "finite"),
        (np.zeros((2, 2)), 1, "positive stock"),
        (np.array([[1.0, 2.0], [0.0, 1.0]]), 1, "symmetric"),
        (np.array([[1.0, 2.0], [2.0, 1.0]]), 1, "semidefinite"),
        (np.eye(2), 0.4, "infeasible"),
        (np.eye(2), float("nan"), "infeasible"),
    ],
)
def test_invalid_covariance_or_cap_rejected(solver, cov, cap, match):
    with pytest.raises(ValueError, match=match):
        solver(cov, cap)

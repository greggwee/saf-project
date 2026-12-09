"""saf.risk.optimizer: closed forms, an independent SLSQP solve, exact feasibility, the prox."""
import math

import numpy as np
import pytest
from scipy.optimize import minimize

from saf.risk.optimizer import (RiskConfig, _prox_cost_and_abs, equality_matrix, objective_value,
                                optimize_book, prox_cost_leverage, unconstrained_solution)

TIGHT = dict(eps_abs=1e-11, eps_rel=1e-10, max_iter=50_000)


def _problem(n=8, k=2, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.standard_normal((n, k))
    cov = b @ np.diag(np.linspace(0.01, 0.004, k)) ** 2 @ b.T + np.diag(rng.uniform(0.01, 0.03, n) ** 2)
    alpha = 3e-4 * rng.standard_normal(n)
    return alpha, cov, b


def _slsqp(alpha, cov, w_prev, b, cfg):
    """Reference: variables [w, t, s] with t >= |w - w_prev|, s >= |w|, all constraints explicit."""
    n = len(alpha)
    a = equality_matrix(n, b, cfg)
    sc = 1e4  # scale the objective for SLSQP's tolerances
    eye, zero = np.eye(n), np.zeros((n, n))
    lin = np.vstack([np.hstack([-eye, eye, zero]), np.hstack([eye, eye, zero]),
                     np.hstack([-eye, zero, eye]), np.hstack([eye, zero, eye]),
                     np.concatenate([np.zeros(2 * n), -np.ones(n)])[None]])
    lin_off = np.concatenate([w_prev, -w_prev, np.zeros(2 * n), [cfg.leverage]])
    lam, cm = cfg.risk_aversion, cfg.days * cov

    def obj(x):
        w, t = x[:n], x[n:2 * n]
        return sc * (-alpha @ w + 0.5 * lam * w @ cov @ w + cfg.tc * t.sum())

    def grad(x):
        return sc * np.concatenate([-alpha + lam * cov @ x[:n], np.full(n, cfg.tc), np.zeros(n)])

    cons = [
        {"type": "eq", "fun": lambda x: a @ x[:n], "jac": lambda x: np.hstack([a, np.zeros((len(a), 2 * n))])},
        {"type": "ineq", "fun": lambda x: lin @ x + lin_off, "jac": lambda x: lin},
        {"type": "ineq", "fun": lambda x: 1e4 * (cfg.vol_target_monthly**2 - x[:n] @ cm @ x[:n]),
         "jac": lambda x: np.concatenate([-2e4 * cm @ x[:n], np.zeros(2 * n)])},
    ]
    x0 = np.concatenate([w_prev, np.full(n, 1e-3), np.abs(w_prev) + 1e-3])
    res = minimize(obj, x0, jac=grad, method="SLSQP", constraints=cons,
                   options={"ftol": 1e-15, "maxiter": 5000})
    assert res.status in (0, 8), res.message  # 8: converged to machine precision on a kink
    return res.x[:n]


def test_prox_matches_brute_force():
    rng = np.random.default_rng(1)
    grid = np.linspace(-3, 3, 600_001)
    for _ in range(40):
        v, c = rng.normal(size=2)
        a, mu = rng.uniform(0, 1, size=2)
        z = _prox_cost_and_abs(np.array([v]), np.array([c]), a, mu)[0]
        f = 0.5 * (grid - v) ** 2 + a * np.abs(grid - c) + mu * np.abs(grid)
        assert z == pytest.approx(grid[f.argmin()], abs=2e-5)


def test_prox_with_leverage_ball_is_feasible_and_optimal():
    rng = np.random.default_rng(2)
    v, c = rng.normal(size=20), rng.normal(size=20) * 0.3
    z, mu = prox_cost_leverage(v, c, 0.1, leverage=3.0)
    assert np.abs(z).sum() == pytest.approx(3.0, rel=1e-9) and mu > 0
    z_free, mu0 = prox_cost_leverage(v, c, 0.1, leverage=1e6)
    assert mu0 == 0 and np.allclose(z_free, _prox_cost_and_abs(v, c, 0.1, 0.0))


def test_closed_form_when_only_neutrality_binds():
    alpha, cov, b = _problem(30, 2)
    cfg = RiskConfig(tc=0, leverage=1e9, vol_target_monthly=1e3, **TIGHT)
    res = optimize_book(alpha, cov, None, b, cfg)
    ref = unconstrained_solution(alpha, cov, b, cfg)
    assert res.converged and not res.vol_binding and not res.leverage_binding
    assert np.allclose(res.weights, ref, atol=1e-7 * np.abs(ref).max())


def test_vol_target_scales_the_closed_form():
    alpha, cov, b = _problem(30, 2, seed=3)
    cfg = RiskConfig(tc=0, leverage=1e9, **TIGHT)
    res = optimize_book(alpha, cov, None, b, cfg)
    ref = unconstrained_solution(alpha, cov, b, cfg)
    ref *= cfg.vol_target_monthly / math.sqrt(21 * ref @ cov @ ref)
    assert res.vol_binding
    assert res.vol_month == pytest.approx(cfg.vol_target_monthly, rel=1e-8)
    assert res.vol_month <= cfg.vol_target_monthly * (1 + 1e-12)
    assert np.allclose(res.weights, ref, atol=1e-6 * np.abs(ref).max())


@pytest.mark.parametrize("seed, leverage, tc, prev_scale", [
    (0, 4.0, 2e-4, 0.0),    # vol target binds
    (1, 0.8, 2e-4, 0.0),    # leverage binds
    (2, 4.0, 5e-4, 0.05),   # costs with a previous book
    (3, 1.0, 1e-4, 0.1),
])
def test_matches_slsqp(seed, leverage, tc, prev_scale):
    alpha, cov, b = _problem(8, 2, seed)
    rng = np.random.default_rng(seed + 10)
    cfg = RiskConfig(tc=tc, leverage=leverage, **TIGHT)
    a = equality_matrix(8, b, cfg)
    w_prev = prev_scale * rng.standard_normal(8)
    w_prev -= a.T @ np.linalg.lstsq(a @ a.T, a @ w_prev, rcond=None)[0]
    res = optimize_book(alpha, cov, w_prev, b, cfg)
    ref = _slsqp(alpha, cov, w_prev, b, cfg)
    f_ref = objective_value(ref, alpha, cov, w_prev, cfg)
    assert res.converged
    assert res.objective >= f_ref - 1e-6 * abs(f_ref) - 1e-12
    assert np.allclose(res.weights, ref, atol=1e-4 * max(np.abs(ref).max(), 1e-3))


def test_constraints_hold_exactly_on_a_realistic_book():
    alpha, cov, b = _problem(150, 3, seed=5)
    cfg = RiskConfig()
    res = optimize_book(alpha, cov, None, b, cfg)
    w = res.weights
    assert abs(w.sum()) < 1e-10
    assert np.abs(b.T @ w).max() < 1e-10
    assert np.abs(w).sum() <= cfg.leverage * (1 + 1e-12)
    assert math.sqrt(21 * w @ cov @ w) <= cfg.vol_target_monthly * (1 + 1e-12)


def test_costs_create_a_no_trade_region():
    alpha, cov, b = _problem(40, 2, seed=6)
    cfg = RiskConfig(tc=2e-4)
    first = optimize_book(alpha, cov, None, b, cfg)
    again = optimize_book(alpha, cov, first.weights, b, cfg)  # same inputs, already optimal
    # Only solver dust (~1e-7 per name at the default tolerance) is traded.
    assert np.abs(again.weights - first.weights).sum() < 1e-5 * np.abs(first.weights).sum()
    tiny = optimize_book(alpha * 1e-3, cov, first.weights, b, RiskConfig(tc=1e-2))
    assert np.allclose(tiny.weights, first.weights, atol=1e-6)


def test_neutrality_switches():
    alpha, cov, b = _problem(20, 2, seed=7)
    w = optimize_book(alpha, cov, None, b, RiskConfig(dollar_neutral=False, factor_neutral=False)).weights
    assert abs(w.sum()) > 1e-4
    assert equality_matrix(20, b, RiskConfig(factor_neutral=False)).shape == (1, 20)
    assert equality_matrix(20, None, RiskConfig()).shape == (1, 20)


def test_input_validation():
    alpha, cov, b = _problem(5, 1)
    with pytest.raises(ValueError):
        optimize_book(alpha[:4], cov, None, b)
    with pytest.raises(ValueError):
        optimize_book(alpha, -np.eye(5), None, None)
    with pytest.raises(ValueError):
        RiskConfig(leverage=0)

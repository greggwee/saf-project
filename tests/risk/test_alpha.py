"""saf.risk.alpha: IC OU process (writeup Table 1), AR(1) error, scores with a target IC."""
import math

import numpy as np
import pytest

from saf.risk.alpha import (ErrorProcess, ICProcess, dispersion_forecast, expected_residual_return,
                            luck_sd, realized_ic, remove_luck, simulate_scores, simulated_alpha)


@pytest.mark.parametrize("half_life, theta, decay, sigma, shock", [
    (5, 0.1386, 0.8706, 0.0126, 0.0118),
    (10, 0.0693, 0.9330, 0.0089, 0.0086),
    (15, 0.0462, 0.9548, 0.0073, 0.0071),
])
def test_ou_fit_reproduces_writeup_table_1(half_life, theta, decay, sigma, shock):
    p = ICProcess.from_interval(-0.04, 0.08, half_life)
    assert p.mu == pytest.approx(0.02)
    assert p.s == pytest.approx(0.024)
    assert p.theta == pytest.approx(theta, abs=5e-5)
    assert p.decay == pytest.approx(decay, abs=5e-5)
    assert p.sigma == pytest.approx(sigma, abs=5e-5)
    assert p.shock_sd == pytest.approx(shock, abs=5e-5)
    assert p.half_life == pytest.approx(half_life)


def test_ou_path_has_the_stationary_moments_and_persistence():
    p = ICProcess.from_interval(-0.04, 0.08, 10)
    x = p.simulate(400_000, np.random.default_rng(0))
    assert x.mean() == pytest.approx(p.mu, abs=2e-3)
    assert x.std() == pytest.approx(p.s, rel=0.03)
    lag1 = np.corrcoef(x[:-1], x[1:])[0, 1]
    assert lag1 == pytest.approx(p.decay, abs=5e-3)


def test_ou_path_starts_at_ic0_and_is_clipped():
    p = ICProcess(mu=0.5, s=0.5, theta=0.01)
    x = p.simulate(2000, np.random.default_rng(1), ic0=0.3)
    assert x[0] == pytest.approx(0.3)
    assert np.abs(x).max() <= 0.99


def test_remove_luck():
    n, mu = 500, 0.02
    s_obs = math.sqrt(0.024**2 + (1 - mu**2) / n)
    assert remove_luck(s_obs, mu, n) == pytest.approx(0.024)
    with pytest.raises(ValueError):
        remove_luck(0.01, mu, n)
    assert luck_sd(0.02, 500) == pytest.approx(0.0447, abs=1e-4)


def test_error_process_is_standardized_and_persistent():
    rng = np.random.default_rng(2)
    e = ErrorProcess(500, rng, phi=0.9)
    xs = np.array([e.step() for _ in range(300)])
    assert np.allclose(xs.mean(axis=1), 0, atol=1e-12)
    assert np.allclose(xs.std(axis=1), 1, atol=1e-12)
    lag1 = np.mean([np.corrcoef(xs[t], xs[t + 1])[0, 1] for t in range(299)])
    assert lag1 == pytest.approx(0.9, abs=0.02)


def test_error_factor_component_shares_variance():
    rng = np.random.default_rng(3)
    e = ErrorProcess(400, rng, phi=0.5, n_factors=2, factor_share=0.6)
    raws = []
    for _ in range(2000):
        e.step()
        raws.append(e.raw)
    raws = np.array(raws)
    # The share of the raw cross-sectional variance explained by the factor loadings is ~psi.
    fit = np.linalg.lstsq(e.gamma, raws.T, rcond=None)[0]
    explained = ((e.gamma @ fit) ** 2).sum() / (raws.T ** 2).sum()
    assert explained == pytest.approx(0.6, abs=0.05)
    with pytest.raises(ValueError):
        ErrorProcess(10, rng, n_factors=0, factor_share=0.2)


def test_scores_have_target_ic_in_expectation_and_unit_variance():
    rng = np.random.default_rng(4)
    ic, n = 0.05, 500
    ics = []
    for _ in range(3000):
        a = rng.standard_normal(n) * 0.02 + 0.001
        z = simulate_scores(a, ic, (lambda x: (x - x.mean()) / x.std())(rng.standard_normal(n)))
        ics.append(realized_ic(z, a))
    assert np.mean(ics) == pytest.approx(ic, abs=0.003)
    assert np.std(ics) == pytest.approx(luck_sd(ic, n), rel=0.1)
    assert z.var() == pytest.approx(1, abs=0.15)


def test_orthogonalized_scores_hit_the_ic_exactly():
    rng = np.random.default_rng(5)
    for ic in (-0.03, 0.0, 0.02, 0.4):
        a = rng.standard_normal(300)
        eta = rng.standard_normal(300)
        z = simulate_scores(a, ic, (eta - eta.mean()) / eta.std(), orthogonalize=True)
        assert realized_ic(z, a) == pytest.approx(ic, abs=1e-12)
        assert z.std() == pytest.approx(1, abs=1e-12)


def test_alpha_scaling():
    z = np.array([-1.0, 0.0, 1.0])
    assert np.allclose(simulated_alpha(z, 0.02, 0.001), [-0.019, 0.001, 0.021])
    assert np.allclose(expected_residual_return(z, 0.02, 0.015), [-3e-4, 0, 3e-4])


def test_dispersion_forecast():
    r = np.tile(np.array([[-0.01, 0.01]]), (50, 1))
    assert dispersion_forecast(r) == pytest.approx(0.01)
    r2 = np.vstack([r, np.tile([[-0.02, 0.02]], (200, 1))])
    assert dispersion_forecast(r2, half_life=5) == pytest.approx(0.02, rel=1e-6)

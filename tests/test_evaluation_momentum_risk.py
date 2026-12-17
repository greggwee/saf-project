"""Momentum information dates and constrained covariance-driven portfolio tilts."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.momentum_risk import momentum_scores, solve_momentum_tracking


@pytest.fixture
def daily():
    dates = pd.bdate_range("2019-01-01", "2021-12-31")
    return pd.DataFrame(
        np.tile([0.0001, 0.0002, 0.0002, -0.0001], (len(dates), 1)),
        index=dates,
        columns=["A", "B", "C", "D"],
    )


def test_momentum_skips_origin_month_and_never_uses_future(daily):
    asof = pd.Period("2020-12", "M")
    original = momentum_scores(daily, asof, ["A", "B", "C", "D"])
    changed = daily.copy()
    changed.loc[changed.index >= "2020-12-01", "A"] = 0.4
    changed.loc[changed.index >= "2021-01-01", "B"] = np.nan
    np.testing.assert_array_equal(original, momentum_scores(changed, asof, list(daily)))
    np.testing.assert_allclose(original, [-1 / 3, 2 / 3, 2 / 3, -1])
    assert original.sum() == pytest.approx(0)


def test_momentum_compounds_the_eleven_required_calendar_months(daily):
    asof = pd.Period("2020-12", "M")
    selected = (daily.index.to_period("M") >= "2020-01") & (daily.index.to_period("M") <= "2020-11")
    daily.loc[selected, "A"] = 0
    daily.loc[pd.Timestamp("2020-01-02"), "A"] = 1
    daily.loc[pd.Timestamp("2020-11-30"), "A"] = -0.75
    # Multiplicative return is -50%; adding returns would incorrectly rank A first.
    scores = momentum_scores(daily, asof, list(daily))
    assert scores[0] == -1


def test_momentum_equal_returns_are_deterministic_zero_scores(daily):
    daily.loc[:, :] = 0
    a = momentum_scores(daily, pd.Period("2020-12", "M"), ["D", "A", "C", "B"])
    np.testing.assert_array_equal(a, np.zeros(4))


def test_missing_momentum_month_or_asset_history_raises(daily):
    asof = pd.Period("2020-12", "M")
    incomplete = daily.loc[daily.index.to_period("M") != "2020-06"]
    with pytest.raises(ValueError, match="eleven consecutive"):
        momentum_scores(incomplete, asof, list(daily))
    daily.loc[pd.Timestamp("2020-06-01"), "A"] = np.nan
    with pytest.raises(ValueError, match="finite, complete"):
        momentum_scores(daily, asof, list(daily))


def test_momentum_does_not_require_unselected_asset_history(daily):
    daily.loc[:, "D"] = np.nan
    result = momentum_scores(daily, pd.Period("2020-12", "M"), ["A", "B", "C"])
    np.testing.assert_allclose(result, [-1, 0.5, 0.5])


def test_tracking_tilt_matches_two_asset_analytic_solution():
    cov = np.diag([0.04, 0.04])
    budget = 0.05
    weights = solve_momentum_tracking(cov, np.array([1.0, -1.0]), 1, budget)
    tilt = budget / np.sqrt(0.08)
    np.testing.assert_allclose(weights, [0.5 + tilt, 0.5 - tilt], atol=1e-7)


def test_tracking_tilt_cap_and_budget_are_enforced():
    cov = np.diag([0.04, 0.09, 0.16, 0.25])
    scores = np.array([1.0, -1.0, 0.3, -0.3])
    weights = solve_momentum_tracking(cov, scores, max_weight=0.4, tracking_budget=0.05)
    assert weights.sum() == pytest.approx(1)
    assert weights.min() >= 0
    assert weights.max() <= 0.4 + 1e-8
    active = weights - 0.25
    assert active @ cov @ active <= 0.05**2 + 1e-9
    assert scores @ weights > 0


def test_zero_budget_or_equal_scores_or_binding_caps_return_equal_weight():
    cov = np.eye(5) * 0.04
    for kwargs in [
        {"scores": np.arange(5), "tracking_budget": 0},
        {"scores": np.ones(5)},
        {"scores": np.arange(5), "max_weight": 0.2},
    ]:
        np.testing.assert_array_equal(solve_momentum_tracking(cov, **kwargs), np.full(5, 0.2))


def test_common_alpha_is_identical_when_only_covariance_changes(daily):
    scores = momentum_scores(daily, pd.Period("2020-12", "M"), list(daily))
    original = scores.copy()
    low_risk = solve_momentum_tracking(np.eye(4) * 0.04, scores, max_weight=0.5)
    high_risk = solve_momentum_tracking(np.eye(4) * 0.16, scores, max_weight=0.5)
    np.testing.assert_array_equal(scores, original)
    assert np.linalg.norm(low_risk - 0.25) > np.linalg.norm(high_risk - 0.25)


def test_covariance_and_tracking_budget_scale_in_the_same_units():
    cov = np.diag([0.04, 0.09, 0.16, 0.25])
    scores = np.array([1.0, -1.0, 0.3, -0.3])
    original = solve_momentum_tracking(cov, scores, 0.5, 0.05)
    scaled = solve_momentum_tracking(cov * 100, scores, 0.5, 0.5)
    np.testing.assert_allclose(original, scaled, atol=1e-10)


@pytest.mark.parametrize("n", [5, 8, 20])
@pytest.mark.parametrize("budget", [0.005, 0.05, 0.20])
def test_solver_handles_tight_and_loose_risk_budgets(n, budget):
    rng = np.random.default_rng(913 + n)
    loadings = rng.normal(size=(n, n))
    cov = loadings @ loadings.T
    vol = rng.uniform(0.10, 0.60, n)
    sd = np.sqrt(np.diag(cov))
    cov = cov / np.outer(sd, sd) * np.outer(vol, vol)
    scores = rng.normal(size=n)
    weights = solve_momentum_tracking(cov, scores, tracking_budget=budget)
    active = weights - 1 / n
    assert weights.sum() == pytest.approx(1)
    assert weights.min() >= 0
    assert weights.max() <= 0.25 + 1e-8
    assert active @ cov @ active <= budget**2 * (1 + 1e-6)
    assert scores @ weights >= scores.mean() - 1e-8


@pytest.mark.parametrize(
    "cov,scores,kwargs,match",
    [
        (np.array([1.0, 2.0]), np.ones(2), {}, "square covariance"),
        (np.eye(4), np.ones(3), {}, "aligned momentum"),
        (np.eye(4), np.array([0, 1, np.nan, 2]), {}, "finite and complete"),
        (np.eye(4), np.arange(4), {"max_weight": 0.2}, "infeasible"),
        (np.eye(4), np.arange(4), {"tracking_budget": -0.1}, "nonnegative"),
        (np.diag([1, 1, 1, 0]), np.arange(4), {}, "positive stock variances"),
        (np.array([[1, 2], [2, 1]]), np.arange(2), {"max_weight": 1}, "semidefinite"),
        (np.array([[1, 0.5], [0, 1]]), np.arange(2), {"max_weight": 1}, "symmetric"),
    ],
)
def test_invalid_tracking_inputs_raise(cov, scores, kwargs, match):
    with pytest.raises(ValueError, match=match):
        solve_momentum_tracking(cov, scores, **kwargs)

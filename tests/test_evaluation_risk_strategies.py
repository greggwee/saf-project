"""Economic checks for diversification and forecast-based risk sizing.

Synthetic data only. Tests distinguish risk objectives, check information timing,
and verify the independent daily-history benchmark without fitting any model.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from saf.evaluation.data import simulate_inputs
from saf.evaluation.gmv import simulate_gmv, solve_gmv
from saf.evaluation.risk_strategies import (
    build_risk_targets,
    solve_maximum_diversification,
)


@pytest.fixture(scope="module")
def observed():
    inputs = simulate_inputs(n_stocks=3, n_months=18, first_target="2006-01", seed=147)
    inputs.forecasts["model"] = inputs.forecasts.model.replace(
        {"historical": "persistence", "demo_smoothed": "corrlib"}
    )
    return inputs


def _one_month(observed):
    month = pd.Period("2006-09", "M")
    return month, observed.forecasts.loc[observed.forecasts.target_month == month].copy()


def _weights(targets):
    keys = ["strategy", "target_month", "stock"]
    return targets.sort_values(keys).set_index(keys).weight


def _diversification_ratio(weights, covariance):
    return weights @ np.sqrt(np.diag(covariance)) / np.sqrt(weights @ covariance @ weights)


def test_maximum_diversification_diagonal_solution_is_inverse_volatility():
    covariance = np.diag([0.01, 0.04, 0.09])
    expected = np.array([1 / 0.1, 1 / 0.2, 1 / 0.3])
    expected /= expected.sum()
    actual = solve_maximum_diversification(covariance, max_weight=1)
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_maximum_diversification_is_distinct_from_gmv_and_scale_invariant():
    standard_deviations = np.array([0.10, 0.20, 0.30])
    correlation = np.full((3, 3), 0.35)
    np.fill_diagonal(correlation, 1)
    covariance = correlation * np.outer(standard_deviations, standard_deviations)
    diversified = solve_maximum_diversification(covariance, max_weight=1)
    expected = 1 / standard_deviations
    expected /= expected.sum()
    np.testing.assert_allclose(diversified, expected, atol=2e-6)
    np.testing.assert_allclose(
        solve_maximum_diversification(17 * covariance, max_weight=1),
        diversified,
        atol=2e-6,
    )
    minimum_variance = solve_gmv(covariance, max_weight=1)
    assert np.linalg.norm(diversified - minimum_variance) > 0.10
    assert (
        _diversification_ratio(diversified, covariance)
        > _diversification_ratio(minimum_variance, covariance) + 0.01
    )


def test_maximum_diversification_respects_binding_position_cap():
    covariance = np.diag([0.001, 0.04, 0.09])
    weights = solve_maximum_diversification(covariance, max_weight=0.5)
    assert weights.sum() == pytest.approx(1)
    assert weights.min() >= -1e-9
    assert weights.max() <= 0.5 + 1e-7
    assert weights[0] == pytest.approx(0.5, abs=2e-6)
    assert _diversification_ratio(weights, covariance) >= _diversification_ratio(
        np.full(3, 1 / 3), covariance
    )


def test_maximum_diversification_matches_independent_direct_ratio_optimization():
    rng = np.random.default_rng(805)
    loadings = rng.normal(size=(8, 4))
    correlation = loadings @ loadings.T + 0.05 * np.eye(8)
    correlation /= np.sqrt(np.outer(np.diag(correlation), np.diag(correlation)))
    volatility = np.geomspace(0.05, 0.80, 8)
    covariance = correlation * np.outer(volatility, volatility)
    weights = solve_maximum_diversification(covariance, max_weight=0.25)

    def inverse_squared_ratio(candidate):
        return (candidate @ covariance @ candidate) / (candidate @ volatility) ** 2

    reference_values = []
    for _ in range(3):
        # Mixing a random point with equal weight makes a feasible starting point.
        random = rng.dirichlet(np.ones(8))
        initial = 0.9 * np.full(8, 1 / 8) + 0.1 * random
        direct = minimize(
            inverse_squared_ratio,
            initial,
            method="SLSQP",
            bounds=[(0, 0.25)] * 8,
            constraints={"type": "eq", "fun": lambda candidate: candidate.sum() - 1},
            options={"ftol": 1e-12, "maxiter": 2000},
        )
        assert direct.success, direct.message
        assert direct.x.sum() == pytest.approx(1)
        assert direct.x.min() >= -1e-8 and direct.x.max() <= 0.25 + 1e-8
        reference_values.append(inverse_squared_ratio(direct.x))
    assert inverse_squared_ratio(weights) <= min(reference_values) + 1e-8


@pytest.mark.parametrize(
    "covariance,max_weight",
    [
        (np.eye(3), 0.30),
        (np.array([[1.0, 2.0], [2.0, 1.0]]), 1),
        (np.array([[1.0, np.nan], [np.nan, 1.0]]), 1),
        (np.diag([0.0, 1.0]), 1),
    ],
)
def test_maximum_diversification_rejects_invalid_risk_problem(covariance, max_weight):
    with pytest.raises(ValueError):
        solve_maximum_diversification(covariance, max_weight=max_weight)


@pytest.mark.parametrize("target_vol", [0.08, 0.30])
def test_constant_correlation_basket_has_known_risk_and_cash_allocation(observed, target_vol):
    month, forecasts = _one_month(observed)
    forecasts["correlation"] = 0.5
    daily = observed.daily_returns.copy()
    past_dates = daily.index[daily.index.to_period("M") < month][-63:]
    annual_asset_volatility = 0.20
    for asset in daily:
        past = daily.loc[past_dates, asset]
        daily.loc[past_dates, asset] = (
            (past - past.mean()) / past.std(ddof=1) * annual_asset_volatility / np.sqrt(252)
        )
    targets, diagnostics = build_risk_targets(
        forecasts,
        daily,
        lookback=63,
        target_vol=target_vol,
        max_weight=0.5,
        families=("vol_target_ew",),
    )
    basket_volatility = annual_asset_volatility * np.sqrt((1 + 2 * 0.5) / 3)
    exposure = min(1.0, target_vol / basket_volatility)
    for model in ["corrlib", "persistence"]:
        positions = targets.loc[targets.strategy == f"vol_target_ew__{model}"]
        np.testing.assert_allclose(positions.weight, np.full(3, exposure / 3), atol=1e-10)
        diagnostic = diagnostics.loc[
            (diagnostics.model == model) & (diagnostics.family == "vol_target_ew")
        ].iloc[0]
        assert diagnostic.forecast_volatility == pytest.approx(basket_volatility)
        assert diagnostic.forecast_variance == pytest.approx(basket_volatility**2)
        assert diagnostic.risky_exposure == pytest.approx(exposure)
        assert diagnostic.post_trade_forecast_volatility == pytest.approx(
            exposure * basket_volatility
        )


def test_higher_forecast_correlation_reduces_fixed_basket_exposure(observed):
    _, forecasts = _one_month(observed)
    forecasts.loc[forecasts.model == "corrlib", "correlation"] = 0.70
    forecasts.loc[forecasts.model == "persistence", "correlation"] = 0.00
    targets, _ = build_risk_targets(
        forecasts,
        observed.daily_returns,
        lookback=63,
        target_vol=0.03,
        max_weight=0.5,
        families=("vol_target_ew",),
    )
    exposure = targets.groupby("strategy").weight.sum()
    assert exposure["vol_target_ew__corrlib"] < exposure["vol_target_ew__persistence"]
    assert exposure["vol_target_ew__persistence"] < 1


def test_future_returns_and_forecasts_do_not_change_earlier_targets(observed):
    cutoff = pd.Period("2006-09", "M")
    original, _ = build_risk_targets(
        observed.forecasts, observed.daily_returns, lookback=63, max_weight=0.5
    )
    changed_daily = observed.daily_returns.copy()
    future = changed_daily.index.to_period("M") >= cutoff
    changed_daily.loc[future, changed_daily.columns[0]] *= 4
    changed_forecasts = observed.forecasts.copy()
    changed_forecasts.loc[changed_forecasts.target_month > cutoff, "correlation"] = 0.80
    changed, _ = build_risk_targets(changed_forecasts, changed_daily, lookback=63, max_weight=0.5)
    pd.testing.assert_series_equal(
        _weights(original.loc[original.target_month <= cutoff]),
        _weights(changed.loc[changed.target_month <= cutoff]),
        atol=1e-10,
        rtol=1e-10,
    )
    assert (original.execution_date > original.signal_date).all()
    assert not original.is_oracle.any()


def test_daily_history_benchmark_uses_exact_past_window_not_supplied_correlations(observed):
    month, forecasts = _one_month(observed)
    targets, diagnostics = build_risk_targets(
        forecasts,
        observed.daily_returns,
        lookback=63,
        target_vol=0.03,
        max_weight=0.5,
        families=("vol_target_ew",),
    )
    # The variance of the daily equal-weight return is an independent identity.
    past = observed.daily_returns.loc[observed.daily_returns.index.to_period("M") < month].tail(63)
    expected_volatility = past.mean(axis=1).std(ddof=1) * np.sqrt(252)
    expected_exposure = min(1.0, 0.03 / expected_volatility)
    baseline = targets.loc[targets.strategy == "vol_target_ew__daily_historical"]
    np.testing.assert_allclose(baseline.weight, np.full(3, expected_exposure / 3), atol=1e-10)
    baseline_diagnostic = diagnostics.loc[diagnostics.model == "daily_historical"].iloc[0]
    assert baseline_diagnostic.forecast_volatility == pytest.approx(expected_volatility)
    changed = forecasts.copy()
    changed["correlation"] = 0.85
    altered, _ = build_risk_targets(
        changed,
        observed.daily_returns,
        lookback=63,
        target_vol=0.03,
        max_weight=0.5,
        families=("vol_target_ew",),
    )
    pd.testing.assert_series_equal(
        _weights(baseline),
        _weights(altered.loc[altered.strategy == "vol_target_ew__daily_historical"]),
        atol=1e-10,
        rtol=1e-10,
    )


def test_risk_targets_remain_identified_when_input_order_changes(observed):
    _, forecasts = _one_month(observed)
    original, _ = build_risk_targets(forecasts, observed.daily_returns, lookback=63, max_weight=0.5)
    shuffled, _ = build_risk_targets(
        forecasts.sample(frac=1, random_state=7),
        observed.daily_returns.loc[:, observed.daily_returns.columns[::-1]],
        lookback=63,
        max_weight=0.5,
    )
    pd.testing.assert_series_equal(_weights(original), _weights(shuffled), atol=1e-10, rtol=1e-10)


def test_all_risk_families_run_in_existing_self_financing_ledger(observed):
    forecasts = observed.forecasts.loc[observed.forecasts.target_month <= pd.Period("2006-03", "M")]
    targets, diagnostics = build_risk_targets(
        forecasts, observed.daily_returns, lookback=63, max_weight=0.5
    )
    expected = {"equal_weight"} | {
        f"{family}__{model}"
        for family in ["vol_target_ew", "max_diversification", "gmv"]
        for model in ["corrlib", "persistence", "daily_historical"]
    }
    assert set(targets.strategy) == expected
    assert not diagnostics.duplicated(["target_month", "model", "family"]).any()
    exposures = targets.groupby(["target_month", "strategy"]).weight.sum()
    assert exposures.between(0, 1 + 1e-8).all()
    optimized = targets.strategy.str.startswith(("gmv__", "max_diversification__"))
    np.testing.assert_allclose(
        targets.loc[optimized].groupby(["target_month", "strategy"]).weight.sum(), 1, atol=1e-8
    )
    assert targets.loc[optimized, "weight"].between(-1e-9, 0.5 + 1e-8).all()
    daily = simulate_gmv(targets, observed.daily_returns, observed.market_returns, cost_bps=5)
    assert set(daily.strategy) == expected
    assert daily.net_nav.gt(0).all()
    assert not daily.is_oracle.any()
    assert (daily.fee_paid >= 0).all()


def test_incomplete_pair_matrix_is_not_filled_with_historical_returns(observed):
    _, forecasts = _one_month(observed)
    with pytest.raises(ValueError):
        build_risk_targets(forecasts.iloc[1:], observed.daily_returns, lookback=63, max_weight=0.5)


def test_missing_past_history_cannot_be_replaced_with_future_returns(observed):
    month, forecasts = _one_month(observed)
    daily = observed.daily_returns
    past = daily.loc[daily.index.to_period("M") < month].tail(62)
    future = daily.loc[daily.index.to_period("M") >= month]
    with pytest.raises(ValueError):
        build_risk_targets(forecasts, pd.concat([past, future]), lookback=63, max_weight=0.5)

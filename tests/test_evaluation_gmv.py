"""Economic invariants: self-financing fees, timing, missing data and causal weights."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.data import simulate_inputs
from saf.evaluation.gmv import (
    build_gmv_targets,
    rebalance_values,
    simulate_gmv,
    solve_gmv,
)
from saf.evaluation.premium import build_monthly_dataset, expanding_window_predictions
from saf.evaluation.suite import EvaluationConfig, run_evaluation


def test_diagonal_covariance_and_weight_cap():
    np.testing.assert_allclose(solve_gmv(np.diag([1.0, 4.0]), 1), [0.8, 0.2], atol=1e-7)
    np.testing.assert_allclose(solve_gmv(np.diag([1.0, 4.0]), 0.6), [0.6, 0.4], atol=1e-7)
    with pytest.raises(ValueError, match="infeasible"):
        solve_gmv(np.eye(2), 0.4)


@pytest.mark.parametrize(
    "values,cash,weights",
    [([0.0, 0.0], 1.0, [0.6, 0.4]), ([0.7, 0.2], 0.1, [0.1, 0.3]), ([0.5, 0.5], 0.0, [0.5, 0.5])],
)
def test_fees_and_post_trade_weights(values, cash, weights):
    new, left, fee, turnover = rebalance_values(np.array(values), cash, np.array(weights), 0.01)
    before = sum(values) + cash
    assert new.sum() + left + fee == pytest.approx(before)
    np.testing.assert_allclose(new / (new.sum() + left), weights, atol=1e-12)
    assert fee == pytest.approx(0.01 * np.abs(new - values).sum())
    assert turnover == pytest.approx(np.abs(new - values).sum() / before)


@pytest.fixture(scope="module")
def inputs():
    return simulate_inputs(n_stocks=5, n_months=72, first_target="2006-01", seed=71)


def test_future_changes_do_not_change_causal_gmv_weights(inputs):
    f = inputs.forecasts.loc[inputs.forecasts.target_month == pd.Period("2009-01", "M")]
    original, _ = build_gmv_targets(f, inputs.daily_returns, {}, lookback=60, max_weight=0.5)
    changed = inputs.daily_returns.copy()
    changed.loc[changed.index >= "2009-01-01", changed.columns[0]] *= 4
    altered, _ = build_gmv_targets(f, changed, {}, lookback=60, max_weight=0.5)
    causal = ~original.is_oracle
    np.testing.assert_allclose(
        original.loc[causal, "weight"], altered.loc[causal, "weight"], atol=1e-12
    )
    # Full-covariance oracle has the smallest chosen future-risk objective under common constraints.
    risks = original.groupby("strategy").realized_variance.first()
    assert risks.oracle_full_cov <= risks.drop("oracle_full_cov").min() + 1e-8
    assert (original.execution_date > original.signal_date).all()


def test_execution_return_not_earned_and_missing_returns_raise():
    dates = pd.bdate_range("2020-01-01", periods=3)
    returns = pd.DataFrame({"A": [0.8, 0.1, -0.2], "B": [0.0, 0.0, 0.0]}, index=dates)
    targets = pd.DataFrame(
        {
            "strategy": ["test", "test"],
            "stock": ["A", "B"],
            "target_month": pd.Period("2020-01", "M"),
            "execution_date": dates[0],
            "weight": [0.5, 0.5],
        }
    )
    market = pd.DataFrame({"target_month": ["2020-01"], "risk_free_return": [0.0]})
    ledger = simulate_gmv(targets, returns, market, cost_bps=0)
    assert ledger.net_return.iloc[0] == pytest.approx(0)
    assert ledger.net_nav.iloc[-1] == pytest.approx(0.5 * 1.1 * 0.8 + 0.5)
    broken = returns.copy()
    broken.loc[dates[1], "A"] = np.nan
    with pytest.raises(ValueError, match="held-stock"):
        simulate_gmv(targets, broken, market)


def test_future_outcomes_do_not_change_earlier_premium_predictions(inputs):
    monthly = build_monthly_dataset(inputs.forecasts, inputs.market_caps, inputs.market_returns)
    original = expanding_window_predictions(monthly, 2009, 24)
    altered = monthly.copy()
    altered.loc[altered.target_month >= pd.Period("2009-01", "M"), "market_excess_return"] += 5
    changed = expanding_window_predictions(altered, 2009, 24)
    first = original.target_month == pd.Period("2009-01", "M")
    np.testing.assert_allclose(
        original.loc[first, "predicted_excess_return"],
        changed.loc[first, "predicted_excess_return"],
    )
    assert (original.fit_through_month <= original.asof_month).all()


def test_all_four_evaluations_and_input_snapshots(inputs, tmp_path):
    cfg = EvaluationConfig(
        first_test_year=2009,
        min_train_months=24,
        variance_lookback=60,
        max_stock_weight=0.5,
        bootstrap_repetitions=100,
    )
    tables = run_evaluation(inputs, tmp_path / "run", cfg)
    assert {"accuracy_summary", "premium_scores", "market_summary", "gmv_summary"} <= tables.keys()
    assert set(tables["accuracy_summary"].n_months) == {36}
    assert set(tables["market_summary"].n_months) == {36}
    assert set(tables["gmv_summary"].n_months) == {36}
    assert {"oracle_correlation", "oracle_full_cov"} <= set(tables["gmv_summary"].strategy)
    assert (tmp_path / "run" / "manifest.json").exists()
    assert (tmp_path / "run" / "inputs" / "pair_forecasts.csv").exists()
    weights = tables["gmv_targets"]
    assert weights.weight.between(0, 0.5 + 1e-8).all()
    np.testing.assert_allclose(weights.groupby(["strategy", "target_month"]).weight.sum(), 1)


def test_incomplete_forecast_matrix_is_rejected(inputs):
    f = inputs.forecasts.loc[inputs.forecasts.target_month == pd.Period("2009-01", "M")]
    with pytest.raises(ValueError, match="complete correlation matrix"):
        build_gmv_targets(f.iloc[1:], inputs.daily_returns, {}, lookback=60, max_weight=0.5)


def test_unaligned_market_calendar_is_rejected(inputs, tmp_path):
    broken = replace(
        inputs, market_prices=inputs.market_prices.drop(inputs.market_prices.index[-2])
    )
    with pytest.raises(ValueError, match="calendars differ"):
        run_evaluation(
            broken,
            tmp_path / "broken",
            EvaluationConfig(
                first_test_year=2009,
                min_train_months=24,
                variance_lookback=60,
                max_stock_weight=0.5,
                bootstrap_repetitions=100,
            ),
        )

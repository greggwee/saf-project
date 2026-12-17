import unittest

import numpy as np
import pandas as pd

from saf.evaluation.timing import (
    build_decisions,
    rebalance_long_cash,
    simulate_portfolios,
)


class RebalancingTests(unittest.TestCase):
    def test_buy_is_self_financing_after_fees(self):
        asset, cash, fee, _turnover = rebalance_long_cash(0, 1, 0.6, 0.01)
        self.assertAlmostEqual(asset + cash + fee, 1)
        self.assertAlmostEqual(asset / (asset + cash), 0.6)
        self.assertAlmostEqual(fee, 0.01 * asset)

    def test_sell_is_self_financing_after_fees(self):
        asset, cash, fee, _turnover = rebalance_long_cash(0.8, 0.2, 0.3, 0.01)
        self.assertAlmostEqual(asset + cash + fee, 1)
        self.assertAlmostEqual(asset / (asset + cash), 0.3)
        self.assertAlmostEqual(fee, 0.01 * (0.8 - asset))


class DecisionTests(unittest.TestCase):
    def setUp(self):
        dates = pd.bdate_range("2019-11-01", "2020-03-31")
        rng = np.random.default_rng(15)
        self.prices = pd.Series(
            100 * np.cumprod(1 + rng.normal(0, 0.01, len(dates))), index=dates, name="SPY"
        )
        self.forecasts = pd.DataFrame(
            {
                "asof_month": ["2019-12", "2020-01", "2020-02"],
                "target_month": ["2020-01", "2020-02", "2020-03"],
                "fit_through_month": ["2019-12"] * 3,
                "predictor": ["historical_ew"] * 3,
                "predicted_excess_return": [0.001, -0.001, 0.002],
                "historical_mean_forecast": [0.0005] * 3,
            }
        )

    def test_future_prices_do_not_change_an_earlier_allocation(self):
        original = build_decisions(self.forecasts, self.prices, variance_lookback=20)
        changed = self.prices.copy()
        changed.loc[changed.index >= "2020-01-01"] *= 5
        altered = build_decisions(self.forecasts, changed, variance_lookback=20)
        first = original.target_month == pd.Period("2020-01", freq="M")
        np.testing.assert_allclose(
            original.loc[first, "target_spy_weight"], altered.loc[first, "target_spy_weight"]
        )
        self.assertTrue((original.execution_date > original.signal_date).all())

    def test_sign_rule_and_bounds(self):
        decisions = build_decisions(self.forecasts, self.prices, variance_lookback=20, rule="sign")
        model = decisions[decisions.strategy == "historical_ew"]
        self.assertEqual(model.target_spy_weight.tolist(), [1, 0, 1])
        self.assertTrue(decisions.target_spy_weight.between(0, 1).all())

    def test_new_holding_does_not_earn_the_execution_days_return(self):
        forecasts = self.forecasts.iloc[:1].copy()
        forecasts.predicted_excess_return = 1
        decisions = build_decisions(forecasts, self.prices, variance_lookback=20, rule="sign")
        market = pd.DataFrame({"target_month": ["2020-01"], "risk_free_return": [0.0]})
        result = simulate_portfolios(decisions, self.prices, market, cost_bps=0)
        holding = result[result.strategy == "buy_and_hold"].reset_index(drop=True)
        self.assertAlmostEqual(holding.iloc[0].net_return, 0)
        dates = self.prices.index[
            self.prices.index.to_period("M") == pd.Period("2020-01", freq="M")
        ]
        self.assertAlmostEqual(
            holding.iloc[1].net_return, self.prices.loc[dates[1]] / self.prices.loc[dates[0]] - 1
        )

    def test_buy_and_hold_matches_price_ratio_after_entry_cost(self):
        forecasts = self.forecasts.iloc[:1].copy()
        decisions = build_decisions(forecasts, self.prices, variance_lookback=20)
        market = pd.DataFrame({"target_month": ["2020-01"], "risk_free_return": [0.0]})
        result = simulate_portfolios(decisions, self.prices, market, cost_bps=5)
        holding = result[result.strategy == "buy_and_hold"]
        dates = self.prices.index[
            self.prices.index.to_period("M") == pd.Period("2020-01", freq="M")
        ]
        expected = self.prices.loc[dates[-1]] / self.prices.loc[dates[0]] / 1.0005
        self.assertAlmostEqual(holding.net_nav.iloc[-1], expected)
        self.assertEqual((holding.fee_paid > 1e-12).sum(), 1)

    def test_cash_accrues_the_monthly_risk_free_return(self):
        forecasts = self.forecasts.iloc[:1].copy()
        decisions = build_decisions(forecasts, self.prices, variance_lookback=20)
        market = pd.DataFrame({"target_month": ["2020-01"], "risk_free_return": [0.003]})
        result = simulate_portfolios(decisions, self.prices, market)
        self.assertAlmostEqual(result[result.strategy == "cash"].net_nav.iloc[-1], 1.003)

    def test_identical_supplied_forecasts_produce_identical_portfolios(self):
        supplied = self.forecasts.assign(predictor="supplied")
        forecasts = pd.concat([self.forecasts, supplied], ignore_index=True)
        decisions = build_decisions(forecasts, self.prices, variance_lookback=20)
        market = pd.DataFrame(
            {
                "target_month": ["2020-01", "2020-02", "2020-03"],
                "risk_free_return": [0.001, 0.001, 0.001],
            }
        )
        result = simulate_portfolios(decisions, self.prices, market)
        original = result[result.strategy == "historical_ew"].net_nav
        substituted = result[result.strategy == "supplied"].net_nav
        np.testing.assert_allclose(original, substituted)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
import pandas as pd

from saf.evaluation.accuracy import (
    accuracy_bootstrap_with_availability,
    block_bootstrap_comparison,
    compare_correlation_forecasts,
    make_demo_forecasts,
    realized_from_daily_returns,
    simulate_correlation_data,
)


class AccuracyTests(unittest.TestCase):
    def setUp(self):
        self.realized = pd.DataFrame(
            {
                "target_month": ["2020-02"] * 3 + ["2020-03"] * 3,
                "stock_i": ["A", "A", "B"] * 2,
                "stock_j": ["B", "C", "C"] * 2,
                "realized_correlation": [0.1, 0.2, 0.3] * 2,
            }
        )
        history = self.realized.drop(columns="realized_correlation").copy()
        history["asof_month"] = ["2020-01"] * 3 + ["2020-02"] * 3
        history["model"] = "historical"
        history["correlation"] = [0.3, 0, 0.4, 0.1, 0.4, 0.5]
        demo = history.assign(model="demo", correlation=[0.1, 0.1, 0.4, 0.3, 0.2, 0.4])
        self.forecasts = pd.concat([history, demo], ignore_index=True)

    def test_hand_calculated_errors_and_relative_mse(self):
        _, monthly, metrics, _ = compare_correlation_forecasts(self.forecasts, self.realized)
        metrics = metrics.set_index("model")
        self.assertAlmostEqual(metrics.loc["historical", "mse"], 0.17 / 6)
        self.assertAlmostEqual(metrics.loc["historical", "mae"], 0.15)
        self.assertAlmostEqual(metrics.loc["historical", "bias"], 0.5 / 6)
        self.assertAlmostEqual(metrics.loc["demo", "mse"], 0.07 / 6)
        self.assertAlmostEqual(metrics.loc["demo", "oos_r2_vs_benchmark"], 1 - 0.07 / 0.17)
        self.assertEqual(metrics.loc["demo", "n_pair_months"], 6)
        self.assertEqual(len(monthly), 4)

    def test_missing_future_outcome_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no realized correlation"):
            compare_correlation_forecasts(self.forecasts, self.realized.iloc[:-1])

    def test_same_month_information_is_not_a_next_month_forecast(self):
        forecasts = self.forecasts.copy()
        forecasts["asof_month"] = forecasts.target_month
        with self.assertRaisesRegex(ValueError, "one month after"):
            compare_correlation_forecasts(forecasts, self.realized)

    def test_reversed_duplicate_realizations_are_rejected(self):
        duplicate = self.realized.iloc[[0]].assign(stock_i="B", stock_j="A")
        with self.assertRaisesRegex(ValueError, "Duplicate realized"):
            compare_correlation_forecasts(self.forecasts, pd.concat([self.realized, duplicate]))

    def test_identical_supplied_forecasts_have_zero_loss_difference(self):
        baseline = self.forecasts[self.forecasts.model == "historical"]
        forecasts = pd.concat([baseline, baseline.assign(model="provided")], ignore_index=True)
        _, monthly, _metrics, _ = compare_correlation_forecasts(forecasts, self.realized)
        comparison = block_bootstrap_comparison(monthly, block_length=1, repetitions=100)
        self.assertEqual(comparison.iloc[0].mean_mse_difference, 0)
        self.assertEqual(comparison.iloc[0].ci_95_low, 0)
        self.assertEqual(comparison.iloc[0].ci_95_high, 0)

    def test_reordered_input_rows_give_the_same_scores(self):
        first = compare_correlation_forecasts(self.forecasts, self.realized)[2]
        second = compare_correlation_forecasts(
            self.forecasts.sample(frac=1, random_state=7),
            self.realized.sample(frac=1, random_state=8),
        )[2]
        pd.testing.assert_frame_equal(first, second)

    def test_block_interval_for_a_constant_monthly_loss_difference(self):
        months = pd.period_range("2020-01", periods=24, freq="M")
        monthly = pd.DataFrame(
            {
                "target_month": list(months) * 2,
                "model": ["historical"] * 24 + ["demo"] * 24,
                "mse": [0.5] * 24 + [0.25] * 24,
            }
        )
        result = block_bootstrap_comparison(monthly, block_length=6, repetitions=100).iloc[0]
        self.assertEqual(result.n_months, 24)
        self.assertAlmostEqual(result.mean_mse_difference, -0.25)
        self.assertAlmostEqual(result.ci_95_low, -0.25)
        self.assertAlmostEqual(result.ci_95_high, -0.25)

    def test_nullable_months_do_not_compress_the_inference_calendar(self):
        realized = self.realized.copy()
        realized.loc[realized.target_month == "2020-03", "realized_correlation"] = np.nan
        evaluated, monthly, metrics, _ = compare_correlation_forecasts(self.forecasts, realized)
        self.assertEqual(len(evaluated), len(self.forecasts))
        self.assertEqual(set(metrics.n_months), {1})
        inference = accuracy_bootstrap_with_availability(monthly, block_length=1, repetitions=100)
        self.assertTrue(inference["loss_difference_intervals"].empty)
        row = inference["accuracy_inference_availability"].iloc[0]
        self.assertEqual(row.status, "unavailable_missing_label_months")
        self.assertEqual(row.unscored_months, "2020-03")
        self.assertEqual(row.calendar_months_dropped, 0)
        with self.assertRaisesRegex(ValueError, "complete matched monthly scores"):
            block_bootstrap_comparison(monthly, block_length=1, repetitions=100)

    def test_available_bootstrap_keeps_original_complete_label_numbers(self):
        monthly = compare_correlation_forecasts(self.forecasts, self.realized)[1]
        old = block_bootstrap_comparison(monthly, block_length=1, repetitions=100)
        new = accuracy_bootstrap_with_availability(monthly, block_length=1, repetitions=100)
        pd.testing.assert_frame_equal(new["loss_difference_intervals"], old)
        self.assertEqual(new["accuracy_inference_availability"].iloc[0].status, "available")

    def test_partial_model_score_availability_is_an_error(self):
        monthly = compare_correlation_forecasts(self.forecasts, self.realized)[1]
        monthly.loc[0, "mse"] = np.nan
        with self.assertRaisesRegex(ValueError, "same monthly label availability"):
            accuracy_bootstrap_with_availability(monthly, block_length=1, repetitions=100)

    def test_interior_unlabelled_month_is_not_resampled_as_adjacent_history(self):
        months = pd.period_range("2020-01", periods=24, freq="M")
        monthly = pd.DataFrame({
            "target_month": list(months) * 2,
            "model": ["historical"] * 24 + ["demo"] * 24,
            "mse": [0.5] * 24 + [0.25] * 24,
        })
        monthly.loc[monthly.target_month == pd.Period("2020-09"), "mse"] = np.nan
        result = accuracy_bootstrap_with_availability(monthly, block_length=6, repetitions=100)
        self.assertTrue(result["loss_difference_intervals"].empty)
        row = result["accuracy_inference_availability"].iloc[0]
        self.assertEqual(row.n_forecast_months, 24)
        self.assertEqual(row.n_scored_months, 23)
        self.assertEqual(row.unscored_months, "2020-09")


class SimulationTimingTests(unittest.TestCase):
    def test_future_realizations_do_not_change_earlier_forecasts(self):
        _, realized = simulate_correlation_data(n_stocks=4, n_months=24, seed=4)
        original = make_demo_forecasts(realized, "2006-01", 24)
        cutoff = pd.Period("2006-06", freq="M")
        altered_realized = realized.copy()
        future = altered_realized.target_month >= cutoff
        altered_realized.loc[future, "realized_correlation"] *= -1
        altered = make_demo_forecasts(altered_realized, "2006-01", 24)
        keys = ["model", "target_month", "stock_i", "stock_j"]
        before = original[original.target_month <= cutoff].sort_values(keys).reset_index(drop=True)
        after = altered[altered.target_month <= cutoff].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(before, after)

    def test_monthly_realized_estimate_matches_observed_returns(self):
        dates = pd.bdate_range("2020-02-01", "2020-02-28")
        rng = np.random.default_rng(5)
        daily = pd.DataFrame(rng.normal(size=(len(dates), 3)), index=dates, columns=["A", "B", "C"])
        realized = realized_from_daily_returns(daily)
        row = realized[(realized.stock_i == "A") & (realized.stock_j == "B")].iloc[0]
        self.assertAlmostEqual(row.realized_correlation, np.corrcoef(daily.A, daily.B)[0, 1])
        self.assertEqual(row.n_observations, 20)


if __name__ == "__main__":
    unittest.main()

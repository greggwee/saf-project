"""Monthly compounding, factor recovery and retrospective active attribution."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.strategy_attribution import factor_attribution

FAMILY = "max_diversification"


@pytest.fixture
def factor_ledgers():
    rng = np.random.default_rng(710)
    months = pd.period_range("2000-01", periods=48, freq="M")
    shocks = rng.normal(0, [0.04, 0.025, 0.025, 0.035], size=(len(months), 4))
    factors = pd.DataFrame(shocks, columns=["mktrf", "smb", "hml", "umd"])
    factors["date"] = months.to_timestamp()
    factors["rf"] = 0.007  # The ledger RF, not this field, funds the portfolios.
    rf = 0.001 + np.linspace(0, 0.0003, len(months))
    specs = {
        f"{FAMILY}__corrlib": (0.002, np.array([1.1, 0.2, -0.15, 0.3])),
        f"{FAMILY}__persistence": (0.001, np.array([0.9, 0.1, -0.05, 0.2])),
        f"{FAMILY}__daily_historical": (0.0005, np.array([1.0, 0.0, 0.1, 0.15])),
        "equal_weight": (0.0, np.array([1.0, 0.0, 0.0, 0.0])),
    }
    rows = []
    for strategy, (alpha, betas) in specs.items():
        monthly_net = rf + alpha + shocks @ betas
        for month, portfolio_return, funding in zip(months, monthly_net, rf, strict=True):
            dates = pd.bdate_range(month.start_time, periods=2)
            day_return = np.sqrt(1 + portfolio_return) - 1
            day_rf = np.sqrt(1 + funding) - 1
            for date in dates:
                rows.append(
                    {
                        "date": date,
                        "strategy": strategy,
                        "net_return": day_return,
                        "risk_free_return": day_rf,
                    }
                )
    return pd.DataFrame(rows), factors, specs


def test_recovers_known_monthly_factor_exposures_and_annual_intercept(factor_ledgers):
    daily, factors, specs = factor_ledgers
    result = factor_attribution(daily, factors)
    portfolios = result.loc[result.kind == "portfolio"].set_index("strategy")
    assert len(portfolios) == len(specs)
    for strategy, (alpha, betas) in specs.items():
        row = portfolios.loc[strategy]
        assert row.n_months == 48
        assert row.hac_lags == 6
        assert row.monthly_alpha == pytest.approx(alpha, abs=1e-12)
        assert row.annual_alpha_arithmetic == pytest.approx(alpha * 12, abs=1e-12)
        np.testing.assert_allclose(
            row[["beta_market", "beta_smb", "beta_hml", "beta_momentum"]].to_numpy(float),
            betas,
            rtol=0,
            atol=1e-12,
        )
        assert row.ci95_low == pytest.approx(alpha * 12, abs=1e-12)
        assert row.ci95_high == pytest.approx(alpha * 12, abs=1e-12)
        assert row.adjusted_r2 == pytest.approx(1)
        assert "not a tradable forecast" in row.fit_kind


def test_matched_active_differences_recover_loading_and_alpha_differences(factor_ledgers):
    daily, factors, specs = factor_ledgers
    result = factor_attribution(daily, factors)
    active = result.loc[result.kind == "active"].set_index("benchmark")
    assert len(active) == 2
    candidate = f"{FAMILY}__corrlib"
    for model in ["persistence", "daily_historical"]:
        benchmark = f"{FAMILY}__{model}"
        row = active.loc[benchmark]
        assert row.candidate == candidate
        assert row.comparison == f"{candidate} - {benchmark}"
        alpha = specs[candidate][0] - specs[benchmark][0]
        betas = specs[candidate][1] - specs[benchmark][1]
        assert row.monthly_alpha == pytest.approx(alpha, abs=1e-12)
        np.testing.assert_allclose(
            row[["beta_market", "beta_smb", "beta_hml", "beta_momentum"]].to_numpy(float),
            betas,
            rtol=0,
            atol=1e-12,
        )


def test_monthly_returns_are_compounded_not_summed(factor_ledgers):
    daily, factors, _ = factor_ledgers
    expected = factor_attribution(daily, factors)
    changed = daily.copy()
    for indices in changed.groupby(
        [changed.strategy, changed.date.dt.to_period("M")]
    ).groups.values():
        first, second = sorted(indices, key=lambda i: changed.loc[i, "date"])
        monthly_net = np.prod(1 + changed.loc[[first, second], "net_return"]) - 1
        changed.loc[first, "net_return"] = 0.20
        changed.loc[second, "net_return"] = (1 + monthly_net) / 1.20 - 1
    actual = factor_attribution(changed, factors)
    columns = [
        "monthly_alpha",
        "annual_alpha_arithmetic",
        "beta_market",
        "beta_smb",
        "beta_hml",
        "beta_momentum",
    ]
    np.testing.assert_allclose(actual[columns], expected[columns], rtol=0, atol=1e-12)


def test_ledger_rf_is_compounded_and_subtracted_once_without_factor_rf_subtraction(factor_ledgers):
    daily, factors, _ = factor_ledgers
    expected = factor_attribution(daily, factors)
    # Changing an unused factor RF cannot change target excess returns. mktrf is
    # already market excess return, so it also receives no second RF subtraction.
    changed_factors = factors.assign(rf=np.linspace(0.03, 0.06, len(factors)))
    actual = factor_attribution(daily, changed_factors)
    pd.testing.assert_frame_equal(actual, expected)
    changed = daily.copy()
    for indices in changed.groupby(changed.date.dt.to_period("M")).groups.values():
        dates = sorted(changed.loc[indices, "date"].unique())
        sample = changed.loc[indices].query("strategy == 'equal_weight'")
        monthly_rf = np.prod(1 + sample.risk_free_return) - 1
        changed.loc[changed.date.eq(dates[0]), "risk_free_return"] = 0.002
        changed.loc[changed.date.eq(dates[1]), "risk_free_return"] = (1 + monthly_rf) / 1.002 - 1
    actual = factor_attribution(changed, factors)
    np.testing.assert_allclose(actual.monthly_alpha, expected.monthly_alpha, atol=1e-12)


def test_input_frames_are_not_modified_and_row_order_is_irrelevant(factor_ledgers):
    daily, factors, _ = factor_ledgers
    before_daily, before_factors = daily.copy(deep=True), factors.copy(deep=True)
    expected = factor_attribution(daily, factors)
    shuffled = factor_attribution(
        daily.sample(frac=1, random_state=7), factors.sample(frac=1, random_state=8)
    )
    pd.testing.assert_frame_equal(daily, before_daily)
    pd.testing.assert_frame_equal(factors, before_factors)
    pd.testing.assert_frame_equal(shuffled, expected)


def test_missing_portfolio_day_is_not_silently_intersected(factor_ledgers):
    daily, factors, _ = factor_ledgers
    with pytest.raises(ValueError, match="same complete daily calendar"):
        factor_attribution(daily.iloc[1:], factors)


def test_duplicate_daily_date_is_rejected(factor_ledgers):
    daily, factors, _ = factor_ledgers
    with pytest.raises(ValueError, match="Duplicate strategy/date"):
        factor_attribution(pd.concat([daily, daily.iloc[[0]]]), factors)


def test_duplicate_factor_month_even_with_distinct_dates_is_rejected(factor_ledgers):
    daily, factors, _ = factor_ledgers
    duplicate = factors.iloc[[0]].assign(date="2000-01-31")
    with pytest.raises(ValueError, match="Duplicate factor month"):
        factor_attribution(daily, pd.concat([factors, duplicate]))


def test_missing_analysis_factor_month_is_not_dropped(factor_ledgers):
    daily, factors, _ = factor_ledgers
    with pytest.raises(ValueError, match="Missing factors"):
        factor_attribution(daily, factors.iloc[1:])


def test_month_gap_across_every_strategy_is_rejected(factor_ledgers):
    daily, factors, _ = factor_ledgers
    keep = daily.date.dt.to_period("M") != pd.Period("2001-06", "M")
    with pytest.raises(ValueError, match="months must be consecutive"):
        factor_attribution(daily.loc[keep], factors)


def test_too_short_history_is_rejected(factor_ledgers):
    daily, factors, _ = factor_ledgers
    with pytest.raises(ValueError, match="at least 24"):
        factor_attribution(daily.loc[daily.date < "2001-12-01"], factors)


def test_portfolios_cannot_use_different_funding_series(factor_ledgers):
    daily, factors, _ = factor_ledgers
    daily.loc[0, "risk_free_return"] += 0.001
    with pytest.raises(ValueError, match="same date-specific RF"):
        factor_attribution(daily, factors)


def test_missing_matched_baseline_is_rejected(factor_ledgers):
    daily, factors, _ = factor_ledgers
    missing = daily.strategy != f"{FAMILY}__daily_historical"
    with pytest.raises(ValueError, match="Missing matched active"):
        factor_attribution(daily.loc[missing], factors)


def test_identical_active_returns_have_zero_alpha_and_undefined_t_statistic(factor_ledgers):
    daily, factors, _ = factor_ledgers
    identical = daily.loc[daily.strategy == f"{FAMILY}__corrlib"].copy()
    daily = pd.concat(
        [
            identical,
            identical.assign(strategy=f"{FAMILY}__persistence"),
            identical.assign(strategy=f"{FAMILY}__daily_historical"),
        ],
        ignore_index=True,
    )
    result = factor_attribution(daily, factors)
    active = result.loc[result.kind == "active"]
    np.testing.assert_array_equal(active.monthly_alpha, 0)
    assert active.hac_t_alpha.isna().all()
    assert active.adjusted_r2.isna().all()
    np.testing.assert_array_equal(active[["ci95_low", "ci95_high"]], 0)


@pytest.mark.parametrize("column", ["net_return", "risk_free_return"])
def test_nonfinite_daily_observations_are_rejected(factor_ledgers, column):
    daily, factors, _ = factor_ledgers
    daily.loc[0, column] = np.nan
    with pytest.raises(ValueError, match="finite observations"):
        factor_attribution(daily, factors)


def test_missing_factor_value_is_rejected_without_dropping_observation(factor_ledgers):
    daily, factors, _ = factor_ledgers
    factors.loc[0, "umd"] = np.nan
    with pytest.raises(ValueError, match="finite observations"):
        factor_attribution(daily, factors)


def test_factor_design_must_have_identifiable_exposures(factor_ledgers):
    daily, factors, _ = factor_ledgers
    factors["hml"] = 2 * factors.smb
    with pytest.raises(ValueError, match="full-rank"):
        factor_attribution(daily, factors)


@pytest.mark.parametrize("hac_lags", [-1, 48, 6.5, True])
def test_invalid_hac_lag_counts_are_rejected(factor_ledgers, hac_lags):
    daily, factors, _ = factor_ledgers
    with pytest.raises(ValueError, match="HAC lag count"):
        factor_attribution(daily, factors, hac_lags=hac_lags)


def test_hac_alpha_interval_matches_independent_bartlett_sandwich(factor_ledgers):
    daily, factors, specs = factor_ledgers
    candidate = f"{FAMILY}__corrlib"
    rng = np.random.default_rng(622)
    noise = rng.normal(0, 0.005, len(factors))
    noise[1:] += 0.5 * noise[:-1]
    x = np.column_stack([np.ones(len(factors)), factors[["mktrf", "smb", "hml", "umd"]]])
    expected_excess = specs[candidate][0] + x[:, 1:] @ specs[candidate][1] + noise
    funding = 0.001 + np.linspace(0, 0.0003, len(factors))
    changed = daily.copy()
    months = pd.PeriodIndex(factors.date, freq="M")
    for month, net in zip(months, expected_excess + funding, strict=True):
        selected = changed.strategy.eq(candidate) & changed.date.dt.to_period("M").eq(month)
        changed.loc[selected, "net_return"] = np.sqrt(1 + net) - 1
    result = factor_attribution(changed, factors)
    row = result.loc[result.strategy.eq(candidate)].iloc[0]
    inverse = np.linalg.inv(x.T @ x)
    beta = inverse @ x.T @ expected_excess
    residual = expected_excess - x @ beta
    scores = x * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, 7):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / 7) * (cross + cross.T)
    standard_error = np.sqrt((inverse @ meat @ inverse)[0, 0])
    critical = 1.959963984540054
    assert row.monthly_alpha == pytest.approx(beta[0], abs=1e-12)
    assert row.hac_t_alpha == pytest.approx(beta[0] / standard_error, abs=1e-10)
    assert row.ci95_low == pytest.approx(12 * (beta[0] - critical * standard_error), abs=1e-11)
    assert row.ci95_high == pytest.approx(12 * (beta[0] + critical * standard_error), abs=1e-11)

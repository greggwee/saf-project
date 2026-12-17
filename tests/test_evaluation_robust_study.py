"""Economic integration checks for robust allocations and continuous evaluation."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.data import simulate_inputs
from saf.evaluation.gmv import matrix_for_month, repair_correlation
from saf.evaluation.risk_strategies import solve_maximum_diversification
from saf.evaluation.robust_study import build_robust_targets, score_continuous_periods


@pytest.fixture(scope="module")
def observed():
    inputs = simulate_inputs(n_stocks=5, n_months=6, first_target="2006-01", seed=416)
    inputs.forecasts["model"] = inputs.forecasts.model.replace(
        {"historical": "persistence", "demo_smoothed": "corrlib"}
    )
    return inputs


def _positions(targets):
    keys = ["strategy", "target_month", "stock"]
    return targets.sort_values(keys).set_index(keys).weight


def _single_month(observed):
    month = pd.Period("2006-03", "M")
    return month, observed.forecasts.loc[observed.forecasts.target_month == month].copy()


@pytest.mark.parametrize("volatility", ["sample63", "ewma94"])
def test_anchor_is_half_independent_diversified_portfolio_and_half_equal_weight(
    observed, volatility
):
    month, forecasts = _single_month(observed)
    targets, _ = build_robust_targets(
        forecasts,
        observed.daily_returns,
        max_weight=0.5,
        volatility=volatility,
        families=("anchor_md50",),
    )
    assets = sorted(observed.daily_returns)
    past = observed.daily_returns.loc[observed.daily_returns.index.to_period("M") < month, assets]
    if volatility == "sample63":
        sd = np.sqrt(past.tail(63).var(ddof=1).to_numpy() * 252)
    else:
        values = past.tail(252).to_numpy()
        weights = 0.94 ** np.arange(len(values) - 1, -1, -1)
        weights /= weights.sum()
        sd = np.sqrt((weights[:, None] * values**2).sum(axis=0) * 252)
    pairs = forecasts.loc[forecasts.model == "corrlib"]
    correlation, _ = repair_correlation(matrix_for_month(pairs, assets))
    independent = solve_maximum_diversification(correlation * np.outer(sd, sd), max_weight=0.5)
    actual = targets.loc[targets.strategy == "anchor_md50__corrlib"].set_index("stock").weight
    np.testing.assert_allclose(
        actual.reindex(assets), 0.5 * independent + 0.5 / len(assets), atol=2e-7
    )


def test_partial_adjustment_carries_previous_target_state_without_future_information(observed):
    targets, _ = build_robust_targets(
        observed.forecasts,
        observed.daily_returns,
        max_weight=0.5,
        families=("smooth_md25", "md_reference"),
    )
    months = sorted(targets.target_month.unique())
    assets = sorted(observed.daily_returns)
    for model in ["corrlib", "persistence", "daily_historical", "ledoit_wolf", "corrlib_blend50"]:
        smooth = (
            targets.loc[targets.strategy == f"smooth_md25__{model}"]
            .pivot(index="target_month", columns="stock", values="weight")
            .reindex(index=months, columns=assets)
        )
        direct = (
            targets.loc[targets.strategy == f"md_reference__{model}"]
            .pivot(index="target_month", columns="stock", values="weight")
            .reindex(index=months, columns=assets)
        )
        previous = np.full(len(assets), 1 / len(assets))
        for month in months:
            expected = 0.25 * direct.loc[month].to_numpy() + 0.75 * previous
            np.testing.assert_allclose(smooth.loc[month], expected, atol=2e-7)
            previous = smooth.loc[month].to_numpy()


def test_future_returns_and_forecasts_cannot_change_existing_orders(observed):
    options = {"max_weight": 0.5, "families": ("norm_gmv", "anchor_md50", "smooth_md25")}
    before, _ = build_robust_targets(observed.forecasts, observed.daily_returns, **options)
    changed_returns = observed.daily_returns.copy()
    changed_returns.loc[changed_returns.index >= "2006-03-01"] *= 1.8
    changed_forecasts = observed.forecasts.copy()
    future = changed_forecasts.target_month >= pd.Period("2006-04", "M")
    changed_forecasts.loc[future, "correlation"] = 0.15
    after, _ = build_robust_targets(changed_forecasts, changed_returns, **options)
    # March orders use February and earlier returns; March's realized outcomes
    # and April's not-yet-known forecasts must leave those orders unchanged.
    cutoff = pd.Period("2006-03", "M")
    np.testing.assert_allclose(
        _positions(before.loc[before.target_month <= cutoff]),
        _positions(after.loc[after.target_month <= cutoff]),
        atol=1e-10,
    )


def test_future_return_availability_is_not_an_allocation_eligibility_filter(observed):
    month, forecasts = _single_month(observed)
    before, _ = build_robust_targets(
        forecasts, observed.daily_returns, max_weight=0.5, families=("norm_gmv",)
    )
    missing_future = observed.daily_returns.copy()
    missing_future.loc[missing_future.index.to_period("M") >= month] = np.nan
    after, _ = build_robust_targets(
        forecasts, missing_future, max_weight=0.5, families=("norm_gmv",)
    )
    np.testing.assert_allclose(_positions(before), _positions(after), atol=1e-10)


def test_all_methods_are_fully_invested_capped_and_report_actual_concentration(observed):
    _, forecasts = _single_month(observed)
    targets, diagnostics = build_robust_targets(
        forecasts, observed.daily_returns, max_weight=0.5, effective_fraction=0.5
    )
    assert targets.weight.ge(-1e-9).all()
    assert targets.weight.le(0.5 + 1e-7).all()
    grouped = targets.groupby(["strategy", "target_month"])
    np.testing.assert_allclose(grouped.weight.sum(), 1, atol=1e-8)
    expected = grouped.weight.apply(lambda w: 1 / np.square(w).sum())
    for row in diagnostics.itertuples(index=False):
        assert row.effective_holdings == pytest.approx(
            expected.loc[(row.strategy, row.target_month)]
        )
        assert np.isfinite(row.forecast_variance) and row.forecast_variance > 0
        assert np.isfinite(row.psd_correction_frobenius) and row.psd_correction_frobenius >= 0
        if row.family == "norm_gmv":
            assert row.effective_holdings >= 0.5 * len(observed.daily_returns.columns) - 1e-6


def test_effective_holdings_floor_prevents_two_quiet_stocks_from_owning_everything(observed):
    month, forecasts = _single_month(observed)
    forecasts["correlation"] = 0.2
    daily = observed.daily_returns.copy()
    past = daily.index.to_period("M") < month
    assets = sorted(daily)
    daily.loc[past, assets[0]] *= 0.05
    daily.loc[past, assets[1]] *= 0.06
    targets, _ = build_robust_targets(
        forecasts,
        daily,
        max_weight=0.5,
        effective_fraction=0.5,
        volatility="sample63",
        families=("norm_gmv",),
    )
    weights = targets.loc[targets.strategy == "norm_gmv__corrlib"].weight.to_numpy()
    effective = 1 / np.square(weights).sum()
    assert 2.5 - 1e-6 <= effective <= 2.5 + 1e-3
    assert np.count_nonzero(weights > 1e-5) >= 3


def test_input_row_and_return_column_order_do_not_change_security_mapping(observed):
    _, forecasts = _single_month(observed)
    options = {"max_weight": 0.5, "families": ("norm_gmv", "erc", "anchor_md50")}
    a, _ = build_robust_targets(forecasts, observed.daily_returns, **options)
    b, _ = build_robust_targets(
        forecasts.sample(frac=1, random_state=25), observed.daily_returns.iloc[:, ::-1], **options
    )
    np.testing.assert_allclose(_positions(a), _positions(b), atol=1e-10)


def test_partial_adjustment_requires_consecutive_months(observed):
    gap = observed.forecasts.target_month != pd.Period("2006-03", "M")
    with pytest.raises(ValueError, match="[Cc]onsecutive|gap|missing"):
        build_robust_targets(
            observed.forecasts.loc[gap],
            observed.daily_returns,
            max_weight=0.5,
            families=("smooth_md25",),
        )


def test_correlation_ensemble_preserves_psd_and_uses_both_information_sources(observed):
    month, forecasts = _single_month(observed)
    targets, diagnostics = build_robust_targets(
        forecasts,
        observed.daily_returns,
        max_weight=0.5,
        volatility="sample63",
        families=("md_reference",),
    )
    assets = sorted(observed.daily_returns)
    past = observed.daily_returns.loc[
        observed.daily_returns.index.to_period("M") < month, assets
    ].tail(63)
    sd = np.sqrt(past.var(ddof=1).to_numpy() * 252)
    core, _ = repair_correlation(
        matrix_for_month(forecasts.loc[forecasts.model == "corrlib"], assets)
    )
    historical, _ = repair_correlation(past.corr().to_numpy())
    ensemble = 0.5 * core + 0.5 * historical
    assert np.linalg.eigvalsh(ensemble).min() > 0
    covariance = ensemble * np.outer(sd, sd)
    expected = solve_maximum_diversification(covariance, max_weight=0.5)
    actual = (
        targets.loc[targets.strategy == "md_reference__corrlib_blend50"]
        .set_index("stock")
        .weight.reindex(assets)
    )
    np.testing.assert_allclose(actual, expected, atol=2e-7)
    row = diagnostics.loc[diagnostics.model == "corrlib_blend50"].iloc[0]
    assert row.forecast_variance == pytest.approx(float(actual @ covariance @ actual), abs=1e-9)


def test_estimated_historical_benchmarks_do_not_depend_on_supplied_model_forecasts(observed):
    _, forecasts = _single_month(observed)
    options = {"max_weight": 0.5, "families": ("md_reference", "erc")}
    before, _ = build_robust_targets(forecasts, observed.daily_returns, **options)
    changed = forecasts.copy()
    changed.loc[changed.model == "corrlib", "correlation"] = 0.9
    after, _ = build_robust_targets(changed, observed.daily_returns, **options)
    methods = ("__daily_historical", "__ledoit_wolf")
    np.testing.assert_allclose(
        _positions(before.loc[before.strategy.str.endswith(methods)]),
        _positions(after.loc[after.strategy.str.endswith(methods)]),
        atol=1e-10,
    )


@pytest.fixture
def continuous_ledger():
    dates = pd.bdate_range("2006-01-02", "2006-06-30")
    rng = np.random.default_rng(152)
    rows = []
    for strategy in ["candidate", "reference"]:
        daily = rng.normal(0.0005, 0.007, len(dates))
        daily[np.flatnonzero(dates.to_period("M") == pd.Period("2006-04", "M"))[0]] = 0.12
        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "strategy": strategy,
                    "net_return": daily,
                    "gross_return": daily,
                    "risk_free_return": 0.00005,
                    "net_nav": np.cumprod(1 + daily),
                    "turnover": np.zeros(len(dates)),
                    "fee_paid": np.zeros(len(dates)),
                    "is_oracle": False,
                }
            )
        )
    ledger = pd.concat(rows, ignore_index=True)
    return ledger


def test_subperiod_statistics_preserve_continuous_returns_and_rebase_only_measurement(
    continuous_ledger,
):
    periods = {"early": ("2006-01", "2006-03"), "later": ("2006-04", "2006-06")}
    scores = score_continuous_periods(continuous_ledger, periods)
    assert set(scores.split) == set(periods)
    for row in scores.itertuples(index=False):
        lo, hi = (pd.Period(m, "M") for m in periods[row.split])
        history = continuous_ledger.loc[continuous_ledger.strategy == row.strategy].sort_values(
            "date"
        )
        selected = history.loc[history.date.dt.to_period("M").between(lo, hi)]
        expected_nav = (1 + selected.net_return).prod()
        assert row.ending_nav == pytest.approx(expected_nav)
        assert row.net_cagr == pytest.approx(expected_nav**4 - 1)
        assert row.n_months == 3
        if row.split == "later":
            # An existing position earns this first return. Evaluation must
            # not replace it with a reset-to-cash return at the split boundary.
            assert selected.net_return.iloc[0] == pytest.approx(0.12)
            reset_nav = (1 + selected.net_return.iloc[1:]).prod() * (
                1 + selected.risk_free_return.iloc[0]
            )
            assert abs(row.ending_nav - reset_nav) > 0.05
            assert abs(row.ending_nav - selected.net_nav.iloc[-1]) > 0.01


def test_period_scoring_is_invariant_to_ledger_row_order(continuous_ledger):
    periods = {"later": ("2006-04", "2006-06")}
    before = score_continuous_periods(continuous_ledger, periods).sort_values("strategy")
    after = score_continuous_periods(
        continuous_ledger.sample(frac=1, random_state=56), periods
    ).sort_values("strategy")
    pd.testing.assert_frame_equal(before.reset_index(drop=True), after.reset_index(drop=True))


def test_period_scoring_rejects_duplicate_strategy_dates(continuous_ledger):
    bad = pd.concat([continuous_ledger, continuous_ledger.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="[Dd]uplicate|unique"):
        score_continuous_periods(bad, {"all": ("2006-01", "2006-06")})


def test_period_scoring_rejects_mismatched_strategy_calendars(continuous_ledger):
    bad = continuous_ledger.drop(index=0)
    with pytest.raises(ValueError, match="[Cc]alendar|same|match|complete"):
        score_continuous_periods(bad, {"all": ("2006-01", "2006-06")})

"""Synthetic independent checks for retrospective research diagnostics."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from saf.evaluation.research_robustness import (
    block_length_sensitivity,
    four_factor_diagnostics,
    period_stability,
    run_research_robustness,
)


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(307)
    months = pd.period_range("2020-01", "2026-06", freq="M")
    x = rng.normal(0, [0.035, 0.018, 0.021, 0.025], (len(months), 4))
    rf = 0.001 + 0.0007 * (1 + np.sin(np.arange(len(months)) / 7))
    factors = pd.DataFrame(x, columns=["mktrf", "smb", "hml", "umd"])
    factors["date"], factors["rf"] = months.to_timestamp("M"), rf
    rows, monthly_expected = [], []
    common_noise = rng.normal(0, 0.006, len(months))
    for family_index, family in enumerate(["maxdiv", "erc", "momentum_vol10"]):
        for model_index, model in enumerate(
            ["corrlib", "shrinkage", "pca5", "intraday_persistence"]
        ):
            alpha = 0.0015 + family_index * 0.0001 - model_index * 0.00015
            beta = np.array(
                [0.8 + family_index * 0.12 + model_index * 0.03, 0.2, -0.15, 0.35]
            )
            returns = rf + alpha + x @ beta + common_noise * (1 + model_index / 10)
            name = f"{family}__{model}"
            for month, actual, funding in zip(months, returns, rf, strict=True):
                dates = pd.bdate_range(month.start_time, month.end_time)
                rows.append(
                    pd.DataFrame(
                        {
                            "date": dates,
                            "strategy": name,
                            "net_return": (1 + actual) ** (1 / len(dates)) - 1,
                            "risk_free_return": (1 + funding) ** (1 / len(dates)) - 1,
                        }
                    )
                )
                monthly_expected.append(
                    {"strategy": name, "month": month, "net_return": actual}
                )
    for name, returns in [("cash", rf), ("market_hold", rf + x[:, 0])]:
        for month, actual, funding in zip(months, returns, rf, strict=True):
            dates = pd.bdate_range(month.start_time, month.end_time)
            rows.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "strategy": name,
                        "net_return": (1 + actual) ** (1 / len(dates)) - 1,
                        "risk_free_return": (1 + funding) ** (1 / len(dates)) - 1,
                    }
                )
            )
            monthly_expected.append(
                {"strategy": name, "month": month, "net_return": actual}
            )
    return pd.concat(rows, ignore_index=True), factors, pd.DataFrame(monthly_expected)


def test_attribution_agrees_with_independent_statsmodels_and_active_response(panel):
    daily, factors, expected = panel
    tables = four_factor_diagnostics(daily, factors)
    summary, coefficients = tables["factor_summary"], tables["factor_coefficients"]
    assert len(summary) == 14 + 9
    assert len(coefficients) == len(summary) * 5
    assert set(coefficients.term) == {"const", "mktrf", "smb", "hml", "umd"}
    design = sm.add_constant(
        factors[["mktrf", "smb", "hml", "umd"]], has_constant="add"
    )
    names = ["maxdiv__corrlib", "maxdiv__shrinkage"]
    realized = expected.pivot(index="month", columns="strategy", values="net_return")
    for kind, response in [
        ("portfolio", realized[names[0]].to_numpy() - factors.rf.to_numpy()),
        ("active", realized[names[0]].to_numpy() - realized[names[1]].to_numpy()),
    ]:
        reference = sm.OLS(response, design).fit(
            cov_type="HAC",
            cov_kwds={"maxlags": 6, "use_correction": False},
            use_t=False,
        )
        selected = coefficients.loc[
            coefficients.kind.eq(kind) & coefficients.candidate.eq(names[0])
        ]
        if kind == "active":
            selected = selected.loc[selected.benchmark.eq(names[1])]
        selected = selected.set_index("term").loc[design.columns]
        np.testing.assert_allclose(selected.estimate, reference.params, atol=5e-14)
        np.testing.assert_allclose(selected.standard_error, reference.bse, atol=5e-14)
        np.testing.assert_allclose(
            selected[["ci95_low", "ci95_high"]], reference.conf_int(), atol=5e-14
        )
        row = summary.loc[summary.kind.eq(kind) & summary.candidate.eq(names[0])]
        if kind == "active":
            row = row.loc[row.benchmark.eq(names[1])]
        row = row.iloc[0]
        assert row.annual_alpha_arithmetic == pytest.approx(
            12 * reference.params["const"], abs=5e-13
        )
        assert row.beta_market == pytest.approx(reference.params.mktrf, abs=5e-14)
        assert row.annual_alpha_ci95_low == pytest.approx(
            12 * reference.conf_int().loc["const", 0], abs=5e-13
        )


def test_monthly_returns_compound_daily_rf_once_and_cash_is_degenerate(panel):
    daily, factors, expected = panel
    tables = four_factor_diagnostics(daily, factors)
    monthly = tables["monthly_portfolio_returns"]
    joined = monthly.merge(
        expected, on=["strategy", "month"], suffixes=("_actual", "_expected")
    )
    np.testing.assert_allclose(
        joined.net_return_actual, joined.net_return_expected, atol=7e-15
    )
    cash = tables["factor_summary"].query("strategy == 'cash'").iloc[0]
    assert cash.monthly_alpha == pytest.approx(0, abs=1e-14)
    assert cash.annual_alpha_arithmetic == pytest.approx(0, abs=1e-13)
    assert np.isnan(cash.hac_t_alpha)
    assert "Constant response" in cash.inference_status
    assert cash.beta_market == 0
    assert len(factors) == cash.n_months


@pytest.mark.parametrize(
    "defect,match",
    [
        ("missing_factor", "Missing factor"),
        ("duplicate_factor", "Duplicate monthly"),
        ("factor_nan", "finite"),
        ("rf_mismatch", "RF differs"),
        ("rank", "full column rank"),
    ],
)
def test_invalid_factors_are_not_silently_dropped(panel, defect, match):
    daily, factor, _ = panel
    factor = factor.copy()
    if defect == "missing_factor":
        factor = factor.iloc[1:]
    elif defect == "duplicate_factor":
        factor = pd.concat([factor, factor.iloc[[0]]], ignore_index=True)
    elif defect == "factor_nan":
        factor.loc[0, "smb"] = np.nan
    elif defect == "rf_mismatch":
        factor["rf"] *= 100
    else:
        factor["umd"] = factor.mktrf
    with pytest.raises(ValueError, match=match):
        four_factor_diagnostics(daily, factor)


@pytest.mark.parametrize(
    "defect,match",
    [
        ("missing_date", "complete daily calendar"),
        ("duplicate_date", "Duplicate strategy/date"),
        ("rf", "same date-specific RF"),
        ("nan", "finite"),
        ("intraday", "without intraday"),
    ],
)
def test_invalid_strategy_panel_is_not_intersected(panel, defect, match):
    daily, factor, _ = panel
    daily = daily.copy()
    if defect == "missing_date":
        daily = daily.iloc[1:]
    elif defect == "duplicate_date":
        daily = pd.concat([daily, daily.iloc[[0]]], ignore_index=True)
    elif defect == "rf":
        daily.loc[0, "risk_free_return"] += 0.0001
    elif defect == "nan":
        daily.loc[0, "net_return"] = np.nan
    else:
        daily.loc[0, "date"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match=match):
        four_factor_diagnostics(daily, factor)


def test_missing_one_matched_benchmark_fails_instead_of_reducing_comparisons(panel):
    daily, factor, _ = panel
    daily = daily.loc[~daily.strategy.eq("erc__intraday_persistence")]
    with pytest.raises(ValueError, match="Missing matched"):
        four_factor_diagnostics(daily, factor)


def test_year_and_leave_one_year_out_statistics_preserve_observed_ledger(panel):
    daily, _, _ = panel
    tables = period_stability(daily)
    years = tables["calendar_year_stability"]
    assert set(years.loc[years.year.eq(2026), "n_months"]) == {6}
    assert years.loc[years.year.eq(2026), "partial_year"].all()
    assert not years.loc[years.year.eq(2025), "partial_year"].any()
    name = "momentum_vol10__corrlib"
    observed = daily.loc[daily.strategy.eq(name)].copy()
    observed["year"] = pd.to_datetime(observed.date).dt.year
    row = years.loc[years.strategy.eq(name) & years.year.eq(2021)].iloc[0]
    assert row.net_return == pytest.approx(
        (1 + observed.loc[observed.year.eq(2021), "net_return"]).prod() - 1
    )
    removed = tables["leave_one_year_out"]
    row = removed.loc[removed.strategy.eq(name) & removed.excluded_year.eq(2021)].iloc[
        0
    ]
    subset = observed.loc[~observed.year.eq(2021)]
    excess = subset.net_return - subset.risk_free_return
    expected_sharpe = excess.mean() / excess.std(ddof=1) * np.sqrt(252)
    assert row.sharpe == pytest.approx(expected_sharpe, abs=1e-13)
    assert row.n_days == len(subset)
    assert "net_return" not in removed and "max_drawdown" not in removed
    periods = tables["fixed_period_stability"]
    assert set(periods.loc[periods.period.eq("2020_2022"), "n_months"]) == {36}
    assert set(periods.loc[periods.period.eq("2023_onward"), "n_months"]) == {42}
    assert len(tables["leave_one_year_out_comparisons"]) == 7 * 9


def test_bootstrap_sensitivity_keeps_original_six_comparisons_and_all_blocks(panel):
    daily, _, _ = panel
    results = block_length_sensitivity(daily, repetitions=50)
    assert len(results) == 18
    assert set(results.block_months) == {6, 12, 18}
    assert set(results.benchmark) == {"shrinkage", "pca5"}
    assert set(results.familywise_comparisons) == {6}
    assert results.loc[results.block_months.eq(12), "is_original_primary_block"].all()
    assert not results.loc[
        ~results.block_months.eq(12), "is_original_primary_block"
    ].any()
    for _, part in results.groupby(["family", "benchmark"]):
        assert part.sharpe_difference.max() - part.sharpe_difference.min() < 1e-14


@pytest.mark.parametrize("blocks", [(), (6, 6), (0,), (1.5,), (True,)])
def test_invalid_block_grid_is_rejected(panel, blocks):
    with pytest.raises(ValueError, match="block|Block"):
        block_length_sensitivity(panel[0], block_lengths=blocks, repetitions=50)


def test_full_wrapper_and_order_invariance_do_not_mutate_inputs(panel):
    daily, factors, _ = panel
    before_daily, before_factors = daily.copy(deep=True), factors.copy(deep=True)
    tables = run_research_robustness(daily, factors, bootstrap_repetitions=50)
    assert {
        "factor_summary",
        "factor_coefficients",
        "calendar_year_stability",
        "fixed_period_stability",
        "leave_one_year_out",
        "bootstrap_block_sensitivity",
    }.issubset(tables)
    shuffled = four_factor_diagnostics(
        daily.sample(frac=1, random_state=3), factors.sample(frac=1, random_state=4)
    )
    pd.testing.assert_frame_equal(tables["factor_summary"], shuffled["factor_summary"])
    pd.testing.assert_frame_equal(daily, before_daily)
    pd.testing.assert_frame_equal(factors, before_factors)

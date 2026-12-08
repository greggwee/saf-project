"""Full-family comparisons must remain paired and disclose the full comparison set."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.universe_strategy_statistics import (
    BENCHMARKS,
    FAMILIES,
    compare_universe_strategies,
)


@pytest.fixture
def ledgers():
    dates = pd.bdate_range("2020-01-01", "2021-06-30")
    rng = np.random.default_rng(91)
    rf = 0.00003 + 0.00001 * np.sin(np.arange(len(dates)) / 33)
    returns = rf + rng.normal(0.0003, 0.008, len(dates))
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "date": dates,
                    "strategy": f"{family}__{model}",
                    "net_return": returns,
                    "risk_free_return": rf,
                }
            )
            for family in FAMILIES
            for model in ("corrlib", *BENCHMARKS)
        ],
        ignore_index=True,
    )


def compare(daily, **kwargs):
    return compare_universe_strategies(daily, repetitions=51, **kwargs)


def test_all_six_comparisons_and_multiplicity_are_retained(ledgers):
    result = compare(ledgers)
    assert set(zip(result.family, result.benchmark, strict=True)) == {
        (family, benchmark) for family in FAMILIES for benchmark in BENCHMARKS
    }
    assert result.n_months.eq(18).all()
    assert result.block_months.eq(12).all()
    assert result.familywise_comparisons.eq(6).all()
    np.testing.assert_allclose(result.familywise_interval_confidence, 1 - 0.05 / 6)
    for name in [
        "sharpe_difference",
        "sharpe_ci_low",
        "sharpe_ci_high",
        "familywise_sharpe_ci_low",
        "familywise_sharpe_ci_high",
    ]:
        np.testing.assert_allclose(result[name], 0, atol=1e-12)
    for name in ["volatility_ratio", "vol_ratio_ci_low", "vol_ratio_ci_high"]:
        np.testing.assert_allclose(result[name], 1, atol=1e-12)
    assert result.analysis_status.str.contains("Exploratory").all()


def test_risk_target_diagnostics_have_independent_daily_and_monthly_definitions(
    ledgers,
):
    result = compare(ledgers)
    row = result.loc[result.family.eq("momentum_vol10")].iloc[0]
    part = ledgers.loc[ledgers.strategy.eq("momentum_vol10__corrlib")].set_index("date")
    vol = part.net_return.std(ddof=1) * np.sqrt(252)
    monthly_vols = part.net_return.groupby(part.index.to_period("M")).std(
        ddof=1
    ) * np.sqrt(252)
    assert row.annual_volatility_corrlib == pytest.approx(vol)
    assert row.annual_vol_target_error_corrlib == pytest.approx(vol - 0.10)
    assert row.monthly_vol_target_mae_corrlib == pytest.approx(
        (monthly_vols - 0.10).abs().mean()
    )
    assert row.monthly_vol_target_rmse_corrlib == pytest.approx(
        np.sqrt(np.mean((monthly_vols - 0.10) ** 2))
    )
    assert (
        result.loc[~result.family.eq("momentum_vol10"), "annual_volatility_target"]
        .isna()
        .all()
    )
    assert (
        result.loc[
            ~result.family.eq("momentum_vol10"), "monthly_vol_target_mae_corrlib"
        ]
        .isna()
        .all()
    )


def test_favorable_and_unfavorable_families_are_not_filtered(ledgers):
    candidate = ledgers.strategy.str.endswith("__corrlib")
    ledgers.loc[candidate, "net_return"] += np.where(
        ledgers.loc[candidate, "strategy"].eq("erc__corrlib"), 0.001, -0.001
    )
    result = compare(ledgers)
    assert len(result) == 6
    assert result.loc[result.family.eq("erc"), "sharpe_difference"].gt(0).all()
    assert result.loc[~result.family.eq("erc"), "sharpe_difference"].lt(0).all()


def test_adjusted_intervals_contain_the_nominal_intervals(ledgers):
    rng = np.random.default_rng(199)
    candidate = ledgers.strategy.str.endswith("__corrlib")
    ledgers.loc[candidate, "net_return"] += rng.normal(0.0001, 0.003, candidate.sum())
    result = compare(ledgers)
    assert result.familywise_sharpe_ci_low.le(result.sharpe_ci_low).all()
    assert result.familywise_sharpe_ci_high.ge(result.sharpe_ci_high).all()


def test_row_order_and_nonprimary_controls_do_not_change_comparisons(ledgers):
    original = compare(ledgers)
    control = ledgers.loc[ledgers.strategy.eq("erc__corrlib")].assign(
        strategy="equal_weight"
    )
    shuffled = pd.concat([ledgers, control], ignore_index=True).sample(
        frac=1, random_state=3
    )
    actual = compare(shuffled)
    pd.testing.assert_frame_equal(original, actual)


def test_different_family_calendars_are_not_silently_intersected(ledgers):
    # Each within-family pair still matches, but the families no longer use the
    # same experiment dates. The wrapper must reject that hidden sample change.
    first = ledgers.date.min()
    different = ledgers.loc[
        ~(ledgers.strategy.str.startswith("erc__") & ledgers.date.eq(first))
    ]
    with pytest.raises(ValueError, match="exact calendar"):
        compare(different)


def test_missing_family_method_and_duplicate_observations_raise(ledgers):
    with pytest.raises(ValueError, match="Every declared"):
        compare(ledgers.loc[~ledgers.strategy.eq("maxdiv__pca5")])
    with pytest.raises(ValueError, match="unique"):
        compare(pd.concat([ledgers, ledgers.iloc[[0]]]))


def test_mismatched_funding_returns_raise(ledgers):
    ledgers.loc[0, "risk_free_return"] += 0.001
    with pytest.raises(ValueError, match="same risk-free"):
        compare(ledgers)


@pytest.mark.parametrize("value", [np.nan, np.inf, -1.1])
def test_invalid_realized_returns_raise(ledgers, value):
    ledgers.loc[0, "net_return"] = value
    with pytest.raises(ValueError, match="finite decimal"):
        compare(ledgers)


def test_comparison_count_depends_on_declared_experiments_not_extra_controls(ledgers):
    result = compare(ledgers, families=("erc",), benchmarks=("shrinkage",))
    assert len(result) == 1
    assert result.familywise_comparisons.iloc[0] == 1
    assert result.familywise_interval_confidence.iloc[0] == pytest.approx(0.95)
    assert result.familywise_sharpe_ci_low.iloc[0] == result.sharpe_ci_low.iloc[0]


@pytest.mark.parametrize(
    "families,benchmarks",
    [((), BENCHMARKS), (("erc", "erc"), BENCHMARKS), (FAMILIES, ("corrlib",))],
)
def test_invalid_comparison_declarations_raise(ledgers, families, benchmarks):
    with pytest.raises(ValueError):
        compare(ledgers, families=families, benchmarks=benchmarks)

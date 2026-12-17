"""Paired time-block inference must preserve shared portfolio-return shocks."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.risk_statistics import paired_portfolio_interval

FAMILY = "max_diversification"


@pytest.fixture
def paired_daily():
    dates = pd.bdate_range("2018-01-01", "2019-06-30")
    rng = np.random.default_rng(981)
    excess = rng.normal(0.0003, 0.008, len(dates))
    rf = np.full(len(dates), 0.00004)
    benchmark = pd.DataFrame(
        {
            "date": dates,
            "strategy": f"{FAMILY}__persistence",
            "net_return": rf + excess,
            "risk_free_return": rf,
        }
    )
    candidate = benchmark.assign(strategy=f"{FAMILY}__corrlib")
    return pd.concat([candidate, benchmark], ignore_index=True)


def _interval(daily, **kwargs):
    return paired_portfolio_interval(
        daily, FAMILY, "persistence", repetitions=201, seed=196, **kwargs
    )


def test_identical_returns_have_zero_sharpe_difference_and_unit_volatility_ratio(
    paired_daily,
):
    result = _interval(paired_daily)
    assert result["family"] == FAMILY
    assert result["benchmark"] == "persistence"
    assert result["n_months"] == 18
    assert result["block_months"] == 6
    for name in ["sharpe_difference", "sharpe_ci_low", "sharpe_ci_high"]:
        assert result[name] == pytest.approx(0, abs=1e-12)
    for name in ["volatility_ratio", "vol_ratio_ci_low", "vol_ratio_ci_high"]:
        assert result[name] == pytest.approx(1, abs=1e-12)


def test_paired_resampling_preserves_exact_common_shocks(paired_daily):
    candidate = paired_daily.strategy == f"{FAMILY}__corrlib"
    # Doubling excess returns changes risk, but cannot change excess Sharpe.
    paired_daily.loc[candidate, "net_return"] = paired_daily.loc[
        candidate, "risk_free_return"
    ] + 2 * (
        paired_daily.loc[candidate, "net_return"]
        - paired_daily.loc[candidate, "risk_free_return"]
    )
    result = _interval(paired_daily)
    for name in ["sharpe_difference", "sharpe_ci_low", "sharpe_ci_high"]:
        assert result[name] == pytest.approx(0, abs=1e-12)
    for name in ["volatility_ratio", "vol_ratio_ci_low", "vol_ratio_ci_high"]:
        assert result[name] == pytest.approx(2, abs=1e-12)


def test_constant_return_improvement_has_positive_paired_interval(paired_daily):
    candidate = paired_daily.strategy == f"{FAMILY}__corrlib"
    paired_daily.loc[candidate, "net_return"] += 0.001
    result = _interval(paired_daily, block_months=12)
    assert result["block_months"] == 12
    assert result["sharpe_difference"] > 0
    assert 0 < result["sharpe_ci_low"] <= result["sharpe_ci_high"]
    for name in ["volatility_ratio", "vol_ratio_ci_low", "vol_ratio_ci_high"]:
        assert result[name] == pytest.approx(1, abs=1e-12)


def test_point_statistics_use_daily_excess_sharpe_and_daily_net_volatility(
    paired_daily,
):
    dates = paired_daily.date
    varying_rf = 0.00005 + 0.00003 * np.sin(np.arange(len(dates)) % (len(dates) // 2))
    # Give each strategy exactly the same date-specific observed funding return.
    paired_daily["risk_free_return"] = varying_rf
    candidate = paired_daily.strategy == f"{FAMILY}__corrlib"
    paired_daily.loc[candidate, "net_return"] += 0.0004
    a = paired_daily.loc[candidate]
    b = paired_daily.loc[~candidate]
    expected_difference = np.sqrt(252) * (
        (a.net_return - a.risk_free_return).mean()
        / (a.net_return - a.risk_free_return).std(ddof=1)
        - (b.net_return - b.risk_free_return).mean()
        / (b.net_return - b.risk_free_return).std(ddof=1)
    )
    result = _interval(paired_daily)
    assert result["sharpe_difference"] == pytest.approx(expected_difference)
    assert result["volatility_ratio"] == pytest.approx(
        a.net_return.std(ddof=1) / b.net_return.std(ddof=1)
    )


def test_statistics_are_invariant_to_input_row_order(paired_daily):
    candidate = paired_daily.strategy == f"{FAMILY}__corrlib"
    paired_daily.loc[candidate, "net_return"] *= 1.1
    original = _interval(paired_daily)
    shuffled = _interval(paired_daily.sample(frac=1, random_state=42))
    assert original.keys() == shuffled.keys()
    for name, value in original.items():
        if isinstance(value, (float, np.floating)):
            assert shuffled[name] == pytest.approx(value, abs=1e-12)
        else:
            assert shuffled[name] == value


def test_different_observed_portfolio_calendars_are_not_silently_intersected(
    paired_daily,
):
    with pytest.raises(ValueError):
        _interval(paired_daily.iloc[1:])


def test_duplicate_strategy_date_is_rejected(paired_daily):
    duplicate = pd.concat([paired_daily, paired_daily.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        _interval(duplicate)


@pytest.mark.parametrize(
    "column,value",
    [("net_return", np.nan), ("net_return", np.inf), ("risk_free_return", np.nan)],
)
def test_missing_or_nonfinite_returns_are_rejected(paired_daily, column, value):
    paired_daily.loc[0, column] = value
    with pytest.raises(ValueError):
        _interval(paired_daily)


@pytest.mark.parametrize("block_months", [0, 19])
def test_invalid_block_lengths_are_rejected(paired_daily, block_months):
    with pytest.raises(ValueError):
        _interval(paired_daily, block_months=block_months)


def test_short_history_is_rejected_instead_of_reporting_spurious_precision(
    paired_daily,
):
    short = paired_daily.loc[paired_daily.date < "2018-12-01"]
    with pytest.raises(ValueError):
        _interval(short)


def test_too_few_bootstrap_repetitions_are_rejected(paired_daily):
    with pytest.raises(ValueError):
        paired_portfolio_interval(paired_daily, FAMILY, "persistence", repetitions=49)


def test_confidence_level_changes_only_interval_tails(paired_daily):
    candidate = paired_daily.strategy == f"{FAMILY}__corrlib"
    rng = np.random.default_rng(991)
    paired_daily.loc[candidate, "net_return"] += rng.normal(
        0.0003, 0.004, candidate.sum()
    )
    nominal = _interval(paired_daily)
    explicit = _interval(paired_daily, confidence_level=0.95)
    wide = _interval(paired_daily, confidence_level=0.99)
    assert nominal == explicit
    assert wide["confidence_level"] == 0.99
    for name in ["sharpe_difference", "volatility_ratio"]:
        assert wide[name] == nominal[name]
    assert wide["sharpe_ci_low"] < nominal["sharpe_ci_low"]
    assert wide["sharpe_ci_high"] > nominal["sharpe_ci_high"]
    assert wide["vol_ratio_ci_low"] <= nominal["vol_ratio_ci_low"]
    assert wide["vol_ratio_ci_high"] >= nominal["vol_ratio_ci_high"]


@pytest.mark.parametrize("level", [-0.1, 0, 1, 1.1, np.nan, np.inf])
def test_invalid_confidence_levels_are_rejected(paired_daily, level):
    with pytest.raises(ValueError, match="Confidence level"):
        _interval(paired_daily, confidence_level=level)

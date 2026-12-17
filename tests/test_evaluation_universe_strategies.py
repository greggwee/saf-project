"""Changing-universe portfolio targets, common signals and causal information."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.universe_risk import estimate_universe_risk
from saf.evaluation.universe_strategies import (
    build_universe_strategy_targets,
    universe_momentum_signal,
)


def _momentum_history():
    dates = pd.bdate_range("2019-01-01", "2021-02-01")
    assets = [str(i) for i in range(1, 7)]
    daily = pd.DataFrame(
        np.tile(np.arange(6) * 0.0001, (len(dates), 1)), index=dates, columns=assets
    )
    daily.loc["2020-05-05", "6"] = np.nan
    return daily, assets


def _example():
    rng = np.random.default_rng(741)
    dates = pd.bdate_range("2018-01-01", "2021-02-01")
    assets = [str(i) for i in range(1, 9)]
    values = rng.normal(0, 0.015, (len(dates), 1)) + rng.normal(
        0.0003, 0.012, (len(dates), len(assets))
    )
    daily = pd.DataFrame(values, index=dates, columns=assets)
    daily.loc[:"2020-12-15", "8"] = np.nan
    daily.loc["2020-05-05", "7"] = np.nan
    asof = pd.Period("2020-12")
    ii, jj = np.triu_indices(len(assets), 1)
    frame = (
        pd.DataFrame(
            {
                "month": asof,
                "target_month": asof + 1,
                "i": np.asarray(assets, dtype=int)[ii],
                "j": np.asarray(assets, dtype=int)[jj],
                "corrlib": 0.1,
                "target": 0.2,
            }
        )
        .iloc[1:]
        .copy()
    )  # One missing pair, without dropping either security.
    risk = estimate_universe_risk(daily, assets, asof)
    return daily, frame, risk


def test_signal_skips_origin_and_future_and_retains_neutral_history_prior():
    daily, assets = _momentum_history()
    asof = pd.Period("2020-12")
    original, diagnostic = universe_momentum_signal(daily, asof, assets, max_weight=1)
    modified = daily.copy()
    modified.loc["2020-12-01":] = 0.8
    changed, changed_diagnostic = universe_momentum_signal(
        modified, asof, assets, max_weight=1
    )
    np.testing.assert_array_equal(changed, original)
    pd.testing.assert_frame_equal(diagnostic, changed_diagnostic)
    np.testing.assert_allclose(original, np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.5]) / 3)
    assert diagnostic.stock.tolist() == assets
    assert diagnostic.neutral_signal_prior_used.tolist() == [False] * 5 + [True]
    assert original[-1] == pytest.approx(1 / len(assets))
    assert diagnostic.momentum_start_month.eq(pd.Period("2020-01")).all()
    assert diagnostic.momentum_end_month.eq(pd.Period("2020-11")).all()


def test_signal_uses_average_ranks_and_neutral_all_missing_portfolio():
    daily, assets = _momentum_history()
    daily[:] = 0.0
    weights, diagnostic = universe_momentum_signal(daily, pd.Period("2020-12"), assets)
    np.testing.assert_allclose(weights, 1 / len(assets))
    assert not diagnostic.neutral_signal_prior_used.any()
    daily[:] = np.nan
    weights, diagnostic = universe_momentum_signal(daily, pd.Period("2020-12"), assets)
    np.testing.assert_allclose(weights, 1 / len(assets))
    assert diagnostic.neutral_signal_prior_used.all()


def test_signal_cap_is_applied_without_stock_removal():
    daily, assets = _momentum_history()
    weights, diagnostic = universe_momentum_signal(
        daily[assets[:4]], pd.Period("2020-12"), assets[:4], max_weight=0.25
    )
    np.testing.assert_allclose(weights, 0.25)
    assert len(diagnostic) == 4
    with pytest.raises(ValueError, match="feasible capital cap"):
        universe_momentum_signal(daily, pd.Period("2020-12"), assets, max_weight=0.1)


def test_signal_order_invariance_and_invalid_history_checks():
    daily, assets = _momentum_history()
    weights, _ = universe_momentum_signal(daily, pd.Period("2020-12"), assets)
    reordered, _ = universe_momentum_signal(daily, pd.Period("2020-12"), assets[::-1])
    np.testing.assert_allclose(reordered[::-1], weights)
    with pytest.raises(ValueError, match="eleven consecutive"):
        universe_momentum_signal(daily.loc["2020-02-01":], pd.Period("2020-12"), assets)
    invalid = daily.copy()
    invalid.loc["2020-05-05", "1"] = -1.1
    with pytest.raises(ValueError, match=">= -1"):
        universe_momentum_signal(invalid, pd.Period("2020-12"), assets)
    with pytest.raises(ValueError, match="sorted unique"):
        universe_momentum_signal(daily.iloc[::-1], pd.Period("2020-12"), assets)


def test_three_families_keep_source_universe_and_share_the_momentum_sleeve():
    daily, frame, risk = _example()
    targets, diagnostics, signals = build_universe_strategy_targets(
        frame, risk, daily, pd.Timestamp("2021-01-01")
    )
    expected = {
        f"{family}__{model}"
        for family in ["maxdiv", "erc", "momentum_vol10"]
        for model in ["corrlib", "shrinkage", "pca5"]
    } | {"fixed_momentum"}
    assert set(targets.strategy) == expected
    assert len(targets) == 10 * len(risk.assets)
    assert len(diagnostics) == 10
    assert set(signals.stock) == set(risk.assets)
    assert signals.neutral_signal_prior_used.sum() == 2
    for _, group in targets.groupby("strategy"):
        assert set(group.stock) == set(risk.assets)
        assert group.weight.sum() <= 1 + 1e-12
        assert group.weight.min() >= 0
        assert group.weight.max() <= 0.25 + 1e-12
        assert group.execution_date.eq(pd.Timestamp("2021-01-01")).all()
    full = targets.loc[targets.family.isin(["maxdiv", "erc", "fixed_momentum"])]
    np.testing.assert_allclose(full.groupby("strategy").weight.sum(), 1)
    fixed = targets.loc[targets.strategy.eq("fixed_momentum")].set_index("stock").weight
    for model in ["corrlib", "shrinkage", "pca5"]:
        strategy = f"momentum_vol10__{model}"
        selected = targets.loc[targets.strategy.eq(strategy)].set_index("stock").weight
        diagnostic = diagnostics.loc[diagnostics.strategy.eq(strategy)].iloc[0]
        fraction = min(0.1 / diagnostic.unscaled_momentum_forecast_volatility, 1.0)
        np.testing.assert_allclose(selected, fixed * fraction)
        assert diagnostic.risky_exposure == pytest.approx(fraction)
        assert diagnostic.forecast_annual_volatility <= 0.1 + 1e-12
    missing = diagnostics.loc[diagnostics.model.eq("corrlib"), "missing_pair_fills"]
    assert missing.eq(1).all()
    assert (
        diagnostics.loc[
            diagnostics.model.isin(["shrinkage", "pca5"]), "missing_pair_fills"
        ]
        .eq(0)
        .all()
    )


def test_all_causal_targets_ignore_future_returns_and_realized_target_labels():
    daily, frame, risk = _example()
    original = build_universe_strategy_targets(
        frame, risk, daily, pd.Timestamp("2021-01-01")
    )
    changed_daily = daily.copy()
    changed_daily.loc["2021-01-01":] = 0.5
    changed_frame = frame.copy()
    changed_frame["target"] = -0.9
    changed_risk = estimate_universe_risk(
        changed_daily, risk.assets, pd.Period("2020-12")
    )
    changed = build_universe_strategy_targets(
        changed_frame, changed_risk, changed_daily, pd.Timestamp("2021-01-01")
    )
    for before, after in zip(original, changed, strict=True):
        pd.testing.assert_frame_equal(
            before.drop(columns="elapsed_seconds", errors="ignore"),
            after.drop(columns="elapsed_seconds", errors="ignore"),
        )


def test_only_supplied_corrlib_matrix_changes_corrlib_allocations():
    daily, frame, risk = _example()
    original, diagnostics, signals = build_universe_strategy_targets(
        frame, risk, daily, pd.Timestamp("2021-01-01")
    )
    modified = frame.copy()
    modified["corrlib"] = 0.8
    changed, changed_diagnostics, changed_signals = build_universe_strategy_targets(
        modified, risk, daily, pd.Timestamp("2021-01-01")
    )
    unchanged = original.model.ne("corrlib")
    pd.testing.assert_frame_equal(original.loc[unchanged], changed.loc[unchanged])
    pd.testing.assert_frame_equal(signals, changed_signals)
    before = diagnostics.set_index("strategy").loc["momentum_vol10__corrlib"]
    after = changed_diagnostics.set_index("strategy").loc["momentum_vol10__corrlib"]
    assert after.risky_exposure < before.risky_exposure


def test_monthly_contract_rejects_changed_universe_and_execution_timing():
    daily, frame, risk = _example()
    with pytest.raises(ValueError, match="next-month execution"):
        build_universe_strategy_targets(frame, risk, daily, pd.Timestamp("2020-12-31"))
    with pytest.raises(ValueError, match="exactly the native"):
        build_universe_strategy_targets(
            frame.loc[frame.i.ne(1) & frame.j.ne(1)],
            risk,
            daily,
            pd.Timestamp("2021-01-01"),
        )
    invalid = frame.copy()
    invalid.loc[invalid.index[0], "target_month"] = pd.Period("2021-02")
    with pytest.raises(ValueError, match="one origin"):
        build_universe_strategy_targets(
            invalid, risk, daily, pd.Timestamp("2021-01-01")
        )

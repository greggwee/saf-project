"""Causality, complete-universe coverage and daily settlement accounting."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.universe_data import NativeUniverseData
from saf.evaluation.universe_risk import archived_matrix, estimate_universe_risk
from saf.evaluation.universe_suite import (
    FullUniverseConfig,
    native_months,
    run_full_universe,
    simulate_universe_portfolios,
)


def _market(dates, rf=0.0):
    return pd.DataFrame(
        {"target_month": dates.to_period("M").unique(), "risk_free_return": rf}
    )


def _targets(dates, allocations):
    return pd.DataFrame(
        [
            {
                "strategy": "test",
                "execution_date": pd.Timestamp(date),
                "target_month": pd.Timestamp(date).to_period("M"),
                "stock": stock,
                "weight": weight,
            }
            for date, weights in zip(dates, allocations)
            for stock, weight in weights.items()
        ]
    )


def test_causal_risk_benchmarks_and_volatility_ignore_future_values_and_rows():
    rng = np.random.default_rng(15)
    dates = pd.bdate_range("2018-01-01", "2020-06-30")
    daily = pd.DataFrame(
        rng.normal(0, 0.01, (len(dates), 5)), index=dates, columns=list("12345")
    )
    daily.loc[daily.index[::7], "2"] = np.nan
    daily.loc[:"2019-12-01", "5"] = np.nan
    assets = list("123456")  # Asset 6 has no past data; it must remain present.
    settings = {"lookback": 40, "n_factors": 3, "min_variance_observations": 20}
    original = estimate_universe_risk(daily, assets, pd.Period("2019-12"), **settings)
    modified = daily.copy()
    modified.loc[modified.index >= "2020-01-01"] = 0.6
    appended = pd.DataFrame(
        0.8, index=pd.bdate_range("2020-07-01", "2020-12-31"), columns=daily.columns
    )
    changed = estimate_universe_risk(
        pd.concat([modified, appended]), assets, pd.Period("2019-12"), **settings
    )
    assert original.assets == changed.assets == assets
    np.testing.assert_array_equal(original.annual_variances, changed.annual_variances)
    pd.testing.assert_frame_equal(original.diagnostics, changed.diagnostics)
    for model in original.correlations:
        np.testing.assert_array_equal(
            original.correlations[model], changed.correlations[model]
        )
    assert original.signal_date == pd.Timestamp("2019-12-31")
    diagnostic = original.diagnostics.set_index("stock")
    assert diagnostic.loc["6", "observations"] == 0
    assert diagnostic.loc["6", "variance_prior_used"]
    assert diagnostic.loc["6", "independent_correlation_prior_used"]


def test_missing_history_gram_shrinkage_formula_pca_residual_and_variance_prior():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2020-01-01", periods=40)
    x = rng.normal(0, 0.02, (40, 6))
    x[::3, 1] = np.nan
    x[:-4, 4] = np.nan
    x[:, 5] = np.nan
    daily = pd.DataFrame(x, index=dates, columns=list("123456"))
    result = estimate_universe_risk(
        daily,
        list(daily.columns),
        dates[-1].to_period("M"),
        lookback=40,
        shrinkage=0.35,
        n_factors=2,
        min_variance_observations=20,
    )
    counts = np.isfinite(x).sum(axis=0)
    means = np.divide(np.nansum(x, axis=0), counts, out=np.zeros(6), where=counts > 0)
    centered = np.where(np.isfinite(x), x - means, 0)
    norms = np.sqrt((centered**2).sum(axis=0))
    standardized = np.divide(
        centered, norms, out=np.zeros_like(centered), where=norms > 0
    )
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        gram = standardized.T @ standardized
    np.fill_diagonal(gram, 1)
    expected_shrinkage = 0.65 * gram + 0.35 * np.eye(6)
    np.testing.assert_allclose(
        result.correlations["shrinkage"], expected_shrinkage, atol=1e-14
    )
    values, vectors = np.linalg.eigh(gram)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        low_rank = (vectors[:, -2:] * values[-2:]) @ vectors[:, -2:].T
    expected_pca = low_rank + np.diag(1 - np.diag(low_rank))
    np.testing.assert_allclose(result.correlations["pca5"], expected_pca, atol=1e-13)
    for matrix in result.correlations.values():
        np.testing.assert_allclose(np.diag(matrix), 1, atol=1e-13)
        assert np.linalg.eigvalsh(matrix).min() >= -1e-12
    sample_variances = daily.var(ddof=1).to_numpy()
    prior = np.median(sample_variances[:4])
    np.testing.assert_allclose(result.annual_variances[:4], sample_variances[:4] * 252)
    np.testing.assert_allclose(result.annual_variances[4:], prior * 252)


@pytest.mark.parametrize("missing", [False, True])
def test_adaptive_identity_shrinkage_matches_sklearn_on_same_standardized_design(
    missing,
):
    sklearn = pytest.importorskip("sklearn.covariance")
    rng = np.random.default_rng(61)
    dates = pd.bdate_range("2020-01-01", periods=80)
    common = rng.normal(0, 0.015, (80, 1))
    x = common + rng.normal(0, 0.01, (80, 7))
    if missing:
        x[::4, 2] = np.nan
        x[:, 6] = np.nan
    daily = pd.DataFrame(x, index=dates, columns=list("1234567"))
    risk = estimate_universe_risk(
        daily,
        list(daily.columns),
        dates[-1].to_period("M"),
        lookback=80,
        min_variance_observations=20,
    )
    counts = np.isfinite(x).sum(axis=0)
    means = np.divide(np.nansum(x, axis=0), counts, out=np.zeros(7), where=counts > 0)
    centered = np.where(np.isfinite(x), x - means, 0)
    norms = np.sqrt((centered**2).sum(axis=0))
    active = norms > 0
    design = centered[:, active] / norms[active] * np.sqrt(80)
    reference = sklearn.LedoitWolf(assume_centered=True).fit(design)
    covariance = reference.covariance_
    corr = covariance / np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))
    expected = np.eye(7)
    expected[np.ix_(active, active)] = corr
    np.testing.assert_allclose(risk.correlations["shrinkage"], expected, atol=1e-13)
    np.testing.assert_allclose(
        risk.diagnostics.shrinkage_coefficient, reference.shrinkage_, atol=1e-13
    )


def test_archived_missing_pairs_are_filled_without_removing_native_assets_or_scoring_targets():
    frame = pd.DataFrame(
        {"i": [1, 2], "j": [2, 3], "corrlib": [0.6, -0.2], "target": [0.1, 0.3]}
    )
    fallback = np.full((3, 3), 0.15)
    np.fill_diagonal(fallback, 1)
    before = frame.copy()
    matrix, missing = archived_matrix(frame, ["1", "2", "3"], "corrlib", fallback)
    assert missing == 1
    assert matrix.shape == (3, 3)
    assert matrix[0, 2] == matrix[2, 0] == 0.15
    assert matrix[0, 1] == matrix[1, 0] == 0.6
    pd.testing.assert_frame_equal(frame, before)
    altered = frame.assign(target=[-0.9, 0.9])
    other, _ = archived_matrix(altered, ["1", "2", "3"], "corrlib", fallback)
    np.testing.assert_array_equal(matrix, other)
    with pytest.raises(ValueError, match="unique unordered"):
        archived_matrix(
            pd.concat([frame, frame.iloc[[0]]]), ["1", "2", "3"], "corrlib", fallback
        )


def test_terminal_return_is_applied_once_then_cash_without_extra_fee():
    dates = pd.bdate_range("2020-01-02", periods=3)
    daily = pd.DataFrame({"A": [0.9, -0.5, np.nan], "B": [0, 0, 0]}, index=dates)
    targets = _targets([dates[0]], [{"A": 1.0, "B": 0.0}])
    ledger, events = simulate_universe_portfolios(
        targets, daily, _market(dates), {"A": dates[1]}, cost_bps=100
    )
    initial_nav = 1 / 1.01
    np.testing.assert_allclose(
        ledger.net_nav, [initial_nav, initial_nav * 0.5, initial_nav * 0.5]
    )
    np.testing.assert_allclose(ledger.gross_return, [0, -0.5, 0], atol=1e-14)
    np.testing.assert_allclose(ledger.fee_paid, [0.01 * initial_nav, 0, 0])
    np.testing.assert_allclose(ledger.cash_weight.iloc[1:], 1)
    assert events.event.tolist() == ["included_terminal_return_then_cash"]
    assert events.value.iloc[0] == pytest.approx(initial_nav * 0.5)


def test_terminal_close_and_later_purchases_reserve_cash_and_do_not_redistribute():
    dates = pd.bdate_range("2020-01-02", periods=4)
    daily = pd.DataFrame(
        {"A": [0, -0.5, np.nan, np.nan], "B": [0, 0, 0.1, 0]}, index=dates
    )
    targets = _targets(
        dates[:3], [{"A": 0.6, "B": 0.4}, {"A": 0.8, "B": 0.2}, {"A": 0.5, "B": 0.5}]
    )
    ledger, events = simulate_universe_portfolios(
        targets, daily, _market(dates), {"A": dates[1]}, cost_bps=0
    )
    np.testing.assert_allclose(ledger.net_nav, [1, 0.7, 0.714, 0.714])
    np.testing.assert_allclose(ledger.cash_weight, [0, 0.8, 0.5, 0.5], atol=1e-14)
    assert (events.event == "included_terminal_return_then_cash").sum() == 1
    reserved = events.loc[
        events.event == "unavailable_execution_weight_reserved_as_cash"
    ]
    assert reserved.date.tolist() == [dates[1], dates[2]]
    assert reserved.value.tolist() == [0.8, 0.5]


def test_unavailable_execution_weight_is_cash_and_fees_apply_only_to_actual_trade():
    dates = pd.bdate_range("2020-01-02", periods=2)
    daily = pd.DataFrame({"A": [np.nan, 0.9], "B": [0, 0.1]}, index=dates)
    targets = _targets([dates[0]], [{"A": 0.6, "B": 0.4}])
    ledger, events = simulate_universe_portfolios(
        targets, daily, _market(dates), {}, cost_bps=100
    )
    initial_nav = 1 / 1.004
    assert ledger.net_nav.iloc[0] == pytest.approx(initial_nav)
    assert ledger.fee_paid.iloc[0] == pytest.approx(0.01 * 0.4 * initial_nav)
    assert ledger.turnover.iloc[0] == pytest.approx(0.4 * initial_nav)
    assert ledger.cash_weight.iloc[0] == pytest.approx(0.6)
    assert ledger.net_nav.iloc[-1] == pytest.approx(initial_nav * (0.6 + 0.4 * 1.1))
    assert events.stock.tolist() == ["A"]


def test_rebalancing_fees_use_drifted_actual_dollars_and_preserve_wealth():
    dates = pd.bdate_range("2020-01-02", periods=3)
    daily = pd.DataFrame({"A": [0, 0.5, 0], "B": [0, 0, 0]}, index=dates)
    targets = _targets(dates[:2], [{"A": 0.5, "B": 0.5}, {"A": 0.2, "B": 0.8}])
    ledger, _ = simulate_universe_portfolios(
        targets, daily, _market(dates), {}, cost_bps=100
    )
    nav0 = 1 / 1.01
    before_a, before_b = nav0 * 0.5 * 1.5, nav0 * 0.5
    after = ledger.net_nav.iloc[1]
    actual_notional = abs(0.2 * after - before_a) + abs(0.8 * after - before_b)
    assert ledger.fee_paid.iloc[1] == pytest.approx(0.01 * actual_notional)
    assert ledger.turnover.iloc[1] == pytest.approx(
        actual_notional / (before_a + before_b)
    )
    assert after + ledger.fee_paid.iloc[1] == pytest.approx(before_a + before_b)
    assert ledger.net_nav.iloc[-1] == pytest.approx(after)


def test_unexplained_held_gap_fails_instead_of_dropping_security():
    dates = pd.bdate_range("2020-01-02", periods=2)
    daily = pd.DataFrame({"A": [0, np.nan], "B": [0, 0]}, index=dates)
    targets = _targets([dates[0]], [{"A": 0.6, "B": 0.4}])
    with pytest.raises(ValueError, match="held-return gap"):
        simulate_universe_portfolios(targets, daily, _market(dates), {}, cost_bps=0)


@pytest.mark.parametrize(
    "defect,match",
    [
        ("unknown_stock", "no native return"),
        ("nan_weight", "finite"),
        ("unsorted", "sorted unique"),
        ("duplicate", "Duplicate stock target"),
    ],
)
def test_invalid_ledger_inputs_fail_clearly(defect, match):
    dates = pd.bdate_range("2020-01-02", periods=2)
    daily = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    targets = _targets([dates[0]], [{"A": 0.6, "B": 0.4}])
    if defect == "unknown_stock":
        targets.loc[0, "stock"] = "C"
    elif defect == "nan_weight":
        targets.loc[0, "weight"] = np.nan
    elif defect == "unsorted":
        daily = daily.iloc[::-1]
    else:
        targets = pd.concat([targets, targets.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match=match):
        simulate_universe_portfolios(targets, daily, _market(dates), {}, cost_bps=0)


def _write_archive(root: Path, frame: pd.DataFrame):
    for year, chunk in frame.groupby(pd.PeriodIndex(frame.target_month, freq="M").year):
        folder = root / f"year={year}"
        folder.mkdir(parents=True)
        chunk.to_parquet(folder / "part.parquet", index=False)


@pytest.fixture
def native_example(tmp_path):
    rng = np.random.default_rng(199)
    months = pd.period_range(
        "2013-09", "2019-12", freq="M"
    )  # 64 train + 12 test months.
    dates = pd.bdate_range("2013-06-01", "2019-12-31")
    market_returns = rng.normal(0.0002, 0.008, len(dates))
    returns = market_returns[:, None] * np.linspace(0.5, 1.2, 6)
    returns += rng.normal(0, 0.01, (len(dates), 6))
    daily = pd.DataFrame(
        returns, index=dates, columns=[str(10001 + i) for i in range(6)]
    )
    realized_source = daily.copy()
    # A short observed origin history must trigger a prior, not remove the name.
    daily.loc[(dates >= "2018-11-01") & (dates <= "2018-12-18"), "10006"] = np.nan
    daily_market = pd.DataFrame({"vwretd": market_returns}, index=dates)
    monthly_market = (1 + daily_market.vwretd).groupby(dates.to_period("M")).prod() - 1
    factors = pd.DataFrame(
        {
            "date": months.to_timestamp("M"),
            "target_month": months,
            "mktrf": monthly_market.reindex(months).to_numpy() - 0.001,
            "rf": 0.001,
        }
    )
    native = NativeUniverseData(
        daily,
        daily.copy(),
        daily_market,
        factors,
        pd.Series(dtype="datetime64[ns]"),
        pd.DataFrame(),
        {"synthetic": True},
    )
    ii, jj = np.triu_indices(6, k=1)
    pieces = []
    for number, month in enumerate(months):
        realized = realized_source.loc[dates.to_period("M") == month].corr().to_numpy()
        part = pd.DataFrame(
            {
                "month": str(month - 1),
                "target_month": str(month),
                "i": ii + 10001,
                "j": jj + 10001,
                "target": realized[ii, jj],
                "cap_i": 100 + ii * 10,
                "cap_j": 100 + jj * 10,
                "corrlib": 0.2 + 0.08 * np.sin(number / 4 + (ii + jj) / 7),
            }
        )
        if number % 9 == 0:
            part = part.iloc[1:].copy()
        pieces.append(part)
    archive = pd.concat(pieces, ignore_index=True)
    root = tmp_path / "archive"
    _write_archive(root, archive)
    config = FullUniverseConfig(
        first_test_year=2019,
        min_train_months=60,
        lookback=40,
        min_variance_observations=20,
        max_weight=0.25,
        bootstrap_repetitions=100,
    )
    return root, native, archive, config


def test_all_four_sections_full_native_universe_and_future_invariance(
    native_example, tmp_path
):
    root, native, archive, config = native_example
    tables = run_full_universe(root, native, tmp_path / "original", config)
    assert set(tables["accuracy_summary"].model) == {"corrlib", "shrinkage", "pca5"}
    assert set(tables["accuracy_summary"].n_months) == {12}
    assert set(tables["accuracy_summary_all_months"].n_months) == {76}
    assert set(tables["universe_coverage"].n_assets) == {6}
    assert (
        tables["universe_coverage"].missing_pairs_filled_only_for_portfolios.sum() > 0
    )
    assert len(tables["premium_scores"]) == 6
    assert "sharpe" in tables["market_summary"] and "sharpe" in tables["gmv_summary"]
    assert len(tables["market_summary"]) == len(tables["gmv_summary"]) == 6
    targets = tables["gmv_targets"]
    assert set(targets.groupby(["strategy", "target_month"]).stock.nunique()) == {6}
    np.testing.assert_allclose(
        targets.groupby(["strategy", "target_month"]).weight.sum(), 1
    )
    assert (targets.execution_date > targets.signal_date).all()
    certificates = tables["optimizer_certificates"]
    assert certificates.normalized_duality_gap.max() <= 1.01e-10
    assert (tmp_path / "original" / "manifest.json").is_file()
    # Change future realized stocks AND target correlations, leaving forecasts
    # and the first test origin's available information untouched.
    changed_daily = native.raw_daily_returns.copy()
    future = changed_daily.index >= "2019-01-01"
    changed_daily.loc[future] *= np.linspace(0.6, 1.5, 6)
    changed_native = replace(
        native,
        raw_daily_returns=changed_daily,
        ledger_daily_returns=changed_daily.copy(),
    )
    changed_archive = archive.copy()
    changed_archive.loc[
        pd.PeriodIndex(archive.target_month, freq="M").year >= 2019, "target"
    ] *= -0.5
    changed_root = tmp_path / "changed_archive"
    _write_archive(changed_root, changed_archive)
    altered = run_full_universe(
        changed_root, changed_native, tmp_path / "altered", config
    )
    first = pd.Period("2019-01", "M")
    for table, columns, keys in [
        ("gmv_targets", ["weight"], ["strategy", "stock"]),
        ("premium_predictions", ["predicted_excess_return"], ["predictor"]),
        (
            "market_decisions",
            ["target_spy_weight", "forecast_monthly_variance"],
            ["strategy"],
        ),
    ]:
        a, b = tables[table], altered[table]
        a = a.loc[a.target_month == first]
        b = b.loc[b.target_month == first]
        if table == "gmv_targets":
            a, b = a.loc[~a.is_oracle], b.loc[~b.is_oracle]
        a, b = a.sort_values(keys), b.sort_values(keys)
        np.testing.assert_allclose(a[columns], b[columns], atol=1e-12, equal_nan=True)
    risk_a = tables["risk_input_diagnostics"].query("target_month == @first")
    risk_b = altered["risk_input_diagnostics"].query("target_month == @first")
    np.testing.assert_array_equal(risk_a.annual_variance, risk_b.annual_variance)
    assert len(list(native_months(root))) == 76


def test_nullable_future_labels_preserve_all_causal_native_outputs(native_example, tmp_path):
    root, native, archive, config = native_example
    baseline = run_full_universe(root, native, tmp_path / "complete", config)
    changed = archive.copy()
    targets = pd.PeriodIndex(changed.target_month, freq="M")
    # Both current label values and their availability vary; forecasts, current
    # membership, capitalization and realized returns remain exactly fixed.
    changed["target"] *= -0.5
    changed.loc[targets.year >= config.first_test_year, "target"] = np.nan
    changed.loc[changed.index[0], "target"] = np.nan
    modified_root = tmp_path / "nullable_archive"
    _write_archive(modified_root, changed)
    loaded = list(native_months(modified_root))
    assert sum(len(frame) for _, frame in loaded) == len(archive)
    assert sum(frame.target.isna().sum() for _, frame in loaded) == changed.target.isna().sum()
    actual = run_full_universe(modified_root, native, tmp_path / "nullable", config)
    for table in [
        "monthly_dataset", "premium_predictions", "premium_regressions",
        "market_decisions", "market_daily", "market_summary",
        "risk_input_diagnostics", "universe_coverage",
    ]:
        pd.testing.assert_frame_equal(actual[table], baseline[table], check_exact=True)
    for table, column in [
        ("gmv_targets", "strategy"), ("gmv_daily", "strategy"),
        ("gmv_summary", "strategy"), ("optimizer_certificates", "strategy"),
        ("covariance_diagnostics", "model"),
    ]:
        expected = baseline[table].loc[baseline[table][column] != "oracle_correlation"].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual[table], expected, check_exact=True)
    assert set(actual["gmv_targets"].groupby(["strategy", "target_month"]).stock.nunique()) == {6}
    assert not actual["oracle_correlation_availability"].included_in_ledger.any()
    assert actual["loss_difference_intervals"].empty
    assert actual["accuracy_inference_availability"].iloc[0].status == "unavailable_missing_label_months"
    assert actual["monthly_accuracy"].mse.isna().all()
    assert set(actual["monthly_accuracy"].n_pairs) == {0}
    assert set(actual["accuracy_summary"].n_months) == {0}
    assert actual["label_coverage_all_months"].n_missing_labels.sum() == changed.target.isna().sum()


@pytest.mark.parametrize("column,value,pattern", [
    ("target", np.inf, "infinity"),
    ("target", -1.01, "between -1 and 1"),
    ("corrlib", np.nan, "missing forecasts"),
    ("target_month", None, "missing dates"),
])
def test_native_reader_rejects_invalid_labels_and_missing_forecasts(
    tmp_path, column, value, pattern
):
    frame = pd.DataFrame({
        "month": ["2020-01"], "target_month": ["2020-02"],
        "i": [11], "j": [22], "target": [0.1], "corrlib": [0.2],
        "cap_i": [1.0], "cap_j": [2.0],
    })
    # Keep the partition name valid even when testing a missing target date.
    folder = tmp_path / "year=2020"
    folder.mkdir()
    frame.loc[0, column] = value
    frame.to_parquet(folder / "part.parquet", index=False)
    with pytest.raises(ValueError, match=pattern):
        list(native_months(tmp_path))

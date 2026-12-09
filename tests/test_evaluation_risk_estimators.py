"""Independent moment identities and no-mutation checks for common risk inputs."""

import numpy as np
import pandas as pd
import pytest

from saf.evaluation.risk_estimators import common_risk_inputs


@pytest.fixture
def histories():
    rng = np.random.default_rng(81)
    common = rng.normal(0, 0.006, (252, 1))
    values = common + rng.normal(0.0003, 0.009, (252, 5))
    long = pd.DataFrame(
        values, index=pd.bdate_range("2019-01-01", periods=252), columns=list("ABCDE")
    )
    return long.tail(63).copy(), long


def test_sample_volatility_and_pearson_match_independent_pandas_calculations(histories):
    short, long = histories
    sd, corrs, diagnostics = common_risk_inputs(short, long, "sample63")
    np.testing.assert_allclose(sd, short.std(ddof=1).to_numpy() * np.sqrt(252), atol=1e-14)
    np.testing.assert_allclose(corrs["daily_historical"], short.corr(), atol=1e-14)
    assert diagnostics["volatility_observations"] == 63
    assert diagnostics["decay"] is None


def test_ewma_uses_normalized_zero_mean_squared_returns(histories):
    short, long = histories
    long = long + 0.02  # A nonzero mean distinguishes second moments from centered variance.
    short = long.tail(63).copy()
    sd, _, info = common_risk_inputs(short, long)
    weights = np.array([0.94 ** (251 - k) for k in range(252)])
    expected = np.sqrt((long.pow(2).mul(weights, axis=0).sum() / weights.sum()) * 252)
    np.testing.assert_allclose(sd, expected, atol=1e-14)
    assert info["decay"] == 0.94
    assert info["volatility_mode"] == "ewma94"


def test_recent_equal_size_shock_gets_more_weight_than_old_shock(histories):
    _, long = histories
    old = long.copy()
    recent = long.copy()
    # Keep the other historical observations identical in the two experiments.
    old.iloc[0, 0] = 0.1
    old.iloc[-1, 0] = 0.0
    recent.iloc[0, 0] = 0.0
    recent.iloc[-1, 0] = 0.1
    a, _, _ = common_risk_inputs(old.tail(63), old)
    b, _, _ = common_risk_inputs(recent.tail(63), recent)
    exact_difference = 252 * (0.1**2) * (1 - 0.94**251) / np.sum(0.94 ** np.arange(252))
    assert b[0] > a[0]
    assert b[0] ** 2 - a[0] ** 2 == pytest.approx(exact_difference)


def test_orthogonal_returns_have_identity_correlations_with_heterogeneous_risks():
    phase = np.arange(63) * 2 * np.pi / 63
    block = np.column_stack([np.sin(phase), 2 * np.cos(phase), 3 * np.sin(2 * phase)]) * 0.01
    long = pd.DataFrame(
        np.tile(block, (4, 1)),
        index=pd.bdate_range("2019-01-01", periods=252),
        columns=list("ABC"),
    )
    sd, correlations, info = common_risk_inputs(long.tail(63), long, "sample63")
    np.testing.assert_allclose(sd, np.array([1, 2, 3]) * 0.01 * np.sqrt(252 * 63 / 124))
    for corr in correlations.values():
        np.testing.assert_allclose(corr, np.eye(3), atol=1e-14)
    assert 0 <= info["lw_shrinkage"] <= 1


@pytest.mark.parametrize("seed,n_assets", [(4, 2), (8, 5), (16, 20), (26, 70)])
def test_ledoit_wolf_matches_independent_sklearn_estimator(seed, n_assets):
    covariance = pytest.importorskip("sklearn.covariance")
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(252, 3))
    loadings = rng.normal(size=(3, n_assets))
    factor_returns = np.einsum("ni,ij->nj", factors, loadings, optimize=False)
    values = (factor_returns + rng.normal(size=(252, n_assets))) * np.geomspace(
        0.002, 0.04, n_assets
    )
    long = pd.DataFrame(
        values,
        index=pd.bdate_range("2020-01-01", periods=252),
        columns=[f"S{k}" for k in range(n_assets)],
    )
    _, corrs, info = common_risk_inputs(long.tail(63), long)
    # Accelerate may expose stale BLAS flags; finite results are checked below.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        reference = covariance.LedoitWolf().fit(long.tail(63).to_numpy())
    assert np.isfinite(reference.covariance_).all()
    sd = np.sqrt(np.diag(reference.covariance_))
    expected = reference.covariance_ / np.outer(sd, sd)
    np.testing.assert_allclose(corrs["ledoit_wolf"], expected, rtol=2e-12, atol=2e-13)
    assert info["lw_shrinkage"] == pytest.approx(reference.shrinkage_, rel=2e-12, abs=2e-13)


def test_correlation_baselines_are_valid_and_permutation_equivariant(histories):
    short, long = histories
    sd, correlations, info = common_risk_inputs(short, long)
    order = ["D", "B", "E", "A", "C"]
    other_sd, other_corr, other_info = common_risk_inputs(short[order], long[order])
    locations = [short.columns.get_loc(asset) for asset in order]
    np.testing.assert_allclose(other_sd, sd[locations], rtol=1e-14)
    assert other_info["lw_shrinkage"] == pytest.approx(info["lw_shrinkage"])
    for name, corr in correlations.items():
        np.testing.assert_allclose(np.diag(corr), 1)
        np.testing.assert_allclose(corr, corr.T)
        assert np.linalg.eigvalsh(corr).min() >= -1e-12
        assert np.abs(corr).max() <= 1
        np.testing.assert_allclose(other_corr[name], corr[np.ix_(locations, locations)], atol=1e-13)


def test_common_return_rescaling_preserves_correlations_and_scales_volatility(histories):
    short, long = histories
    a_sd, a_corr, a_info = common_risk_inputs(short, long)
    b_sd, b_corr, b_info = common_risk_inputs(short * 3, long * 3)
    np.testing.assert_allclose(b_sd, a_sd * 3)
    for name in a_corr:
        np.testing.assert_allclose(b_corr[name], a_corr[name], atol=1e-13)
    assert b_info["lw_shrinkage"] == pytest.approx(a_info["lw_shrinkage"])


def test_historical_inputs_are_never_mutated(histories):
    short, long = histories
    short_copy, long_copy = short.copy(deep=True), long.copy(deep=True)
    common_risk_inputs(short, long)
    pd.testing.assert_frame_equal(short, short_copy)
    pd.testing.assert_frame_equal(long, long_copy)


@pytest.mark.parametrize("which,length", [(0, 62), (1, 251)])
def test_exact_window_lengths_are_required(histories, which, length):
    frames = list(histories)
    frames[which] = frames[which].tail(length)
    with pytest.raises(ValueError, match="exactly"):
        common_risk_inputs(*frames)


def test_window_dates_and_overlapping_values_must_agree(histories):
    short, long = histories
    shifted = short.copy()
    shifted.index = shifted.index + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="final 63"):
        common_risk_inputs(shifted, long)
    changed = short.copy()
    changed.iloc[0, 0] += 0.001
    with pytest.raises(ValueError, match="final 63"):
        common_risk_inputs(changed, long)


@pytest.mark.parametrize(
    "bad",
    [
        "nan",
        "infinity",
        "below_minus_one",
        "constant_asset",
        "duplicate_date",
        "duplicate_asset",
        "timezone",
        "wrong_asset_order",
        "unknown_mode",
    ],
)
def test_invalid_histories_are_rejected(histories, bad):
    short, long = [frame.copy(deep=True) for frame in histories]
    mode = "ewma94"
    if bad == "nan":
        long.iloc[-1, 0] = np.nan
        short = long.tail(63).copy()
    elif bad == "infinity":
        long.iloc[-1, 0] = np.inf
        short = long.tail(63).copy()
    elif bad == "below_minus_one":
        long.iloc[-1, 0] = -1.1
        short = long.tail(63).copy()
    elif bad == "constant_asset":
        long.iloc[:, 0] = 0
        short = long.tail(63).copy()
    elif bad == "duplicate_date":
        dates = long.index.to_list()
        dates[-1] = dates[-2]
        long.index = pd.DatetimeIndex(dates)
        short = long.tail(63).copy()
    elif bad == "duplicate_asset":
        long.columns = ["A", "A", "C", "D", "E"]
        short = long.tail(63).copy()
    elif bad == "timezone":
        long.index = long.index.tz_localize("America/New_York")
        short = long.tail(63).copy()
    elif bad == "wrong_asset_order":
        long = long[long.columns[::-1]]
    else:
        mode = "unknown"
    with pytest.raises(ValueError):
        common_risk_inputs(short, long, mode)

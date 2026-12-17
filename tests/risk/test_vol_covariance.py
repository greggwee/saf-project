"""saf.risk.vol and saf.risk.covariance: monthly vols, D C D, correlation checks and providers."""
import math

import numpy as np
import pandas as pd
import pytest

from saf.risk.covariance import (MonthlyForecastCorrelation, TrailingCorrelation, average_correlation,
                                 blend_correlation_spike, check_correlation, constant_correlation,
                                 daily_covariance, monthly_covariance, pairs_to_correlation,
                                 pca_factor_correlation, shrunk_correlation)
from saf.risk.factors import estimate_loadings, residual_returns, true_alpha
from saf.risk.vol import (Garch11, GarchVol, LagEwmaVol, ewma_decay, fit_garch11, garch_filter,
                          garch_monthly_variance, lag_ewma_monthly_vol)


# ------------------------------------------------------------------------------------ vol


def test_streaming_equals_batch_and_hand_formula():
    rng = np.random.default_rng(0)
    r = rng.standard_normal((80, 4)) * 0.01
    est = LagEwmaVol(4, half_life=10, max_lag=2)
    for row in r:
        est.update(row)
    assert np.allclose(est.monthly_vol(), lag_ewma_monthly_vol(r, 10, 2))
    d = ewma_decay(10)
    t = len(r) - 1
    g = []
    for k in range(3):
        w = d ** (t - np.arange(k, t + 1))
        g.append((w[:, None] * r[k:] * r[: len(r) - k]).sum(0) / w.sum())
    bracket = g[0] + 2 * ((1 - 1 / 3) * g[1] + (1 - 2 / 3) * g[2])
    expect = np.sqrt(21 * np.maximum(bracket, 0.1 * g[0]))
    assert np.allclose(est.monthly_vol(), expect)


def test_no_lags_is_sqrt21_times_ewma_daily_vol():
    rng = np.random.default_rng(1)
    r = rng.standard_normal((100, 3)) * 0.02
    est = LagEwmaVol(3, half_life=15, max_lag=0)
    for row in r:
        est.update(row)
    assert np.allclose(est.monthly_vol(), math.sqrt(21) * np.sqrt(est.daily_variance()))


def test_mean_reversion_lowers_and_momentum_raises_the_monthly_vol():
    rng = np.random.default_rng(2)
    for phi, sign in ((-0.3, -1), (0.3, 1)):
        e = rng.standard_normal(5000) * 0.01
        x = np.empty_like(e)
        x[0] = e[0]
        for t in range(1, len(e)):
            x[t] = phi * x[t - 1] + e[t]
        m = lag_ewma_monthly_vol(x[:, None], half_life=500, max_lag=4)[0]
        naive = math.sqrt(21) * math.sqrt(np.mean(x[-2000:] ** 2))
        assert sign * (m - naive) > 0


def test_floor_keeps_the_monthly_variance_positive():
    r = np.tile([[0.01], [-0.01]], (30, 1))  # perfect daily mean reversion
    m = lag_ewma_monthly_vol(r, half_life=20, max_lag=1, floor_frac=0.1)
    g0 = 1e-4
    assert m[0] == pytest.approx(math.sqrt(21 * 0.1 * g0), rel=1e-6)


def test_garch_fit_recovers_parameters_and_eq21_limit():
    rng = np.random.default_rng(3)
    true = Garch11(a=0.08, b=0.9, long_run=1e-4)
    n = 6000
    r = np.empty(n)
    s2 = true.long_run
    for t in range(n):
        r[t] = math.sqrt(s2) * rng.standard_normal()
        s2 = true.omega + true.a * r[t] ** 2 + true.b * s2
    fit = fit_garch11(r)
    assert fit.a == pytest.approx(0.08, abs=0.03)
    assert fit.persistence == pytest.approx(0.98, abs=0.015)
    assert garch_monthly_variance(fit, fit.long_run) == pytest.approx(21 * fit.long_run)
    hi = garch_monthly_variance(fit, 4 * fit.long_run)
    assert 21 * fit.long_run < hi < 21 * 4 * fit.long_run
    s2_path, nxt = garch_filter(fit, r[:10])
    assert s2_path[0] == fit.long_run
    assert nxt == pytest.approx(fit.omega + fit.a * r[9] ** 2 + fit.b * s2_path[9])


def test_garch_vol_falls_back_then_fits():
    rng = np.random.default_rng(4)
    gv = GarchVol(2, refit_every=50, min_obs=100)
    for row in rng.standard_normal((99, 2)) * 0.01:
        gv.update(row)
    assert gv.params is None and np.isfinite(gv.monthly_vol()).all()
    gv.update(rng.standard_normal(2) * 0.01)
    assert gv.params is not None
    assert np.allclose(gv.monthly_vol(), math.sqrt(21) * 0.01, rtol=0.3)


# ----------------------------------------------------------------------------- factors


def test_loadings_and_true_alpha():
    rng = np.random.default_rng(5)
    b = rng.standard_normal((6, 2))
    f = rng.standard_normal((300, 2)) * 0.01
    r = 0.0002 + f @ b.T + rng.standard_normal((300, 6)) * 1e-4
    bh, a = estimate_loadings(r, f)
    assert np.allclose(bh, b, atol=0.02) and np.allclose(a, 0.0002, atol=2e-5)
    assert np.allclose(residual_returns(r, f, bh)[0], r[0] - bh @ f[0])
    assert np.allclose(true_alpha(r[1], f[1], bh), r[1] - bh @ f[1])
    with pytest.raises(ValueError):
        estimate_loadings(r[:2], f[:2])


# --------------------------------------------------------------------------- covariance


def test_check_correlation_rejects_defects_and_repairs_on_request():
    good = constant_correlation(4, 0.3)
    assert np.allclose(check_correlation(good), good)
    asym = good.copy()
    asym[0, 1] = 0.5
    bad_diag = good.copy()
    bad_diag[2, 2] = 0.9
    for bad in (asym, bad_diag, np.full((2, 3), 0.1), np.array([[1.0, np.nan], [np.nan, 1.0]])):
        with pytest.raises(ValueError):
            check_correlation(bad)
    not_psd = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1.0]])
    with pytest.raises(ValueError, match="semi-definite"):
        check_correlation(not_psd)
    fixed = check_correlation(not_psd, repair=True)
    assert np.linalg.eigvalsh(fixed)[0] > -1e-10 and np.allclose(np.diag(fixed), 1)


def test_dcd_scaling():
    c = constant_correlation(3, 0.5)
    s = np.array([0.05, 0.10, 0.08])
    m = monthly_covariance(s, c)
    assert np.allclose(np.diag(m), s**2)
    assert m[0, 1] == pytest.approx(0.5 * 0.05 * 0.10)
    assert np.allclose(daily_covariance(s, c), m / 21)
    with pytest.raises(ValueError):
        monthly_covariance(np.array([0.1, -0.1, 0.1]), c)


def test_spike_blend():
    c = constant_correlation(5, 0.2)
    assert blend_correlation_spike(c, 0.25) is c
    out = blend_correlation_spike(c, 0.6, threshold=0.1, weight=0.5)
    assert average_correlation(out) == pytest.approx(0.4)
    assert np.linalg.eigvalsh(out)[0] > 0


def test_pairs_to_correlation_round_trip_and_failures():
    assets = ["a", "b", "c"]
    pairs = pd.DataFrame({"i": ["a", "a", "c"], "j": ["b", "c", "b"], "rho": [0.1, 0.2, 0.3]})
    c = pairs_to_correlation(pairs, assets, "rho")
    assert c[0, 1] == 0.1 and c[2, 0] == 0.2 and c[1, 2] == 0.3 and np.allclose(c, c.T)
    with pytest.raises(ValueError):
        pairs_to_correlation(pairs.iloc[:2], assets, "rho")
    with pytest.raises(ValueError):
        pairs_to_correlation(pd.concat([pairs.iloc[:2], pairs.iloc[:1]]), assets, "rho")
    with pytest.raises(ValueError):
        pairs_to_correlation(pairs.assign(j=["b", "c", "z"]), assets, "rho")


def test_monthly_forecast_provider_uses_the_target_month_and_never_falls_back():
    assets = ["x", "y"]
    f = {pd.Period("2020-01", "M"): np.array([[1, 0.1], [0.1, 1.0]]),
         pd.Period("2020-02", "M"): pd.DataFrame([[1, 0.2], [0.2, 1.0]], index=assets, columns=assets)}
    p = MonthlyForecastCorrelation(f, assets)
    assert p(pd.Timestamp("2020-01-31"), None)[0, 1] == 0.1
    assert p(pd.Timestamp("2020-02-03"), None)[0, 1] == 0.2
    with pytest.raises(KeyError):
        p(pd.Timestamp("2020-03-02"), None)


def test_trailing_provider_refreshes_and_reads_history_only():
    rng = np.random.default_rng(6)
    r = rng.standard_normal((400, 5))
    prov = TrailingCorrelation(window=252, refresh=21, estimator="sample")
    c1 = prov(None, r[:300])
    assert np.allclose(c1, np.corrcoef(r[48:300], rowvar=False))
    assert prov(None, r[:310]) is c1  # within the refresh period
    assert not np.allclose(prov(None, r[:321]), c1)
    with pytest.raises(ValueError):
        prov(None, r[:100])


@pytest.mark.parametrize("est", [shrunk_correlation, lambda x: pca_factor_correlation(x, 2)])
def test_structured_correlations_are_valid(est):
    rng = np.random.default_rng(7)
    r = rng.standard_normal((60, 2)) @ rng.standard_normal((2, 40)) + rng.standard_normal((60, 40))
    c = est(r)
    check_correlation(c)
    assert np.allclose(np.diag(c), 1)

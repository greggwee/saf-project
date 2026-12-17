"""saf.risk.backtest and saf.risk.validation: leakage, ledger, bias ratio, horse race, fundamental law."""
import math

import numpy as np
import pandas as pd
import pytest

from saf.risk import BacktestConfig, ErrorProcess, ICProcess, RiskConfig, run_backtest
from saf.risk.covariance import TrailingCorrelation
from saf.risk.synthetic import OracleCorrelation, make_market
from saf.risk.validation import (bias_ratio, covariance_horse_race, fundamental_law_check,
                                 information_ratio, min_variance_weights, raw_daily_builder,
                                 smoothed_monthly_builder, stress_labels, summarize,
                                 transfer_coefficient)

N, WARM = 30, 63


def _run(market, seed=1, **cfg):
    rng = np.random.default_rng(seed)
    ic = ICProcess.from_interval(-0.04, 0.08, 10)
    err = ErrorProcess(market.returns.shape[1], rng)
    config = BacktestConfig(warmup=WARM, loading_window=WARM, store_weights=True, **cfg)
    return run_backtest(market.dates, market.returns, market.factors, OracleCorrelation(market),
                        ic, err, rng, config)


@pytest.fixture(scope="module")
def market():
    return make_market(N, WARM + 60, n_factors=2, seed=0)


@pytest.fixture(scope="module")
def result(market):
    return _run(market)


def test_no_lookahead_beyond_t_plus_1(market, result):
    """w_t may depend on R_{t+1} (alpha_true, simulator only) but never on rows > t+1."""
    t = 20  # decision index in the backtest
    row = WARM + t
    m2 = make_market(N, WARM + 60, n_factors=2, seed=0)
    m2.returns[row + 2:] *= -3.0
    m2.factors[row + 2:] += 0.05
    w2 = _run(m2).weights
    assert np.allclose(w2[: t + 1], result.weights[: t + 1])
    assert not np.allclose(w2[t + 3], result.weights[t + 3])


def test_every_book_is_neutral_and_within_limits(market, result):
    d = result.daily
    assert (d["net_exposure"].abs() < 1e-9).all()
    assert (d["max_factor_exposure"] < 1e-9).all()
    cfg = result.config.risk
    assert (d["gross_leverage"] <= cfg.leverage * (1 + 1e-9)).all()
    assert (d["ex_ante_vol_month"] <= cfg.vol_target_monthly * (1 + 1e-9)).all()
    assert d["converged"].mean() > 0.95


def test_ledger_identities(market, result):
    d, w = result.daily, result.weights
    r_next = market.returns[WARM + 1: WARM + 1 + len(d)]
    assert np.allclose(d["gross"], np.einsum("ij,ij->i", w, r_next))
    turnover = np.abs(np.diff(np.vstack([np.zeros(N), w]), axis=0)).sum(1)
    assert np.allclose(d["turnover"], turnover)
    assert np.allclose(d["net"], d["gross"] - result.config.risk.tc * turnover)
    assert np.allclose(d["surprise"], d["gross"] - d["expected"])
    assert d.index[0] == market.dates[WARM]


def test_reproducible(market, result):
    again = _run(market)
    pd.testing.assert_frame_equal(again.daily, result.daily)


def test_alpha_ic_mean_option(market):
    res = _run(market, alpha_ic="mean")
    assert np.isfinite(res.daily["net"]).all()
    with pytest.raises(ValueError):
        BacktestConfig(alpha_ic="oracle")


@pytest.mark.slow
def test_oracle_risk_model_hits_the_vol_target():
    m = make_market(60, 252 + 504, n_factors=3, seed=3)
    rng = np.random.default_rng(4)
    res = run_backtest(m.dates, m.returns, m.factors, OracleCorrelation(m), ICProcess.from_interval(-0.04, 0.08, 10),
                       ErrorProcess(60, rng), rng, BacktestConfig(warmup=252))
    realized = res.daily["surprise"].iloc[5:].std() * math.sqrt(252)
    assert realized == pytest.approx(0.10, rel=0.2)


# ---------------------------------------------------------------------------- validation


def test_bias_ratio_is_one_for_a_correct_forecast_and_two_when_vol_is_halved():
    rng = np.random.default_rng(5)
    vol_m = np.repeat(rng.uniform(0.01, 0.05, 400), 21)
    pnl = rng.standard_normal(len(vol_m)) * vol_m / math.sqrt(21)
    good = bias_ratio(pnl, vol_m)
    assert good.loc["all", "n_blocks"] == 400
    assert good.loc["all", "band_low"] < good.loc["all", "bias"] < good.loc["all", "band_high"]
    assert bias_ratio(pnl, vol_m / 2).loc["all", "bias"] == pytest.approx(2 * good.loc["all", "bias"])


def test_bias_ratio_groups_and_drops_flat_blocks():
    rng = np.random.default_rng(6)
    vol_m = np.full(21 * 20, 0.03)
    vol_m[:21] = 0.0
    pnl = rng.standard_normal(len(vol_m)) * 0.03 / math.sqrt(21)
    labels = np.where(np.arange(len(pnl)) < 21 * 10, "calm", "stressed")
    out = bias_ratio(pnl, vol_m, labels)
    assert out.loc["all", "n_blocks"] == 19 and out.loc["all", "n_dropped"] == 1
    assert out.loc["calm", "n_blocks"] == 9 and out.loc["stressed", "n_blocks"] == 10


def test_stress_labels_mark_the_high_vol_blocks():
    m = np.concatenate([np.full(21 * 8, 0.01) * np.resize([1, -1], 21 * 8),
                        np.full(21 * 2, 0.05) * np.resize([1, -1], 21 * 2)])
    lab = stress_labels(m, quantile=0.8)
    assert (lab[: 21 * 8] == "calm").all() and (lab[21 * 8:] == "stressed").all()


def test_min_variance_and_horse_race_prefer_the_true_structure():
    m = make_market(40, 252 + 252, n_factors=3, seed=7)
    w = min_variance_weights(m.true_covariance(0))
    assert w.sum() == pytest.approx(1)
    race = covariance_horse_race(m.dates, m.returns, {
        "raw_daily_63": raw_daily_builder(63),
        "oracle": smoothed_monthly_builder(OracleCorrelation(m)),
        "pca": smoothed_monthly_builder(TrailingCorrelation(estimator="pca")),
    }, start=252)
    assert race.index[0] in {"oracle", "pca"}
    assert race.loc["raw_daily_63", "rank"] == 3


def test_transfer_coefficient_and_information_ratio():
    sigma = np.array([0.01, 0.02, 0.03, 0.04])
    alpha = np.array([1.0, -2.0, 0.5, 3.0]) * 1e-4
    perfect = alpha / sigma**2
    assert transfer_coefficient(alpha, perfect, sigma) == pytest.approx(1.0)
    assert transfer_coefficient(alpha, -perfect, sigma) == pytest.approx(-1.0)
    assert information_ratio(np.array([0.01, -0.01, 0.01, -0.01]) + 0.001) > 0


def test_fundamental_law_and_summary(result):
    fl = fundamental_law_check(result.daily, N)
    assert fl["breadth"] == N * 252
    assert fl["expected_ir"] == pytest.approx(
        result.daily["ic_target"].mean() * math.sqrt(N * 252) * result.daily["transfer_coef"].mean())
    s = summarize(result.daily, N, result.config.risk.vol_target_monthly)
    assert s["annual_vol_target"] == pytest.approx(0.10)
    assert s["max_abs_net_exposure"] < 1e-9 and "fundamental_law" in s

"""Point-in-time universe: entry, exit, delisting, no look-ahead (saf.risk.universe, run_backtest)."""
import numpy as np
import pandas as pd
import pytest

from saf.risk import BacktestConfig, ErrorProcess, ICProcess, run_backtest
from saf.risk.alpha import ErrorProcess as EP
from saf.risk.covariance import PITForecastCorrelation, TrailingCorrelation
from saf.risk.factors import estimate_loadings, estimate_loadings_panel
from saf.risk.synthetic import OracleCorrelation, make_market
from saf.risk.universe import complete_window, eligibility_matrix
from saf.risk.validation import covariance_horse_race, raw_daily_builder, smoothed_monthly_builder

N, W, T = 30, 63, 63 + 150
NEW, GONE, JOIN, LEAVE = 0, 1, 2, 3  # asset roles in the churn market
LIST_AT, DELIST_AT, JOIN_AT, LEAVE_AT = 100, 120, 100, 140


def _churn_market(seed=0):
    """Asset 0 lists late (NaN before row 100); 1 is delisted (NaN from row 121); 2 joins the index
    at row 100 and 3 leaves it at row 140 (returns stay valid); the rest are always members."""
    m = make_market(N, T, n_factors=2, seed=seed)
    r = m.returns.copy()
    r[:LIST_AT, NEW] = np.nan
    r[DELIST_AT + 1:, GONE] = np.nan
    member = np.ones((T, N), bool)
    member[:JOIN_AT, JOIN] = False
    member[LEAVE_AT:, LEAVE] = False
    return m, r, member


def _run(m, r, member, seed=1, **cfg):
    rng = np.random.default_rng(seed)
    config = BacktestConfig(warmup=W, loading_window=W, store_weights=True, **cfg)
    return run_backtest(m.dates, r, m.factors, OracleCorrelation(m), ICProcess.from_interval(-0.04, 0.08, 10),
                        ErrorProcess(N, rng), rng, config, universe=member)


def test_complete_window_and_eligibility():
    r = np.ones((10, 3))
    r[2, 0] = np.nan
    r[:4, 1] = np.nan
    cw = complete_window(r, 3)
    assert not cw[:2].any()  # not enough rows yet
    assert cw[:, 2].tolist() == [False, False] + [True] * 8
    assert cw[:, 0].tolist() == [False] * 5 + [True] * 5  # row 2 is in the windows ending at 2, 3, 4
    assert cw[:, 1].tolist() == [False] * 6 + [True] * 4  # valid from row 4: first full window ends at 6
    member = np.ones((10, 3), bool)
    member[:, 2] = False
    assert not eligibility_matrix(r, member, 3)[:, 2].any()
    assert (eligibility_matrix(r, None, 3) == cw).all()
    with pytest.raises(ValueError):
        eligibility_matrix(r, member[:5], 3)


def test_error_process_standardizes_over_the_mask_only():
    rng = np.random.default_rng(0)
    e = EP(50, rng)
    mask = np.arange(50) < 30
    for _ in range(5):
        eta = e.step(mask)
        assert eta[mask].mean() == pytest.approx(0, abs=1e-12) and eta[mask].std() == pytest.approx(1)
        assert (eta[~mask] == 0).all()
    with pytest.raises(ValueError):
        e.step(np.zeros(50, bool))


def test_loadings_panel_nan_rows_and_parity():
    rng = np.random.default_rng(1)
    f = rng.standard_normal((120, 2)) * 0.01
    r = f @ rng.standard_normal((2, 6)) + rng.standard_normal((120, 6)) * 1e-3
    b, a = estimate_loadings_panel(r, f)
    b0, a0 = estimate_loadings(r, f)
    assert np.allclose(b, b0) and np.allclose(a, a0)
    r2 = r.copy()
    r2[5, 3] = np.nan
    b2, _ = estimate_loadings_panel(r2, f)
    assert np.isnan(b2[3]).all() and np.allclose(np.delete(b2, 3, 0), np.delete(b0, 3, 0))


def test_pit_forecast_provider_slices_by_month_and_refuses_strangers():
    c1 = np.array([[1, .2, .1], [.2, 1, .3], [.1, .3, 1.0]], np.float32)
    c2 = np.array([[1, .5], [.5, 1.0]], np.float32)
    p = PITForecastCorrelation({pd.Period("2020-01", "M"): (np.array([0, 2, 5]), c1),
                                pd.Period("2020-02", "M"): (np.array([2, 5]), c2)})
    assert np.allclose(p(pd.Timestamp("2020-01-15"), None, assets=np.array([2, 5])), [[1, .3], [.3, 1]])
    assert np.allclose(p(pd.Timestamp("2020-02-03"), None, assets=np.array([2, 5])), c2)
    with pytest.raises(KeyError):
        p(pd.Timestamp("2020-02-03"), None, assets=np.array([0, 2]))  # 0 left the universe
    with pytest.raises(KeyError):
        p(pd.Timestamp("2020-03-02"), None, assets=np.array([2, 5]))
    bad = np.array([[1, .99, -.99], [.99, 1, .99], [-.99, .99, 1.0]], np.float32)
    assert PITForecastCorrelation({pd.Period("2020-01", "M"): (np.arange(3), bad)}).n_repaired == 1


def test_point_in_time_book_entry_exit_and_delisting():
    m, r, member = _churn_market()
    res = _run(m, r, member)
    d, w, trad = res.daily, res.weights, res.meta["tradable"]
    row = lambda t: t - W  # decision day t -> row in daily / weights
    # weights exist only on tradable assets, and every book is neutral over them
    assert (w[~trad] == 0).all()
    assert (d["net_exposure"].abs() < 1e-9).all() and (d["max_factor_exposure"] < 1e-9).all()
    assert d["n_tradable"].tolist() == trad.sum(axis=1).tolist()
    # late listing: not tradable until a full window of returns exists (rows 100..162)
    first = LIST_AT + W - 1
    assert not trad[row(first - 1), NEW] and trad[row(first), NEW]
    assert (w[:row(first), NEW] == 0).all() and np.abs(w[row(first):, NEW]).sum() > 0
    # index entry: tradable as soon as it joins (its returns pre-date the join)
    assert not trad[row(JOIN_AT - 1), JOIN] and trad[row(JOIN_AT), JOIN]
    # index exit: closed out at the rebalance, cost charged as forced turnover
    assert trad[row(LEAVE_AT - 1), LEAVE] and not trad[row(LEAVE_AT), LEAVE]
    assert d["forced_turnover"].iloc[row(LEAVE_AT)] == pytest.approx(abs(w[row(LEAVE_AT - 1), LEAVE]))
    assert (w[row(LEAVE_AT):, LEAVE] == 0).all()
    # delisting: held on the last day with a return, earns 0 on the missing day, then out
    assert d["n_no_return_next"].iloc[row(DELIST_AT)] == 1 and trad[row(DELIST_AT), GONE]
    assert not trad[row(DELIST_AT + 1), GONE]
    ledger = np.einsum("ij,ij->i", w, np.nan_to_num(r[W + 1:W + 1 + len(d)]))
    assert np.allclose(d["gross"], ledger)
    turnover = np.abs(np.diff(np.vstack([np.zeros(N), w]), axis=0)).sum(1)
    assert np.allclose(d["turnover"], turnover)
    assert np.allclose(d["net"], d["gross"] - res.config.risk.tc * turnover)


def test_point_in_time_has_no_look_ahead_past_t_plus_1():
    m, r, member = _churn_market()
    base = _run(m, r, member).weights
    t = 125  # a decision day after the delisting and before the exit
    m2, r2, member2 = _churn_market()
    m2.factors[t + 2:] += 0.05
    r2[t + 2:] = np.where(np.isnan(r2[t + 2:]), np.nan, r2[t + 2:] * -3.0)
    w2 = _run(m2, r2, member2).weights
    assert np.allclose(w2[:t + 1 - W], base[:t + 1 - W])
    assert not np.allclose(w2[t + 3 - W], base[t + 3 - W])


def test_fixed_and_pit_all_true_membership_agree():
    m = make_market(N, T, n_factors=2, seed=2)
    fixed = _run(m, m.returns, None)
    pit = _run(m, m.returns, np.ones((T, N), bool))
    assert np.allclose(fixed.weights, pit.weights)
    with pytest.raises(ValueError, match="universe"):
        _run(m, np.where(np.arange(T)[:, None] < 90, np.nan, m.returns), None)


def test_horse_race_on_a_changing_universe():
    m, r, member = _churn_market()
    trad = eligibility_matrix(r, member, W)
    race = covariance_horse_race(m.dates, r, {
        "raw_daily": raw_daily_builder(W),
        "trailing_pca": smoothed_monthly_builder(TrailingCorrelation(window=W, estimator="pca")),
        "oracle": smoothed_monthly_builder(OracleCorrelation(m)),
    }, start=W, tradable=trad)
    assert set(race.index) == {"raw_daily", "trailing_pca", "oracle"} and np.isfinite(race["realized_vol_annual"]).all()


def test_floor_eigenvalues_conditions_a_near_singular_correlation():
    from saf.risk.covariance import check_correlation, floor_eigenvalues

    rng = np.random.default_rng(0)
    b = rng.standard_normal((40, 3))
    c = b @ b.T + 1e-6 * np.eye(40)  # three factors and almost no idiosyncratic part
    sd = np.sqrt(np.diag(c))
    c = c / np.outer(sd, sd)
    assert np.linalg.eigvalsh(c)[0] < 1e-5
    f = floor_eigenvalues(c, 0.1)
    check_correlation(f)
    assert np.allclose(np.diag(f), 1) and np.allclose(f, f.T)
    assert np.linalg.eigvalsh(f)[0] > 0.05  # near the floor; unit-diagonal rescaling lowers it a little
    healthy = 0.7 * np.eye(40) + 0.3
    assert floor_eigenvalues(healthy, 0.1) is healthy and floor_eigenvalues(c, 0.0) is c


def test_pit_provider_floors_every_month_and_counts_them():
    rng = np.random.default_rng(1)
    b = rng.standard_normal((20, 2))
    c = b @ b.T + 1e-7 * np.eye(20)
    sd = np.sqrt(np.diag(c))
    c = (c / np.outer(sd, sd)).astype(np.float32)
    healthy = (0.6 * np.eye(20) + 0.4).astype(np.float32)
    fc = {pd.Period("2020-01", "M"): (np.arange(20), c), pd.Period("2020-02", "M"): (np.arange(20), healthy)}
    raw = PITForecastCorrelation(fc)
    floored = PITForecastCorrelation(fc, min_eig=0.1)
    assert raw.n_floored == 0 and floored.n_floored == 1  # only the singular month changed
    a = np.arange(5, 15)
    lo = lambda p, d: np.linalg.eigvalsh(p(pd.Timestamp(d), None, assets=a))[0]
    assert lo(raw, "2020-01-10") < 1e-5 < 0.05 < lo(floored, "2020-01-10")
    assert np.allclose(floored(pd.Timestamp("2020-02-10"), None, assets=a), raw(pd.Timestamp("2020-02-10"), None, assets=a))

import numpy as np
import pandas as pd
import pytest

import saf.regime_features as rf
from saf.realized import daily_block
from saf.regime_features import (block_days, factor_residuals, ff_features, mean_offdiag_corr, pca_spectrum,
                                 read_fred, regime_daily, vix_features, window_features)
from tests.test_realized import synthetic_month


def factor_returns(rows, N, loading, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(rows, 1))
    return loading * f + np.sqrt(1 - loading ** 2) * rng.normal(size=(rows, N))


def test_pca_spectrum_identity_and_one_factor():
    rng = np.random.default_rng(0)
    iid = pca_spectrum(rng.normal(size=(4000, 40)))
    assert iid["pc1_share"] < 0.05 and iid["eff_rank"] > 0.9 and iid["n_factors"] == 0
    one = pca_spectrum(factor_returns(4000, 40, 0.8))
    assert one["pc1_share"] == pytest.approx(0.64, abs=0.03)       # λ_1 / N ≈ ρ + (1 - ρ)/N
    assert one["pc2_5_share"] < iid["pc2_5_share"] * 1.5 and one["eff_rank"] < iid["eff_rank"]
    assert one["n_factors"] >= 1


def test_pca_spectrum_gram_matches_the_correlation_matrix():
    X = factor_returns(30, 60, 0.6, seed=2)                       # rows < N uses the Gram matrix
    out = pca_spectrum(X)
    Z = X / np.sqrt((X ** 2).mean(axis=0))
    lam = np.sort(np.linalg.eigvalsh(Z.T @ Z / 30))[::-1]
    assert out["pc1_share"] == pytest.approx(lam[0] / 60) and out["pc2_5_share"] == pytest.approx(lam[1:5].sum() / 60)
    assert np.isnan(pca_spectrum(X[:, :1])["pc1_share"])


def test_mean_offdiag_corr_matches_the_matrix_average():
    X = factor_returns(200, 12, 0.5)
    X[:, 3] = 0.0                                                  # zero variance is dropped
    C = np.corrcoef(np.delete(X, 3, axis=1).T)
    assert mean_offdiag_corr(X) == pytest.approx(C[np.triu_indices(11, 1)].mean())
    assert np.isnan(mean_offdiag_corr(X[:, :1]))


def test_residual_correlation_removes_the_factor():
    rng = np.random.default_rng(3)
    F = rng.normal(size=(500, 2))
    r = F @ rng.uniform(0.5, 1.5, size=(2, 30)) + 0.5 * rng.normal(size=(500, 30))
    assert mean_offdiag_corr(r) > 0.4
    assert abs(mean_offdiag_corr(factor_residuals(r, F))) < 0.03


def test_ff_features_are_causal_and_use_available_columns():
    idx = pd.bdate_range("2019-01-01", periods=400)
    rng = np.random.default_rng(4)
    ff = pd.DataFrame(rng.normal(0, 0.01, (400, 3)), index=idx, columns=["mktrf", "smb", "hml"])
    out = ff_features(ff)
    assert list(out.columns) == list(rf.FF_COLS) and out["mkt_vol_21"].iloc[:20].isna().all()
    assert out["mkt_vol_21"].iloc[-1] == pytest.approx(ff["mktrf"].iloc[-21:].std() * np.sqrt(252))
    assert out["mkt_ret_21"].iloc[-1] == pytest.approx(ff["mktrf"].iloc[-21:].sum())
    assert (out["mkt_dd_252"].dropna() <= 1e-12).all()
    assert out["style_vol_21"].iloc[-1] == pytest.approx(
        np.sqrt((ff[["smb", "hml"]] ** 2).mean(axis=1).iloc[-21:].mean() * 252))
    cut = ff_features(ff.iloc[:300])                              # a later day never changes an earlier value
    pd.testing.assert_frame_equal(cut, out.iloc[:300])
    assert ff_features(ff[["mktrf"]])["style_vol_21"].isna().all()


def test_window_features_and_regime_daily(monkeypatch):
    monkeypatch.setattr(rf, "MIN_STOCKS", 2)
    months = ["2024-06", "2024-07"]
    blocks = [(m, daily_block(synthetic_month(m, seed=i), m)) for i, m in enumerate(months)]
    days = [d for _, b in blocks for d in block_days(b)]
    perm = blocks[0][1].permnos
    out = window_features(days[:30], perm, pca_window=21, resid_window=63)
    assert 0 < out["pc1_share"] <= 1 and np.isnan(out["rho_63"]) and np.isnan(out["rho_res_63"])
    ff = pd.DataFrame(np.random.default_rng(5).normal(0, 0.01, (len(days), 2)),
                      index=pd.DatetimeIndex([d.date for d in days]), columns=["mktrf", "hml"])
    full = window_features(days, perm, ff=ff, pca_window=21, resid_window=len(days))
    assert -1 <= full["rho_res_63"] <= 1 and -1 <= full["rho_63"] <= 1
    assert full["rho_res_63"] != full["rho_63"]

    M = regime_daily(blocks, lambda m: perm if m == "2024-07" else None, ff=ff, pca_window=10, resid_window=15)
    assert list(M.columns) == ["date", *rf.REGIME_COLS]
    assert len(M) == len(blocks[1][1].dates) and M["date"].is_monotonic_increasing
    assert M["pc1_share"].notna().all()                           # the warm-up month filled the window
    # causal: dropping the last session leaves every earlier row unchanged
    short = [blocks[0], (months[1], daily_block(synthetic_month(months[1], seed=1), months[1]))]
    short[1][1].dates = short[1][1].dates[:-1]
    short[1][1].ptr = short[1][1].ptr[:-1]
    short[1][1].kept = short[1][1].kept[:-1]
    M2 = regime_daily(short, lambda m: perm if m == "2024-07" else None, ff=ff, pca_window=10, resid_window=15)
    pd.testing.assert_frame_equal(M2, M.iloc[:-1].reset_index(drop=True))


def test_read_fred_and_vix_changes(tmp_path):
    idx = pd.bdate_range("2019-01-01", periods=400)
    rng = np.random.default_rng(6)
    v = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.03, 400)) + 2.8), index=idx)
    f = tmp_path / "vixcls.csv"
    raw = v.copy().astype(object)
    raw.iloc[100] = "."                                           # a holiday, FRED's missing mark
    pd.DataFrame({"observation_date": idx.strftime("%Y-%m-%d"), "VIXCLS": raw.to_numpy()}).to_csv(f, index=False)
    got = read_fred(f)
    assert got.isna().sum() == 1 and got.index[0] == idx[0] and got.iloc[0] == pytest.approx(v.iloc[0])

    out = vix_features(got, calendar=idx)
    assert list(out.columns) == ["dvix_5", "dvix_21"] == list(rf.VIX_COLS)      # changes only, no level
    assert out["dvix_5"].iloc[-1] == pytest.approx(np.log(v.iloc[-1] / v.iloc[-6]))
    assert out["dvix_21"].iloc[-1] == pytest.approx(np.log(v.iloc[-1] / v.iloc[-22]))
    assert out["dvix_5"].iloc[:5].isna().all() and out["dvix_21"].iloc[:21].isna().all()
    # the holiday is carried one session, so the change over it is finite
    assert out["dvix_5"].iloc[100] == pytest.approx(np.log(v.iloc[99] / v.iloc[95]))
    cut = vix_features(got.iloc[:300], calendar=idx[:300])        # causal
    pd.testing.assert_frame_equal(cut, out.iloc[:300])


def test_regime_daily_adds_the_vix_changes(monkeypatch):
    monkeypatch.setattr(rf, "MIN_STOCKS", 2)
    b = daily_block(synthetic_month("2024-07"), "2024-07")
    idx = pd.DatetimeIndex(b.dates)
    vix = pd.Series(np.linspace(15, 25, len(idx)), index=idx)
    M = regime_daily([("2024-07", b)], lambda m: b.permnos, vix=vix, pca_window=5, resid_window=5)
    assert M["dvix_5"].iloc[5:].notna().all() and M["mkt_vol_21"].isna().all()
    assert "vix_log" not in M.columns
    assert regime_daily([("2024-07", b)], lambda m: b.permnos, pca_window=5, resid_window=5)["dvix_5"].isna().all()

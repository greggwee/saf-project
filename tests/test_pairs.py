import numpy as np
import pandas as pd
import pytest

from saf.factor import factor_correlation, projection
from saf.folds import fold_masks, make_folds, standardize
from saf.grid import nyse_sessions
from saf.pairs import (
    COLUMNS,
    EXP,
    FEATURES,
    TARGET,
    frc_features,
    load_window,
    pair_table,
    realized_features,
    sector_features,
)
from saf.realized import daily_block
from tests.test_realized import synthetic_month


def blocks(months, seed=0):
    return [daily_block(synthetic_month(m, seed=seed + k), m) for k, m in enumerate(months)]


def features_of(bl, month):
    tau, first = nyse_sessions(month).index[[-1, 0]]
    win = load_window(bl, bl[-1].permnos, tau)
    return realized_features(win, first)


def test_projection_and_frc():
    rng = np.random.default_rng(0)
    L = rng.normal(size=(6, 2))
    P = projection(L)
    assert np.allclose(P @ P, P) and np.allclose(P @ L, L)
    X = rng.normal(size=(40, 6))
    C = X.T @ X
    # full-rank loadings span everything: FRC equals the correlation of C
    R, n_fill = factor_correlation(C, np.eye(6), np.ones(6, bool))
    d = np.sqrt(np.diag(C))
    assert n_fill == 0 and np.allclose(R, np.clip(C / np.outer(d, d), -1, 1))
    C[0, 1] = C[1, 0] = np.nan
    valid = np.array([True] * 5 + [False])
    R, n_fill = factor_correlation(C, L, valid)
    assert n_fill == 2 and np.isnan(R[5]).all() and np.allclose(np.diag(R)[:5], 1)


def test_sector_features():
    F = np.array([[1, .2, .4, .9], [.2, 1, .6, .9], [.4, .6, 1, .9], [.9, .9, .9, 1]])
    feats = {k: F for k in EXP}
    out = sector_features(feats, np.array([10, 10, 10, 0]))
    S = out["ExpScRC_d"]
    assert S[0, 1] == pytest.approx(0.4) and S[1, 2] == pytest.approx(0.4)   # mean of .2, .4, .6
    assert S[0, 3] == 0 and S[3, 3] == 0                                     # unknown sector -> 0
    out = sector_features(feats, np.array([10, 15, 10, 15]))
    assert out["ExpScRCneg_q"][0, 1] == 0 and out["ExpScRCneg_q"][0, 2] == pytest.approx(0.4)


def test_pair_table_schema_and_weights():
    N = 4
    mats = {k: np.full((N, N), 0.3) for k in FEATURES}
    mats[TARGET] = np.full((N, N), 0.5)
    mats[TARGET][0, 1] = np.nan                                               # no target -> nullable label
    df = pair_table("2024-07", np.array([10, 20, 30, 40]), mats, np.array([10, 10, 20, 0]),
                    np.array([1.0, 2.0, 3.0, 100.0]), np.array([500, 20, 500, 500]), np.full((N, N), 21))
    assert list(df.columns) == COLUMNS and len(df) == 6
    assert df.loc[(df.permno_i == 10) & (df.permno_j == 20), TARGET].isna().all()
    assert (df["permno_i"] < df["permno_j"]).all()
    assert df["w_vw"].sum() == pytest.approx(1)
    mw = dict(zip([10, 20, 30, 40], np.minimum([1, 2, 3, 100], np.quantile([1, 2, 3, 100], 0.9))))
    total = sum(mw[i] * mw[j] for i, j in zip(df.permno_i, df.permno_j))
    r = df[(df.permno_i == 30) & (df.permno_j == 40)].iloc[0]
    assert r["w_vw"] == pytest.approx(mw[30] * mw[40] / total) and r["mcap_j"] == 100
    assert df.loc[(df.permno_i == 20) & (df.permno_j == 30), "hist_days_min"].item() == 20
    assert df.dtypes["RC_d"] == np.float32 and df.dtypes["hist_days_min"] == np.int16


def test_features_have_unit_diagonal_and_bounds():
    bl = blocks(["2024-05", "2024-06", "2024-07"])
    feats, _covs, _kept, n_month = features_of(bl, "2024-07")
    for k, F in feats.items():
        assert np.nanmax(np.abs(F)) <= 1
        assert np.allclose(np.diag(F), 1), k
    assert n_month[0, 1] == len(nyse_sessions("2024-07"))


def test_no_lookahead():
    """Features of month t are unchanged when every block after tau is replaced."""
    months = ["2024-05", "2024-06", "2024-07"]
    a = blocks(months + ["2024-08"], seed=0)
    b = blocks(months + ["2024-08"], seed=0)
    b[-1] = daily_block(synthetic_month("2024-08", seed=99), "2024-08")      # shifted future data
    b[-1].R *= 3
    fa, ca, _, _ = features_of(a, "2024-07")
    fb, cb, _, _ = features_of(b, "2024-07")
    for k in fa:
        assert np.array_equal(fa[k], fb[k], equal_nan=True), k
    L = np.random.default_rng(1).normal(size=(4, 2))
    kept = {h: np.full(4, 30) for h in ca}
    ra, _ = frc_features(ca, kept, L)
    rb, _ = frc_features(cb, kept, L)
    for k in ra:
        assert np.array_equal(ra[k], rb[k], equal_nan=True)


def test_folds_and_standardize():
    f = make_folds("2026-05")
    assert f["test_year"].tolist() == list(range(2015, 2027))
    r = f.iloc[0]
    assert (r.train_first, r.train_last, r.valid_first, r.valid_last, r.test_last) == \
        ("2010-01", "2013-11", "2014-01", "2014-11", "2015-12")
    assert f.iloc[-1]["test_last"] == "2026-05"
    months = pd.period_range("2010-01", "2015-12", freq="M").to_timestamp()
    df = pd.DataFrame({"month": np.repeat(months, 3)})
    for c in FEATURES:
        df[c] = np.arange(len(df), dtype=float)
    tr, va, te = fold_masks(df, r)
    assert not df.loc[tr, "month"].isin([pd.Timestamp("2013-12-01")]).any()
    assert va.sum() == 33 and te.sum() == 36
    s_tr, _s_va, s_te = standardize(df, r)
    assert s_tr["RC_d"].mean() == pytest.approx(0, abs=1e-6) and s_tr["RC_d"].std() == pytest.approx(1)
    mu, sd = df.loc[tr, "RC_d"].mean(), df.loc[tr, "RC_d"].std()
    assert s_te["RC_d"].iloc[0] == pytest.approx((df.loc[te, "RC_d"].iloc[0] - mu) / sd)

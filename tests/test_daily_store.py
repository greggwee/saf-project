"""The denoised-store input gives the same features as the 15-min returns when it holds their RCov."""
import numpy as np
import pandas as pd
import pytest

from saf.daily_store import DailyStore, MatrixWindow, write_store
from saf.pairs import FEATURES, TARGET, realized_features, target_matrix
from saf.realized import ANNUALIZATION, Window, daily_block
from tests.test_realized import synthetic_month

MONTHS = ["2023-12", "2024-01"]                        # crosses a year file boundary


def blocks_and_store(tmp_path, drop=None):
    """Daily blocks of MONTHS and a store holding their daily RCov / RCov^- (NaN where not kept),
    with the store's assets in a different order than the blocks' permnos."""
    blocks = [daily_block(synthetic_month(m, seed=k, drop=drop), m) for k, m in enumerate(MONTHS)]
    union = np.unique(np.concatenate([b.permnos for b in blocks]))   # point-in-time union universe
    order = union[::-1]                                  # store order differs from sorted permnos
    dates, cov, semi = [], [], []
    for b in blocks:
        w = Window.from_blocks([b], order)               # this month's returns on the union, 0 if absent
        for d in range(len(b.dates)):
            r = w.R[w.day == d]
            rn = np.minimum(r, 0)
            c, s = ANNUALIZATION * r.T @ r, ANNUALIZATION * rn.T @ rn
            dead = ~w.kept[d]
            c[dead, :] = c[:, dead] = np.nan
            s[dead, :] = s[:, dead] = np.nan
            dates.append(b.dates[d])
            cov.append(c)
            semi.append(s)
    write_store(tmp_path / "daily", order, dates, np.array(cov), np.array(semi), {"estimator": "realized_cov"})
    return blocks, DailyStore(tmp_path / "daily")


def test_store_window_reproduces_return_features(tmp_path):
    drop = {(20, pd.Timestamp("2024-01-08")), (30, pd.Timestamp("2024-01-09")),
            (40, pd.Timestamp("2023-12-15"))}
    blocks, store = blocks_and_store(tmp_path, drop)
    permnos = np.array([10, 20, 30, 40, 99])           # 99 is in neither input
    tau, first = pd.Timestamp("2024-01-31"), pd.Timestamp("2024-01-02")
    w_ret = Window.from_blocks(blocks, permnos, end=tau).tail(30)
    w_mat = store.window(permnos, end=tau, n_days=30)
    assert np.array_equal(w_ret.dates, w_mat.dates) and np.array_equal(w_ret.kept, w_mat.kept)
    f_ret, c_ret, k_ret, n_ret = realized_features(w_ret, first)
    f_mat, c_mat, k_mat, n_mat = realized_features(w_mat, first)
    for name in f_ret:
        np.testing.assert_allclose(f_mat[name], f_ret[name], atol=1e-5, equal_nan=True, err_msg=name)
    for h in c_ret:
        np.testing.assert_allclose(c_mat[h], c_ret[h], rtol=1e-5, equal_nan=True)
        assert np.array_equal(k_mat[h], k_ret[h])
    assert np.array_equal(n_mat, n_ret)
    assert np.all(np.isnan(f_mat["RC_m"][4, :4]))       # absent stock never kept


def test_point_in_time_entry(tmp_path):
    """A stock that joins the index in January (no December data: NaN rows in a union-universe store)
    gets the same features as from the returns, and the month-t horizons only use its January days."""
    from saf.grid import nyse_sessions
    drop = {(40, d) for d in nyse_sessions("2023-12").index}
    blocks, store = blocks_and_store(tmp_path, drop)
    permnos = np.array([10, 20, 30, 40])
    tau, first = pd.Timestamp("2024-01-31"), pd.Timestamp("2024-01-02")
    w_ret = Window.from_blocks(blocks, permnos, end=tau)
    w_mat = store.window(permnos, end=tau, n_days=500)
    assert not w_mat.kept[: len(nyse_sessions("2023-12")), 3].any()
    f_ret, _, k_ret, _ = realized_features(w_ret, first)
    f_mat, _, k_mat, _ = realized_features(w_mat, first)
    for name in f_ret:
        np.testing.assert_allclose(f_mat[name], f_ret[name], atol=1e-5, equal_nan=True, err_msg=name)
    assert np.isfinite(f_mat["RC_m"][0, 3]) and k_mat["m"][3] == k_ret["m"][3]


def test_store_target_matches(tmp_path):
    blocks, store = blocks_and_store(tmp_path)
    permnos = blocks[1].permnos
    t_ret = target_matrix(Window.from_blocks(blocks[1:], permnos))
    t_mat = target_matrix(store.window(permnos, "2024-01-01", "2024-01-31"))
    np.testing.assert_allclose(t_mat, t_ret, atol=1e-5, equal_nan=True)


def test_window_slicing(tmp_path):
    _, store = blocks_and_store(tmp_path)
    assert store.years() == [2023, 2024]
    w = store.window([10, 20], end="2024-01-05", n_days=5)
    assert len(w.dates) == 5 and pd.Timestamp(w.dates[-1]) <= pd.Timestamp("2024-01-05")
    assert pd.Timestamp(w.dates[0]).year == 2023     # window reaches back into the previous year
    assert isinstance(w.tail(2), MatrixWindow) and len(w.tail(2).dates) == 2
    assert len(store.window([10], start="2030-01-01").dates) == 0
    assert store.meta["estimator"] == "realized_cov"


def test_missing_store(tmp_path):
    with pytest.raises(FileNotFoundError):
        DailyStore(tmp_path / "nope")


def test_feature_list_unchanged():
    assert len(FEATURES) == 25 and TARGET == "target_RC_next"

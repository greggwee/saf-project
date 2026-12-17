import numpy as np
import pandas as pd
import pytest

from saf.grid import nyse_sessions, session_grid
from saf.realized import (ANNUALIZATION, MIN_DAYS, DailyBlock, Window, corr_from, daily_block, exp_weights,
                          horizon_weights)

PERMNOS = [10, 20, 30, 40]


def synthetic_month(month, seed=0, drop=None, holes=None):
    """Adjusted-panel rows of ``month`` for 4 stocks with correlated random returns.

    ``drop``: {(permno, date)} stock-days absent; ``holes``: {(permno, date): k} first k 15-min
    returns of that day set to NaN."""
    rng = np.random.default_rng(seed)
    rows = []
    for d, close in nyse_sessions(month)["close"].items():
        g = session_grid(d, close)
        f = rng.normal(0, 0.002, len(g))
        for i, p in enumerate(PERMNOS):
            if drop and (p, d) in drop:
                continue
            r = 0.5 * f + rng.normal(0, 0.002, len(g)) * (1 + i / 2)
            r15 = r.copy()
            r15[0] = np.nan
            on = np.full(len(g), np.nan)
            on[0] = r[0]
            k = (holes or {}).get((p, d), 0)
            r15[1:1 + k] = np.nan
            rows.append(pd.DataFrame({"permno": p, "date": d, "grid_time": g, "ret_15m": r15,
                                      "ret_overnight_adj": on}))
    return pd.concat(rows, ignore_index=True)


def brute_daily(block):
    """List of (RCov_d N x N, kept_d) from the block, one per day."""
    out = []
    for d in range(len(block.dates)):
        r = block.R[block.ptr[d]:block.ptr[d + 1]].astype(np.float64)
        out.append((ANNUALIZATION * r.T @ r, block.kept[d]))
    return out


def test_block_half_day_holiday_and_keep_rule():
    d3, d5 = pd.Timestamp("2024-07-03"), pd.Timestamp("2024-07-05")
    df = synthetic_month("2024-07", holes={(20, d5): 2, (30, d5): 3}, drop={(40, d3)})
    b = daily_block(df, "2024-07")
    dates = pd.DatetimeIndex(b.dates)
    assert pd.Timestamp("2024-07-04") not in dates                        # holiday absent
    i3, i5 = dates.get_loc(d3), dates.get_loc(d5)
    assert b.ptr[i3 + 1] - b.ptr[i3] == 15 and b.ptr[i5 + 1] - b.ptr[i5] == 27   # half day: 15 returns
    assert b.kept[i5].tolist() == [True, True, False, True]               # 2 missing kept, 3 dropped
    assert not b.kept[i3, 3]                                              # absent stock-day
    assert np.all(b.R[b.ptr[i5]:b.ptr[i5 + 1], 2] == 0)                   # dropped day zeroed
    assert b.R[b.ptr[i5] + 1, 1] == 0                                     # missing return in kept day = 0
    # row 0 of each day is the overnight return
    first = df[(df["permno"] == 10) & (df["date"] == d5)].iloc[0]
    assert b.R[b.ptr[i5], 0] == pytest.approx(first["ret_overnight_adj"], rel=1e-6)


def test_block_roundtrip(tmp_path):
    b = daily_block(synthetic_month("2024-07"), "2024-07")
    b.save(tmp_path / "x.npz")
    c = DailyBlock.load(tmp_path / "x.npz")
    assert np.array_equal(b.R, c.R) and np.array_equal(b.kept, c.kept) and np.array_equal(b.dates, c.dates)


def test_daily_rcov_psd_and_unit_diagonal():
    b = daily_block(synthetic_month("2024-07"), "2024-07")
    for C, k in brute_daily(b):
        assert np.allclose(C, C.T) and np.linalg.eigvalsh(C).min() > -1e-12
    w = Window.from_blocks([b], b.permnos)
    R = w.correlation(horizon_weights(w, "m", "2024-07-01"), min_days=MIN_DAYS["m"])
    assert np.allclose(np.diag(R), 1)


@pytest.mark.parametrize("negative", [False, True])
def test_window_matches_brute_force_with_missing_days(negative):
    drop = {(20, pd.Timestamp("2024-07-08")), (30, pd.Timestamp("2024-07-09")), (30, pd.Timestamp("2024-07-10"))}
    b = daily_block(synthetic_month("2024-07", seed=3, drop=drop), "2024-07")
    w = Window.from_blocks([b], b.permnos)
    wts = exp_weights(5, len(w.dates))
    got = w.correlation(wts, negative=negative)
    N = len(b.permnos)
    exp = np.full((N, N), np.nan)
    for i in range(N):
        for j in range(N):
            S = Ai = Aj = 0.0
            for d in range(len(b.dates)):
                if not (b.kept[d, i] and b.kept[d, j]):
                    continue                                            # renormalise over common days
                r = b.R[b.ptr[d]:b.ptr[d + 1]].astype(np.float64)
                r = np.minimum(r, 0) if negative else r
                S += wts[d] * r[:, i] @ r[:, j]
                Ai += wts[d] * r[:, i] @ r[:, i]
                Aj += wts[d] * r[:, j] @ r[:, j]
            exp[i, j] = S / np.sqrt(Ai * Aj)
    assert np.allclose(got, np.clip(exp, -1, 1))


def test_horizon_min_days_and_covariance():
    days = nyse_sessions("2024-07").index
    drop = {(40, d) for d in days[:10]}                                   # 40 kept on 12 days < 15
    b = daily_block(synthetic_month("2024-07", drop=drop), "2024-07")
    w = Window.from_blocks([b], b.permnos)
    R = w.correlation(np.ones(len(w.dates)), min_days=MIN_DAYS["m"])
    assert np.isnan(R[0, 3]) and np.isfinite(R[0, 1])
    C = w.covariance(np.ones(len(w.dates)))
    daily = brute_daily(b)
    common = [c[0, 3] for c, k in daily if k[0] and k[3]]
    assert C[0, 3] == pytest.approx(np.mean(common))
    assert C[3, 3] == pytest.approx(np.mean([c[3, 3] for c, k in daily if k[3]]))


def test_exp_weights():
    w = exp_weights(1, 500)
    assert w.sum() == pytest.approx(1) and w[-1] == pytest.approx(w[-2] * 2)   # lambda = log 2
    assert len(exp_weights(63, 20)) == 20 and exp_weights(63, 20)[-1] > exp_weights(63, 20)[0]


def test_window_alignment_and_tail():
    b1 = daily_block(synthetic_month("2024-06", seed=1), "2024-06")
    df = synthetic_month("2024-07", seed=2)
    b2 = daily_block(df[df["permno"] != 40], "2024-07")                    # 40 leaves in July
    w = Window.from_blocks([b1, b2], np.array([10, 40, 99]))
    assert w.kept[:, 2].sum() == 0                                         # never present
    assert w.kept[:len(b1.dates), 1].all() and not w.kept[len(b1.dates):, 1].any()
    t = w.tail(5)
    assert len(t.dates) == 5 and t.R.shape[0] == int(np.diff(b2.ptr)[-5:].sum())
    assert np.array_equal(t.dates, w.dates[-5:])


def test_corr_from_clips_and_nan():
    S = np.array([[1.0, 2.0], [2.0, 0.0]])
    A = np.array([[1.0, 1.0], [0.0, 0.0]])
    R = corr_from(S, A)
    assert np.isnan(R[1, 1]) and np.isnan(R[0, 1])

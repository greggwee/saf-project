"""Rolling k-day sample correlations for the shrinkage benchmark (saf.sample_corr)."""
import numpy as np
import pandas as pd

from saf.realized import Window, daily_block
from saf.sample_corr import sample_columns, sample_corr_rows, sample_correlations
from tests.test_realized import synthetic_month


def _window():
    blocks = [daily_block(synthetic_month(m, seed=s), m) for s, m in enumerate(("2024-06", "2024-07"))]
    return Window.from_blocks(blocks, blocks[0].permnos)


def test_k_day_correlation_is_the_equal_weight_correlation_of_the_last_k_sessions():
    win = _window()
    mats = sample_correlations(win, (5, 10, 30))
    for k, C in mats.items():
        w = win.tail(k)
        ref = w.correlation(np.ones(len(w.dates)))
        np.testing.assert_allclose(C, ref, equal_nan=True)
        assert np.allclose(np.diag(C), 1.0)
    # brute force for k = 5: pooled 15-min + overnight returns of the last 5 sessions
    w = win.tail(5)
    R = w.R
    S = R.T @ R
    np.testing.assert_allclose(mats[5], np.clip(S / np.sqrt(np.outer(np.diag(S), np.diag(S))), -1, 1), atol=1e-10)
    assert sample_columns((5, 10)) == ["SC_5", "SC_10"]


def test_min_days_rule_gives_nan_for_short_history():
    win = _window()
    mats = sample_correlations(win, (500,))                       # 0.6 * 500 = 300 common days needed
    off = ~np.eye(len(win.permnos), dtype=bool)
    assert np.isnan(mats[500][off]).all()


def test_rows_follow_the_pairs_and_missing_stocks_are_nan():
    permnos = np.array([10, 20, 30])
    C = np.array([[1, .1, .2], [.1, 1, .3], [.2, .3, 1]])
    df = sample_corr_rows(pd.Timestamp("2024-07-31"), permnos, {5: C}, [10, 20, 10], [30, 30, 99])
    assert list(df.columns) == ["month", "i", "j", "SC_5"]
    np.testing.assert_allclose(df["SC_5"].to_numpy()[:2], [0.2, 0.3], rtol=1e-6)
    assert np.isnan(df["SC_5"].iloc[2])

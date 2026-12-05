"""Rolling k-day sample correlations for the shrinkage benchmark (not model features).

For month t with feature date tau (last NYSE session of t) and the pairs of t, ``SC_<k>`` is the
realized correlation of the last k sessions up to tau: equal day weights over those sessions, the
same daily return matrices (15-min returns plus the adjusted overnight return) and missing-day
rules as the RC features (:mod:`saf.realized`), so SC_21 is close to RC_m. A pair needs at least
``ceil(MIN_DAY_FRAC * k)`` common kept days, else NaN. Values in [-1, 1]; timestamps are NYSE
sessions (America/New_York).

The shrinkage benchmark (`saf.corrlib.models.shrinkage`) also uses RC_d, RC_w and RC_m (k = 1, 5
and the month's sessions) from the feature panel, so it runs without this file.
"""
import math

import numpy as np
import pandas as pd

#: Window lengths k (trading days) of the SC_<k> columns.
SAMPLE_K = (10, 42, 63, 126, 252)
MIN_DAY_FRAC = 0.6


def sample_columns(ks=SAMPLE_K) -> list[str]:
    return [f"SC_{k}" for k in ks]


def sample_correlations(win, ks=SAMPLE_K) -> dict:
    """k -> (N, N) correlation over the last k sessions of ``win`` (a :class:`saf.realized.Window`
    ending at tau, with at least max(ks) sessions when available)."""
    out = {}
    for k in ks:
        w = win.tail(k)
        out[k] = w.correlation(np.ones(len(w.dates)), min_days=max(1, math.ceil(MIN_DAY_FRAC * k)))
    return out


def sample_corr_rows(month_end, permnos, mats: dict, i_perm, j_perm) -> pd.DataFrame:
    """Long rows (month, i, j, SC_<k>...) for the pairs (i_perm, j_perm) of one month.

    ``month_end``: Timestamp of the origin month's end (the model inputs' ``month``); ``permnos``
    (N,) sorted, the rows / columns of every matrix in ``mats`` (k -> N x N). Pairs whose stock is
    not in ``permnos`` get NaN.
    """
    permnos = np.asarray(permnos, np.int64)
    i_perm, j_perm = np.asarray(i_perm, np.int64), np.asarray(j_perm, np.int64)
    a = np.minimum(np.searchsorted(permnos, i_perm), len(permnos) - 1)
    b = np.minimum(np.searchsorted(permnos, j_perm), len(permnos) - 1)
    ok = (permnos[a] == i_perm) & (permnos[b] == j_perm)
    out = pd.DataFrame({"month": pd.Timestamp(month_end), "i": i_perm, "j": j_perm})
    for k, C in mats.items():
        v = np.full(len(i_perm), np.nan, np.float32)
        v[ok] = C[a[ok], b[ok]]
        out[f"SC_{k}"] = v
    return out

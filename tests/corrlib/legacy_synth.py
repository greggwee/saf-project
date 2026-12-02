"""Synthetic inputs with planted structure.

- a two-state Markov regime visible in M (column 'zbar' rises with stress)
- coefficients of y on x differ by regime, and in the calm state by a threshold
  of 0.5 on Z column 'pair_char'
- label noise on top
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from saf.corrlib.legacy import Inputs

GAP = 21


def make_synthetic(n_assets: int = 10, n_days: int = 900, n_folds: int = 2, seed: int = 0,
                   noise: float = 0.03, test_frac: float = 0.15):
    rng = np.random.default_rng(seed)
    assets = [f"A{k:02d}" for k in range(n_assets)]
    pairs = list(itertools.combinations(assets, 2))
    P, T = len(pairs), n_days

    # regime path
    state = np.zeros(T, int)
    for t in range(1, T):
        state[t] = state[t - 1] if rng.random() < 0.985 else 1 - state[t - 1]
    zbar = 0.2 + 0.4 * state + 0.06 * rng.normal(size=T)
    logvol = -4.0 + 0.8 * state + 0.15 * rng.normal(size=T)
    days = np.arange(T)
    M = pd.DataFrame({"zbar": zbar, "logvol": logvol}, index=pd.Index(days, name="t"))

    # pair characteristics
    pair_char = rng.uniform(size=P)
    sector = rng.integers(0, 3, size=n_assets)
    same = np.array([float(sector[assets.index(a)] == sector[assets.index(b)]) for a, b in pairs])

    # HAR-like features: slow level + faster noise, per pair-day
    mu = 0.2 + 0.25 * same
    har_m = mu[None, :] + 0.08 * np.cumsum(rng.normal(size=(T, P)) * 0.1, axis=0) / np.sqrt(np.arange(1, T + 1))[:, None]
    har_w = har_m + 0.05 * rng.normal(size=(T, P))
    har_d = har_w + 0.08 * rng.normal(size=(T, P))
    extra = rng.normal(size=(T, P))

    s = state[:, None]
    hi = (pair_char[None, :] >= 0.5)
    y_calm = np.where(hi, 0.30 + 0.60 * har_d + 0.10 * har_m, 0.05 + 0.15 * har_d + 0.55 * har_m)
    y_stress = 0.40 + 0.45 * har_d + 0.30 * har_m
    y = np.where(s == 1, y_stress, y_calm) + noise * rng.normal(size=(T, P))
    y = np.clip(y, -0.95, 0.95)

    idx = pd.MultiIndex.from_tuples([(t, a, b) for t in days for a, b in pairs], names=["t", "i", "j"])
    X = pd.DataFrame({"har_d": har_d.ravel(), "har_w": har_w.ravel(), "har_m": har_m.ravel(),
                      "extra": extra.ravel()}, index=idx)
    Z = pd.DataFrame({"pair_char": np.tile(pair_char, T), "same_sector": np.tile(same, T)}, index=idx)
    ys = pd.Series(y.ravel(), index=idx, name="y")

    # walk-forward folds with a GAP-day embargo, test window at the end
    n_test = int(T * test_frac)
    test_days = days[T - n_test:]
    usable = T - n_test - GAP
    val_len = usable // (n_folds + 2)
    folds = []
    for k in range(n_folds):
        val_end = usable - (n_folds - 1 - k) * val_len
        val_start = val_end - val_len
        folds.append((days[: val_start - GAP], days[val_start:val_end]))
    inp = Inputs(X=X, y=ys, Z=Z, M=M, har_cols=["har_d", "har_w", "har_m"], folds=folds,
                 test_days=test_days)
    truth = {"state": state, "threshold": 0.5, "split_col": "pair_char"}
    return inp, truth

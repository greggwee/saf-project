"""Pair subsampling for large universes (SPEC models/, Scale).

Subsampling is by pair, not by row: a sampled pair keeps its full history.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def subsample_pairs(pairs: np.ndarray, strata: np.ndarray, n_pairs: int | None,
                    min_per_pool: int = 500, seed: int = 0) -> np.ndarray:
    """Boolean row mask keeping whole pairs.

    Each pair is assigned to its most frequent stratum (e.g. its leaf). Every
    stratum keeps min(min_per_pool, pairs available); the rest of the budget is
    shared in proportion to stratum size.
    """
    pairs = np.asarray(pairs)
    if n_pairs is None:
        return np.ones(len(pairs), bool)
    df = pd.DataFrame({"pair": pairs, "s": np.asarray(strata)})
    of = df.groupby(["pair", "s"]).size().reset_index().sort_values(0, ascending=False) \
        .drop_duplicates("pair").set_index("pair")["s"]
    if len(of) <= n_pairs:
        return np.ones(len(pairs), bool)
    rng = np.random.default_rng(seed)
    sizes = of.value_counts().sort_index()
    base = np.minimum(sizes, min_per_pool)
    left = max(n_pairs - int(base.sum()), 0)
    room = sizes - base
    extra = (room / room.sum() * left).astype(int) if room.sum() > 0 else room * 0
    chosen = []
    for s in sizes.index:
        members = np.sort(of.index[of.to_numpy() == s].to_numpy())
        k = int(min(sizes[s], base[s] + extra[s]))
        chosen.append(rng.choice(members, size=k, replace=False))
    return np.isin(pairs, np.concatenate(chosen))

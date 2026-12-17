"""Pair subsampling (stratified by pool) for large universes."""
from __future__ import annotations

import numpy as np
import pandas as pd


def subsample_pairs(index: pd.MultiIndex, labels, n_pairs: int, min_per_pool: int = 500,
                    seed: int = 0) -> np.ndarray:
    """Boolean row mask keeping whole pairs (full history).

    Each pair is assigned to its most frequent pool label. Every pool keeps
    min(min_per_pool, pairs available); the remaining budget is shared in
    proportion to pool size.
    """
    rng = np.random.default_rng(seed)
    pair = pd.MultiIndex.from_arrays([index.get_level_values("i"), index.get_level_values("j")])
    df = pd.DataFrame({"pair": pair.to_flat_index(), "pool": np.asarray(labels)})
    pool_of = df.groupby("pair")["pool"].agg(lambda s: s.value_counts().index[0])
    if len(pool_of) <= n_pairs:
        return np.ones(len(index), bool)
    chosen = []
    sizes = pool_of.value_counts()
    base = {p: min(min_per_pool, c) for p, c in sizes.items()}
    left = max(n_pairs - sum(base.values()), 0)
    extra_cap = sizes - pd.Series(base)
    share = (extra_cap / extra_cap.sum() * left).astype(int) if extra_cap.sum() > 0 else extra_cap * 0
    for p, c in sizes.items():
        k = int(min(c, base[p] + share.get(p, 0)))
        members = pool_of.index[pool_of.to_numpy() == p].to_numpy()
        chosen.extend(rng.choice(members, size=k, replace=False).tolist())
    return df["pair"].isin(set(chosen)).to_numpy()


def day_chunks(days, chunk_days: int = 50):
    uniq = np.unique(np.asarray(days))
    for c in range(0, len(uniq), chunk_days):
        yield uniq[c:c + chunk_days]

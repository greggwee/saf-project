"""Shared helpers for the legs: row keys, feature standardisation, month chunks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..names import CLIP


def origin_ordinals(index: pd.MultiIndex) -> np.ndarray:
    return pd.PeriodIndex(index.get_level_values("t"), freq="M").asi8.copy()


def pair_codes(index: pd.MultiIndex) -> np.ndarray:
    i = index.get_level_values("i").to_numpy(np.int64)
    j = index.get_level_values("j").to_numpy(np.int64)
    return i * 1_000_003 + j


class Standardizer:
    """Train-row moments for the 25 features, shared by every state of a window."""

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = X.mean(0)
        sd = X.std(0)
        self.sd_ = np.where(sd > 0, sd, 1.0)
        return self

    def design(self, X: np.ndarray) -> np.ndarray:
        """[1, (x − mean) / sd]."""
        return np.column_stack([np.ones(len(X)), (X - self.mean_) / self.sd_])

    def to_original(self, theta: np.ndarray) -> np.ndarray:
        """Coefficients (..., p) on the standardised scale -> original feature scale."""
        theta = np.asarray(theta, float)
        slopes = theta[..., 1:] / self.sd_
        icpt = theta[..., 0] - (slopes * self.mean_).sum(-1)
        return np.concatenate([icpt[..., None], slopes], axis=-1)


def month_chunks(origin: np.ndarray, chunk_months: int):
    """Row masks covering `chunk_months` distinct months at a time."""
    months = np.unique(origin)
    for c in range(0, len(months), chunk_months):
        yield np.isin(origin, months[c:c + chunk_months])


def clip(v: np.ndarray) -> np.ndarray:
    return np.clip(v, -CLIP, CLIP)

"""Given inputs: container, validation and target-space transforms.

The library never builds features, labels, HMM series or splits. It only
checks that what it was given is shaped correctly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CLIP = 0.999
INDEX_NAMES = ("t", "i", "j")
TARGET_SPACES = ("raw", "fisher_z")


class InputError(ValueError):
    """Raised when the given inputs are malformed."""


@dataclass
class Inputs:
    """Everything the caller supplies.

    X, y, Z share one MultiIndex (t, i, j) with i < j. M is indexed by day t.
    folds is a list of (train_days, val_days); test_days are held out.
    Folds are assumed already purged and embargoed by the caller.
    """

    X: pd.DataFrame
    y: pd.Series
    Z: pd.DataFrame
    M: pd.DataFrame
    har_cols: list[str]
    folds: list[tuple[np.ndarray, np.ndarray]]
    test_days: np.ndarray = field(default_factory=lambda: np.array([]))
    sort_col: str | None = None

    def __post_init__(self) -> None:
        self.folds = [(np.asarray(tr), np.asarray(va)) for tr, va in self.folds]
        self.test_days = np.asarray(self.test_days)
        if self.sort_col is None and len(self.M.columns):
            self.sort_col = self.M.columns[0]
        validate_inputs(self)

    @property
    def days(self) -> np.ndarray:
        return self.X.index.get_level_values("t").to_numpy()

    def rows(self, days, require_y: bool = True) -> np.ndarray:
        """Boolean row mask for the given days (optionally only rows with a label)."""
        mask = np.isin(self.days, np.asarray(days))
        if require_y:
            mask &= self.y.notna().to_numpy()
        return mask


def validate_inputs(inp: Inputs) -> None:
    X, y, Z, M = inp.X, inp.y, inp.Z, inp.M
    if not isinstance(X.index, pd.MultiIndex) or tuple(X.index.names) != INDEX_NAMES:
        raise InputError(f"X must have a MultiIndex named {INDEX_NAMES}, got {X.index.names}")
    if X.index.has_duplicates:
        raise InputError("X has duplicate (t, i, j) rows")
    i = X.index.get_level_values("i")
    j = X.index.get_level_values("j")
    if not np.all(np.asarray(i) < np.asarray(j)):
        raise InputError("every row must have i < j")
    for name, obj in (("y", y), ("Z", Z)):
        if not obj.index.equals(X.index):
            raise InputError(f"{name} index must equal X index (same rows, same order)")
    if X.isna().any().any():
        raise InputError("X contains NaN")
    if Z.isna().any().any():
        raise InputError("Z contains NaN")
    missing = [c for c in inp.har_cols if c not in X.columns]
    if missing:
        raise InputError(f"har_cols not in X: {missing}")
    days = pd.Index(np.unique(inp.days))
    if not days.isin(M.index).all():
        raise InputError("M must contain every day present in X")
    if M.isna().any().any():
        raise InputError("M contains NaN")
    if inp.sort_col not in M.columns:
        raise InputError(f"sort_col {inp.sort_col!r} is not a column of M")
    for k, (tr, va) in enumerate(inp.folds):
        if len(tr) == 0 or len(va) == 0:
            raise InputError(f"fold {k} has an empty train or validation set")
        if not (pd.Index(tr).isin(days).all() and pd.Index(va).isin(days).all()):
            raise InputError(f"fold {k} contains days not present in X")
        if np.max(tr) >= np.min(va):
            raise InputError(f"fold {k}: training days must precede validation days")
    if len(inp.test_days) and inp.folds:
        last = max(np.max(va) for _, va in inp.folds)
        if np.min(inp.test_days) <= last:
            raise InputError("test days must come after every validation day")


def to_target(y, space: str = "raw") -> np.ndarray:
    """Map correlations to the training target space."""
    v = np.clip(np.asarray(y, dtype=float), -CLIP, CLIP)
    if space == "raw":
        return v
    if space == "fisher_z":
        return np.arctanh(v)
    raise ValueError(f"target_space must be one of {TARGET_SPACES}")


def from_target(v, space: str = "raw") -> np.ndarray:
    """Map model output back to correlations, clipped to (-1, 1)."""
    v = np.asarray(v, dtype=float)
    if space == "fisher_z":
        v = np.tanh(v)
    elif space != "raw":
        raise ValueError(f"target_space must be one of {TARGET_SPACES}")
    return np.clip(v, -CLIP, CLIP)


def unique_sorted(days) -> np.ndarray:
    return np.unique(np.asarray(days))

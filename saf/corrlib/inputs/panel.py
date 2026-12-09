"""The monthly pair panel and its checks.

Row (t, i, j): forecast made at the end of origin month t for pair i < j; its
label is the realized correlation of target month t + 1. `X`, `y`, `Z` share a
MultiIndex named (t, i, j) with t the origin month-end Timestamp. `M` is the
daily HMM input indexed by trading date.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from itertools import pairwise

import numpy as np
import pandas as pd

from ..names import ALL_FEATURES, HAR_COLS, SORT_COL
from .windows import (
    BLOCKS,
    InputError,
    LabelIntervals,
    RollingConfig,
    Window,
    assess_windows,
    block_months,
    calendar_labels,
    usability_reasons,
)

INDEX_NAMES = ("t", "i", "j")


@dataclass
class Panel:
    """Everything corrlib reads from corrforecast, for all windows."""

    X: pd.DataFrame
    y: pd.Series
    Z: pd.DataFrame
    M: pd.DataFrame
    windows: list[Window]
    labels: pd.DataFrame | None = None
    caps: pd.DataFrame | None = None
    config: RollingConfig = field(default_factory=RollingConfig)
    har_cols: tuple[str, ...] = HAR_COLS
    sort_col: str = SORT_COL
    feature_names: tuple[str, ...] = ALL_FEATURES
    meta: dict = field(default_factory=dict)
    bench: pd.DataFrame | None = None       # benchmark-only inputs (SC_<k>), rows aligned with X
    Xd: pd.DataFrame | None = None          # Leg 2's denoised feature set, same rows and columns as X

    def __post_init__(self) -> None:
        if self.labels is None:
            self.labels = calendar_labels(self.M.index)
        self.label_intervals = LabelIntervals(self.labels)

    # ---------------------------------------------------------- cached arrays
    @cached_property
    def origin(self) -> np.ndarray:
        """Origin-month ordinal per row."""
        return pd.PeriodIndex(self.X.index.get_level_values("t"), freq="M").asi8.copy()

    @cached_property
    def target(self) -> np.ndarray:
        """Target-month ordinal per row (origin + 1)."""
        return self.origin + 1

    @cached_property
    def pair(self) -> np.ndarray:
        """Integer pair id per row."""
        i = self.X.index.get_level_values("i").to_numpy(np.int64)
        j = self.X.index.get_level_values("j").to_numpy(np.int64)
        return i * (int(j.max()) + 1) + j

    @cached_property
    def Xv(self) -> np.ndarray:
        return self.X.to_numpy(np.float64)

    @cached_property
    def yv(self) -> np.ndarray:
        return self.y.to_numpy(np.float64)

    @cached_property
    def has_y(self) -> np.ndarray:
        return np.isfinite(self.yv)

    def features(self, name: str = "raw") -> pd.DataFrame:
        """The feature matrix of a feature set: "raw" (X) or "denoised" (Xd)."""
        if name == "raw":
            return self.X
        if name == "denoised" and self.Xd is not None:
            return self.Xd
        raise KeyError(f"no {name!r} feature set in this panel (build it with data/scripts/build_denoised.py)")

    def has_features(self, name: str) -> bool:
        return name == "raw" or (name == "denoised" and self.Xd is not None)

    def usable_windows(self) -> list[Window]:
        return [w for w in self.windows if w.usable]

    def rows(self, months, require_y: bool = True) -> np.ndarray:
        """Rows in target months, optionally requiring finite fitting/scoring labels.

        Forecast callers must use ``require_y=False``: label availability never
        defines the origin-feature universe.
        """
        m = np.isin(self.target, np.asarray(months, dtype=np.int64))
        return m & self.has_y if require_y else m

    def block_rows(self, window: Window, block: str, require_y: bool = True) -> np.ndarray:
        """Rows of a block after the label-interval purge."""
        return self.rows(block_months(window, block, self.label_intervals), require_y)


def validate_inputs(p: Panel) -> None:
    """SPEC inputs/ checks. Raises InputError with a clear message."""
    X, y, Z, M = p.X, p.y, p.Z, p.M
    if not isinstance(X.index, pd.MultiIndex) or tuple(X.index.names) != INDEX_NAMES:
        raise InputError(f"X must have a MultiIndex named {INDEX_NAMES}, got {list(X.index.names)}")
    if X.index.has_duplicates:
        raise InputError("X has duplicate (t, i, j) rows")
    i = X.index.get_level_values("i").to_numpy()
    j = X.index.get_level_values("j").to_numpy()
    if not np.all(i < j):
        raise InputError(f"every row must have i < j ({int(np.sum(i >= j))} rows do not)")
    for name, obj in (("y", y), ("Z", Z)):
        if not obj.index.equals(X.index):
            raise InputError(f"{name} index is misaligned with X (same rows, same order required)")
    if p.caps is not None and not p.caps.index.equals(X.index):
        raise InputError("caps index is misaligned with X")
    if tuple(X.columns) != tuple(p.feature_names):
        raise InputError("X columns must equal names.ALL_FEATURES in order; "
                         f"got {list(X.columns)[:5]}...")
    if not np.isfinite(p.Xv).all():
        raise InputError("X contains NaN or inf")
    if not np.isfinite(Z.to_numpy(np.float64)).all():
        raise InputError("Z contains NaN or inf")
    if np.isinf(p.yv).any():
        raise InputError("y contains inf; only NaN may denote an unknown target")
    if (np.abs(p.yv[p.has_y]) > 1).any():
        raise InputError("observed y correlations must lie in [-1, 1]")
    missing = [c for c in p.har_cols if c not in X.columns]
    if missing:
        raise InputError(f"har_cols not in X: {missing}")
    if not isinstance(M.index, pd.DatetimeIndex) or not M.index.is_monotonic_increasing \
            or M.index.has_duplicates:
        raise InputError("M must be indexed by unique, increasing trading dates")
    if p.sort_col not in M.columns:
        raise InputError(f"sort column {p.sort_col!r} is not a column of M")
    _validate_windows(p)
    _validate_purge(p)


def _validate_windows(p: Panel) -> None:
    cfg = p.config
    ws = p.windows
    if not ws:
        raise InputError("no windows")
    if not any(w.usable for w in ws):
        raise InputError("no usable window")
    for w in ws:
        for b in BLOCKS:
            a, z = w.range(b)
            if z.ordinal - a.ordinal + 1 != cfg.length(b):
                raise InputError(f"window {w.window}: {b} spans {z.ordinal - a.ordinal + 1} months, "
                                 f"expected {cfg.length(b)}")
        if not (w.train[1] < w.val[0] and w.val[1] < w.test[0]):
            raise InputError(f"window {w.window}: blocks must be ordered train < val < test")
        if w.val[0] != w.train[1] + 1 or w.test[0] != w.val[1] + 1:
            raise InputError(f"window {w.window}: blocks must be contiguous")
        if w.usable and w.n_months:
            n = {b: w.n_months.get(b) if w.n_months.get(b) is not None else cfg.length(b) for b in BLOCKS}
            for r in usability_reasons(w, n, p.label_intervals, cfg):
                raise InputError(f"window {w.window} is marked usable but "
                                 + r.replace("train n_months", "train block shorter than min_train_months:")
                                    .replace("val n_months", "val block is not full:")
                                    .replace("test n_months", "test block is not full:"))
        # A supplied splits.json (or a direct Panel) cannot certify itself by
        # claiming counts that are not present in its actual features/labels.
        assessed = assess_windows([w], p.target, p.has_y, p.label_intervals, cfg)[0]
        if w.usable and not assessed.usable:
            raise InputError(f"window {w.window} is marked usable but actual panel availability: "
                             f"{assessed.reason}")
    for a, b in pairwise(ws):
        if b.window != a.window + 1:
            raise InputError("windows must be listed in order")
        if b.test[0] != a.test[1] + 1:
            raise InputError(f"windows {a.window} and {b.window}: test blocks must be adjacent "
                             "(an overlap or a gap that is not a dropped window)")
        if b.train[0].ordinal - a.train[0].ordinal != cfg.step_months:
            raise InputError(f"windows {a.window} and {b.window} do not advance by step_months")
    dates = p.M.index
    for w in p.usable_windows():
        start = (w.train[0] - 1).start_time      # first day of the first train origin month
        end = w.train[1].end_time
        inside = dates[(dates >= start) & (dates <= end)]
        if len(inside) == 0 or inside[0].to_period("M") != w.train[0] - 1 \
                or inside[-1].to_period("M") != w.train[1]:
            raise InputError(f"window {w.window}: daily M does not cover its train period")
        origins = np.concatenate([w.months(b) - 1 for b in BLOCKS])
        present = dates.to_period("M").asi8
        missing = np.unique(origins[~np.isin(origins, present)])
        if len(missing):
            raise InputError(f"window {w.window}: daily M does not cover every origin month; "
                             f"missing {[str(pd.Period(ordinal=int(m), freq='M')) for m in missing]}")


def _validate_purge(p: Panel) -> None:
    """Re-check the purge from labels.parquet and compare drops with splits.json."""
    L = p.label_intervals
    for w in p.usable_windows():
        tr = block_months(w, "train", L)
        va = block_months(w, "val", L)
        if len(tr) and (L.end(tr) >= L.cut(w.val[0].ordinal, w.embargo_months)).any():
            raise InputError(f"window {w.window}: a train label reaches the validation cut-off")
        if len(va) and (L.end(va) >= L.cut(w.test[0].ordinal, w.embargo_months)).any():
            raise InputError(f"window {w.window}: a validation label reaches the test cut-off")
        dropped = 0
        for b in ("train", "val"):
            raw = p.rows(w.months(b))
            dropped += int(raw.sum() - p.block_rows(w, b).sum())
        if dropped != w.n_purged_rows:
            raise InputError(f"window {w.window}: corrlib purges {dropped} rows but splits.json "
                             f"says n_purged_rows = {w.n_purged_rows}")

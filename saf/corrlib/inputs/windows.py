"""Rolling windows in target months, label-interval purge and inner walk-forward folds.

All months here are *target* months, stored as pandas monthly Period ordinals
(int64) for speed. A row belongs to a block by its target month only.
Purge rule (SPEC "Purging and embargo", features_spec §5.2): with embargo e,
cut(block) = label_start(first month of block - e); a fitting row is dropped if
its label interval ends on or after the cut of the block it is checked against.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

log = logging.getLogger(__name__)

BLOCKS = ("train", "val", "test")


class InputError(ValueError):
    """Raised when inputs, windows or folds break the spec's contract."""


@dataclass(frozen=True)
class RollingConfig:
    """Window lengths in target months (corrforecast `ModelConfig`)."""

    train_months: int = 48
    val_months: int = 12
    test_months: int = 6
    step_months: int = 6
    min_train_months: int = 36
    embargo_months: int = 0
    refit_on_train_plus_val: bool = False

    def length(self, block: str) -> int:
        return {"train": self.train_months, "val": self.val_months, "test": self.test_months}[block]


def period(x) -> pd.Period:
    """'YYYY-MM', a Timestamp or a Period -> monthly Period."""
    if isinstance(x, pd.Period):
        return x.asfreq("M")
    return pd.Period(x, freq="M")


def ordinal(x) -> int:
    return int(period(x).ordinal)


def to_period(o: int) -> pd.Period:
    return pd.Period(ordinal=int(o), freq="M")


@dataclass(frozen=True)
class Window:
    """One rolling window: inclusive target-month ranges per block."""

    window: int
    train: tuple[pd.Period, pd.Period]
    val: tuple[pd.Period, pd.Period]
    test: tuple[pd.Period, pd.Period]
    n_months: dict = field(default_factory=dict, compare=False)
    usable: bool = True
    reason: str | None = None
    n_purged_rows: int = 0
    embargo_months: int = 0
    n_feature_months: dict = field(default_factory=dict, compare=False)
    n_labeled_months: dict = field(default_factory=dict, compare=False)

    def range(self, block: str) -> tuple[pd.Period, pd.Period]:
        return getattr(self, block)

    def months(self, block: str) -> np.ndarray:
        a, b = self.range(block)
        return np.arange(a.ordinal, b.ordinal + 1, dtype=np.int64)

    @property
    def ols(self) -> tuple[pd.Period, pd.Period]:
        """Train ∪ validation, the HAR sample on test."""
        return (self.train[0], self.val[1])

    def to_json(self) -> dict:
        def blk(b):
            a, z = self.range(b)
            return {"start": str(a), "end": str(z), "n_months": self.n_months.get(b)}
        return {"window": self.window, "train": blk("train"), "val": blk("val"), "test": blk("test"),
                "n_feature_months": self.n_feature_months, "n_labeled_months": self.n_labeled_months,
                "n_purged_rows": self.n_purged_rows, "usable": self.usable, "reason": self.reason}


def make_windows(first_test_month, last_test_month, cfg: RollingConfig = RollingConfig()) -> list[Window]:
    """features_spec §5.2: test = [first + k*step, +test-1], val and train before it."""
    if cfg.test_months != cfg.step_months:
        raise InputError("test_months must equal step_months so test blocks tile the period")
    first, last = period(first_test_month), period(last_test_month)
    span = last.ordinal - first.ordinal + 1
    if span <= 0 or span % cfg.step_months:
        raise InputError(f"{first}..{last} is not a multiple of step_months={cfg.step_months}")
    out, k = [], 0
    while True:
        ts = first + k * cfg.step_months
        if ts > last:
            break
        te = ts + cfg.test_months - 1
        vs = ts - cfg.val_months
        trs = vs - cfg.train_months
        out.append(Window(k, (trs, vs - 1), (vs, ts - 1), (ts, te), embargo_months=cfg.embargo_months))
        k += 1
    return out


# ---------------------------------------------------------------- label intervals
def calendar_labels(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar-month label intervals from trading dates (corrforecast's labels.parquet rule)."""
    d = pd.DatetimeIndex(dates).sort_values()
    g = pd.Series(d, index=d.to_period("M"))
    tab = g.groupby(level=0).agg(["min", "max", "size"])
    tab.columns = ["label_start", "label_end", "n_days"]
    tab.index.name = "target_month"
    return tab


class LabelIntervals:
    """Lookup of label_start / label_end by target-month ordinal."""

    def __init__(self, labels: pd.DataFrame):
        lab = labels.copy()
        if not isinstance(lab.index, pd.PeriodIndex):
            if "target_month" in lab.columns:
                lab = lab.set_index("target_month")
            lab.index = pd.PeriodIndex(pd.to_datetime(lab.index), freq="M")
        self.table = lab.sort_index()
        self._start = dict(zip(lab.index.asi8, pd.to_datetime(lab["label_start"]).to_numpy()))

    def start(self, o: int) -> np.datetime64:
        try:
            return self._start[int(o)]
        except KeyError:
            raise InputError(f"no label interval for target month {to_period(o)}") from None

    def end(self, months: np.ndarray) -> np.ndarray:
        months = np.asarray(months, dtype=np.int64)
        ords = self.table.index.asi8
        pos = np.clip(np.searchsorted(ords, months), 0, len(ords) - 1)
        bad = ords[pos] != months
        if bad.any():
            missing = np.unique(months[bad])[:5]
            raise InputError(f"labels.parquet has no interval for {[str(to_period(m)) for m in missing]}")
        return pd.to_datetime(self.table["label_end"]).to_numpy()[pos]

    def cut(self, first_check_month: int, embargo: int) -> np.datetime64:
        """Purge cut-off before a checking block starting at `first_check_month`."""
        return self.start(first_check_month - embargo)


def purge_months(fit_months: np.ndarray, first_check_month: int, labels: LabelIntervals,
                 embargo: int) -> np.ndarray:
    """Boolean mask over `fit_months`: True = keep (label ends before the cut)."""
    fit_months = np.asarray(fit_months, dtype=np.int64)
    if len(fit_months) == 0:
        return np.zeros(0, bool)
    return labels.end(fit_months) < labels.cut(first_check_month, embargo)


def block_months(window: Window, block: str, labels: LabelIntervals) -> np.ndarray:
    """Target months of a block after the purge (train vs val cut, val vs test cut)."""
    m = window.months(block)
    if block == "train":
        return m[purge_months(m, window.val[0].ordinal, labels, window.embargo_months)]
    if block == "val":
        return m[purge_months(m, window.test[0].ordinal, labels, window.embargo_months)]
    return m


def usability_reasons(w: Window, n_months: dict, labels: LabelIntervals, cfg: RollingConfig) -> list[str]:
    """Why a window is unusable (empty list = usable).

    Train: post-purge n_months >= min_train_months. Validation and test must be
    full *before* the purge (data availability): purged months are added back,
    so an embargo or an overlapping label never makes every window unusable
    (DECISIONS.md, "Usable windows and the purge").
    """
    reasons = []
    if n_months["train"] < cfg.min_train_months:
        reasons.append(f"train n_months {n_months['train']} < {cfg.min_train_months}")
    for b in ("val", "test"):
        purged_months = len(w.months(b)) - len(block_months(w, b, labels))
        if n_months[b] + purged_months < cfg.length(b):
            reasons.append(f"{b} n_months {n_months[b]} < {cfg.length(b) - purged_months}")
    return reasons


def assess_windows(windows: list[Window], target_months: np.ndarray, has_y: np.ndarray,
                   labels: LabelIntervals, cfg: RollingConfig) -> list[Window]:
    """Assess fitting labels and forecasting features independently.

    Every panel row must already have eligible origin features. ``n_months``
    counts finite-label months for train/validation and feature months for test;
    a test block never needs labels. The two explicit count dictionaries retain
    both kinds of availability after the planned-calendar purge. Saved usability
    flags and counts are recomputed, so old target-filtered splits cannot decide
    which origin rows receive forecasts.
    """
    tm = np.asarray(target_months, dtype=np.int64)
    has_y = np.asarray(has_y, bool)
    if tm.ndim != 1 or has_y.shape != tm.shape:
        raise InputError("target_months and has_y must be aligned one-dimensional arrays")
    feature_months = set(np.unique(tm).tolist())
    present, counts = np.unique(tm[has_y], return_counts=True)
    labeled_counts = dict(zip(present.tolist(), counts.tolist()))
    out = []
    for w in windows:
        w = replace(w, embargo_months=cfg.embargo_months)
        n, nf, ny, purged = {}, {}, {}, 0
        for b in BLOCKS:
            raw = w.months(b)
            kept = set(block_months(w, b, labels).tolist())
            nf[b] = sum(1 for m in raw if m in kept and m in feature_months)
            ny[b] = sum(1 for m in raw if m in kept and m in labeled_counts)
            n[b] = nf[b] if b == "test" else ny[b]
            if b != "test":
                purged += sum(labeled_counts.get(m, 0) for m in raw if m not in kept)
        reasons = usability_reasons(w, n, labels, cfg)
        if not reasons and n["train"] < cfg.train_months:
            log.warning("window %d: short train block (%d < %d months), accepted",
                        w.window, n["train"], cfg.train_months)
        out.append(replace(w, n_months=n, n_feature_months=nf, n_labeled_months=ny,
                           n_purged_rows=purged, usable=not reasons,
                           reason="; ".join(reasons) or None))
    return out


# ---------------------------------------------------------------- inner folds
@dataclass(frozen=True)
class InnerFold:
    """Fitting and checking target months of one inner walk-forward fold (purged)."""

    fit: np.ndarray
    check: np.ndarray


def assert_walk_forward(folds: list[InnerFold], train_months: np.ndarray | None = None) -> None:
    """Every fitting month precedes every checking month, all inside the train window."""
    for k, f in enumerate(folds):
        if len(f.fit) == 0 or len(f.check) == 0:
            raise InputError(f"inner fold {k} is empty")
        if np.max(f.fit) >= np.min(f.check):
            raise InputError(f"inner fold {k} is not walk-forward: a fitting month is not before "
                             "every checking month (shuffled or K-fold splits are not allowed)")
        if train_months is not None and not np.isin(np.concatenate([f.fit, f.check]), train_months).all():
            raise InputError(f"inner fold {k} uses months outside the train window")


def inner_folds(train_months: np.ndarray, labels: LabelIntervals, embargo: int = 0,
                n_splits: int = 4, splitter=None) -> list[InnerFold]:
    """`TimeSeriesSplit(n_splits)` on the sorted train target months, purged by label intervals.

    `splitter` may be passed to test that non-walk-forward splits are rejected.
    """
    months = np.unique(np.asarray(train_months, dtype=np.int64))
    k = n_splits
    while k > 1 and len(months) // (k + 1) < 3:
        k -= 1
    sp = splitter if splitter is not None else TimeSeriesSplit(n_splits=k)
    raw = [InnerFold(months[a], np.sort(months[b])) for a, b in sp.split(months)]
    assert_walk_forward(raw, months)                 # ordering is checked before the purge
    folds = []
    for f in raw:
        keep = purge_months(f.fit, int(f.check[0]), labels, embargo)
        folds.append(InnerFold(f.fit[keep], f.check))
    assert_walk_forward(folds, months)
    return folds

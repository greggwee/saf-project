"""Regime context of one window: window clusters plus inner-fold clusters from refitted HMMs."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from ..inputs.panel import Panel
from ..inputs.windows import InnerFold, Window, block_months, inner_folds
from .clusters import ClusterTooSmall, TimeClusters, single_state
from .hmm import RegimeModel, fit_period, fold_period, n_states_of, regime_name

log = logging.getLogger(__name__)


@dataclass
class FoldContext:
    """One inner walk-forward fold: target months and clusters from the fold's own HMM."""

    fold: InnerFold
    clusters: TimeClusters

    def weights(self, origin: np.ndarray, target: np.ndarray, state: int) -> tuple[np.ndarray, np.ndarray]:
        """(w_fit, w_check) row memberships of `state`; zero outside the fold's months."""
        wf, wc = np.zeros(len(origin)), np.zeros(len(origin))
        for out, months in ((wf, self.fold.fit), (wc, self.fold.check)):
            m = np.isin(target, months)
            if m.any():
                out[m] = self.clusters.fit_weights(origin[m])[:, state]
        return wf, wc


@dataclass
class RegimeContext:
    """What the legs need from the regime in one window."""

    regime: str                                     # requested: "off" | "hmmK" | "hmmK:<input set>"
    clusters: TimeClusters
    model: RegimeModel | None = None
    folds: list[FoldContext] = field(default_factory=list)
    table: object = None                            # month_table (p_stress, state, block)
    labels: object = None                           # LabelIntervals, for purged early-stopping splits
    embargo: int = 0
    train_months: np.ndarray | None = None
    fallback: str | None = None                     # why hmmK fell back to fewer states in this window

    @property
    def n_states(self) -> int:
        return self.clusters.n_states

    @property
    def effective(self) -> str:
        """The regime actually used after any fallback ("off", "hmmK" or "hmmK:<set>")."""
        return regime_name(self.n_states, self.regime)


def regime_context(panel: Panel, window: Window, regime: str = "hmm2", with_folds: bool = True,
                   cache: dict | None = None) -> RegimeContext:
    """Fit the window HMM on its train days, label months, build clusters, refit the HMM per inner fold.

    `regime="hmmK"`: if a state has fewer than 12 train months, the window falls back to K − 1
    states (refitted), down to `regime="off"`; `ctx.fallback` says why. `cache` (a dict) reuses
    HMM fits.
    """
    cache = {} if cache is None else cache
    tr = block_months(window, "train", panel.label_intervals)
    origins = np.concatenate([window.months(b) - 1 for b in ("train", "val", "test")])
    folds = inner_folds(tr, panel.label_intervals, window.embargo_months) if with_folds else []
    extra = dict(labels=panel.label_intervals, embargo=window.embargo_months, train_months=tr)

    def off(reason=None):
        ctx = RegimeContext(regime, single_state(origins), fallback=reason, **extra)
        ctx.folds = [FoldContext(f, single_state(np.concatenate([f.fit, f.check]) - 1)) for f in folds]
        return ctx

    if regime == "off":
        return off()

    def fitted(name, tag, start, end):
        k = (window.window, name, tag)
        if k not in cache:
            cache[k] = RegimeModel(name).fit(panel.M, start, end)
        return cache[k]

    reasons = []
    for K in range(n_states_of(regime), 1, -1):
        name = regime_name(K, regime)
        r = fitted(name, "window", *fit_period(window))
        table = r.month_table(panel.M, window)
        clusters = TimeClusters(table, n_states=K)
        try:
            clusters.check(tr - 1)
        except ClusterTooSmall as e:
            nxt = regime_name(K - 1, regime)
            log.info("window %d: %s falls back to %s: %s", window.window, name, nxt, e)
            reasons.append(f"{name} -> {nxt}: {e}")
            continue
        ctx = RegimeContext(regime, clusters, r, table=table, fallback="; ".join(reasons) or None, **extra)
        for f in folds:
            rf = fitted(name, ("fold", int(f.fit[0]), int(f.fit[-1])), *fold_period(f.fit))
            tab = rf.month_states(panel.M, np.concatenate([f.fit, f.check]) - 1)
            ctx.folds.append(FoldContext(f, TimeClusters(tab, n_states=K)))
        return ctx
    ctx = off("; ".join(reasons))
    ctx.model, ctx.table = r, table
    return ctx

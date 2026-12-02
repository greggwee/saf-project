"""Time clusters: month states ŝ_t -> per-state row weights (hard clusters, SPEC "From labels to time clusters").

Month t belongs to state ŝ_t only; each state's legs are fitted on that cluster,
unweighted, and a row of month t is forecast with f_{ŝ_t}. Assignments depend
only on ρ̄ up to d(t), never on y.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_CLUSTER_MONTHS = 12


class ClusterTooSmall(RuntimeError):
    """A state's train cluster holds fewer than 12 months."""


class TimeClusters:
    """Per-month state membership. `table`: index = origin-month ordinals, column `state`."""

    def __init__(self, table: pd.DataFrame, n_states: int | None = None):
        self.state = table["state"].astype(int)
        self.n_states = n_states or int(self.state.max()) + 1
        self.p_stress = table["p_stress"] if "p_stress" in table else None

    def _states(self, origins: np.ndarray) -> np.ndarray:
        pos = self.state.index.get_indexer(np.asarray(origins, dtype=np.int64))
        if (pos < 0).any():
            raise KeyError("origin months without a regime state")
        return self.state.to_numpy()[pos]

    def fit_weights(self, origins: np.ndarray) -> np.ndarray:
        """(n, S) one-hot memberships of rows with these origin months."""
        return np.eye(self.n_states)[self._states(origins)]

    predict_weights = fit_weights          # prediction uses f_{ŝ_t}

    def months_per_state(self, train_origins: np.ndarray) -> np.ndarray:
        months = np.unique(np.asarray(train_origins, np.int64))
        return self.fit_weights(months).sum(axis=0)

    def check(self, train_origins: np.ndarray, min_months: int = MIN_CLUSTER_MONTHS) -> None:
        n = self.months_per_state(train_origins)
        if self.n_states > 1 and (n < min_months).any():
            raise ClusterTooSmall(f"train months per state {n.astype(int).tolist()} (minimum {min_months})")


def single_state(origins: np.ndarray) -> TimeClusters:
    """`regime="off"`: every month in the one state."""
    idx = pd.Index(np.unique(np.asarray(origins, np.int64)), name="origin")
    return TimeClusters(pd.DataFrame({"state": 0}, index=idx), n_states=1)

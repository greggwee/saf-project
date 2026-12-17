"""Who is tradable on which day when the universe changes (point-in-time membership).

The book is built on a fixed column order (every asset that is ever in the universe). On decision
day t (close of t, held over t -> t+1) an asset is tradable when

* it is a member that day (`member[t]`, known at the previous month-end), and
* it has a finite return on each of the last `window` days up to and including t, so its vol state,
  factor loadings and trailing correlations rest on a full window (a new listing waits `window`
  days; an asset with a gap is out until the gap leaves the window).

Nothing here looks past t.
"""
from __future__ import annotations

import numpy as np


def complete_window(returns: np.ndarray, window: int) -> np.ndarray:
    """(T, N) bool: True at (t, i) when returns[t-window+1 .. t, i] are all finite (False for t < window-1)."""
    r = np.asarray(returns, float)
    if window < 1:
        raise ValueError("window must be positive")
    cum = np.vstack([np.zeros((1, r.shape[1]), dtype=np.int64), np.cumsum(np.isfinite(r), axis=0)])
    out = np.zeros(r.shape, dtype=bool)
    out[window - 1:] = (cum[window:] - cum[:-window]) == window
    return out


def eligibility_matrix(returns: np.ndarray, member: np.ndarray | None, window: int) -> np.ndarray:
    """(T, N) bool of tradable assets: member and complete trailing window (see module doc).

    member: (T, N) bool point-in-time membership, or None for a fixed universe (every asset).
    """
    ok = complete_window(returns, window)
    if member is None:
        return ok
    member = np.asarray(member, bool)
    if member.shape != ok.shape:
        raise ValueError(f"member must have the shape of returns {ok.shape}, got {member.shape}")
    return ok & member

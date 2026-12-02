"""Supervised partition of the split-variable space within each regime (Leg 2)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ridge import ridge_loss, ridge_solve, sse, suff_stats
from .splitvars import build_split_vars, split_var_names
from .tree import ModelTree, SingleLeaf, TreeNode


@dataclass
class Partition:
    """Maps rows to (state, leaf): state from the time clusters, leaf from that state's tree."""

    trees: list                     # one ModelTree / SingleLeaf per state
    split_names: list[str]

    def leaves(self, S: np.ndarray, state: np.ndarray) -> np.ndarray:
        out = np.zeros(len(state), int)
        for s, tree in enumerate(self.trees):
            m = state == s
            if m.any():
                out[m] = tree.apply(S[m])
        return out

    def labels(self, S: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Pool names 's{state}/l{leaf}'."""
        leaf = self.leaves(S, state)
        return np.array([f"s{s}/l{l}" for s, l in zip(state, leaf)])

    @property
    def n_leaves(self) -> list[int]:
        return [t.n_leaves for t in self.trees]


__all__ = ["Partition", "ModelTree", "SingleLeaf", "TreeNode", "build_split_vars", "split_var_names",
           "ridge_loss", "ridge_solve", "sse", "suff_stats"]

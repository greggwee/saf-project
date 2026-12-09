"""Resumable window searches: append-only checkpoints of a `GridSearch`.

A `leg2` window runs for hours, and a preempted container restarts the search from scratch. The
search is deterministic given what it has already evaluated, so it is enough to keep

  * every `Evaluated` (validation loss and predictions of each configuration scored), and
  * every grown tree partition (`GridSearch._partitions`; a leaf fit on a saved partition does not
    regrow the tree), plus the small bookkeeping (Leg 2 timings, per-leaf status, tree report, θ).

On restart the stages replay: configurations already scored come from the checkpoint, and new
ones reuse the saved trees. Fitted models are not saved (large); a model needed again (test
forecasts of the selected configuration) is refitted on its saved partition, which costs a leaf
fit, not a tree.

Layout of the checkpoint folder (one per window):

    meta.json           window and fingerprint of the search space (and of the inputs, `key`)
    chunk_00000.pkl     {"evaluated": [...], "partitions": {...}, "state": {...}}, written atomically
    chunk_00001.pkl     only what is new since the previous chunk; "state" is cumulative

New results are buffered and written at most every `every_s` seconds (and on `flush()`), so a
preemption loses at most that much work plus the evaluation in progress. `commit` (e.g. a Modal
`Volume.commit`) runs after each write, so a chunk survives the container.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import shutil
import time
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

#: GridSearch attributes saved whole in every chunk (small).
STATE = ("leg2_seconds", "per_leaf_seconds", "per_leaf_status", "trees", "thetas_out")


def fingerprint(window: int, space, key: str = "") -> str:
    """Hash of the window number, the search space's settings (its repr) and an optional `key`
    (e.g. the model inputs' fingerprint, so a checkpoint from older inputs is never reused)."""
    return hashlib.sha1(f"{window}|{space!r}|{key}".encode()).hexdigest()


class Checkpoint:
    """Append-only checkpoint of one window's search in `folder`.

    `restore(gs)` loads earlier chunks into a fresh `GridSearch` (if the fingerprint matches; a
    folder from another space or window is cleared). `add(gs, ev)` records a new evaluation and
    writes a chunk when `every_s` seconds have passed since the last one. `flush(gs)` writes
    whatever is pending. `clear()` deletes the folder once the window's result is saved.
    `key` enters the fingerprint (e.g. the inputs' fingerprint): a checkpoint written with another
    key is cleared, like one from another space or window.
    """

    def __init__(self, folder, every_s: float = 300.0, commit: Callable[[], None] | None = None,
                 key: str = ""):
        self.folder = Path(folder)
        self.key = key
        self.every_s = float(every_s)
        self.commit = commit
        self._pending: list = []
        self._saved_parts: set = set()
        self._n = 0
        self._last = time.monotonic()

    # ------------------------------------------------------------------ restore
    def restore(self, gs) -> int:
        """Load the chunks into `gs`; returns the number of evaluations restored."""
        fp = fingerprint(gs.window.window, gs.space, self.key)
        meta = self.folder / "meta.json"
        if meta.exists() and json.loads(meta.read_text()).get("fingerprint") != fp:
            log.warning("window %d: checkpoint in %s is from another search, cleared", gs.window.window, self.folder)
            shutil.rmtree(self.folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        if not meta.exists():
            meta.write_text(json.dumps({"window": gs.window.window, "fingerprint": fp}))
            self._commit()
            return 0
        chunks = sorted(self.folder.glob("chunk_*.pkl"))
        state = None
        for p in chunks:
            with open(p, "rb") as f:
                c = pickle.load(f)
            for ev in c["evaluated"]:
                gs.evaluated[ev.config.key] = ev
            gs._partitions.update(c["partitions"])
            state = c["state"]
        if state is not None:
            for k in STATE:
                setattr(gs, k, state[k])
        self._saved_parts = set(gs._partitions)
        self._n = len(chunks)
        if chunks:
            log.info("window %d: resumed from %d checkpoint chunks: %d evaluations, %d trees",
                     gs.window.window, len(chunks), len(gs.evaluated), len(gs._partitions))
        return len(gs.evaluated)

    # ------------------------------------------------------------------ save
    def add(self, gs, ev) -> None:
        self._pending.append(ev)
        if time.monotonic() - self._last >= self.every_s:
            self.flush(gs)

    def flush(self, gs) -> None:
        new_parts = {k: v for k, v in gs._partitions.items() if k not in self._saved_parts}
        if not self._pending and not new_parts:
            return
        chunk = {"evaluated": self._pending, "partitions": new_parts,
                 "state": {k: getattr(gs, k) for k in STATE}}
        path = self.folder / f"chunk_{self._n:05d}.pkl"
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(chunk, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)                     # a chunk is either whole or absent
        self._commit()
        self._n += 1
        self._saved_parts |= set(new_parts)
        self._pending = []
        self._last = time.monotonic()

    def clear(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)
        self._commit()

    def _commit(self) -> None:
        if self.commit is not None:
            self.commit()

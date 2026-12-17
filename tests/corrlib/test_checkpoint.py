"""Resumable window searches (saf.corrlib.search.checkpoint)."""
import json

import numpy as np
import pytest

from saf.corrlib.models import LocalLinearTree
from saf.corrlib.search import Checkpoint, Config, GridSearch, RollingRunner, leg2_space


def _space(**kw):
    base = dict(max_leaves=(1, 4), min_leaf_pairs=(20,), lam_var=(0.0, 1.0), lam=(0.0, 1e-3, 1e-2),
                rho=(0.0, 0.5, 1.0), max_train_pairs=None, min_pairs_per_pool=3, leg_lam_grid=(0.0, 1e-3),
                leg_rho_grid=(0.5,), psd=(False,), n_passes=1, split_lam_var=(0.0, 0.1))
    base.update(kw)
    return leg2_space(**base)


class Preempted(RuntimeError):
    pass


class StopAfter(GridSearch):
    """A search that dies (like a preempted container) after `n` new evaluations."""
    n = 0

    def evaluate(self, cfg, stage):
        if cfg.key not in self.evaluated:
            if StopAfter.n <= 0:
                raise Preempted
            StopAfter.n -= 1
        return super().evaluate(cfg, stage)


@pytest.fixture()
def count_growth(monkeypatch):
    """Counts Leg 2 fits that grow a tree (no partition given)."""
    calls = {"grown": 0}
    fit = LocalLinearTree.fit

    def counted(self, *a, partition=None, **kw):
        if partition is None and self.max_leaves > 1:
            calls["grown"] += 1
        return fit(self, *a, partition=partition, **kw)

    monkeypatch.setattr(LocalLinearTree, "fit", counted)
    return calls


@pytest.fixture(scope="module")
def reference(small):
    p, _ = small
    return GridSearch(p, p.windows[0], _space()).run()


def test_resume_after_interruption_matches_uninterrupted(small, reference, tmp_path, count_growth):
    p, _ = small
    w = p.windows[0]
    StopAfter.n = 6                                  # dies in stage 2, after some trees are grown
    with pytest.raises(Preempted):
        StopAfter(p, w, _space(), checkpoint=Checkpoint(tmp_path, every_s=0)).run()
    grown_before = count_growth["grown"]
    assert grown_before > 0 and list(tmp_path.glob("chunk_*.pkl")) and not list(tmp_path.glob("*.tmp"))

    ck = Checkpoint(tmp_path, every_s=0)
    gs = GridSearch(p, w, _space(), checkpoint=ck)
    restored_trees = len(gs._partitions)
    assert len(gs.evaluated) == 6 and restored_trees > 0             # restored, trees included
    grown_before = count_growth["grown"]
    res = gs.run()
    assert res.selected == reference.selected and res.best == reference.best
    ref = reference.table.set_index("config")["r2_rel"]
    got = res.table.set_index("config")["r2_rel"]
    assert set(got.index) == set(ref.index)
    np.testing.assert_allclose(got.loc[ref.index].to_numpy(), ref.to_numpy(), rtol=1e-10)
    assert len(res.trees) == len(reference.trees)                    # tree report kept, not duplicated
    # only the trees not grown before the interruption are grown now
    assert count_growth["grown"] - grown_before == len(gs._partitions) - restored_trees


def test_restore_after_finish_replays_without_fitting(small, reference, tmp_path, count_growth):
    p, _ = small
    w = p.windows[0]
    GridSearch(p, w, _space(), checkpoint=Checkpoint(tmp_path, every_s=1e9)).run()   # flushed at the end
    assert len(list(tmp_path.glob("chunk_*.pkl"))) == 1
    grown = count_growth["grown"]
    gs = GridSearch(p, w, _space(), checkpoint=Checkpoint(tmp_path, every_s=1e9))
    res = gs.run()
    assert count_growth["grown"] == grown                            # nothing regrown
    assert res.selected == reference.selected


def test_checkpoint_from_another_space_is_cleared(small, tmp_path):
    p, _ = small
    w = p.windows[0]
    (tmp_path / "meta.json").write_text(json.dumps({"window": w.window, "fingerprint": "other"}))
    (tmp_path / "chunk_00000.pkl").write_bytes(b"not a pickle")
    gs = GridSearch(p, w, _space(), checkpoint=Checkpoint(tmp_path))
    assert gs.evaluated == {} and not list(tmp_path.glob("chunk_*.pkl"))
    assert json.loads((tmp_path / "meta.json").read_text())["fingerprint"] != "other"


def test_writes_are_throttled_and_committed(small, tmp_path):
    p, _ = small
    commits = []
    ck = Checkpoint(tmp_path, every_s=1e9, commit=lambda: commits.append(1))
    gs = GridSearch(p, p.windows[0], _space(), checkpoint=ck)
    n0 = len(commits)                                                # meta.json
    gs.evaluate(Config(leg2=True, max_leaves=1, lam=1e-3, rho=0.5, link="tanh", psd=False), "t")
    assert not list(tmp_path.glob("chunk_*.pkl")) and len(commits) == n0
    ck.flush(gs)
    assert len(list(tmp_path.glob("chunk_*.pkl"))) == 1 and len(commits) == n0 + 1
    ck.flush(gs)                                                     # nothing new: no empty chunk
    assert len(list(tmp_path.glob("chunk_*.pkl"))) == 1
    ck.clear()
    assert not tmp_path.exists()


def test_rolling_runner_passes_a_checkpoint_per_window(small, tmp_path):
    p, _ = small
    seen = []

    def make(w):
        seen.append(w)
        return Checkpoint(tmp_path / f"window_{w:03d}", every_s=0)

    RollingRunner(p, _space(), windows=[p.windows[0].window], warm_start=False, checkpoints=make).run()
    assert seen == [p.windows[0].window] and list((tmp_path / f"window_{seen[0]:03d}").glob("chunk_*.pkl"))

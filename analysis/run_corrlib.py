"""Run corrlib (the model stage) on the model inputs, one rolling window at a time.

Inputs: data/model_inputs/ (data/scripts/build_model_inputs.py). Windows are independent (warm
starts across windows touch only convex steps, SPEC.md "Leakage audit"), so each can run in its own
process or Modal container and the out-of-sample evaluation runs once on the saved results.

    python analysis/run_corrlib.py windows                          # list the rolling windows
    python analysis/run_corrlib.py fit --window 0 --space fast      # -> results/corrlib_15min/window_000.pkl
    python analysis/run_corrlib.py fit --space fast                 # every usable window, in sequence
    python analysis/run_corrlib.py evaluate                         # -> results/corrlib_15min/*.csv, predictions/

On Modal (parallel windows): see analysis/modal_corrlib.py.
"""
import argparse
import json
import logging
import os
import pickle
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from saf.corrlib import from_corrforecast, validate_inputs, write_corrforecast_predictions  # noqa: E402
from saf.corrlib.inputs.provenance import (  # noqa: E402
    input_fingerprint,
    require_origin_coverage,
    require_saved_input_match,
)
from saf.corrlib.regime.inputs import expand_regimes  # noqa: E402
from saf.corrlib.search import Checkpoint, RollingRunner, SearchSpace, fast_space, leg2_space, params  # noqa: E402

INPUTS = ROOT / "data" / "model_inputs"
OUT = ROOT / "results" / "corrlib_15min"
log = logging.getLogger("run_corrlib")


def search_space(name, hmm_inputs=("A",)):
    """The named search space, its HMM regimes expanded over the input sets ``hmm_inputs``.

    ``default``: grid search over the spec's full grid with every on/off permutation (hours per
    window on the full panel). ``fast``: random search over the same ranges, a few draws per stage
    and a one-at-a-time ablation (tens of minutes per window). ``smoke``: tiny, for tests.
    ``leg2``: Leg 2 only (Leg 1 off, tanh, PSD, 100-leaf penalized tree, 60,000 pairs), staged
    coordinate search over 15-value penalty grids (``saf.corrlib.search.leg2_space``).
    ``hmm_inputs``: HMM input sets compared in stage 1 (saf.corrlib.regime.inputs; "A" = rc_ew alone).
    """
    space = _named_space(name)
    return replace(space, regime=expand_regimes(space.regime, hmm_inputs))


def _named_space(name):
    if name == "default":
        return SearchSpace()
    if name == "fast":
        return fast_space(max_train_pairs=20_000)
    if name == "leg2":
        return leg2_space()
    if name == "smoke":
        return SearchSpace(regime=("off", "hmm2", "hmm3"),
                           leg1=[("gbt", params(dict(learning_rate=0.1, num_leaves=7, min_child_samples=20)))],
                           max_leaves=(1, 2), min_leaf_pairs=(3,), lam_var=(0.0,), lam=(0.0,), rho=(0.5,),
                           link=("tanh",), per_leaf=(False,), psd=(False, True), max_configs_per_stage=6,
                           max_train_pairs=None, min_pairs_per_pool=3, lasso_benchmark=False)
    raise ValueError(f"unknown search space {name!r}")


def window_path(out, k):
    return Path(out) / f"window_{k:03d}.pkl"


def usable_windows(inputs):
    """Numbers of the usable rolling windows of ``inputs``."""
    return [w.window for w in from_corrforecast(inputs, validate=False).usable_windows()]


def checkpoint_dir(out, k):
    return Path(out) / "checkpoints" / f"window_{k:03d}"


def fit_window(inputs, window, out, space="fast", hmm_inputs=("A",), commit=None, checkpoint_every=300.0):
    """Search, select and forecast one window; pickle its ``WindowResult``. Returns the path.

    The search checkpoints to ``<out>/checkpoints/window_NNN`` every ``checkpoint_every`` seconds
    (``None``: no checkpoints) and resumes from there if an earlier attempt was interrupted;
    ``commit`` (e.g. a Modal ``Volume.commit``) runs after each checkpoint write. The folder is
    deleted once the window's result is saved."""
    t0 = time.time()
    path = window_path(out, window)
    if path.exists():
        raise FileExistsError(f"Preserve the previous fit: use a fresh results folder ({path}).")
    require_origin_coverage(inputs)
    fingerprint = input_fingerprint(inputs)
    panel = from_corrforecast(inputs, windows=[window])
    ckpt = None if checkpoint_every is None else \
        Checkpoint(checkpoint_dir(out, window), every_s=checkpoint_every, commit=commit,
                   key=json.dumps(fingerprint, sort_keys=True, default=str))
    runner = RollingRunner(panel, search_space(space, hmm_inputs), [window], warm_start=False,
                           checkpoints=(lambda w: ckpt) if ckpt else None).run()
    if fingerprint != input_fingerprint(inputs):
        raise ValueError("Model inputs/source changed during fitting; discard this fit and rerun.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"space": space, "hmm_inputs": tuple(hmm_inputs), "result": runner.results[0],
                     "input_fingerprint": fingerprint}, f)
    os.replace(tmp, path)
    if ckpt is not None:
        ckpt.clear()
    log.info("window %d: %s in %.0f s -> %s", window, runner.results[0].selected.label(), time.time() - t0, path)
    return path


def evaluate(inputs, out, space="fast", hmm_inputs=("A",)):
    """Out-of-sample evaluation, once, over every saved window. Writes CSVs and predictions
    (one column per model: corrlib, HAR, LW, the restricted families and the benchmarks)."""
    files = sorted(Path(out).glob("window_*.pkl"))
    if not files:
        raise SystemExit(f"no window_*.pkl in {out}")
    saved = [pickle.loads(f.read_bytes()) for f in files]
    require_origin_coverage(inputs)
    fingerprint = input_fingerprint(inputs)
    for path, item in zip(files, saved):
        require_saved_input_match(item, fingerprint, context=path.name)
        if item.get("space") != space:
            raise ValueError(f"{path.name}: saved search space differs from --space={space}.")
    incomplete = Path(out) / ".incomplete_export"
    incomplete.touch()
    results = sorted((s["result"] for s in saved), key=lambda r: r.window)
    panel = from_corrforecast(inputs, validate=False)
    validate_inputs(panel)
    runner = RollingRunner(panel, search_space(space, hmm_inputs), [r.window for r in results])
    runner.results = results
    rep = runner.evaluate()
    out = Path(out)
    for k, v in rep.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(out / f"{k}.csv", index=False)
    (out / "notes.txt").write_text("\n".join(rep["notes"]) + f"\nn_test_months: {rep['n_test_months']}\n")
    preds = runner.predictions()
    wins = [w for w in panel.windows if w.window in {r.window for r in results}]
    if fingerprint != input_fingerprint(inputs):
        raise ValueError("Model inputs/source changed during evaluation; discard these outputs and rerun.")
    # Downstream comparisons need the selected model AND its saved benchmarks.
    write_corrforecast_predictions(out / "predictions", preds, panel.y.reindex(preds.index), wins, caps=panel.caps)
    provenance = {"input_fingerprint": fingerprint,
                  "window_files": [p.name for p in files], "search_space": space,
                  "target_policy": "Keep origin-eligible forecasts; score finite targets only",
                  "certifies_point_in_time": False,
                  "status": "Exact vintage recorded; membership, feature publication timing and "
                            "realized terminal-return coverage still require independent validation."}
    (out / "predictions" / "input_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    origin = Path(inputs) / "features" / "origin_universe.parquet"
    if origin.exists():
        shutil.copy2(origin, out / "predictions" / "origin_universe.parquet")
    incomplete.unlink()
    log.info("evaluated %d windows, %d test months -> %s", len(results), rep["n_test_months"], out)
    return rep


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("command", choices=["windows", "fit", "evaluate"])
    a.add_argument("--inputs", default=str(INPUTS))
    a.add_argument("--out", default=str(OUT))
    a.add_argument("--window", type=int, action="append", help="window number (repeatable; default all)")
    a.add_argument("--space", default="fast", choices=["fast", "leg2", "default", "smoke"])
    a.add_argument("--hmm-inputs", default="A",
                   help="comma-separated HMM input sets compared in stage 1, e.g. A,D,Fd "
                        "(saf.corrlib.regime.inputs.INPUT_SETS, or columns joined by '+'); default A = rc_ew")
    args = a.parse_args()
    hmm_inputs = tuple(x for x in args.hmm_inputs.split(",") if x)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.command == "windows":
        panel = from_corrforecast(args.inputs, validate=False)
        for w in panel.windows:
            print(w.window, w.train, w.val, w.test, "usable" if w.usable else f"unusable: {w.reason}")
    elif args.command == "fit":
        for k in args.window or usable_windows(args.inputs):
            fit_window(args.inputs, k, args.out, args.space, hmm_inputs)
    else:
        rep = evaluate(args.inputs, args.out, args.space, hmm_inputs)
        print(rep["oos"].to_string(index=False))


if __name__ == "__main__":
    main()

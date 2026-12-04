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
import logging
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from saf.corrlib import from_corrforecast, validate_inputs, write_corrforecast_predictions  # noqa: E402
from saf.corrlib.search import RollingRunner, SearchSpace, params  # noqa: E402

INPUTS = ROOT / "data" / "model_inputs"
OUT = ROOT / "results" / "corrlib_15min"
log = logging.getLogger("run_corrlib")


def hmm_regimes(inputs=("A",)):
    """Regime names of the HMM input sets (saf.corrlib.regime.inputs): "A" is plain "hmm2"; "off" is always in."""
    return ("off", *dict.fromkeys("hmm2" if k == "A" else f"hmm2:{k}" for k in inputs))


def search_space(name, hmm_inputs=("A",)):
    """``default``: the spec's grid (hours per window on the full panel). ``fast``: one GBT, small
    trees and penalty grids, shared penalties only (minutes per window). ``smoke``: tiny, for tests.
    ``hmm_inputs``: the HMM input sets compared in stage 1 (see ``hmm_regimes``)."""
    regime = hmm_regimes(hmm_inputs)
    if name == "default":
        return SearchSpace(regime=regime)
    if name == "fast":
        return SearchSpace(regime=regime,
                           leg1=[("gbt", params(dict(learning_rate=0.1, num_leaves=31, min_child_samples=2000)))],
                           max_leaves=(1, 4), min_leaf_pairs=(5000,), lam_var=(0.0, 1.0), lam=(0.0, 1e-3),
                           rho=(0.5,), link=("tanh",), per_leaf=(False,), max_configs_per_stage=20,
                           max_train_pairs=20_000)
    if name == "smoke":
        return SearchSpace(regime=regime,
                           leg1=[("gbt", params(dict(learning_rate=0.1, num_leaves=7, min_child_samples=20)))],
                           max_leaves=(1, 2), min_leaf_pairs=(3,), lam_var=(0.0,), lam=(0.0,), rho=(0.5,),
                           link=("tanh",), per_leaf=(False,), max_configs_per_stage=6, max_train_pairs=None,
                           min_pairs_per_pool=3)
    raise ValueError(f"unknown search space {name!r}")


def window_path(out, k):
    return Path(out) / f"window_{k:03d}.pkl"


def usable_windows(inputs):
    """Numbers of the usable rolling windows of ``inputs``."""
    return [w.window for w in from_corrforecast(inputs, validate=False).usable_windows()]


def fit_window(inputs, window, out, space="fast", hmm_inputs=("A",)):
    """Search, select and forecast one window; pickle its ``WindowResult``. Returns the path."""
    t0 = time.time()
    panel = from_corrforecast(inputs, windows=[window])
    runner = RollingRunner(panel, search_space(space, hmm_inputs), [window], warm_start=False).run()
    path = window_path(out, window)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"space": space, "hmm_inputs": tuple(hmm_inputs), "result": runner.results[0]}, f)
    log.info("window %d: %s in %.0f s -> %s", window, runner.results[0].selected.label(), time.time() - t0, path)
    return path


def evaluate(inputs, out, space="fast", hmm_inputs=("A",)):
    """Out-of-sample evaluation, once, over every saved window. Writes CSVs and predictions."""
    files = sorted(Path(out).glob("window_*.pkl"))
    if not files:
        raise SystemExit(f"no window_*.pkl in {out}")
    saved = [pickle.loads(f.read_bytes()) for f in files]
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
    write_corrforecast_predictions(out / "predictions", preds[["corrlib"]], panel.y.reindex(preds.index), wins, caps=panel.caps)
    log.info("evaluated %d windows, %d test months -> %s", len(results), rep["n_test_months"], out)
    return rep


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("command", choices=["windows", "fit", "evaluate"])
    a.add_argument("--inputs", default=str(INPUTS))
    a.add_argument("--out", default=str(OUT))
    a.add_argument("--window", type=int, action="append", help="window number (repeatable; default all)")
    a.add_argument("--space", default="fast", choices=["fast", "default", "smoke"])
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

"""Run the model stage on Modal: model inputs once, then one container per rolling window.

Pipeline (15-min, no denoised leg): data/features/ (build_features.py, shared on the team Drive)
-> build_model_inputs.py -> corrlib per window (analysis/run_corrlib.py) -> one evaluation.

Setup, once (local):
  pip install modal && modal setup
  # download the Drive folder Data/features/ (pairs_*, chars_*, daily/*.npz; ~3.3 GB), then
  modal volume create saf-model
  modal volume put saf-model path/to/features /features

Run:
  modal run analysis/modal_corrlib.py --stage inputs                  # ~15 min, -> /model_inputs
  modal run analysis/modal_corrlib.py --stage windows                 # list the rolling windows
  modal run analysis/modal_corrlib.py --stage fit --window 0          # time one window first
  modal run --detach analysis/modal_corrlib.py --stage fit            # every window, in parallel
  modal run analysis/modal_corrlib.py --stage status
  modal run analysis/modal_corrlib.py --stage evaluate                # once, after every window
  modal volume get saf-model /results/corrlib_15min results/          # CSVs + predictions locally

``--space fast`` (default) or ``--space default`` (the spec's full grid; hours per window);
``--run NAME`` keeps several result sets apart; ``--force`` refits windows already saved.
"""
import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "saf-corrlib"
VOLUME_NAME = os.environ.get("SAF_MODAL_VOLUME", "saf-model")     # override for smoke tests
VOL = "/vol"
FEATURES, INPUTS, RESULTS = f"{VOL}/features", f"{VOL}/model_inputs", f"{VOL}/results"
MAX_CONTAINERS = 23               # one per window of the 2015-01 .. 2026-06 test period
WINDOW_TIMEOUT = 12 * 3600

root = Path(__file__).resolve().parents[1]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgomp1")                                          # LightGBM's OpenMP runtime
    .pip_install_from_requirements(str(root / "requirements.txt"))    # saf's pinned stack
    .pip_install("scipy>=1.13", "scikit-learn>=1.5", "hmmlearn>=0.3.3", "lightgbm>=4.5",
                 "statsmodels>=0.14")                                 # corrlib_project/pyproject.toml
    .add_local_dir(root / "saf", "/root/saf")
    .add_local_dir(root / "corrlib_project" / "corrlib", "/root/corrlib_project/corrlib")
    .add_local_file(root / "data" / "scripts" / "build_model_inputs.py", "/root/data/scripts/build_model_inputs.py")
    .add_local_file(root / "analysis" / "run_corrlib.py", "/root/analysis/run_corrlib.py")
)
app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _runner():
    sys.path[:0] = ["/root", "/root/corrlib_project", "/root/analysis"]
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import run_corrlib
    return run_corrlib


@app.function(volumes={VOL: vol}, cpu=4, memory=32768, timeout=3 * 3600)
def build_inputs():
    """features/ -> model_inputs/ on the volume."""
    subprocess.run([sys.executable, "/root/data/scripts/build_model_inputs.py", "--features", FEATURES, "--out", INPUTS],
                   check=True, cwd="/root", env={**os.environ, "PYTHONPATH": "/root"})
    vol.commit()


@app.function(volumes={VOL: vol}, memory=32768, timeout=1800)
def windows():
    """(usable window numbers, printable table)."""
    _runner()                                        # sets sys.path
    from corrlib import from_corrforecast
    panel = from_corrforecast(INPUTS, validate=False)
    lines = [f"{w.window:3d} train {w.train[0]}..{w.train[1]}  val {w.val[0]}..{w.val[1]}  "
             f"test {w.test[0]}..{w.test[1]}  {'usable' if w.usable else w.reason}" for w in panel.windows]
    return [w.window for w in panel.usable_windows()], "\n".join(lines)


@app.function(volumes={VOL: vol}, cpu=8, memory=65536, timeout=WINDOW_TIMEOUT, max_containers=MAX_CONTAINERS)
def fit(window: int, space: str, run: str):
    """Search + forecast one window; writes results/<run>/window_NNN.pkl."""
    vol.reload()
    _runner().fit_window(INPUTS, window, f"{RESULTS}/{run}", space)
    vol.commit()
    return window


@app.function(volumes={VOL: vol}, cpu=8, memory=98304, timeout=4 * 3600)
def evaluate(space: str, run: str):
    """Out-of-sample evaluation once over the saved windows; returns the R² / DM table."""
    vol.reload()
    rep = _runner().evaluate(INPUTS, f"{RESULTS}/{run}", space)
    vol.commit()
    return rep["oos"].to_string(index=False)


@app.local_entrypoint()
def main(stage: str = "fit", window: int = -1, space: str = "fast", run: str = "corrlib_15min",
         force: bool = False):
    if stage == "inputs":
        build_inputs.remote()
        print(f"model inputs written to {VOLUME_NAME}:/model_inputs")
        return
    if stage == "windows":
        print(windows.remote()[1])
        return
    if stage == "evaluate":
        print(evaluate.remote(space, run))
        return
    done = {int(e.path.split("_")[-1][:3]) for e in vol.listdir(f"/results/{run}") if e.path.endswith(".pkl")} \
        if _exists(f"/results/{run}") else set()
    if stage == "status":
        usable = windows.remote()[0]
        print(f"{len(done & set(usable))}/{len(usable)} windows done; missing: {sorted(set(usable) - done)}")
        return
    if stage != "fit":
        raise SystemExit(f"unknown stage {stage!r}: inputs, windows, fit, status, evaluate")
    todo = [window] if window >= 0 else windows.remote()[0]
    todo = [w for w in todo if force or w not in done]
    print(f"fitting windows {todo} with space={space!r}, run={run!r}")
    for w in fit.map(todo, kwargs={"space": space, "run": run}):
        print(f"window {w} done")


def _exists(path):
    try:
        vol.listdir(path)
        return True
    except Exception:            # noqa: BLE001  (missing folder)
        return False

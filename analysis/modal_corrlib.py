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
  modal run analysis/modal_corrlib.py --stage samplecorr              # SC_<k> for the LW benchmark
  modal run analysis/modal_corrlib.py --stage denoise                 # BMN denoised features (Leg 2 alternative)
  modal run analysis/modal_corrlib.py --stage windows                 # list the rolling windows
  modal run analysis/modal_corrlib.py --stage fit --window 0          # time one window first
  modal run --detach analysis/modal_corrlib.py --stage fit            # every window, in parallel
  modal deploy analysis/modal_corrlib.py                              # robust: deploy, then
  modal run analysis/modal_corrlib.py --stage fit --spawn             # spawn every window and return
  modal run analysis/modal_corrlib.py --stage status
  modal run analysis/modal_corrlib.py --stage evaluate                # once, after every window
  modal volume get saf-model /results/corrlib_15min results/          # CSVs + predictions locally

``--space fast`` (default), ``--space leg2`` (Leg 2 only, staged coordinate search) or
``--space default`` (the spec's full grid; hours per window); ``--hmm-inputs A,D,Fd`` compares HMM
input sets (needs features/regime_daily.parquet in the model inputs);
``--run NAME`` keeps several result sets apart; ``--force`` refits windows already saved.
``--spawn`` submits each window to the *deployed* app (``modal deploy`` first, with the code to run)
and returns at once: the fits keep running if this client exits, unlike ``modal run --detach``, whose
parallel map was cancelled when the client was killed. Preempted containers restart their window.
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
    .pip_install_from_requirements(str(root / "requirements-model.txt"))   # saf.corrlib's stack
    .add_local_dir(root / "saf", "/root/saf")
    .add_local_file(root / "data" / "scripts" / "build_model_inputs.py", "/root/data/scripts/build_model_inputs.py")
    .add_local_file(root / "data" / "scripts" / "build_sample_corr.py", "/root/data/scripts/build_sample_corr.py")
    .add_local_file(root / "data" / "scripts" / "build_denoised.py", "/root/data/scripts/build_denoised.py")
    .add_local_file(root / "analysis" / "run_corrlib.py", "/root/analysis/run_corrlib.py")
)
app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _runner():
    sys.path[:0] = ["/root", "/root/analysis"]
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


@app.function(volumes={VOL: vol}, cpu=4, memory=65536, timeout=4 * 3600)
def build_sample_corr():
    """features/daily + model_inputs/pairs -> model_inputs/features/sample_corr (LW benchmark inputs)."""
    vol.reload()
    subprocess.run([sys.executable, "/root/data/scripts/build_sample_corr.py", "--features", FEATURES,
                    "--inputs", INPUTS], check=True, cwd="/root", env={**os.environ, "PYTHONPATH": "/root"})
    vol.commit()


@app.function(volumes={VOL: vol}, cpu=8, memory=65536, timeout=4 * 3600)
def build_denoised(estimator: str = "bmn"):
    """features/daily -> BMN daily matrices -> denoised features -> model_inputs/features/denoised."""
    vol.reload()
    subprocess.run([sys.executable, "/root/data/scripts/build_denoised.py", "--features", FEATURES,
                    "--inputs", INPUTS, "--estimator", estimator],
                   check=True, cwd="/root", env={**os.environ, "PYTHONPATH": "/root"})
    vol.commit()


@app.function(volumes={VOL: vol}, memory=32768, timeout=1800)
def windows():
    """(usable window numbers, printable table)."""
    _runner()                                        # sets sys.path
    from saf.corrlib import from_corrforecast
    panel = from_corrforecast(INPUTS, validate=False)
    lines = [f"{w.window:3d} train {w.train[0]}..{w.train[1]}  val {w.val[0]}..{w.val[1]}  "
             f"test {w.test[0]}..{w.test[1]}  {'usable' if w.usable else w.reason}" for w in panel.windows]
    return [w.window for w in panel.usable_windows()], "\n".join(lines)


@app.function(volumes={VOL: vol}, cpu=8, memory=65536, timeout=WINDOW_TIMEOUT, max_containers=MAX_CONTAINERS)
def fit(window: int, space: str, run: str, hmm_inputs: str = "A"):
    """Search + forecast one window; writes results/<run>/window_NNN.pkl. The search checkpoints to
    results/<run>/checkpoints/window_NNN (committed to the volume), so a preempted container's
    restart resumes where it stopped instead of starting over."""
    vol.reload()
    _runner().fit_window(INPUTS, window, f"{RESULTS}/{run}", space, _sets(hmm_inputs), commit=vol.commit)
    vol.commit()
    return window


@app.function(volumes={VOL: vol}, cpu=8, memory=98304, timeout=4 * 3600)
def evaluate(space: str, run: str, hmm_inputs: str = "A"):
    """Out-of-sample evaluation once over the saved windows; returns the R² / DM table."""
    vol.reload()
    rep = _runner().evaluate(INPUTS, f"{RESULTS}/{run}", space, _sets(hmm_inputs))
    vol.commit()
    return rep["oos"].to_string(index=False)


def _sets(hmm_inputs: str) -> tuple:
    """"A,D,Fd" -> ("A", "D", "Fd"): the HMM input sets (run_corrlib --hmm-inputs)."""
    return tuple(x for x in hmm_inputs.split(",") if x)


@app.local_entrypoint()
def main(stage: str = "fit", window: int = -1, space: str = "fast", run: str = "corrlib_15min",
         force: bool = False, hmm_inputs: str = "A", spawn: bool = False):
    if stage == "inputs":
        build_inputs.remote()
        print(f"model inputs written to {VOLUME_NAME}:/model_inputs")
        return
    if stage == "denoise":
        build_denoised.remote()
        print(f"denoised (BMN) features written to {VOLUME_NAME}:/model_inputs/features/denoised")
        return
    if stage == "samplecorr":
        build_sample_corr.remote()
        print(f"sample correlations written to {VOLUME_NAME}:/model_inputs/features/sample_corr")
        return
    if stage == "windows":
        print(windows.remote()[1])
        return
    if stage == "evaluate":
        print(evaluate.remote(space, run, hmm_inputs))
        return
    done = {int(e.path.split("_")[-1][:3]) for e in vol.listdir(f"/results/{run}") if e.path.endswith(".pkl")} \
        if _exists(f"/results/{run}") else set()
    if stage == "status":
        usable = windows.remote()[0]
        print(f"{len(done & set(usable))}/{len(usable)} windows done; missing: {sorted(set(usable) - done)}")
        return
    if stage != "fit":
        raise SystemExit(f"unknown stage {stage!r}: inputs, samplecorr, denoise, windows, fit, status, evaluate")
    todo = [window] if window >= 0 else windows.remote()[0]
    todo = [w for w in todo if force or w not in done]
    print(f"fitting windows {todo} with space={space!r}, hmm_inputs={hmm_inputs!r}, run={run!r}")
    kw = {"space": space, "run": run, "hmm_inputs": hmm_inputs}
    if spawn:                    # fire and forget on the deployed app: survives this client exiting
        deployed = modal.Function.from_name(APP_NAME, "fit")
        for w in todo:
            print(f"window {w}: spawned {deployed.spawn(w, **kw).object_id}")
        print("check progress with --stage status; run --stage evaluate once every window is saved")
        return
    for w in fit.map(todo, kwargs=kw):
        print(f"window {w} done")


def _exists(path):
    try:
        vol.listdir(path)
        return True
    except Exception:            # noqa: BLE001  (missing folder)
        return False

# analysis/

Thin scripts that run the model stage and produce the tables and figures of the paper and slides.

| Script | What it does |
| --- | --- |
| `run_corrlib.py` | corrlib on `data/model_inputs/`, one rolling window at a time (`fit`), then one out-of-sample evaluation (`evaluate`) -> `results/corrlib_15min/` |
| `modal_corrlib.py` | the same on Modal: model inputs once, one container per window in parallel, evaluation once |
| `run_risk_simulation.py` | simulated alpha with a target IC -> risk-managed market-neutral book (vol target, leverage, neutrality) on a synthetic market, plus the risk-model validation -> `results/risk/<run>/` (`make risk-sim`, `docs/risk/SPEC.md`) |
| `run_risk_book.py` | the same book on real data: corrlib forecasts as C_t, CRSP daily returns, FF factors, plus a covariance horse race of every corrlib model -> `results/risk/<run>/` (`make risk-book`, SPEC §9) |

## Full pipeline, 15-min, no denoised leg

```bash
# 1. features (already built and shared on the Drive: Data/features/), else:
python data/scripts/build_features.py
# 2. corrlib inputs from the features (pairs, chars, daily blocks), ~15 min
python data/scripts/build_model_inputs.py
# 3. model, one window to time it, then all windows, then the evaluation
python analysis/run_corrlib.py windows
python analysis/run_corrlib.py fit --window 0
python analysis/run_corrlib.py fit
python analysis/run_corrlib.py evaluate
```

On Modal, steps 2-3 run in parallel windows (see the docstring of `modal_corrlib.py`):

```bash
modal volume create saf-model
modal volume put saf-model path/to/features /features
modal run analysis/modal_corrlib.py --stage inputs
modal run analysis/modal_corrlib.py --stage fit --window 0
modal run --detach analysis/modal_corrlib.py --stage fit
modal run analysis/modal_corrlib.py --stage evaluate
modal volume get saf-model /results/corrlib_15min results/
```

Install the model dependencies for local runs: `pip install -e ".[model]"` (macOS: LightGBM
needs `brew install libomp`).

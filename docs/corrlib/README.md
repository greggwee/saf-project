# corrlib

Regime-aware forecasts of next-month realized correlation matrices for S&P 500 pairs,
extending Bollerslev, Li & Tang (2026). Built to `SPEC.md` (v3); choices the spec
leaves open are in `DECISIONS.md`.

corrlib is the modelling stage. Features, labels, split variables, the daily HMM input
and the rolling windows come from `corrforecast` (`docs/features_spec.md`); corrlib
only reads and checks them.

## Install

corrlib lives in the shared package as `saf.corrlib` (code `saf/corrlib/`, tests `tests/corrlib/`,
this spec and its decisions in `docs/corrlib/`). From the repo root:

```bash
pip install -e ".[dev,model]"               # or: pip install -r requirements-dev.txt
pytest tests/corrlib                        # 70 tests, about 2 minutes
python analysis/run_corrlib_synthetic.py    # synthetic end-to-end example
```

Parity tests against corrforecast (loader, HAR, R², value weights, DM, prediction files)
import it read-only from `$CORRFORECAST_SRC`, `<repo>/src` or `../saf-project-feature/src`
and are skipped if none is found. `CORRFORECAST_RUN_DIR=<run>` enables a smoke test on a
real corrforecast run once it writes `market_daily.parquet`, `labels.parquet` and
`splits.json`.

## Use

```python
from saf.corrlib import CorrelationForecaster, from_corrforecast
from saf.corrlib.search import SearchSpace

panel = from_corrforecast("artifacts/saf_wrds_15min")      # features/, forecasts/splits.json
fc = CorrelationForecaster(panel, SearchSpace()).fit()      # search per window, forecast each test block once
report = fc.evaluate()                                      # out of sample, allowed once
report["selection"], report["ablation"], report["oos"]      # per-window choice, ablation, R²/DM
fc.write_predictions("artifacts/corrlib/saf_wrds_15min")    # for corrforecast's `external` model type
```

Timing: row (t, i, j) is a forecast at the end of origin month t for target month t + 1.
Windows are 48/12/6 target months, step 6: everything is fitted on train, tuned on
validation and applied to test without refitting.

## How it works

1. **Regime (set 1).** `regime` ∈ {off, hmm2}. hmm2 is a two-state Gaussian HMM on the raw
   daily average pair correlation ρ̄_d (`rc_ew`), fitted once on the window's train days
   (μ_0 < μ_1: calm, stress). A hand-written forward filter runs continuously through
   validation and test; month t is labelled with the most likely state on its last
   trading day, and each state's months form its training cluster (a window with fewer than
   12 months in a state falls back to off).
2. **Two legs per state.** Leg 1: LightGBM or a random forest. Leg 2: a model tree on
   symmetric pair characteristics (split by leaf-regression loss, pruned on inner
   walk-forward folds with refitted HMMs), then tanh-link regressions per leaf, fitted
   jointly under a cross-leaf variance penalty and a per-leaf elastic net.
3. **Assembly.** Clip, mirror, nearest correlation matrix (Higham).
4. **Search.** Staged grid per window (HMM, Leg 1, Leg 2, then every on/off permutation of
   the components), simplest configuration within one HAC standard error of the best
   validation R²_rel against HAR.
5. **Evaluation and tests.** Diebold–Mariano on monthly Frobenius losses (Newey–West, HLN),
   BLT's cross-stock DM, Clark–West for ablation pairs, Driscoll–Kraay coefficient and
   leaf-equality tests on validation months (sample splitting), stability across windows.

## Layout

| Package | Contents |
| --- | --- |
| `inputs/` | `Panel`, `from_corrforecast`, `validate_inputs`, windows, label-interval purge, inner folds |
| `regime/` | `RegimeModel` (off / hmm2), `forward_filter`, `month_states`, `TimeClusters`, `regime_context` |
| `grouping/` | `ModelTree`, `Partition`, split variables, sufficient-statistics ridge |
| `models/` | `HARModel`, `TreeLeg` (Leg 1), `LocalLinearTree` (Leg 2), penalized NLS solver |
| `penalty/` | `Penalty`, `cross_leaf_variance`, size-weighted θ̄ |
| `assembly/` | `to_matrix`, `nearest_correlation`, chunked `project_predictions` |
| `evaluation/` | Frobenius loss, R²_rel, value weights, reports, `write_corrforecast_predictions` |
| `significance/` | `diebold_mariano`, `clark_west`, `coefficient_tests`, `leaf_equality_test`, HAC |
| `search/` | `Config`, `SearchSpace`, `GridSearch`, `RollingRunner`, ablation table |
| `pipeline.py` | `CorrelationForecaster` |
| `legacy/` | v1 models kept out of the default search: `PooledLinear`, `SplineVC`, `HybridModel` |

Tests run on the synthetic generator in `saf/corrlib/synthetic.py` (planted two-state regime in
daily ρ̄, tanh labels, a planted split on |size_i − size_j|, `null=True` for no structure),
which can also write corrforecast-format fixtures (`write_corrforecast_run`).

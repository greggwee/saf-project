# corrlib

Regime-aware forecasts of next-month realized correlation matrices for S&P 500 pairs,
extending Bollerslev, Li & Tang (2026). Built to `SPEC.md` (v3.2); choices the spec
leaves open are in `DECISIONS.md`.

corrlib is the modelling stage. Features, labels, split variables, the daily HMM input
and the rolling windows come from `corrforecast` (`docs/features_spec.md`); corrlib
only reads and checks them.

## Install

corrlib lives in the shared package as `saf.corrlib` (code `saf/corrlib/`, tests `tests/corrlib/`,
this spec and its decisions in `docs/corrlib/`). From the repo root:

```bash
pip install -e ".[dev,model]"               # or: pip install -r requirements-dev.txt
pytest tests/corrlib                        # 119 tests, about 2 minutes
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

1. **Regime (set 1).** `regime` ∈ {off, hmm2, hmm3, hmm4}: the number of states K is a
   hyperparameter chosen on validation. hmmK is a K-state Gaussian HMM on the raw daily
   average pair correlation ρ̄_d (`rc_ew`); `hmmK:<set>` reads an input set of daily series
   instead (Fisher-transformed and standardised on the fitting days, full covariance;
   `--hmm-inputs A,D,Fd`, compared first with `analysis/hmm_diagnostics.py`). It is fitted once on the window's train days
   (μ_0 < … < μ_{K−1}: calmest to most stressed). A hand-written forward filter runs
   continuously through validation and test; month t is labelled with the most likely state
   on its last trading day, and each state's months form its training cluster (a state with
   fewer than 12 months makes the window refit with K − 1 states, down to off).
2. **Two legs per state.** Leg 1: LightGBM or a random forest on the features and pair
   characteristics. Leg 2: a model tree on the feature space (split by leaf-regression
   loss, pruned on inner walk-forward folds with refitted HMMs; or, with `penalized_splits`,
   split on the leaf fit's own penalized objective and sized on the nested path of subtrees),
   then tanh-link regressions
   per leaf, fitted jointly under a cross-leaf variance penalty and a per-leaf elastic net,
   optionally subject to the PSD constraint on every training month's predicted matrix
   (augmented Lagrangian).
3. **Assembly.** Clip, mirror, nearest correlation matrix (Higham).
4. **Search.** Staged per window (HMM K, BLT lasso benchmark, Leg 1, Leg 2, then the
   ablation of the components); grid search with every on/off permutation (`default`),
   random search over the same ranges with a one-at-a-time ablation (`fast`), or the Leg 2-only
   staged coordinate search over 25-value penalty grids (`leg2`: HMM, tree of 100 or 500
   leaves, λ_var, λ, ρ sweeps, per-leaf tuning); simplest configuration within one HAC standard
   error of the best validation R²_rel against HAR.
5. **Evaluation and tests.** Two benchmarks: HAR and LW-style shrinkage of a rolling k-day
   sample correlation toward its monthly mean, (k, δ) tuned on validation; every model, the BLT
   lasso replication included, gets R²_rel against each. Diebold–Mariano on monthly Frobenius losses (Newey–West, HLN),
   BLT's cross-stock DM, Clark–West for ablation pairs, Driscoll–Kraay coefficient and
   leaf-equality tests on validation months (sample splitting), stability across windows.

## Layout

| Package | Contents |
| --- | --- |
| `inputs/` | `Panel`, `from_corrforecast`, `validate_inputs`, windows, label-interval purge, inner folds |
| `regime/` | `RegimeModel` (off / hmmK / hmmK:<set>), `forward_filter`, `month_states`, `TimeClusters`, `regime_context`, input sets, diagnostics |
| `grouping/` | `ModelTree` (ridge-z or penalized splits, nested-path size), `Partition`, split variables, sufficient-statistics ridge and `penalized_fit` |
| `models/` | `HARModel`, `LWShrinkage` (benchmarks), `TreeLeg` (Leg 1), `LocalLinearTree` (Leg 2), penalized NLS solver |
| `penalty/` | `Penalty`, `cross_leaf_variance`, size-weighted θ̄, `PSDConstraint` (augmented Lagrangian) |
| `assembly/` | `to_matrix`, `nearest_correlation`, chunked `project_predictions` |
| `evaluation/` | Frobenius loss, R²_rel, value weights, reports, `write_corrforecast_predictions` |
| `significance/` | `diebold_mariano`, `clark_west`, `coefficient_tests`, `leaf_equality_test`, HAC |
| `search/` | `Config`, `SearchSpace` (`default`, `fast`, `leg2`), `GridSearch`, `RollingRunner`, ablation table |
| `pipeline.py` | `CorrelationForecaster` |
| `legacy/` | v1 models kept out of the default search: `PooledLinear`, `SplineVC`, `HybridModel` |

Tests run on the synthetic generator in `saf/corrlib/synthetic.py` (planted two-state regime in
daily ρ̄, tanh labels, a planted split on the feature FRC_m, `null=True` for no structure),
which can also write corrforecast-format fixtures (`write_corrforecast_run`).

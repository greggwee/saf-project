# Connect the shared corrlib run

The shared `corrlib_15min_v31` folder inspected on 2026-12-05 contains 13
aggregate result files. It includes `oos.csv`, `monthly_loss.csv`, model-selection
and coefficient/regime diagnostics, but no pair-level prediction archive.

These files support an actual Part 1 comparison at the native matrix-loss level.
They do not contain the individual correlations needed by the equity-premium or
portfolio calculations. A squared error sum cannot be inverted into forecast
correlations, covariance matrices, security IDs, or portfolio weights.

## What is connected now

```sh
python analysis/read_corrlib_summary.py \
  --run data/evaluation/corrlib_15min_v31_shared \
  --out artifacts/shared_run_accuracy_01
```

This reconstructs EW relative R2 from the native monthly Frobenius squared-error
sums, checks it against `oos.csv`, and writes the actual accuracy table, aligned
monthly loss history, a section-readiness JSON and a two-page report. Native
`monthly_loss.t` is the origin month; the corresponding target month is t+1.
The observed run has 138 target months, 2015-01 through 2026-06.

Native Frobenius sums count both symmetric off-diagonal entries. Without pair
counts/records they do not give per-pair RMSE, MAE, bias or calibration. They are
kept separate from the earlier example's equal-month pair-MSE statistics. VW R2
and DM p-values are supplied producer results; this importer does not recompute
them. No Parts 2-4 performance is generated from aggregate losses.

## Missing forecast handoff

Provide the run's `predictions/forecasts/predictions/year=YYYY/*.parquet` files.
The required columns are:

```text
month, target_month, i, j, target, corrlib, HAR
```

Include other archived benchmark columns, such as `blt_lasso`, when available,
and historical `cap_i,cap_j` for VW predictors. `i/j` are actual stable PERMNOs,
not positions in an array. Retain the earlier forecast history required to train
the separate ERP regression: at least 60 observed monthly forecasts/outcomes by
default. An archive starting in 2015 ordinarily gives portfolio tests from 2020.

A small, explicitly chosen stock subset is enough for the first connection test.
Every method needs all pairs in the intended origin-known universe. Do not
choose names based on future return availability or fill omitted forecasts from
subsequent realized correlations. The separate denoised daily matrices are
realized measurements, not this model's archived next-month predictions.

## Export from saved windows without training

If those parquet files were not retained, the producer can extract the forecasts
already stored in `window_*.pkl`. Run this in the matching model-code environment
that produced its own trusted pickle files, with `saf.evaluation` installed on
that branch. It loads one window at a time, reads stored test forecasts, and
does not call `fit`, `predict`, or rerun the hyperparameter search.

The following eight IDs are AAPL, MSFT, AMZN, COST, CSCO, JPM, PG and TXN in the
repository's committed reference mapping. They are an explicit exploratory
subset, not a point-in-time index universe or a selection based on results.

```sh
python analysis/export_evaluation_forecasts.py \
  --inputs data/model_inputs \
  --run results/corrlib_15min_v31 \
  --out artifacts/corrlib_evaluation_handoff_8 \
  --assets 14593 10107 84788 87055 76076 47896 18163 15579 \
  --models corrlib HAR blt_lasso
```

The export preserves stored projected forecasts and reads matching observed
targets/caps from `data/model_inputs/features/pairs`. A missing requested model
raises an error; no model is substituted. A partial export is marked incomplete
and rejected by the downstream reader. Use an empty output folder outside the
original run. Return this small export folder rather than the multi-GB model
pickles. Do not commit data or forecasts to Git.

## Finish Parts 2-4

Once the prediction records arrive, the existing `--corrlib-run` adapter reads
them directly. Pair forecasts/targets and historical caps connect Sections 1/2;
independent market/RF and adjusted SPY prices connect Sections 2/3; correctly
identified stock total returns and origin eligibility connect Section 4.

The shared Drive also has source-data folders, but its model-summary folder
does not bundle those supporting inputs. Current local stock/SPY snapshots stop
at 2025-12; either restrict a first comparison to that end month, or supply the
matching 2026 return data. Full PIT entry/exit and delisting-settlement validation
remains separate work. See [the full specification](evaluation_handoff.md).

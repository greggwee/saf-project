# Connect the shared corrlib run

The shared `corrlib_15min_v31` folder initially contained 13 aggregate result
files. A `predictions/year=YYYY/` archive was subsequently added on 2026-12-05:
23 parquet files, with 138 target months from 2015-01 through 2026-06. The
forecast columns currently contain **corrlib only**, without HAR or blt_lasso.
The archive also supplies dates, real PERMNO pairs, observed targets and as-of caps.

The original aggregate files support native matrix-loss comparisons. The new
pair records now connect all four sections. Aggregate squared error sums alone
still cannot reconstruct individual forecast correlations or portfolio weights.

## Actual-forecast connection completed

`analysis/run_shared_corrlib_example.py` uses the actual stored corrlib predictions
unchanged. It explicitly constructs a second method, **persistence**, by copying
each pair's previous calendar month's archived realized correlation. This is a
simple historical benchmark, not HAR and not a reconstructed producer forecast.
Missing intermediate pairs/months raise an error; they are never imputed.

The eight stocks previously specified for this connection are AAPL, MSFT, AMZN,
COST, CSCO, JPM, PG and TXN. Their actual PERMNOs are verified against the committed
reference mapping. All 28 pairs are complete in all 138 archived months.

```sh
python analysis/run_shared_corrlib_example.py \
  --predictions data/evaluation/corrlib_15min_v31_predictions \
  --stock-prices path/to/adjusted_daily_close.csv \
  --spy-prices path/to/spy_adjusted_daily_close.csv \
  --market-returns path/to/monthly_market.csv \
  --output-dir artifacts/actual_corrlib_comparison_01
```

Inputs: native forecasts; date plus ticker columns of adjusted stock prices;
date,adjusted_close (or date,SPY) prices; decimal monthly market/RF returns.
Optional `--stock-map TICKER=PERMNO ...` must be decided before examining outcomes.
Defaults retain targets through 2025-12 because the cached returns stop there.
Persistence requires December 2014's realized correlation to predict January
2015; that earlier target is absent. Both methods therefore start in February
2015. The separate equity-premium regression uses earlier forecasts/outcomes;
the default January 2021 test start ensures at least 60 prior months at its annual
refit. The common evaluation covers 60 months, 2021-01 through 2025-12.

Outputs: a small native-format archive with corrlib and persistence columns,
normalized return files, ticker/PERMNO map, fixed-sample coverage file, 17 result
CSVs, input snapshots, a source-hashed manifest and a six-page report. Source
corrlib values/targets are preserved exactly. The fixed-sample file validates
coverage; it does not establish historical index membership. No forecast model
is trained, and no source data are committed to Git.

Assumptions: prior-month realized correlations are finalized by the forecast
origin; no revision/publication lag is modeled. The stock sample uses present-day
survivor knowledge. Yahoo adjusted close returns measure portfolio P&L, while
the archived intraday targets score pair accuracy and the correlation oracle.
Full-covariance hindsight uses future daily-close covariance. These definitions
can differ. Fees, volatility, caps, RF treatment and execution follow the full
specification unchanged. The ERP predictor here summarizes eight stocks, not
the full market. Scaling and PIT entry/exit/delisting work remain pending.

This run found lower correlation error for corrlib but no improvement in the
implemented market-timing or GMV risk results. See the validation record for
numbers; better pair-level accuracy alone does not ensure portfolio gains.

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

## Remaining HAR / other benchmark handoff

For a direct comparison with the producer's HAR benchmark, provide an archive
with both forecast columns. The standard native columns are:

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

The existing `--corrlib-run` adapter reads multi-model records directly, including
the small archive produced by the explicit persistence helper above. It accepts
`<run>/predictions/year=YYYY/` as well as the original nested layout.
Pair forecasts/targets and historical caps connect Sections 1/2;
independent market/RF and adjusted SPY prices connect Sections 2/3; correctly
identified stock total returns and origin eligibility connect Section 4.

The shared Drive also has source-data folders, but its model-summary folder
does not bundle those supporting inputs. Current local stock/SPY snapshots stop
at 2025-12; either restrict a first comparison to that end month, or supply the
matching 2026 return data. Full PIT entry/exit and delisting-settlement validation
remains separate work. See [the full specification](evaluation_handoff.md).

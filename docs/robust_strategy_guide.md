# Robust allocation: second research round

## High level

This round improves portfolio construction and implementation controls. It does
not change the team's raw corrlib forecasts or erase the earlier results.
All available history was already exposed, so every new result is exploratory.
The rules were recorded in robust_strategy_protocol.md before this round's
later-period calculations, without claiming an untouched holdout.

The main new candidate is GMV with a concentration bound. Secondary controls
balance risk contributions, anchor optimized weights to equal weight, or smooth
target changes. The primary candidate is retained even when it performs poorly.

## Inputs =

- Native parquet: month,target_month,i,j,target,corrlib. Stable PERMNOs are used
  directly, not matrix offsets. Preserve earlier target history for persistence.
- Native CRSP yearly daily files: dlycaldt,permno,dlyret. Decimal total returns,
  with complete past and held-stock observations; no filling or dropping.
- CRSP daily index: caldt,vwretd. This supports a hypothetical index tracker,
  not a claim about observed SPY ETF execution.
- FF monthly file: date,mktrf,rf, already decimal. No division by100 occurs.
- Original fixed 20-company ticker,permno map, plus the same named 8-stock
  sensitivity subset. No stocks are selected on subsequent performance.

## Outputs =

- summary.csv: all families, correlation methods, samples, volatility modes,
  costs and reporting periods; CAGR, period return, daily annualized volatility,
  excess Sharpe, drawdown and traded notional.
- diagnostics_summary.csv: effective holdings, largest weights and deviations
  from equal forecast risk contributions, by strategy/case/period.
- cases/<case>/targets.csv,diagnostics.csv,continuous_daily.csv: monthly orders,
  forecast-risk checks and the actual continuous 5 bps ledgers.
- primary_daily.csv: the 20-stock EWMA case's continuous daily returns.
- inputs/: normalized stock/index/market returns, selected native pair records
  and ID map, allowing teammates to inspect exactly what was evaluated.
- manifest.json and frozen_protocol.md: settings, source hashes, environment,
  Git revision and explicit prior result exposure. Partial runs are marked.
- An eight-page report built from saved CSVs, with exploratory status on every
  page and all stronger/weaker comparisons retained.

## Detailed approach

1. Read only the original 20 names from the native sources. Preserve corrlib
   values exactly and construct persistence from the previous calendar month's
   archived target. January 2015 is not traded because December 2014's target is
   absent. No omitted pairs are manufactured.
2. At each month-end, use only earlier returns. Primary stock volatility is the
   normalized weighted mean of the last 252 squared returns, weights 0.94^age,
   annualized by 252. Conditional mean is assumed zero. The sample 63-session
   centered variance is a sensitivity. These are common to every method.
3. Compare corrlib, persistence, past 63-session daily Pearson correlation,
   classic Ledoit-Wolf covariance converted to correlation, and a labelled
   50/50 corrlib/daily-correlation ensemble. Multiply every correlation matrix
   by the SAME individual stock volatilities. Thus the LW control tests its
   correlation component, not its untouched full covariance estimator.
4. Norm-constrained GMV minimizes forecast variance with full investment,
   nonnegative weights, a 25% capital cap, and sum(weights squared)<=2/N.
   Effective holdings=1/sum(weights squared), so 20 stocks require at least 10.
5. Equal-risk construction minimizes the convex log risk-budget objective,
   then normalizes to capital weights. Each stock aims to contribute 1/N of
   predicted portfolio risk. Binding capital caps may prevent exact equality;
   diagnostics report the remaining deviation. Numerical solutions require
   feasibility and first-order certificates; unchecked failures are rejected.
6. The capital anchor averages maximum-diversification weights and equal weight
   50/50. Partial adjustment moves 25% toward the current MD target, retaining 75%
   of the prior adjusted target, initialized at equal weight. This is target
   smoothing, not optimization against actual current holdings. Actual trading
   costs are still calculated from drifted holdings by the ledger.
7. Run one continuous ledger from February 2015 through June 2026. Trade after
   the first next-month close and drift holdings between trades. Pay 5 bps per
   dollar bought/sold; 0/10 bps are sensitivities. Keep positions and fees through
   period boundaries. Rebase measurement/graphs only; do not restart cash or
   splice independently reset candidate NAVs.
8. Report development 2015-2020, validation 2021-2022, the already exposed 2023-2025
   and January-June 2026 slices, plus the continuous January 2017-June 2026 view.
   All periods are fixed. The initial February 2015-December 2016 ledger history
   supplies signal-state warmup. Six-month returns are actual period returns,
   while their annualized volatility/Sharpe are descriptive.
9. Keep all five constructions, all five correlation methods, both stock samples,
   both volatility modes and all costs. Better construction can help every
   covariance method; only matched within-family differences isolate the
   correlation method's contribution.

## Run

```sh
python analysis/run_robust_strategy_study.py \
  --predictions data/evaluation/corrlib_15min_v31_predictions \
  --crsp-dir data/evaluation/shared_crsp \
  --ff-monthly data/evaluation/shared_ff/ff_factors_monthly.parquet \
  --stock-map data/evaluation/original 20_id_map.csv \
  --output-dir artifacts/robust_study_01 \
  --pdf artifacts/robust_study_01/robust_comparison.pdf
```

Use an empty output folder and the existing pinned evaluation environment.
The NumPy Ledoit-Wolf estimator is checked against an installed scikit-learn
reference in optional tests; no sklearn model-training dependency is needed
to run this study. Source data and generated outputs are not committed.

## What this round found

On the 20-stock EWMA continuous ledger, 2023-2025 corrlib Sharpe is 0.37 for the
MD reference, 0.66 for equal-risk allocation, 0.64 for the capital anchor and 0.45
for smoothing. Norm-constrained GMV is 0.20. Equal weight remains 0.86. All are
on identical dates with 5 bps costs; they must not be compared directly with
earlier reports that restarted cash at period boundaries.

Over 2017-June 2026, corrlib ERC's mean effective holdings are 17.9, versus 11.5
for MD; mean largest stock weight falls from 16.5% to 9.3%. Corrlib anchored MD
raises Sharpe from 0.81 to 0.85 and reduces annual traded notional from 4.24 to 2.19.
LW anchored MD is stronger at 0.89, while equal weight is 0.87. These are useful
construction findings, not evidence that pure corrlib dominates every baseline.

The trend gate and naive variance-bias calibration did not improve earlier
validation and were not promoted. Their development scripts/results remain
with the local study. Numerical stress checks rejected artificial nearly
zero-risk ERC cases when optimality could not be certified; no failed output
was silently accepted. All actual study cases completed.

## What remains

New forecasts afterJune 2026 or an independently chosen, unexposed sample are
needed for stronger evidence. More rolling analysis of the same history does
not restore a holdout. Obtain genuine HAR forecasts, audit upstream training
and resolve full-universe membership/target/history gaps before scaling.
An archive's missing-row mask can depend on later target availability, so a
historical fill alone does not establish causal availability.

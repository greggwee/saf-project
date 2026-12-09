# Additional strategies: implementation and handoff

The original four-section evaluation is unchanged. This study adds three
economically motivated uses of the same archived correlation forecasts and
keeps ordinary GMV as a reference. It does not search the final period for a
winning parameter set or replace an unfavorable result.

## High level

Maximum diversification asks which stock mix gives the greatest diversification
relative to the stocks' individual risks. Momentum with a tracking-risk limit
uses one common return signal and asks how much to tilt within a fixed risk
budget. Equal-weight risk targeting keeps stock proportions unchanged and uses
the covariance forecast to decide how much capital to put at risk versus cash.

In every family, compare actual corrlib, previous-month realized correlation
(persistence), and a stronger historical daily-close correlation baseline.
All methods use identical stock volatilities, constraints, timing and costs.

## Inputs =

- Native parquet forecasts: month,target_month,i,j,target,corrlib, optional caps.
  i/j are genuine PERMNOs. The previous observed target supplies persistence;
  it is not HAR, and it is assumed finalized by the forecast origin.
- Stock prices: date plus the original 20 adjusted-price ticker columns. The
  reference mapping must associate each ticker with a single genuine PERMNO.
- SPY prices: date,adjusted_close or the older date,SPY cache.
- Monthly market/RF: decimal target_month,market_return,risk_free_return, or
  the other already supported French/native formats.
- The frozen protocol in correlation_strategy_research.md. It records the
  development search, parameter choices, dates and known prior result visibility.

Supporting native CRSP/FF files and a separately frozen2026 supplement are
described in native_strategy_extension_protocol.md. Native DlyRet is a total
return, not the price-only DlyRetx. The extract does not by itself establish a
complete corporate-action/delisting settlement audit.

## Outputs =

- summary.csv: every strategy, sample/window case, period and cost assumption;
  net CAGR, annual volatility, excess Sharpe, drawdown, turnover and exposure.
- risk_summary.csv: fixed-basket QLIKE and annual-volatility RMSE/MAE by method.
- uncertainty.csv: paired-block Sharpe differences and volatility ratios, with
  approximate intervals for six- and twelve-month blocks.
- cases/<case>/targets.csv,diagnostics.csv,basket_risk.csv,daily_<split>.csv:
  monthly orders, forecast risk, retrospective risk scores and the 5 bps ledgers.
- primary_targets.csv,primary_diagnostics.csv,primary_daily.csv: convenient
  primary-case outputs for charts and inspection.
- manifest.json and frozen_protocol.md: settings, source hashes, Git revision,
  limitations and the exact protocol used. Partial runs are marked incomplete.
- An eight-page report generated from those CSVs. Generated data/PDFs stay out
  of Git; editable instructions and implementation are version controlled.

## Detailed calculations

1. Read the original 20 price-file columns, map their tickers to actual PERMNOs,
   and filter native parquet before loading unnecessary pairs. Retain all 190
   pairs per target month; missing pairs or returns stop the study.
2. Preserve stored corrlib forecasts and targets exactly. Join each pair's prior
   calendar-month target to create persistence. Do not bridge gaps with a row
   shift. Remove only the first archive month from both methods, since its
   preceding observed target is absent.
3. Convert adjusted prices to decimal simple returns, without forward filling.
   At each origin, estimate each stock's sample variance from the past 63 daily
   observations, annualized by 252. The252-day window is a disclosed sensitivity.
4. Build each full correlation matrix with diagonal 1, apply the common numerical
   PSD repair, and calculate covariance = correlation * volatility_i * volatility_j.
   The daily historical baseline uses Pearson correlation of precisely the same
   historical return window. Only correlations differ within a comparison.
5. Maximum diversification maximizes (weighted average individual volatility)
   divided by predicted portfolio volatility, with nonnegative fully invested
   weights and a 25% stock cap. The code solves an equivalent convex quadratic
   program in volatility-normalized weights; caps apply to actual capital weights.
6. The common momentum signal compounds months origin-11 through origin-1,
   skipping the most recent month, then converts returns into centered ranks.
   Maximize the same rank score for every method with full investment, the same
   stock cap, and predicted annual tracking volatility <=5% relative to equal
   weight. A covariance forecast changes the risk constraint, not the alpha.
7. Risk targeting holds equal relative stock weights. Predict their annual
   volatility and invest min(1,10%/predicted_volatility) in the risky basket;
   the rest earns RF. No leverage, shorts or expected-return regression is used.
8. Generate orders at the origin. Execute after the first next-month close.
   Holdings earn returns before that close's trades and drift between monthly
   rebalances. Solve post-fee positions self-consistently, charging 5 bps per
   dollar bought or sold. Zero/10 bps costs are sensitivity cases.
9. Start development, validation and test periods independently in cash. The
   dates are 2015-02..2020-12,2021-01..2022-12 and2023-01..2025-12. Earlier
   price history supplies formation/warmup data. The old eight-stock full-period
   GMV/timing aggregate had already been observed; this is a reserved test for
   new strategy choices, not a pristine independent data sample.
10. Report every strategy, including equal weight, SPY and ordinary GMV. Sharpe
    uses daily net returns minus daily RF, with sqrt(252) annualization. Cash RF
    is the observed monthly rate retrospectively spread over observed sessions.
11. Separately score the covariance forecast for one fixed equal-weight basket.
    Compare predicted variance with within-month daily-close realized covariance.
    QLIKE = realized/predicted - log(realized/predicted) -1. This measurement
    never feeds back into orders. Daily-close risk differs from the intraday
    target against which the original correlation forecasts were trained/scored.
12. Resample paired calendar-month blocks for uncertainty. Both methods use the
    same resampled dates. Only 36 test months and multiple explored candidates
    limit inference; the intervals are conditional and not multiple-testing
    corrections. Do not claim superiority from a favorable single table row.

## Run

```sh
python analysis/run_correlation_strategy_study.py \
  --predictions data/evaluation/corrlib_15min_v31_predictions \
  --stock-prices path/to/adjusted_daily_close.csv \
  --spy-prices path/to/spy_adjusted_daily_close.csv \
  --market-returns path/to/monthly_market.csv \
  --output-dir artifacts/correlation_strategy_study_01 \
  --pdf artifacts/correlation_strategy_study_01/strategy_comparison.pdf
```

Use the pinned evaluation environment and a fresh output folder. This command
does not retrain corrlib. The original four evaluations remain available through
their existing CLI.

The native-data supplement, coverage audit, factor attribution and combined
report are separate reproducible entry points:

```sh
python analysis/run_native_strategy_extension.py \
  --predictions data/evaluation/corrlib_15min_v31_predictions \
  --crsp-dir data/evaluation/shared_crsp \
  --ff-monthly data/evaluation/shared_ff/ff_factors_monthly.parquet \
  --stock-map artifacts/correlation_strategy_study_01/prepared_inputs/id_map.csv \
  --output-dir artifacts/native_extension_01
python analysis/audit_evaluation_coverage.py \
  --predictions data/evaluation/corrlib_15min_v31_predictions \
  --crsp-dir data/evaluation/shared_crsp \
  --end-target 2026-06 --out artifacts/coverage_01.json
python analysis/run_strategy_attribution.py \
  --daily artifacts/correlation_strategy_study_01/primary_daily.csv \
  --factors data/evaluation/shared_ff/ff_factors_monthly.parquet \
  --output artifacts/correlation_strategy_study_01/factor_attribution.csv
python analysis/build_strategy_research_report.py \
  --primary-study artifacts/correlation_strategy_study_01 \
  --native-study artifacts/native_extension_01 \
  --audit artifacts/coverage_01.json \
  --output artifacts/research_report.pdf
```

The native supplement uses CRSP dlyret and FF monthly decimal returns directly.
Its index_hold benchmark is a hypothetical CRSP index tracker, not actual SPY.
The six-month historical extension is descriptive. Factor attribution is a
retrospective diagnostic, never a fitted trading signal. The combined PDF has
bookmarks and separate study/supplement page numbering.

## What needs to change before a 500-stock claim

Use an independently defined origin-known eligible universe, not the names that
happen to have subsequently observed targets. The native pre2023 audit found
missing forecast pairs, insufficient past-return histories and missing eligible
index members. The audit reports gaps without filling forecasts or dropping
names. Agree explicit causal coverage/entry/exit rules upstream before scaling.

Monthly full-universe matrices and optimized targets need streaming/caching and
runtime validation. Factor covariance models may improve stability/speed, but
500 stocks do not mathematically require one. The stronger daily historical
baseline and genuine producer HAR forecasts should both remain in comparisons.

Keep target definitions aligned and upgrade the common volatility model using
development data. Audit dividend/delisting handling, data vintages, funding,
execution and costs. A better volatility estimator can improve every method;
its benefit must not be attributed solely to corrlib.

## Research references

Maximum diversification follows Choueifaty and Coignard's diversification ratio:
https://www.tobam.fr/wp-content/uploads/2014/12/TOBAM-JoPM-Maximum-Div-2008.pdf

The capped inverse-volatility exposure is a related risk-management experiment,
not an exact replication of Moreira and Muir's primary inverse-variance strategy:
https://amoreira2.github.io/alan-moreira.github.io/VolPortfolios_published.pdf

Variance-loss interpretation with noisy realized proxies follows Patton:
https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf

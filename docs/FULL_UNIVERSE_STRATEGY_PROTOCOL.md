# Full archived-universe strategy extension: frozen comparison rules

Date: 5 December 2026. This protocol fixes three additional strategy families before inspecting their new full-universe performance outputs. Earlier correlation, ERP, GMV, timing and smaller-sample strategy results have already been inspected. This is an **exploratory historical extension**, not formal preregistration or a newly untouched holdout.

The purpose is to measure where a correlation forecast has economic value. A profitable strategy and an accurate correlation forecast are different outcomes. Selecting whichever strategy happens to favor Corrlib would not establish that Corrlib is generally the best method. Keep every declared family, benchmark, cost case and unfavorable result in the report.

## Fixed scope and common controls

- Use the complete security set in each supplied monthly native forecast file, approximately 489–501 PERMNOs. Membership changes over time. Do not pick stocks from their future survival, returns or coverage.
- Evaluate January 2020–June 2026, the same 78 months as the completed four-section study. Earlier returns supply causal estimation windows and momentum history. All declared strategies share the same observed exchange sessions.
- Methods: the supplied Corrlib correlation forecast, origin-only Ledoit-Wolf shrinkage on the standardized incomplete-history return design, and PCA5 with diagonal residual. Benchmark horizons and inputs remain as specified in `EVALUATION_FULL_UNIVERSE_SPEC.md`.
- Use the identical trailing 252-session common stock-volatility vector and the existing available-history/median-prior policy for every correlation method. Native source gaps remain missing for signal estimation. Retain and disclose all missing-pair fills, variance priors and PSD corrections.
- Rebalance at the first target-month session's close, after the existing holdings earn that day's return. New positions begin earning subsequent returns. Use the same self-financing ledger, CRSP CIZ settlement-once policy, validated isolated valuation bridges and cash handling as the original full-universe study.
- Primary cost is 5 basis points per actual dollar bought or sold. A 0-basis-point case is a fixed gross sensitivity, not an alternative outcome to select when it looks better. Both use the same target decisions and uninterrupted daily ledgers. Do not reset the portfolios when computing annual or other descriptive slices.
- All risky portfolios are long-only. Use a 25% maximum stock weight at the monthly target close; realized weights can subsequently drift. No leverage, short positions, turnover penalty or return-dependent parameter search is introduced. Cash earns the same realized monthly French RF allocated by daily compounding.
- Equal weight and the common fully invested momentum sleeve are controls. They are separate reference portfolios, not additional Corrlib forecasts.

## Three strategy families

### 1. Maximum diversification (`maxdiv`)

High level: choose a portfolio whose stocks diversify one another as much as the predicted risk matrix permits.

Inputs = the origin's full correlation matrix, the common stock-volatility vector, long-only/full-investment constraints and stock cap.

Outputs = monthly stock weights, diversification/optimizer diagnostics and daily realized returns/NAV after costs.

Detailed approach: maximize `(sum_i w_i * sigma_i) / sqrt(w' Sigma w)`, with `Sigma = D R D`, sum of weights one, nonnegative weights and the common cap. Each method changes only `R`. A transformed numerical solver must preserve the stock-weight constraints and certify its solution rather than silently alter the economic objective. The historical sample volatilities in the numerator are identical across methods.

### 2. Equal risk contribution (`erc`)

High level: spread forecast portfolio risk across stocks rather than allocate an equal number of dollars to each stock.

Inputs = the same monthly securities, method-specific correlations, common stock volatilities and long-only stock constraints.

Outputs = monthly stock weights, risk-budget/optimizer diagnostics and the same daily accounting outputs.

Detailed approach: use equal positive risk budgets in the convex risk-budget formulation. The unconstrained stock risk contribution is `w_i * (Sigma w)_i`, and contributions sum to portfolio variance. The implementation must verify its optimum and stock cap. If the cap binds, disclose that the constrained optimum can prevent exact equality of all contributions; do not describe every capped outcome as exactly equal risk. Each method changes only the correlation estimate.

### 3. Correlation-controlled momentum (`momentum_vol10`)

High level: keep one common momentum stock portfolio, then use each correlation forecast to decide how much of it to hold versus cash.

Inputs = past stock returns for a fixed 12–1 momentum signal, one common momentum weighting rule, the method's correlation matrix, the common volatility vector and a fixed 10% annual volatility target.

Outputs = common risky-sleeve weights, each method's risky exposure/cash fraction, forecast basket risk, realized risk-target diagnostics and daily returns/NAV.

Detailed approach: at origin month `t`, compound raw daily returns from calendar months `t-11` through `t-1` inclusive: eleven return months, skipping the whole origin month. Require finite returns on every exchange-session row in that window. Rank only stocks with complete history, average ties, and assign percentile `(rank - 0.5) / n_complete`. Give every incomplete-history stock a neutral score of 0.5; preserve its identity and raw missing data. Normalize the positive scores to fully invested sleeve weights, enforcing the 25% capital cap by iterative saturation if needed. The same stock basket is used for all three methods. The fully invested `fixed_momentum` control holds this same basket without a correlation-based exposure decision.

Calculate the risky sleeve's annual predicted variance `b' Sigma b`; set its total risky allocation to `clip(0.10 / sqrt(b' Sigma b), 0, 1)`, and keep the balance in cash. Thus only predicted co-movement changes the exposure across methods. No regression, fitted return forecast, momentum lookback search or model-specific stock selection is involved.

The no-leverage restriction matters: when predicted sleeve volatility is below 10%, exposure stops at 100%, so even an ideal risk estimate cannot always attain 10% portfolio volatility. Delayed execution, monthly rebalancing, realized shocks and cash-return variation also prevent exact target matching. Report full-period volatility and monthly annual-volatility MAE/RMSE around 10% as descriptive risk-control outcomes, not guaranteed target attainment.

## Primary outcome and complete reporting

The common economic primary is **net excess-return Sharpe**, calculated as `sqrt(252) * mean(net_return - RF) / std(net_return - RF, ddof=1)` from daily observations. This is fixed for all three new families; do not change the primary metric after seeing which method wins.

For every family and method, also report net CAGR, daily annualized realized volatility, maximum drawdown from initial wealth one, turnover, fees, terminal/failed-execution cash events, average cash/risky exposure and relevant optimizer/risk diagnostics. Show the 0-basis-point sensitivity alongside the primary 5-basis-point case. Show calendar-year compounded returns for stability; label January–June 2026 as a partial year. A secondary metric favoring one method does not replace an unfavorable primary result.

Original GMV and ERP-based index/cash results remain visible as separate existing experiments. The new momentum family is stock momentum with correlation-controlled exposure; the existing index/cash strategy is driven by the equity-premium regression. These mechanisms should not share a single ambiguous strategy name.

## Paired uncertainty and multiplicity

There are six prespecified primary comparisons: Corrlib versus shrinkage and Corrlib versus PCA5 within each of the three families. Comparing different families directly measures a change of strategy and cannot isolate the correlation method.

Use the existing paired circular month-block bootstrap with 12-month blocks, 2,000 repetitions and seed 2026. Resample the same calendar-month blocks for the two methods so shared market shocks remain paired; concatenate the selected daily returns and recompute daily statistics. All nine model/family ledgers must have identical dates and RF; do not silently intersect calendars or drop bad outcomes.

Report:

- Corrlib-minus-benchmark Sharpe difference, with its nominal 95% percentile interval.
- A Bonferroni-adjusted Sharpe interval at confidence `1 - 0.05/6 = 99.1667%`, for an approximate familywise 95% view of the six declared primary comparisons. Use the same bootstrap draw seed; the adjustment changes the tail quantiles rather than the economic result.
- Corrlib/benchmark realized volatility ratio and its nominal 95% interval as a risk diagnostic, not six additional primary significance tests.

Positive Sharpe differences favor Corrlib. A volatility ratio below one means lower Corrlib realized volatility, which is not automatically preferable for a strategy targeting a particular risk level. All percentile intervals are approximate. A 78-month sample spans only about six nonoverlapping 12-month blocks, and the extreme adjusted tails are noisy with 2,000 draws. These intervals do not correct the full history of previously explored strategies, models and metrics. They do not resolve upstream sample selection or turn this extension into confirmatory evidence.

Use `compare_universe_strategies` in `saf/evaluation/universe_strategy_statistics.py` for the six comparisons and risk-target diagnostics. Its primary output is one row per family/benchmark; `familywise_sharpe_ci_low/high` are the adjusted Sharpe bounds. Preserve the numerical outputs and frozen protocol with the run manifest.

## Interpretation and known limitations

The supplied archive omits some securities that appear in repository origin membership, including SVB and Signature before their March 2023 failures. The backtest follows all supplied forecast names, but this does not establish a complete independently validated PIT S&P 500 strategy. Its absolute performance can understate crisis exposure. The comparison is conditional on the archive's availability and the documented accounting assumptions.

Daily-close shrinkage/PCA and the trained intraday correlation forecast differ in sampling frequency, horizon and inputs. These controlled portfolio tests assess the economic use of each supplied/estimated risk input; they do not isolate forecasting architecture or show superiority to every possible covariance estimator. Fixed 5-basis-point linear costs and liquidating corporate consideration at its final CRSP mark remain approximations to revisit.

An appropriate conclusion is: “Under the declared strategy, costs, sample and archive assumptions, Corrlib produced higher/lower net Sharpe than the two benchmarks.” Report uncertainty and unfavorable families alongside it. A method that wins one exploratory family is not established as universally best. Freeze a future untouched period or externally justified new sample for any subsequent confirmatory comparison.

## Data handling and publication

Keep source forecasts, CRSP data, detailed derived results and PDF outputs local and outside version control. Publish reusable implementation, tests and this protocol under the existing authorized branch workflow. Publication of derived results requires separate authorization; source-data licensing restrictions continue to apply.

## Run and connect the pipelines

Install `python -m pip install -r requirements-evaluation.txt`, then run:

```sh
python analysis/run_full_universe_strategies.py \
  --predictions data/evaluation/corrlib_15min_v31_predictions \
  --crsp-dir data/evaluation/shared_crsp \
  --ff-monthly data/evaluation/shared_ff/ff_factors_monthly.parquet \
  --reference-dir artifacts/full_universe_lw_pca_verified_2026_12_05 \
  --out artifacts/full_universe_strategy_fresh_run \
  --pdf artifacts/full_universe_strategy_fresh_run/report.pdf
```

The optional `--reference-dir` imports the original GMV and ERP-driven index/cash summaries for context. The runner verifies the same forecast/return sources, dates, volatility assumptions, constraints and execution code before presenting them together. Omit this option to run only the new strategies. Use a fresh output folder; earlier studies are preserved.

| Output | Contents |
| --- | --- |
| `strategy_targets.csv` | Every monthly source security, strategy, signal/execution date and target capital weight; includes zero weights |
| `strategy_diagnostics.csv` | Risky/cash exposure, forecast variance, PSD repairs and allocator certificates |
| `signal_diagnostics.csv`, `risk_input_diagnostics.csv`, `universe_coverage.csv` | Momentum priors, past observation counts, common volatility assumptions and monthly security coverage |
| `strategy_daily.csv`, `strategy_summary.csv` | Continuous primary-cost daily ledgers and net performance for all eleven portfolios |
| `zero_cost_summary.csv` | Prespecified gross sensitivity for the identical targets |
| `paired_intervals.csv` | All six declared comparisons, nominal and familywise Sharpe intervals, and risk-target diagnostics |
| `calendar_year_returns.csv` | Actual compounded calendar-year returns; incomplete years explicitly flagged |
| `basket_variance_monthly.csv`, `basket_variance_summary.csv` | Common momentum basket's matched forecast-risk errors and QLIKE; a separate diagnostic from trading P&L |
| `portfolio_accounting_events.csv`, `source_accounting_events.csv` | Corporate settlements, verified valuation bridges and unavailable-execution cash reservations |
| `manifest.json` | Frozen settings/protocol hash, input and evaluation-source hashes, code revision and interpretation limits |

The monthly archive contract and supporting native file fields remain those in [the full-universe integration specification](EVALUATION_FULL_UNIVERSE_SPEC.md). Reading forecasts does not retrain the upstream model. Changing the forecast archive automatically changes the monthly securities; there is no fixed 20-stock list.

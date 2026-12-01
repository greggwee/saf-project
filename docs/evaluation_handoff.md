# Four evaluation sections explained

Version 3.0. Each section follows: high level, inputs =, outputs =, detailed approach, assumptions, and what needs to change. Each section occupies three pages.

**Current status:** all four calculations run on synthetic data and consume the
team's native forecast format. The implementation is on `feature/testing-stage`,
based on the correlation-forecasting pipeline. The scaling and membership changes
listed below remain plans, not code that has already been implemented.

## How the four sections connect

| Section | What it takes in | What it produces |
| --- | --- | --- |
| 1 Accuracy | Pair correlation forecasts and subsequent realized correlations. | Error scores and uncertainty comparisons. |
| 2 Equity premium | Pair forecasts, historical caps and subsequent market/RF returns. | A forecast of next month's market excess return. |
| 3 Market/cash | Section 2's return forecasts, daily SPY prices and realized RF. | Daily strategy returns and performance after costs. |
| 4 GMV | Pair forecasts, past stock returns, subsequent stock returns and covariance targets. | Stock weights and portfolio performance after costs. |

Section 4 does not require Section 2's return predictions. Its weights are chosen
from risk forecasts; actual subsequent stock returns determine performance.

## Conventions that all team members must use

- `asof_month` is when a forecast is known; `target_month` is the following month.
- Use stable security IDs such as PERMNO. The same ID must identify the same asset
  in forecasts, returns, capitalizations and matrices.
- Returns are decimal simple total returns: 0.02 means 2%. Correlations are in
  [-1,1]. Covariance matrices use annualized decimal-return variance units.
- Every method is evaluated on the same origin-known eligible universe and dates.
  Exclude duplicate/reversed pairs and self-correlations. Record changes in membership.

**What changes for 500 stocks?** There is no 20-stock limit in the calculations.
Exactly 500 stocks have 124,750 unique pairs per month; two methods over 240
months produce 59,880,000 forecast rows. The current full-history loader makes
several large copies. Long-history memory handling and point-in-time membership
therefore need work even though the individual calculations accept 500 stocks.

`--n-stocks 500` only generates 500 SIMULATED stocks. Real stock selection comes
from the delivered assets, membership and forecasts, using `--team-run`.

All numerical examples in this document are actual outputs from the saved
20-stock simulation. They are examples of format and mechanics, not real S&P 500
results or evidence for the group's new method.
`historical` carries last month's correlation forward; `demo_smoothed` is a fixed
EWMA with alpha=0.25. Replace these with the agreed benchmark and actual group forecasts.

**Provisional assumptions:** replace synthetic inputs and validate/calibrate
volatility, RF, costs and execution before reporting real results. Gamma and
portfolio caps are research design choices: agree them before testing and report
sensitivity, rather than selecting them to maximize test-period Sharpe.

The new verification passed 122 repository tests and 31 earlier-prototype tests,
plus the complete 20-stock CLI/PDF run. Real-data and full historical 500-stock
validation remain pending. Sharpe is reported for every portfolio in Parts 3/4;
forecast-only Parts 1/2 have no standalone Sharpe.

Each real run must report its actual manifest settings and data sources. Validate
replacement models before the final test and keep assumptions consistent across methods.

<!-- PAGEBREAK -->

## 1 Accuracy

### High level

determine which method's next-month correlation forecasts are closer
to the correlations subsequently measured in that month. This section makes no trades.

### Inputs =
| Input | Required fields or object | Meaning |
| --- | --- | --- |
| Pair forecasts | `asof_month, target_month, stock_i, stock_j, model, correlation` | One predicted correlation per unique pair, month and method. |
| Realized pair targets | `target_month, stock_i, stock_j, realized_correlation` | One common observed target for all methods. |
| Comparison settings | Benchmark name and chosen OOS months. | For example, HAR vs the supplied method on identical dates. |
| Optional covariance diagnostic | Common past stock variances plus future covariance targets. | Adds full-matrix covariance RMSE; it is separate from pair correlation scoring. |

Standalone correlation accuracy needs neither SPY prices nor a premium-regression
training period. The current all-four CLI also requires the other sections' inputs.

### Outputs =
| Output CSV | Contents |
| --- | --- |
| accuracy_summary | Per-model MSE, RMSE, MAE, bias and relative OOS R2. |
| monthly_accuracy / pair_accuracy | Errors by target month / by stock pair. |
| forecast_vs_realized | Individual forecasts, outcomes, signed/absolute/squared errors. |
| loss_difference_intervals | Monthly MSE difference, 95% interval and fraction of months improved. |
| calibration_bins | Whether groups of similar forecasts match their average outcomes. |
| covariance_diagnostics | Matrix covariance RMSE and PSD repair size; currently calculated inside the GMV builder. |

<!-- PAGEBREAK -->

## 1 Accuracy - detailed approach

### Detailed approach
1. Validate a one-month horizon, finite correlations, unique IDs/pairs and identical
   coverage across models. Match each prediction to its future outcome using target month and pair.
2. Calculate signed error = forecast - realized, absolute error and squared error.
3. Average losses across eligible pairs within each month, then give each month
   equal weight. This avoids overweighting months with more constituents.
4. Report MAE, RMSE, bias and relative OOS R2 = 1 - model MSE / benchmark MSE.
5. Compare the methods' MONTHLY mean squared errors using 2,000 circular bootstrap
   resamples of 12-month blocks; report an approximate 95% interval.

### What realized correlation means

For the team run, use `features/monthly/rc_m.npy`: the upstream pipeline's monthly
correlation derived from its average daily intraday covariance estimates. The
simulation uses daily returns inside the target month. Neither is latent true
correlation. All methods must use the same chosen target definition.

Only one half of the correlation matrix is scored. If exactly 500 stocks are
eligible, that is 124,750 observations per month PER method. The diagonal is excluded.

### Example output from the saved simulation
Pair STOCK_000 / STOCK_001, forecast origin 2018-05, target 2018-06:

| Model | Forecast | Realized | Signed error |
| --- | --- | --- | --- |
| demo_smoothed | 0.211989 | 0.618806 | -0.406817 |
| historical | 0.360888 | 0.618806 | -0.257918 |

Across all 120 test months, 190 pairs per month:

| Model | RMSE | MAE | R2 vs baseline |
| --- | --- | --- | --- |
| demo_smoothed | 0.2323 | 0.1868 | +41.87% |
| historical | 0.3047 | 0.2435 | +0.00% |

Errors are in correlation units. Positive relative R2 indicates lower squared
error than the historical baseline; it is not a percentage investment return.

<!-- PAGEBREAK -->

## 1 Accuracy - assumptions and changes

### Assumptions

These are initial modelling assumptions, not claims that they are optimal or realistic enough for the final experiment.

| Assumption | Current implementation | What needs reviewing or changing |
| --- | --- | --- |
| Realized target | Demo: daily within-month Pearson correlation. Team: stored monthly intraday-based correlation. | Validate target sampling, coverage and corporate-action treatment; realized estimates are noisy, not population truth. |
| Weights and horizon | One month ahead; equal pairs within a month, then equal months. Same pairs/dates across methods. | Agree the origin-known eligible universe and common scoring mask; report excluded targets without altering causal portfolios. |
| Inference | 12-month circular blocks, 2,000 draws; conditional approximate 95% interval. | Check block-length sensitivity and enough independent time blocks. Shared-stock pairs are dependent. |
| Benchmark | Demo: previous month's correlation; EWMA alpha=0.25 is a placeholder. | Use archived baseline and actual group forecasts; do not choose the benchmark after seeing results. |
| Covariance diagnostic | Common trailing stock variances; matrix-entry RMSE includes the diagonal before PSD repair. | Validate the common volatility model and units; keep covariance and correlation metrics distinct. |
| Sharpe | Not defined for correlation forecast errors. | Read the corresponding method's strategy Sharpe in Parts 3 and 4. |

### What needs to change

1. `data.load_team_run` and `accuracy.compare_correlation_forecasts`: read/match each month, accumulate summaries and write partitioned detailed errors. Preserve equal-month weighting.
2. Upstream `models/rolling.py` and `features/panel.py`: audit missing-future-target filtering. Archive all origin-eligible forecasts; use a common disclosed scoring mask for genuinely unmeasurable outcomes.
3. `suite.run_evaluation`: add an accuracy-only runner and separate covariance diagnostics from GMV. No standalone-section CLI exists yet.
4. Validate the streaming result against the existing batch result with changing stock counts. Scoring one synthetic 500-stock month has passed; the full history has not been validated.

Current functions: `accuracy.compare_correlation_forecasts` returns matched rows,
monthly scores, overall scores and pair-level scores. `block_bootstrap_comparison`
and `calibration_bins` produce the additional diagnostic tables.

<!-- PAGEBREAK -->

## 2 Equity risk premium

### High level

test whether predicted market-wide comovement helps forecast the
following month's market return above the risk-free return. It is a second-stage
return regression, separate from the upstream correlation forecasting model.

### Inputs =
| Input | Required fields | Meaning |
| --- | --- | --- |
| Pair forecast history | Same forecast contract as Section 1. | Include an earlier archived forecast period for training, not just the OOS test years. |
| Historical market caps | `asof_month, stock, market_cap` | Positive capitalization available at the origin; needed for the VW predictor. |
| Monthly market/RF returns, Python API | `target_month, market_return, risk_free_return` | Decimal TOTAL market return and matching monthly RF. The target is their difference. |
| Native market panel instead | `month, mkt_excess, rf` | The adapter reconstructs total market return as mkt_excess + rf. |
| Settings | OOS start year and minimum training history. | Default at least 60 earlier monthly observations; coefficients refit annually. |

One row per month is used in the return regression, however many stocks generated
the correlation predictor. The existing market target is the supplied broad-market
excess return; it is not the average return of the constituent stocks.

### Outputs =
| Output CSV | Contents |
| --- | --- |
| monthly_dataset | Origin/target, <model>_ew and <model>_vw predictors, pair counts, market/RF returns. |
| premium_regressions | Full-history alpha, beta, HAC t-statistic, adjusted R2 and sample size. |
| premium_predictions | OOS predicted/actual premium, alpha/beta, n_train and fit_through_month. |
| premium_scores | Return MSE, historical-mean benchmark MSE and OOS R2. |

<!-- PAGEBREAK -->

## 2 Equity risk premium - detailed approach

### Detailed approach
1. Reduce each method's pair forecasts to an equal-weighted (EW) average and a
   value-weighted (VW) average. VW uses products of as-of stock market caps after
   capping individual caps at the monthly 90th percentile.
2. Match each origin-month predictor to the following month's market excess return.
3. Fit a separate regression for each method/weighting: excess return next month
   = alpha + beta x average predicted correlation + error.
4. For tradeable OOS predictions, fit only on outcomes already observed by the
   origin month. Expand training through time, refit once per test year, and hold
   those coefficients fixed for that year.
5. Compare prediction MSE to a benchmark that forecasts the past mean market
   premium, updated monthly. Save a separate full-history association table with
   six-lag HAC t-statistics and adjusted R2.

The full-history fitted values never feed the trading backtest. A correlation
of 0.5 does not imply a 50% premium; the estimated alpha and beta map one into the other.

### Example output from the saved simulation
Forecasts made at the end of May 2018 for June 2018:

| Predictor | Predicted premium | Actual premium | Fit through |
| --- | --- | --- | --- |
| demo_smoothed_ew | 0.410% | -4.455% | 2017-12 |
| historical_ew | 0.292% | -4.455% | 2017-12 |

For Demo EWMA EW, the average correlation input was 0.183539. The historical
fit had alpha = 0.005815 and beta = -0.009373. Therefore:

```text
predicted excess return = 0.005815 + (-0.009373 x 0.183539)
                       = 0.004095, approximately 0.410%
```

The actual June excess return was -4.455%. The fit used
144 earlier months and ended in 2017-12. A poor realized
month is possible even with a positive expected premium. This example shows the
date alignment and mapping, not evidence of predictability.

<!-- PAGEBREAK -->

## 2 Equity risk premium - assumptions and changes

### Assumptions

These are initial modelling assumptions, not claims that they are optimal or realistic enough for the final experiment.

| Assumption | Current implementation | What needs reviewing or changing |
| --- | --- | --- |
| Return target and RF | Supplied broad-market monthly excess return. Demo RF is 2% effective annual; real RF is the supplied monthly series. | Confirm RF source/units and market definition. The native RF adapter does not rescale percentages. |
| Correlation aggregate | EW or VW pair average; individual as-of caps capped at the monthly 90th percentile before pair products. | Validate historical caps and point-in-time coverage. EW/VW are experiment choices, not automatically optimal. |
| Regression | Linear intercept/slope; at least 60 prior months; expanding history; annual coefficient refit. | Use genuine earlier forecasts; validate specification/refit/window on a validation period, not the final OOS returns. |
| Controls and inference | Correlation only; no macro controls. Full-history table uses six-lag HAC inference. | Add origin-known paper controls for fuller replication and check inference conventions; static fitted values stay out of trading. |
| Market proxy | ERP target is broad-market return; Part 3 trades SPY. | Document and measure proxy differences; a different return target is a separate research specification. |
| Sharpe | Not defined for regression coefficients or return forecast errors. | Evaluate those forecasts through the Part 3 allocation rule; the default trading experiment uses EW predictors. |

### What needs to change

1. `premium.build_monthly_dataset`: aggregate EW/VW while streaming pairs by month, saving the small monthly predictor table. The return regression itself needs no 500-column expansion.
2. `data.load_team_run`: supply origin-known caps and genuine earlier forecast/outcome archives; confirm native monthly RF decimal units.
3. `suite.run_evaluation`: permit reuse of saved monthly predictors without reloading all pairs. The existing all-four CLI still loads the whole archive.
4. Add macro controls only as a separate, dated-input specification. Prespecify windows and refits; compare to the same historical-mean premium benchmark.

Current functions: `premium.build_monthly_dataset`, `expanding_window_predictions`,
`score_predictions` and `paper_style_regressions`.

<!-- PAGEBREAK -->

## 3 Market and cash

### High level

assess whether Section 2's premium forecasts improve a tradeable
market/cash allocation after costs. The engine trades one market instrument,
even when the underlying correlation forecasts use 500 stocks.

### Inputs =
| Input | Required fields or object | Meaning |
| --- | --- | --- |
| OOS premium predictions | `asof_month, target_month, predictor, fit_through_month, predicted_excess_return, historical_mean_forecast` | From Section 2. Each predictor has the same consecutive test months. |
| Adjusted SPY prices | `date, adjusted_close`, or an equivalent Series. | Daily total-return adjusted prices covering warmup and all test dates. |
| Monthly RF | `target_month, risk_free_return` | Realized monthly simple cash return, in decimal units. |
| Settings | Variance lookback, risk aversion and trading cost. | Defaults: 252 past daily returns, gamma=3, 5 bps per dollar bought or sold. |

The primary experiment uses the EW correlation predictors' return forecasts.
The historical-mean benchmark, market buy-and-hold and cash are also included.
SPY may differ from the broad-market return series used to train Section 2.

### Outputs =
| Output CSV | Contents |
| --- | --- |
| market_decisions | Signal/execution dates, predicted premium, common variance and target SPY weight. |
| market_daily | Gross/net returns, RF, start/end exposure, turnover, fees, and net_nav. |
| market_summary | Net CAGR, annual volatility, excess Sharpe, maximum drawdown, annual traded notional and final wealth. |

<!-- PAGEBREAK -->

## 3 Market and cash - detailed approach

### Detailed approach
1. At the signal month's last observed close, estimate daily SPY variance from
   its preceding 252 returns. Multiply by 21 to obtain a monthly variance forecast.
2. Compute target market weight = clip(predicted premium / (3 x monthly variance),
   0,1). The remaining weight is cash. Every predictor uses the same risk estimate and rule.
3. Execute at the first next-month session's close. New holdings do not earn the
   return leading up to that close; existing holdings do.
4. Drift adjusted-share and cash holdings daily. Rebalance monthly using actual
   dollar holdings and solve post-fee target weights. Charge 5 bps on purchases
   and sales. There is no forced final liquidation.
5. Compound monthly realized RF across the month's observed daily sessions for
   cash accounting. Calculate net wealth, returns, volatility, Sharpe and drawdown.

At least 253 preceding adjusted prices are needed to obtain 252 returns. No
transaction fee is charged merely because a month changes; fees depend on actual
dollars traded. Taxes and a market-impact model are outside this initial specification.

### Example output from the saved simulation
These decisions were known on 2018-05-31 and executed at the close on
2018-06-01. The market here is a synthetic proxy, NOT actual SPY.

| Strategy | Premium forecast | Market weight | Cash weight |
| --- | --- | --- | --- |
| demo_smoothed_ew | 0.410% | 89.41% | 10.59% |
| historical_ew | 0.292% | 63.70% | 36.30% |
| historical_mean | 0.449% | 98.05% | 1.95% |

The common monthly variance forecast was 0.00152677. For Demo EWMA:

```text
market weight = clip(0.00409526 / (3 x 0.00152677), 0, 1)
              = 0.894098, or 89.41%
cash weight   = 10.59%
```

The ledger records fees and drift after these target decisions. A target weight
is not a realized portfolio return. All displayed weights come from the actual
saved simulation, rather than a hand-picked hypothetical formula.


Net annualized excess Sharpes in this simulation: historical EW 0.41; demo EWMA EW 0.36; mean-premium rule 0.32; market hold 0.35; cash N/A (zero excess-return variation).

<!-- PAGEBREAK -->

## 3 Market and cash - assumptions and changes

### Assumptions

These are initial modelling assumptions, not claims that they are optimal or realistic enough for the final experiment.

| Assumption | Current implementation | What needs reviewing or changing |
| --- | --- | --- |
| Volatility forecast | Sample variance of last 252 daily SPY returns, ddof=1, multiplied by 21 for monthly variance. | Validate a common forward volatility model; review equal historical weights and the fixed 21-session approximation. |
| Risk-free rate | Demo: 2% effective annual. Real: supplied monthly RF, normally from the team's Fama-French panel. | Replace the demo rate with historical RF; confirm series definition, units, date alignment and cash/funding interpretation. |
| Daily cash accrual | Spread observed monthly RF into equal compounded daily returns over that month's sessions. | Prefer observed aligned daily cash returns if available; this retrospective accounting approximation does not set the signal. |
| Position rule | Premium / (3 x monthly variance), clipped to [0,1]; risk aversion 3; monthly rebalance. | Prespecify risk preference and leverage policy; run sensitivity checks without selecting the best test-period Sharpe. |
| Execution and costs | First next-month close; 5 bps per dollar bought/sold; no spread, market impact or taxes; no final liquidation. | Calibrate costs/liquidity and realistic execution with available data; agree end-of-test treatment. |
| Performance | Net daily excess Sharpe with sqrt(252); same RF and dates for every strategy. Cash Sharpe is N/A. | Check serial dependence and daily/monthly reporting sensitivity. Sharpe is dimensionless, not a return percentage. |

### What needs to change

1. `timing.build_decisions`: validate the volatility model and monthly horizon scaling. Use the same model/settings for every forecast method.
2. `timing.simulate_portfolios`: replace the synthetic cash source with documented historical RF and, if available, aligned daily cash returns; validate execution/cost data and funding assumptions.
3. `suite.py` / `cli.py`: add a runner that reads Part 2's small premium_predictions table. The current CLI still requires all four sections' inputs.
4. The two-asset trading engine needs no 500-stock dimension change. Agree gamma, costs and leverage before the final OOS test; review Sharpe annualization rather than optimizing those choices on its result.

Current functions: `timing.build_decisions`, `simulate_portfolios` and
`gmv.summarize_portfolios` (the latter is shared for performance reporting).

<!-- PAGEBREAK -->

## 4 Global minimum variance

### High level

test whether different correlation forecasts produce lower-risk
stock portfolios. Choose weights using risk forecasts; score performance using
actual subsequent stock returns. No expected-return signal is used.

### Inputs =
| Input | Required fields or object | Meaning |
| --- | --- | --- |
| Complete pair forecasts | Same contract as Section 1. | All unique pairs for the origin-known eligible universe, for each method. |
| Historical daily stock returns | `date, asset_id, ret`, converted to a wide table. | At least 252 prior observed daily simple total returns for every eligible asset. |
| Subsequent daily stock returns | Same IDs and return definition. | Actual holding-period outcomes, including appropriate corporate-action and delisting treatment. |
| Future realized covariances | Monthly Period -> labelled covariance DataFrame, or native cov_m.npy. | Annualized targets for diagnostics/oracles. These do not belong in causal weight selection. |
| Monthly RF and constraints | Monthly decimal RF; maximum stock weight and fee rate. | RF for excess Sharpe/cash accounting; defaults are long-only, 25% cap and 5 bps. |

The same eligible assets, variance estimator and portfolio constraints apply to
every method each month. The current code requires finite realized targets and
complete return histories; missing data stop the run rather than being zero-filled.

For direct Python calls, run `validate_pair_forecasts` first so month columns are
pandas monthly Periods. Daily returns must have a DatetimeIndex and stable string
asset columns; covariance dictionary keys are monthly Periods with matching labels.

### Outputs =
| Output CSV | Contents |
| --- | --- |
| gmv_targets | Target-month stock weights, signal/execution dates, forecast/realized quadratic variance and is_oracle flag. |
| gmv_daily | Gross/net returns, RF, turnover, fees, wealth and oracle flag. |
| gmv_summary | Net CAGR, annual volatility, excess Sharpe, drawdown, annual traded notional and final wealth. |

<!-- PAGEBREAK -->

## 4 Global minimum variance - detailed approach

### Detailed approach
1. Reconstruct each method's symmetric correlation matrix from unique pairs and
   add a unit diagonal. Repair non-PSD forecasts by eigenvalue flooring at 1e-6
   followed by rescaling to a unit diagonal; record the repair size.
2. Estimate each stock's variance from 252 past daily returns, annualized by 252.
   Use those SAME variances for every correlation method.
3. Form covariance = diag(stock volatilities) x correlation x diag(stock volatilities).
4. Minimize w'Cov w subject to sum(w)=1 and 0 <= w <= 0.25. Include equal weight,
   a future-correlation oracle and a full future-covariance oracle as benchmarks.
5. Trade at the first next-month close, drift holdings daily, deduct actual trade
   fees and compare net performance. Oracle strategies are explicitly labelled as hindsight.

### Example output from the saved simulation
All 120 OOS months, with the same 20 synthetic stocks and costs:

| Strategy | Net CAGR | Annual volatility | Excess Sharpe |
| --- | --- | --- | --- |
| demo_smoothed | 5.74% | 7.02% | 0.53 |
| equal_weight | 5.35% | 9.05% | 0.39 |
| historical | 5.71% | 8.06% | 0.47 |
| oracle_correlation | 6.29% | 5.63% | 0.74 |
| oracle_full_cov | 5.69% | 5.39% | 0.66 |

Each run also saves every stock weight, as in the June 2018 example. The two
oracles use future realized estimates and are not tradeable. Their objectives
are future covariance risk, not maximizing CAGR; lower net return is possible.

<!-- PAGEBREAK -->

## 4 Global minimum variance - assumptions and changes

### Assumptions

These are initial modelling assumptions, not claims that they are optimal or realistic enough for the final experiment.

| Assumption | Current implementation | What needs reviewing or changing |
| --- | --- | --- |
| Stock volatility | Each stock's last 252 daily sample-return variance x 252; same variance model across correlation methods. | Validate a common forward volatility estimator and warmup, including pre-entry histories. Correlation-only comparisons keep these fixed. |
| Matrix repair | Eigenvalues below 1e-6 are floored, followed by unit-diagonal rescaling. | Assess conditioning and alternative regularization. Numerical feasibility alone does not establish forecast quality. |
| Constraints | Fully invested, long-only, maximum 25% per stock; no mean-return objective. | Agree concentration/leverage limits before testing; setting cap=1/N forces equal weights. Factor models are optional baselines, not a stock-count requirement. |
| Execution and fees | Monthly first-next-close execution; drift holdings; 5 bps per dollar bought/sold; no final liquidation. | Calibrate asset/liquidity-specific costs and implement an agreed delisting/merger cash-settlement treatment. |
| RF and Sharpe | Same monthly-to-daily RF convention as Part 3; RF affects cash/Sharpe, not the fully invested GMV weights. | Use real aligned RF and validate annualized Sharpe assumptions. Compare every covariance method and benchmark on common dates. |
| Oracles | Future correlation or full future covariance used only for labelled hindsight portfolios. | Keep outside causal methods; oracle Sharpe is not achievable performance and need not maximize CAGR. |

### What needs to change

1. `data.load_team_run`: load only active monthly matrices and supply pre-entry returns. Agree origin-known eligibility and benchmark definitions; stream history and snapshots to bound RAM.
2. `gmv.build_gmv_targets`: separate causal weights from future diagnostic/oracle data; retain the causal universe when future targets are missing.
3. `gmv.simulate_gmv`: implement agreed cash-settlement events for exits/delistings. Proposed event fields are date, asset_id, event_type; apply the final total return once, then transfer marked proceeds to cash. This event input is not implemented.
4. `gmv.solve_gmv`: profile the existing solver at realistic scale; use a validated QP solver only if needed. A statistical factor/shrinkage model is an optional risk-model baseline, not mandatory for 500 stocks.
5. Validate actual costs, RF, constraints and the common volatility estimator. Real S&P 500 data, actual new-method forecasts, full PIT handling and long-history runtime remain pending.

Current functions: `gmv.build_gmv_targets`, `solve_gmv`, `simulate_gmv` and
`summarize_portfolios`. The existing separate upstream GMV application has
different unconstrained/beta-neutral rules; do not mix their results under one specification.

<!-- PAGEBREAK -->

## Sharpe ratios and risk-free assumptions

### What is calculated

```text
daily excess return = daily NET portfolio return - matching daily RF
annualized Sharpe   = sqrt(252) x mean(daily excess return)
                     / sample_std(daily excess return, ddof=1)
```

This is net of modeled trading fees. It is dimensionless: 0.41 is a Sharpe ratio,
not a 41% return. Mean/CAGR divided by portfolio volatility is not the implemented
calculation. The square-root annualization convention needs review when returns
have serial dependence; a monthly-return robustness calculation and uncertainty
intervals would be additional work.

### All current portfolio strategies and benchmarks

These are actual outputs from the verified 20-stock SIMULATION, 2016-2025:

| Part | Strategy | Net annualized Sharpe | Role |
| --- | --- | --- | --- |
| 3 | buy_and_hold | 0.35 | benchmark |
| 3 | cash | N/A | benchmark |
| 3 | demo_smoothed_ew | 0.36 | model strategy |
| 3 | historical_ew | 0.41 | model strategy |
| 3 | historical_mean | 0.32 | benchmark |
| 4 | demo_smoothed | 0.53 | model strategy |
| 4 | equal_weight | 0.39 | benchmark |
| 4 | historical | 0.47 | model strategy |
| 4 | oracle_correlation | 0.74 | hindsight oracle |
| 4 | oracle_full_cov | 0.66 | hindsight oracle |

Cash matches the RF return, so its excess-return volatility is zero and Sharpe
is undefined (stored as NaN, displayed as N/A). A changing RF can give cash a
nonzero raw-return volatility without making its excess-return Sharpe defined.
Oracles use future information and are hindsight references only.

### Which sections can have a Sharpe ratio

Parts 1/2 produce forecast errors and regression statistics; they have no portfolio
Sharpe until connected to an investment rule. Part 3 reports the EW-predictor
strategies; VW predictions remain forecast robustness outputs under the current
runner. Part 4 reports every supplied risk method, equal weight and both oracles.

### RF that must be changed for a real run

The demo assumes 2% effective annual RF. Real runs use the supplied market panel's
monthly RF, prepared from the team's Fama-French data. Confirm the underlying
series, source vintage and decimal units: the adapter does not convert percentages.
The daily cash return is (1+monthly RF)^(1/n_sessions)-1, a retrospective accounting
approximation. Replace/validate this with aligned daily cash/funding returns if
available. Use the same RF definition for every strategy and performance score.

The normal pipeline writes `market_summary.csv` and `gmv_summary.csv`. Combine
their rows for a cross-section Sharpe comparison like the table above; a separate
combined comparison file is not an automatic core-pipeline output.

<!-- PAGEBREAK -->

## How to run and what has been verified

### What can be run today

The current CLI runs all four sections together after the group's forecasting
pipeline has produced its artifacts. Check out `feature/testing-stage`, then
install with `python -m pip install -e '.[reports,dev]'`.

```sh
python -m saf.evaluation.cli \
  --team-run artifacts/saf_wrds_15min_pit \
  --models HAR LASSO --benchmark HAR \
  --spy-prices data/processed/spy_adjusted.csv \
  --first-test-year 2020 \
  --output-dir artifacts/evaluation_real_01 \
  --pdf artifacts/evaluation_real_01/report.pdf
```

Use selected model names that exist in the archived files. `--forecast-csv`
replaces all model forecasts; it still needs a native run for real data. Omitting
`--team-run` selects simulation. A new independent-section CLI is NOT implemented.

### Files the native adapter reads

The run needs `config.resolved.yaml`, `forecasts/predictions/year=YYYY/*.parquet`
and `features/monthly/{assets,months,cov_m,rc_m,rv_d,rv_w,rv_m}.npy`. The config
must point to accessible daily, monthly and market panels. The native monthly
stock panel also needs `sector`, as required by the reused upstream loader.
Raw quotes and daily intraday covariance stores need not be transferred after
the monthly matrices are available. `evaluation_interface.json` lists full fields.

### Changes shared across the four sections

1. Refactor `data.load_team_run` and `suite.run_evaluation` to stream by month,
   preserve common sample definitions, and write partitioned details incrementally.
2. Avoid loading all monthly arrays into float64 at once. Use memory-mapped
   arrays or monthly storage and cast only the active slice when needed.
3. Change the output/snapshot writer to reference or copy immutable partitions;
   hash large files in chunks rather than using `read_bytes()` on whole files.
4. Add section-specific runners and validate the saved intermediate contracts.
   These are planned code changes; direct reusable functions already exist.
5. Expand `report.export_report` beyond its fixed two-method layout if more
   forecast methods are compared. CSVs are written before PDF generation.

**Validation status:** the integrated suite passed 122 tests. Lint/format pass;
Mypy reports eight unchanged upstream errors. See `docs/evaluation_validation.md`. An additional
single-month synthetic 500-stock check has passed pair scoring, EW/VW aggregation
and one constrained GMV solve. It does not establish full-history memory/runtime,
bootstrap behavior on a long sample, or correct PIT membership handling.

The group must provide actual data/forecasts, fix origin eligibility/export
issues, test a real slice, implement/profile scaling changes as necessary, then
run the agreed full experiment. The new method and real S&P 500 results remain pending.

The current run produced all 17 core result tables, input snapshots, the manifest
and the optional six-page results PDF. The specs and comparison table use that
fresh run. Earlier standalone code also passed 31 tests. The tests do not access
WRDS/Databento or establish real S&P 500 investment performance.

`evaluation_assumptions.json` documents current choices and required review. It
is not an executable settings file: change actual CLI/config parameters or source
functions as appropriate, then rerun. The 500-stock memory, membership and
settlement plans remain marked as unimplemented. Do not tune assumptions to win
on the final OOS Sharpe.

The editable source is `docs/evaluation_handoff.md`; the published convenience PDF
is `docs/evaluation_handoff.pdf`. Rebuild it with
`python -m saf.evaluation.specification --output docs/evaluation_handoff.pdf`.

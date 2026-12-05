# Four evaluations: corrlib handoff

Version 4.1. Implementation branch: `feature/testing-stage-corrlib`, based on main at `e40e7c9`. This document describes the downstream evaluation package, not a change to the team's model specification.

## High level

The modelling pipeline produces forecasts of next month's pair correlations. This package reads those archived forecasts once and asks four separate questions: are they accurate; do they predict the equity premium; do the premium forecasts help a market/cash allocation; and do the correlation matrices improve minimum-variance portfolios?

| Section | Input | Main output |
| --- | --- | --- |
| 1 Accuracy | Forecast and subsequent observed correlation per pair | Error scores and paired uncertainty comparisons |
| 2 Equity premium | Average forecast correlation and historical market/RF returns | Next-month market excess-return forecasts |
| 3 Market/cash | Section 2 forecasts, adjusted SPY prices and RF | Daily portfolio returns and net performance |
| 4 GMV | Forecast matrices, stock return histories and future observations | Portfolio weights, daily returns and net performance |

Section 4 does not use Section 2's return forecasts. All four sections share the same final test months in the integrated CLI. Earlier archived correlation forecasts train the separate equity-premium regression.

## What runs now

The package reads native corrlib wide parquet files. `i` and `j` are stable security IDs (normally PERMNOs), never positions in an assets array. No `corrforecast` installation, resolved YAML or monthly NPY matrix store is required. Reading saved forecasts does not retrain HMMs, trees or any other forecasting model.

The exporter now saves all available model and benchmark columns. An older run containing only `corrlib` needs separately archived HAR forecasts or a saved-window `evaluate` export for a direct HAR comparison. The explicit shared-run helper instead adds previous-month persistence; it never labels that baseline HAR. Neither reader retrains the model.

The actual-model comparison uses archived corrlib forecasts, intraday targets and genuine PERMNOs for eight previously specified stocks. Persistence copies the previous month's realized target, assumed finalized at the origin. January 2015 is excluded because the preceding realized month is absent. History is February 2015-December 2025; the common test is 2021-2025. Archived caps enable EW/VW ERP. See `docs/shared_run_handoff.md` for the command and assumptions.

The separate 20-stock example retains historical/EWMA placeholder forecasts and artificial IDs; it does not use trained corrlib. Both examples use fixed survivor samples, cached adjusted Yahoo prices and French market/RF returns. Neither is a full PIT S&P 500 study.

## Shared conventions

- `asof_month` / native `month`: when a forecast is known. `target_month`: the following month.
- Simple total returns are decimals: 0.02 means 2%. Native correlation values are in [-1,1]. Covariance and stock variances are annualized by 252.
- Models must cover identical dates and unique unordered pairs. No diagonal, duplicate/reversed pairs or missing forecasts are allowed.
- Supply origin-known `asof_month,stock` eligibility where available. The loader checks that every method covers all pairs in that universe. It never fills missing forecasts from future outcomes.
- Pre-entry history, changing membership and delisting settlements still need a full PIT validation. Missing held-stock returns stop the run.

<!-- PAGEBREAK -->

## 1 Accuracy

### High level

Compare each forecast with the correlation subsequently measured for the same pair and target month. This is a forecasting test and makes no trades.

### Inputs =
| Input | Fields | Meaning |
| --- | --- | --- |
| Native forecasts | `month,target_month,i,j,<models>` | Archived next-month forecasts; at least two chosen methods |
| Observed targets | Native `target` | One common subsequently realized correlation per pair/month |
| Comparison settings | Benchmark, final test months, block length and draws | Same scoring sample for every method |

The adapter converts wide model columns to `asof_month,target_month,stock_i,stock_j,model,correlation`. It converts native `target` to `realized_correlation`. Supporting stock/SPY/market returns are needed by the all-four CLI, not by the reusable pair-accuracy function alone.

### Outputs =
| File | Contents |
| --- | --- |
| `accuracy_summary.csv` | MSE, RMSE, MAE, bias and relative OOS R2 per method |
| `monthly_accuracy.csv` | Scores per method and target month |
| `pair_accuracy.csv` | Scores per stock pair |
| `forecast_vs_realized.csv` | Matched forecasts, targets and row errors |
| `loss_difference_intervals.csv` | Paired monthly MSE differences and block-bootstrap interval |
| `calibration_bins.csv` | Mean forecast and mean outcome within forecast bins |
| `covariance_diagnostics.csv` | Full-matrix covariance RMSE and PSD repair size, calculated by Section 4 |

Sharpe is not defined for correlation errors. Each method's portfolio Sharpe appears in Sections 3 and 4.

<!-- PAGEBREAK -->

## 1 Accuracy: detailed approach

1. Read only selected native model columns. Optional asset/month filters are applied before conversion to the long pair table. IDs are preserved directly.
2. Validate the one-month horizon, finite correlations, unique pairs and equal coverage across methods. Explicit eligibility also checks complete origin-universe matrices.
3. Match each pair forecast to native `target` by target month and stock IDs. Missing targets raise an error; they do not silently change the sample.
4. Compute error = forecast - realized, squared error and absolute error for every row. Thus 0.50 predicted versus 0.30 observed gives error +0.20 and squared error 0.04.
5. Average pair losses within each month. Average those monthly scores equally across time, so months with more pairs do not automatically receive more weight.
6. Report RMSE = sqrt(MSE), MAE, bias and R2 = 1 - model MSE / benchmark MSE. Positive R2 means lower forecast error, not an investment return.
7. Compare each method's monthly MSE with the benchmark. Resample paired monthly differences in circular 12-month blocks, with 2,000 draws by default. Pair dependence is handled by aggregating within month before resampling.
8. Produce monthly/pair diagnostics and calibration bins. Section 4 additionally combines correlations with common historical variances for covariance diagnostics.

### Assumptions

The archived target is a noisy estimate, not latent population truth. In the real-price example it is within-month daily Pearson correlation with at least 15 common observations; the actual team archive normally uses intraday realized correlations. The two target definitions must not be mixed in one headline comparison.

The confidence interval is approximate and conditional on the archived forecasts. It does not correct for searching many models. Block length and adequate independent time blocks need review.

### What needs to change / 500 stocks

Exactly 500 stocks produce 124,750 unique pairs per month. There is no 20-stock mathematical limit. Use explicit asset/month filters for a small comparison. The loader still materializes the selected history and the suite saves detailed rows; full-history 500-stock memory/runtime is not established. A monthly iterator, incremental summaries and partitioned error/snapshot output remain needed for a large run.

Origin eligibility and statistical scoring availability are separate. The upstream feature builder drops rows without future targets; those missing forecasts must be resolved upstream before claiming a causal portfolio experiment on the full origin-known universe.

Current API: `accuracy.compare_correlation_forecasts`, `block_bootstrap_comparison`, `calibration_bins`; adapter: `corrlib.load_corrlib_run`.

<!-- PAGEBREAK -->

## 2 Equity risk premium

### High level

Ask whether forecast market-wide comovement helps predict next month's market return above the risk-free rate. A predicted correlation is the regression input; the output is an expected market excess return.

### Inputs =
| Input | Fields | Meaning |
| --- | --- | --- |
| Pair forecast history | Same long forecasts as Section 1 | Must include separate earlier forecasts to train this regression |
| Optional historical caps | Native `cap_i,cap_j` | As-of caps; converted to one stock/origin cap record |
| Monthly market returns | `target_month,market_return,risk_free_return` | Simple decimal total-market and RF returns |
| Accepted excess-market alternative | `month,mkt_excess,rf` or `date,mktrf,rf` | Total market return is excess market + RF |

`--market-units percent` explicitly divides both supplied market/RF columns by 100. Default units are decimal. `market_daily.parquet` with `rc_ew,rv_ew` is an HMM correlation input, not a market-return series, and is rejected here.

### Outputs =
| File | Contents |
| --- | --- |
| `monthly_dataset.csv` | EW/VW correlation predictors and subsequent market/RF outcomes |
| `premium_regressions.csv` | Full-history intercept/slope, six-lag HAC t-statistics and R2 |
| `premium_predictions.csv` | OOS expected and actual premium, coefficients, training count and fit-through month |
| `premium_scores.csv` | Return MSE, historical-mean benchmark MSE and OOS R2 |

Without historical caps, only EW is produced. No present-day or invented caps are substituted. This section is a forecast evaluation; portfolio Sharpe is reported through Section 3.

<!-- PAGEBREAK -->

## 2 Equity risk premium: detailed approach

1. For each model and origin month, average its forecast pair correlations equally to obtain the EW predictor.
2. If caps are supplied, check positive, consistent as-of cap records. Cap individual stock caps at that month's 90th percentile. Pair weight = capped cap_i x capped cap_j; normalize weights to obtain the VW average.
3. Match each origin's predictor to the following month's market excess return = total market return - RF. Future returns are joined for retrospective estimation/evaluation, not used to construct the predictor.
4. Report a separate full-history regression of next-month excess return on an intercept and the correlation predictor. Its HAC t-statistic uses six monthly lags. These fitted values never feed the trading backtest.
5. For OOS forecasts, require at least 60 earlier observed forecast/return months. At the start of each test year, fit intercept and slope on the expanding history whose outcomes are already observed by that origin. Hold those coefficients fixed for that year.
6. Predict premium = fitted intercept + fitted slope x current correlation predictor. Save the latest outcome month used in fitting to audit timing.
7. Separately calculate a historical-mean premium forecast from prior observed returns, updated each month.
8. Score each correlation-based return forecast against the same actual excess returns and historical-mean forecast. Positive OOS R2 means lower return forecast MSE, not positive trading profit.

### Assumptions

This is a Section 5.2-style correlation-only regression. It does not reproduce the paper's full macro-control specification or sample. Linearity, expanding history, 60-month minimum and annual refit are prespecified research choices.

The supplied market defines the return target. The cached example uses Kenneth French Mkt-RF plus RF for total return, with real historical monthly RF. SPY in Section 3 is a traded proxy and can differ from that market.

### What needs to change / 500 stocks

The regression still has one row per month, not 500 predictors. Stream the EW/VW pair aggregation and reuse the small saved monthly table. Supply genuine archived earlier forecasts, document RF units/source and consider origin-known paper controls for fuller replication. If corrlib forecasts begin in 2015, a 60-month ERP training period ordinarily postpones the first trading year to 2020.

Current API: `premium.build_monthly_dataset`, `paper_style_regressions`, `expanding_window_predictions`, `score_predictions`.

<!-- PAGEBREAK -->

## 3 Market and cash

### High level

Use Section 2's expected market premium to choose how much to hold in SPY and how much to hold in cash. Compare forecast methods under the same trading rule and costs.

### Inputs =
| Input | Fields | Meaning |
| --- | --- | --- |
| OOS premium predictions | Section 2 output | EW predictors are the prespecified primary experiment |
| Adjusted SPY prices | `date,adjusted_close` | Positive daily total-return adjusted prices, including volatility warmup |
| Monthly historical RF | Same monthly market table | Realized cash accrual and excess-return performance |
| Trading settings | Lookback, gamma, fees | Defaults: 252 daily returns, gamma 3, fees 5 bps per dollar traded |

### Outputs =
| File | Contents |
| --- | --- |
| `market_decisions.csv` | Premium, monthly variance, signal/execution dates and target weights |
| `market_daily.csv` | Gross/net returns, cash/market exposures, fees, turnover and NAV |
| `market_summary.csv` | Net CAGR, annual volatility, excess Sharpe, drawdown and annual traded notional |

Each correlation method, historical-mean premium rule, market-hold benchmark and cash benchmark receives a summary row. Cash Sharpe is N/A when its excess-return standard deviation is zero.

<!-- PAGEBREAK -->

## 3 Market and cash: detailed approach

1. At the origin month's last observed SPY close, take the last 252 daily simple SPY returns and compute sample variance (ddof=1). Multiply by 21 for forecast monthly variance.
2. Set SPY weight = clip(predicted monthly premium / (3 x forecast monthly variance), 0, 1). Cash receives the remainder. Gamma is a fixed risk preference, not tuned to test Sharpe.
3. A month-end signal executes at the first observed next-month session's close. Existing holdings earn that day's returns before trading; new holdings earn returns after execution.
4. Drift shares and cash between monthly rebalances. Apply 5 basis points to dollars actually bought plus dollars sold. Solve the target holding after fees so the ledger remains self-financing.
5. Allocate observed monthly RF across that month's sessions using daily RF = (1+monthly RF)^(1/n_sessions)-1. This retrospective accounting approximation never sets the signal.
6. Apply the same allocation rule to the past-mean premium forecast. Also track market hold and cash on the same start/end calendar. No final forced liquidation is imposed.
7. Calculate daily net excess return = net portfolio return - matching daily RF. Sharpe = sqrt(252) x mean(excess) / sample_std(excess). Volatility = sqrt(252) x sample_std(net portfolio return).
8. Calculate compounded wealth, CAGR, maximum drawdown including the initial unit of capital, and annual traded notional. Report all methods, not only the best-performing one.

### Assumptions

The variance window is backward-looking and equally weighted; 21 sessions approximates a month. Execution is at a closing price without a spread or impact model. Costs, taxes, cash funding and realistic tradability need review. Aligned observed daily RF would improve the monthly allocation convention.

The fixed 20-company price example has real SPY returns and historical RF but placeholder correlation forecasts. It cannot establish the trained corrlib model's trading value. The rule is an additional experiment, not a position rule prescribed by the paper.

### What needs to change / 500 stocks

The trading engine still holds one market instrument and cash. Its dimensions do not grow to 500 assets. Add a section-only runner to reuse the saved monthly predictions without loading all pair history. Validate volatility, funding, execution and costs before the final full-universe study; choose assumptions before viewing its test Sharpe.

Current API: `timing.build_decisions`, `simulate_portfolios`, and shared `gmv.summarize_portfolios`.

<!-- PAGEBREAK -->

## 4 Global minimum variance

### High level

Choose stock weights that minimize forecast risk. Compare different correlation forecasts while holding stock volatility forecasts and portfolio constraints fixed. No expected-return signal is required.

### Inputs =
| Input | Fields/object | Meaning |
| --- | --- | --- |
| Complete pair forecasts | Section 1 long table | All pairs in each origin-known universe, for every method |
| Daily stock total returns | Wide date/ID table or `date,asset_id,ret` | Earlier history estimates variance; subsequent returns score holdings |
| Archived realized pair targets | Native `target` | Correlation accuracy target and hindsight correlation oracle |
| Optional true realized covariance | API `realized_covariances` dictionary | Supplied annualized covariance matrices; not required by CLI |
| Monthly RF | Same market table | Cash accounting and Sharpe, not the fully invested GMV objective |

Native CRSP long columns `dlycaldt,permno,dlyret` are also accepted. Returns must already include the appropriate total-return/delisting treatment. No forward fill or zero-return substitution is performed.

### Outputs =
| File | Contents |
| --- | --- |
| `gmv_targets.csv` | Per-stock weights, signal/execution dates, predicted/realized risk and oracle flag |
| `gmv_daily.csv` | Gross/net returns, RF, traded notional, fees, wealth and oracle flag |
| `gmv_summary.csv` | Net CAGR, volatility, excess Sharpe, drawdown and annual traded notional |
| `covariance_diagnostics.csv` | Covariance RMSE, correlation correction norm, variance fit-through month and asset count |

Compare all causal methods, equal weight, the correlation oracle and the full-covariance oracle. Oracles are labelled hindsight benchmarks and are never investable strategies.

<!-- PAGEBREAK -->

## 4 Global minimum variance: detailed approach

1. At each origin, use the prespecified eligible stock set. Require complete correlation forecasts for it. Missing future returns must not select a convenient surviving universe.
2. Build each symmetric correlation matrix from unique pairs and add a unit diagonal. Floor eigenvalues below 1e-6 and rescale to unit diagonal; save the correction norm. PSD repair permits optimization but does not prove forecast quality.
3. For each stock, compute sample variance from its last 252 daily total returns known at the origin, then multiply by 252. The same variance vector is used for every correlation method.
4. Form covariance = diag(stock volatility) x repaired correlation x diag(stock volatility).
5. Solve min w'Cov w subject to sum(w)=1 and 0<=w<=0.25. This is long-only, fully invested GMV. There is no expected-return term or beta-neutral constraint.
6. The correlation oracle uses the subsequent archived correlation target and the same historical stock variances. The full-covariance oracle uses a supplied covariance store, or otherwise the subsequent daily-close sample covariance. With intraday correlation targets those two oracle targets differ; the manifest states this explicitly.
7. Execute at the first next-month close, drift holdings daily, and charge fees on actual bought/sold dollars exactly as in Section 3. Missing held-stock outcomes stop the run; no final liquidation is imposed.
8. Report portfolio risk, returns, Sharpe, drawdown and turnover. Lower realized volatility is the central GMV question. Oracles minimize a future risk objective and need not maximize CAGR or net Sharpe.

### Assumptions

Historical daily variance, 25% stock caps, monthly trading, eigenvalue flooring and 5-bps fees are provisional research assumptions. For the CLI's fallback covariance diagnostic/oracle, future risk is estimated from daily close returns; it is not an intraday covariance forecast/target. Use the API's explicitly supplied annualized covariance dictionary when that target is available and document its source.

### What needs to change / 500 stocks

A statistical factor model is an optional benchmark/regularizer, not a mathematical requirement for 500 stocks. Profile the dense constrained solve on the actual universe, then adopt a validated QP solver if needed. Stream monthly inputs and snapshots. Supply pre-entry return histories, origin eligibility, complete forecasts, and an agreed delisting/merger settlement ledger. Full PIT handling and long-history scaling remain unvalidated.

Current API: `gmv.build_gmv_targets`, `solve_gmv`, `simulate_gmv`, `summarize_portfolios`.

<!-- PAGEBREAK -->

## Run the adapted pipeline

### Install without training dependencies

```sh
python -m pip install -r requirements-evaluation.txt
```

This installs evaluation/report dependencies. It does not require LightGBM or hmmlearn. Model training/export commands still require the team's model environment.

### Evaluate saved real corrlib forecasts

```sh
python -m saf.evaluation.cli \
  --corrlib-run results/corrlib_15min \
  --models corrlib HAR --benchmark HAR \
  --stock-returns data/evaluation/daily_returns.parquet \
  --market-returns data/evaluation/monthly_market.csv \
  --spy-prices data/evaluation/spy_adjusted.csv \
  --eligibility data/evaluation/origin_eligibility.csv \
  --first-test-year 2020 \
  --output-dir artifacts/evaluation_real_01 \
  --pdf artifacts/evaluation_real_01/report.pdf
```

The archive is `results/corrlib_15min/predictions/forecasts/predictions/year=YYYY/*.parquet`. It contains `month,target_month,i,j,target,<selected model columns>`, optionally `cap_i,cap_j`. Missing benchmark columns cause an actionable error. No saved model pickle is loaded by the evaluator.

For a small test, add `--assets` with a prespecified ID list and/or `--forecast-start` / `--forecast-end` with target-month bounds. Include the earlier ERP training history. An eligibility file used with an asset subset must describe that same intended subset.

Without `--corrlib-run`, the CLI runs an explicitly labelled fully synthetic example. External data flags cannot silently select this mode. The six-page PDF currently supports two correlation methods; CSV calculations accept more.

### Outputs and remaining work

Each fresh output directory contains 17 core CSV tables, normalized input snapshots and `manifest.json` with settings, source/input hashes and provenance. Existing experiments are not overwritten. Large model pickles and licensed inputs/results stay outside Git.

The real-price example is generated by `analysis/run_evaluation_example.py` using explicitly supplied cached stock, SPY and monthly market/RF files. It requires no network download or expensive model fit. Its report answers what the four calculations do; it is not evidence about the group's trained model.

The actual eight-stock comparison runs through `analysis/run_shared_corrlib_example.py`: native corrlib predictions plus adjusted stock/SPY prices and monthly market/RF inputs. It explicitly adds prior-month persistence because HAR is absent. See `docs/shared_run_handoff.md` for the command and assumptions.

The remaining handoff is producer HAR/other benchmark forecasts and full PIT supporting returns/eligibility. Audit upstream future-target filtering, entry/exit/delisting handling, oracle target definitions and full-history resource use before reporting a full S&P 500 economic study.

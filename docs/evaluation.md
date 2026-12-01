# Four evaluations of correlation forecasts

This module adds an independent downstream evaluation suite to the forecasting
branch. The implementation branch is `feature/testing-stage`. Shared logic lives in `saf/evaluation/`; the `saf-evaluate` command is a
thin entry point. It does not change the existing paper-replication applications
or their output conventions. The earlier workspace prototypes for aggregation,
accuracy and market/cash accounting are consolidated into this shared package.

The detailed per-section specification is [evaluation_handoff.md](evaluation_handoff.md),
with a readable [combined PDF](evaluation_handoff.pdf). Rebuild the PDF with
`python -m saf.evaluation.specification --output docs/evaluation_handoff.pdf`.
It follows High level, Inputs, Outputs, Detailed approach, Assumptions, and What
needs to change. [evaluation_assumptions.json](evaluation_assumptions.json) records
the current assumptions and required review; it is documentation, not executable
configuration. Parts 3 and 4 report net excess-return Sharpe for every strategy
and benchmark; Parts 1 and 2 are forecast evaluations without standalone Sharpe.

## High-level design

1. **Accuracy:** compare an archived month-t forecast with the same realized
   month-(t+1) correlation target across models. Compute RMSE, MAE, bias, relative
   OOS R-squared, calibration bins, pair/month diagnostics, and approximate
   circular-block confidence intervals for paired monthly MSE differences.
   Aggregate pairs within a month before resampling; do not treat shared-stock
   pairs as independent. Also score full covariance entrywise RMSE after applying
   the same historical variance forecasts to every correlation method.
2. **Equity premium:** average forecast pair correlations equally and by products
   of capped historical market capitalizations. Run a Section 5.2-style
   correlation-only predictive regression with 6-lag HAC t-statistics. Separately
   generate expanding-window return forecasts, refitted annually, using only
   market outcomes observed by the forecast-origin month. Compare return MSE to
   the historical-mean premium benchmark. The static regression table does not
   supply fitted values to the trading backtest.
3. **Market/cash:** use EW-based premium forecasts in the fixed rule
   `clip(predicted premium / (3 * forecast monthly variance), 0, 1)`. Monthly
   variance is 21 times the trailing 252-session daily market-return variance.
   Include mean-premium, market-hold and cash benchmarks. Signals formed at
   month-end execute at the first session's close next month. New holdings earn
   returns only after that close. This allocation rule is an additional experiment,
   not a position rule prescribed by the paper.
4. **GMV:** combine every correlation forecast with the same trailing 252-session
   stock variances, annualized by 252. Repair non-PSD correlations by eigenvalue
   flooring and unit-diagonal rescaling, recording the correction size. Solve
   `min w'Cov w` with `sum(w)=1`, `0<=w<=0.25`. Compare to equal weight and two
   hindsight oracles. The default is long-only; it differs from the existing
   unconstrained/beta-neutral paper application. It does not require return forecasts.

All four OOS evaluations use the same target months. The full-history association
table is labelled separately. Default trading fees are 5 bps per dollar bought
or sold, applied to actual drifted positions. GMV solves post-fee weights exactly
and marks positions daily. No forced end-of-test liquidation is imposed.

## Run the synthetic demonstration

From the repository root:

```sh
python -m pip install -e '.[dev,reports]'
python -m saf.evaluation.cli \
  --output-dir artifacts/evaluation_demo \
  --pdf artifacts/evaluation_demo/report.pdf
```

Use a new output folder for each experiment; nonempty folders are not overwritten.
The default has 20 synthetic stocks, 240 forecast-origin/target pairs of months
covering 2006-2025, plus 12 warmup months. The first 120 months train the initial
premium regressions and 2016-2025 provides 120 OOS months. There are 190 distinct
stock pairs in each month. Dates use weekdays, not an exchange calendar.

Stock returns share persistent market and sector shocks and have heterogeneous
volatilities. The synthetic market proxy shares stock shocks plus independent
noise. It is not actual SPY. No correlation-to-market-return coefficient is
planted. Correlations are measured from observed returns, not latent generator
states. Both historical persistence and `demo_smoothed` (EWMA alpha=0.25) use
past observations only. The latter is a placeholder, not the team's new method.
This seeded demonstration validates mechanics, not investment efficacy.

Changing `--first-target`/`--n-months` may require setting `--first-test-year`.
Smaller stock universes may need a higher `--max-stock-weight` for feasibility.
At least 60 earlier monthly observations and 12 OOS months are required by the
default regression/bootstrap settings; functions expose these settings for tests.

## Connect a completed team forecasting run

```sh
python -m saf.evaluation.cli \
  --team-run artifacts/saf_wrds_15min \
  --models HAR LASSO \
  --spy-prices data/processed/spy_adjusted.csv \
  --first-test-year 2020 \
  --output-dir artifacts/evaluation_real_01 \
  --pdf artifacts/evaluation_real_01/report.pdf
```

The SPY CSV has `date,adjusted_close`, using total-return adjusted daily prices
(for example, yfinance `Close` with `auto_adjust=True`). Prepare the price file
from the same trading calendar, covering the volatility warmup and test months.
The adapter reads the run's resolved config, archived forecast columns, stored
matrix asset ordering, monthly realized covariance/correlation, daily CRSP
returns, historical capitalizations, and monthly market/RF returns. Stable asset
IDs are converted to strings. Model punctuation is replaced by underscores and
the mapping is recorded. Relative upstream data paths resolve against the team
repository root, so this adapter can also be invoked from another working directory.

Forecast archives must include a **separate premium-regression training history**.
For example, 2015-2019 forecasts and subsequently observed returns can train the
initial 2020 premium regression. Without an explicit first test year, a team run
starts at the first January with the requested minimum training history. The
correlation models' own earlier training is an upstream responsibility.

The suite does not silently intersect methods, select future survivors, replace
missing pair correlations with zero, or assign zero returns to missing holdings.
It requires complete forecast matrices for each origin-month universe, complete
as-of variance histories, and actual holding-period total returns. It stops on
missing observations. For an unbalanced/PIT run, define eligibility at the origin,
provide delisting-inclusive returns for exited assets, and ensure the forecast
archive includes all origin-eligible names. The upstream run's use of future
target availability or balanced full-sample membership requires a separate audit.
This evaluator cannot repair omitted forecasts or unknown delisting outcomes.

Monthly market returns are the ERP target; SPY is the traded proxy and may differ
from that market. Monthly realized RF is allocated across that month's observed
sessions for cash accounting; it does not affect signals.

## Replace the forecast method

An optional `--forecast-csv` replaces **all** forecast columns with a long table:

```csv
asof_month,target_month,stock_i,stock_j,model,correlation
2019-12,2020-01,10001,10002,historical,0.40
2019-12,2020-01,10001,10002,our_method,0.45
```

Include every unique pair and all models, matching dates/coverage, including the
training history. Exclude the diagonal and duplicate/reversed pairs; values must
be finite in [-1,1]. Supply `--benchmark historical` if the benchmark is renamed.
The file can also replace forecasts for the simulated universe without
`--team-run`; its asset IDs and dates must match that synthetic dataset.

The covariance/correlation target is common to all methods. The demo measures
within-month daily Pearson correlation; a team run preserves its own intraday
realized target. Neither is an observation of latent population correlation.

## The two oracles

- `oracle_correlation`: future realized correlation plus the same historical
  variances as the causal methods; isolates perfect knowledge of the chosen
  correlation estimate.
- `oracle_full_cov`: future realized correlations and variances.

These are infeasible hindsight benchmarks and are explicitly flagged in the
saved weights, daily results and summaries. They minimize the selected future
covariance objective under identical constraints. This need not maximize CAGR
or Sharpe, or minimize net daily portfolio volatility after drift, costs, and
execution delay. They are not included among the forecast-accuracy models or
premium regressors and cannot feed the causal trading rule.

## Outputs and limitations

The run saves 17 CSV result tables, input snapshots, configuration and file hashes
in `manifest.json`, and an optional six-page report. The hashes also cover the
evaluation source, since a git revision alone does not identify uncommitted work.
Raw licensed data snapshots remain under the gitignored `artifacts/` folder.
Per-run source snapshots and generated result reports must not be committed.
The specification PDF is a convenience export of the editable documentation.
See [validation results](evaluation_validation.md) for checks and existing upstream
type-check failures.

The current premium suite is correlation-only: it does not reproduce all Table 6
Welch-Goyal controls, which are not supplied by the team adapter. The existing
`corrforecast.applications.equity_premium` application supports those controls if
they are added upstream. A full paper replication also needs the paper's sample,
features, inference conventions and portfolio details. This suite is an initial
controlled comparison, not a claim of exact replication.

All costs, caps and windows are prespecified assumptions. No hyperparameters are
tuned on the OOS portfolio results. Bootstrap intervals are approximate and
conditional on forecasts; block length and temporal stability matter. There is
no claim of real profitability from the simulation.

```sh
pytest -q
ruff check saf/evaluation tests/test_evaluation_*.py
ruff format --check saf/evaluation tests/test_evaluation_*.py
```

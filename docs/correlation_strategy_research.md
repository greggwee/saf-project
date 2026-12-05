# Additional correlation strategy study: frozen protocol

Protocol written before evaluating new strategies on 2023-2025. The earlier
eight-stock 2021-2025 aggregate GMV/timing results have already been observed;
this is a reserved strategy-design test, not a pristine independent dataset.
The producer's own model selection/training needs its separate timing audit.

## Purpose and sample

Find an economically motivated use for correlation forecasts and report whether
it improves held-out results. A favorable result is not guaranteed or required.
Keep the original four evaluations and their unfavorable results intact.

Primary universe: all 20 companies in the original cached price dataset, chosen
before inspecting these forecasts. All 190 pairs are complete for all 138
archived target months. This is a fixed survivor sample, not PIT S&P 500.
Eight previously used companies are a robustness sample, not an alternative
universe to select after seeing which performs better.

The available forecast history is January 2015-June 2026. Prices/RF currently
stop in December 2025. Persistence needs the preceding observed month, so both
archived methods start February 2015. No synthetic correlation forecasts or
invented HAR columns are used.

## Development and evaluation periods

- Development: 2015-02 through 2020-12.
- Validation: 2021-01 through 2022-12.
- Reserved final comparison: 2023-01 through 2025-12.

Every split starts independently in cash, and both methods receive identical
initial conditions. Earlier price history supplies past-only volatility/momentum.
Do not choose strategy parameters or the comparison window using final results.

Development exploration examined six families (GMV, minimum correlation, maximum
diversification, and volatility targeting of equal-weight, inverse-volatility
and momentum baskets), 63/252-day windows and 8/20-stock samples. Their complete
development/validation results are retained. Maximum diversification performed
better than persistence in both earlier periods, but the daily-close baseline
was stronger. It is therefore a candidate, not an established winner.

## Fixed comparison methods and assumptions

1. Actual archived corrlib forecasts.
2. Persistence of previous-calendar-month archived realized intraday correlations,
   assumed finalized by month-end, with no modeled publication/revision lag.
3. A stronger historical baseline: Pearson correlation of the same past daily
   close returns used to estimate individual volatilities.

All three use the same past-only stock volatility model. Primary lookback is
63 sessions; the unchanged 252-session estimator is a disclosed sensitivity.
Covariance is D R D. Correct non-PSD correlations numerically using the same
eigenvalue floor. No separate forecast error calibration is fitted on test data.
Use a common 25% stock cap for optimized risky sleeves. No leverage/shorts.

Primary costs are 5 bps per dollar bought or sold, with 0/10 bps sensitivity.
Execute after the first next-month close, carry drifted positions between trades,
pay fees from capital, and use historical monthly French RF spread across
sessions for realized cash accounting. No final liquidation is assumed.

## Prespecified strategies

**Maximum diversification (main additional candidate):** maximize
(w' individual volatilities) / sqrt(w' covariance w), long-only, fully invested,
with the same stock cap. Solve the equivalent convex quadratic problem in
volatility-normalized weights. This gives correlations a more direct role than
ordinary GMV's preference for low-volatility stocks. It does not guarantee a
higher Sharpe ratio without additional assumptions about expected returns.

**Equal-weight risk target (secondary):** keep relative stock weights fixed at
1/N, estimate basket volatility using each covariance forecast, and hold
min(1, 10% / predicted annual volatility) of capital in that basket. Remainder
earns RF. The 10% target is a fixed risk-budget choice, not a tuned return signal.

**Momentum with tracking-risk constraint (secondary):** use one common 12-1
momentum rank signal for all covariance methods. Maximize the rank score subject
to long-only weights, the same cap, full investment, and predicted annual
tracking volatility no greater than 5% relative to equal weight. The forecast
changes the risk constraint, not the momentum signal. The 5% budget is fixed.

**References:** ordinary GMV using the same covariance, unscaled equal weight,
and SPY buy-and-hold on the same calendar. Report all variants; do not retain
only favorable families or omit the daily historical baseline.

## Measurements and decision rule

For each strategy report net CAGR, annual daily-return volatility, annualized
daily excess Sharpe, maximum drawdown, turnover and exposure. Main candidate
comparison is net excess Sharpe against both persistence and daily historical;
report realized risk alongside it, not just the best-looking metric.

Separately score fixed-equal-weight predicted variance with realized daily-close
variance, QLIKE and volatility RMSE/MAE. Pair MSE, portfolio-risk prediction and
portfolio performance answer different questions. Daily-close covariance is not
the archived intraday target.

Use paired month-block resampling for uncertainty in final differences, keeping
all methods' dates paired. Six-month blocks are primary, twelve-month blocks a
sensitivity. With only 36 test months, intervals are approximate and evidence
is limited. Multiple families/windows/universes are disclosed; no favorable
single result is treated as proof of general superiority.

## Primary research references

- Choueifaty and Coignard (2008), maximum diversification:
  https://www.tobam.fr/wp-content/uploads/2014/12/TOBAM-JoPM-Maximum-Div-2008.pdf
- Moreira and Muir (2017), volatility-managed portfolios and variants:
  https://amoreira2.github.io/alan-moreira.github.io/VolPortfolios_published.pdf
  Our capped inverse-volatility exposure rule is not their main inverse-variance rule.
- Patton (2011), variance losses with noisy proxies:
  https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf
- Jagannathan and Ma (2003), constraints and covariance regularization:
  https://www.nber.org/system/files/working_papers/w8922/w8922.pdf

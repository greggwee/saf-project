# Round two: robust portfolio construction, exploratory protocol

The previous round exposed results through June 2026. No part of this dataset
is now an untouched holdout. The following rules are fixed before calculating
this round's later-period results; causal rolling calculations do not undo
previous interactive research. All new comparisons are exploratory.

## Purpose

Test whether concentration, noisy stock volatilities and trading instability
explain weak portfolio results, while distinguishing better construction from
additional information supplied by corrlib. Keep equal weight and stronger
covariance baselines visible. A higher score is not a required outcome.

Primary universe is the same original 20 survivor companies; the same eight
are a sensitivity sample. No company is added/removed based on its subsequent
performance or forecast coverage. Native CRSP total returns and FF monthly
decimal RF are used. The fixed survivor selection and upstream training audit
remain limitations, and this is not a complete PIT S&P 500 backtest.

## Development work already examined

Using only months through 2022, independent development checks examined capped
equal-risk budgeting, a 50/50 equal-weight/maximum-diversification blend, 25%
partial target adjustment, and a ten-month index trend gate. The trend gate
was unfavorable and is not promoted. Smoothing reduced turnover while giving
up some validation performance. Equal-risk budgeting beat equal weight in
both earlier periods, but the historical covariance baseline remained strong.

Risk-only mean-ratio variance calibration and adaptive inverse-QLIKE mixtures
were also checked. Calibration overreacted to COVID and worsened validation;
adaptive mixing added almost nothing over 50/50. Neither is promoted. Retain
their development results so the research path is visible.

## Prespecified construction rules

1. **Norm-constrained GMV, main new candidate:** minimize predicted variance
   subject to sum(weights)=1, weights>=0, stock cap25%, and
   sum(weights squared)<=2/N. Effective holdings are1/sum(weights squared),
   so the 20-stock portfolio must have at least ten effective holdings.
2. **Capped equal-risk budgeting:** solve the standard convex log risk-budget
   problem with equal budgets and the same capital-weight cap. If a cap binds,
   exact equal risk contributions need not remain feasible; report deviations.
3. **Equal-weight anchor:** fixed50% maximum-diversification weights plus50%
   equal weight. Include the unblended maximum-diversification and equal-weight
   endpoints. Improvements shared by every covariance method are construction
   improvements, not exclusive evidence of corrlib information.
4. **Partial target adjustment:** move25% toward the new maximum-diversification
   target and retain75% of the previous adjusted target, initialized at equal
   weight. This is target smoothing, not an optimizer of actual current turnover.
5. **Unmodified maximum diversification:** same objective/cap as a reference.

No new directional alpha signal, leverage, shorting, trend gate or performance-
tuned family selector is added. All stock portfolios remain fully invested.

## Common volatility and correlation methods

Primary common stock volatility is normalized EWMA of the last252 squared daily
returns with fixed lambda0.94 and zero conditional mean, annualized by252.
The existing63-day sample variance is a sensitivity. Apply the same volatilities
to every correlation method within a case; do not attribute a common-volatility
upgrade solely to corrlib.

Correlation methods are actual archived corrlib, previous-calendar-month
intraday persistence, daily Pearson correlation of the past63 sessions,
Ledoit-Wolf scaled-identity covariance normalized to a correlation matrix, and
an explicit fixed50/50 corrlib/daily-correlation ensemble. The Ledoit-Wolf
diagonal is replaced with the common volatilities for a controlled correlation
comparison; this is not a claim to evaluate its unmodified full covariance.
The ensemble is labelled separately from pure corrlib. All receive the same
PSD correction, portfolio constraints and execution/cost assumptions.

## Continuous chronological evaluation

Form monthly targets from February2015 through June2026, using only prices and
forecasts known at each origin. Start the ledger once in cash, trade after the
first next-month close, and carry actual drifted holdings through year/period
boundaries. Charge costs on actual bought/sold dollars, not on target changes.
Do not concatenate independently restarted candidate NAVs or erase switch costs.

Report development2015-2020, validation2021-2022, exposed later periods2023-2025
and January-June2026, and a continuous2017-June2026 view after two years of
strategy warmup. These are fixed reporting periods, not intervals chosen for
favorable performance. Later data never change earlier weights or settings.

Primary costs5bps;0/10bps are disclosed sensitivities. A native CRSP index
tracker is a separately labelled hypothetical reference, not actual SPY ETF
execution. RF is the observed monthly FF return spread across sessions for
realized cash accounting. No final liquidation is imposed.

## Measurements and interpretation

Report net return/CAGR, annual volatility, excess Sharpe, maximum drawdown,
turnover, effective holdings and cap/risk-budget diagnostics. Use actual period
returns for the six-month segment; its annualized metrics are descriptive only.
Compare corrlib against every baseline under identical construction rules.
Show both the absolute construction gain and the within-family corrlib advantage.

Report all families, windows, universes and cost cases. Previously observed
history and multiple candidate searches prevent a new claim of out-of-sample
discovery. Useful improvements must survive genuine later forecasts before
being described as reliable. Producer HAR forecasts remain outstanding.

Full-universe forecast gaps are not silently filled. In particular, an archive's
missing-row mask may itself reflect later target availability; substituting a
historical value does not prove that the availability decision was knowable at
the origin. A complete unfiltered origin forecast export is needed first.

## Research basis

Norm constraints and estimation risk: DeMiguel et al. (2009),
https://pubsonline.informs.org/doi/10.1287/mnsc.1080.0986

Trading-cost regularization and robustness: Olivares-Nadal and DeMiguel (2018),
https://pubsonline.informs.org/doi/10.1287/opre.2017.1699

Ledoit-Wolf estimation: source formula checked against the installed official
scikit-learn covariance implementation; the small NumPy estimator requires
no new model-training dependency.

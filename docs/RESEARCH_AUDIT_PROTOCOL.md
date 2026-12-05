# Research audit and group handoff

This extension checks the existing four-section evaluation and three portfolio experiments. These checks were added after earlier results had been inspected. They assess robustness, benchmark fairness and engineering consistency; they do not create a new untouched holdout or select favorable settings.

## What remains fixed

Keep the supplied monthly forecast universe, original Corrlib/Ledoit-Wolf/PCA5 predictions, common volatility estimates, 25% stock target cap, next-session-close execution, terminal-return policy, primary 5 bps transaction cost and original strategy rules. Reuse cached original target weights and verify that all original ERP predictions and primary daily ledgers reproduce. Stop if input hashes, source execution/risk code, timing, costs or assumptions differ.

The primary comparison remains January 2020-June 2026. Earlier January 2015-December 2019 forecast months train the ERP regression. Every observed source pair is retained for scoring, with equal pair weight within month and equal weight across months. Every monthly source stock remains in portfolio target tables, including zero weights and documented priors. This conditionally evaluates the archive; it does not establish an independent point-in-time universe.

## Additional matched-frequency diagnostic

Daily-close LW/PCA and the upstream intraday forecasting method differ in sampling frequency. Add a transparent reference that forecasts the next month using the preceding month's realized intraday pair correlation. At origin `t`, only the archive label for month `t` may enter the forecast of month `t+1`. Build current outputs before observing the current target outcome. A missing prior pair uses the same origin-available daily LW estimate; count the fallback separately from current matrix holes. The initial January 2015 month has no previous intraday archive and uses an explicit LW fallback. It contributes only to the ERP warm-up, not the common 2020 onward comparison.

This reference supplements the earlier primary benchmarks. It is not HAR, BLT-lasso, a newly trained model, or a substitute chosen to obtain favorable performance. The earlier model names and rules stay visible. Use the same PSD repair, stock variances, constraints and execution for the diagnostic's GMV, maximum-diversification, ERC and momentum-risk-control allocations. The momentum sleeve is exactly the cached common fixed-momentum basket. For ERP, use the same annual expanding regressions and prevailing-mean forecast conventions.

The producer's separate `monthly_loss.csv` and `oos.csv` may provide aggregate HAR, BLT-lasso or ablation results even when pair forecasts are absent. Reconcile the Corrlib monthly Frobenius loss to twice the native unique-pair count times its independently rescored MSE before comparing these files. Check reported loss-ratio arithmetic separately. A per-model missing-prediction mask can change support: aggregate consistency alone does not prove identical pair IDs/counts. Label any loss normalized by native counts as conditional on common support, not verified same-pair MSE for an unobserved external model. These aggregates cannot reconstruct forecast matrices, ERP correlation averages or portfolio results. Request raw origin-certified model predictions and per-model coverage for a definitive common-support comparison; do not omit available producer baselines when describing the breadth of the evidence.

The forecast and past-label observations are separate operations. Unit tests must establish that current/future labels cannot affect the current diagnostic forecast, stale/future state fails, current source IDs are retained, and incomplete prior coverage is disclosed. Assumed availability of finalized realized correlations by origin month-end still requires an upstream publication-timing audit.

## Cost and dependence sensitivity

Reprice every fixed stock target and every fixed index/cash decision at 0, 5, 10 and 25 bps per actual dollar bought/sold. Only 5 bps remains the primary case. Costs do not change signals, target weights, sample dates or portfolio constraints. Report every level; do not choose a cost assumption because it makes Corrlib look stronger. Check that terminal wealth does not increase when fees rise under identical targets.

Retain the original six primary comparisons for the three new portfolio rules versus LW/PCA. Recalculate paired circular-month-block intervals with 6-, 12- and 18-month blocks, 5,000 draws, seed 2026. The 12-month block is the original choice. All grid results are diagnostics; no winning block is selected. The six-comparison adjustment does not account for the wider history of model/strategy exploration.

## Factor attribution, periods and ERP inference

Use native decimal monthly Fama-French market/size/value/momentum factors for retrospective four-factor regressions. Compound daily portfolio returns and RF within each month, subtract RF once, use six-lag HAC uncertainty, and report all coefficient/alpha intervals. Annualized alpha and its bounds are 12 times the monthly intercept, not a compound return. Fit matched Corrlib-minus-benchmark monthly return spreads separately; RF cancels. Realized factor exposures are diagnostics, not strategy inputs or causal evidence of forecasting alpha.

Report every calendar year, flag incomplete 2026, compare the fixed 2020-2022 and 2023-June 2026 periods, and remove each calendar year's observations in turn for leave-one-year-out Sharpe checks. Keep the original continuous trading path; do not restart holdings for these diagnostic summaries or choose a favorable window. The matched momentum basket's common realized variance supports a separate forecast-risk MSE/QLIKE comparison. Target-tracking errors and higher returns caused by larger exposure must not be described as universal forecast superiority.

ERP forecast inference follows [the methods audit](RESEARCH_METHODS_AUDIT.md). Report approximate HAC paired MSPE-gain tests and paired month-block intervals for all Corrlib-versus-benchmark EW/VW comparisons, including Holm adjustment. Prevailing-mean comparisons receive conditional raw loss intervals rather than an unjustified Clark-West significance claim. Forecast estimation paths are not refitted inside the loss bootstrap; interpret uncertainty accordingly.

## Source causality and release status

The audited current main revision is `e40e7c9f76cce57270bede61662edc4be31576f4`. Its pair builder filters on finite following-month targets, and its input loader removes missing targets before test prediction. A market-feature universe can inherit that target-filtered pair membership. Historical fitting/scoring needs finite labels; origin-known forecast/investment membership must not depend on whether a future label exists. A late-stage counter showing zero dropped test rows does not rule out earlier filtering.

The exact producer revision of the supplied forecast archive was not independently recovered. Do not assert that every omission has one proven cause, or that the forecasting model intentionally used future outcomes. Do state that the reviewed source path is insufficient to certify origin-known membership and feature construction, and that the supplied archive alone cannot establish a complete tradable PIT S&P 500 strategy. This affects interpretation even when all downstream numerical checks pass.

Before a point-in-time investment claim, the producer must separate origin-known universe/feature eligibility from future scoring labels, separate training/validation label availability from test feature availability in window assessment, rebuild any affected market aggregates/features, and export all eligible test predictions even when targets are missing. See the concrete handoff and regression-test specification in [RESEARCH_METHODS_AUDIT.md](RESEARCH_METHODS_AUDIT.md). Re-exported input hashes require rerunning the primary studies and this audit. No downstream zero-fill or report wording repairs missing upstream predictions.

## Reproduce

```sh
python analysis/run_research_audit.py \
  --predictions data/evaluation/corrlib_15min_v31_predictions \
  --crsp-dir data/evaluation/shared_crsp \
  --ff-monthly data/evaluation/shared_ff/ff_factors_monthly.parquet \
  --original-dir artifacts/full_universe_lw_pca_verified_2026_12_05 \
  --strategies-dir artifacts/full_universe_three_strategies_verified_2026_12_05 \
  --producer-loss-dir data/evaluation/corrlib_15min_v31_shared \
  --out artifacts/research_audit_fresh_run \
  --pdf artifacts/research_audit_fresh_run/report.pdf
```

The numerical source of truth is the saved CSV/JSON folder, including reference/input/code/protocol hashes and explicit quality gates. The PDF reads those outputs without choosing a strategy or refitting a model. Source data, detailed results and PDFs remain local and outside Git. Only generic implementation, synthetic tests and specifications are published under the existing branch authorization.

The producer-loss folder is optional. Its tables supplement the directly rescored four-method comparisons and retain an explicit unverified-support status for aggregate-only models. A corrected complete-origin export can contain missing future labels; adapting the downstream reader must keep all eligible forecasts for ERP aggregation and investment decisions while applying a finite-label mask only to accuracy scoring. The current complete-label archive contract must not be reused by silently dropping those origin rows. Restoring previously omitted securities also requires verified realized terminal/OTC/settlement returns for them; current unexplained gaps correctly stop a held-position ledger.

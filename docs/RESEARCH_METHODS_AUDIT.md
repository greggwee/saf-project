# Research methods audit

This note distinguishes the paper's methods, the downstream evaluation's deliberate adaptations, and the remaining upstream data requirements. It is a methods specification, not a private performance-results table.

The primary paper is [Bollerslev, Li and Tang, *Forecasting and Managing Correlation Risks*](../Bollerslev.pdf), especially Section 5.2, Equation (9), Table 6 and endnotes 21–22; Section 5.3, Equations (10)–(11); and Section 5.4, Equations (12)–(15). The relevant printed pages are 13–16, with control-variable definitions in the endnotes. These pages were read and rendered for this audit.

The upstream source paths described below were checked against repository main revision `e40e7c9f76cce57270bede61662edc4be31576f4` and the evaluation branch descended from it. This identifies the audited source. It does **not** establish which exact producer revision generated the downloaded prediction archive.

## 1. What the equity-premium implementation does and how it compares with the paper

| Item | Paper | Current implementation and status |
| --- | --- | --- |
| Predictor and horizon | Average the stock-pair **forecasts** for month `t+1`, made with information through `t`; use that average to predict the next month's market excess return | Same basic one-month-ahead predictive-regression construction. The predictor is the model's correlation forecast, not the later realized correlation label |
| Equal weighting | Sum over ordered, non-diagonal stock pairs, divided by `N(N-1)` | Mean over unique unordered pairs. These are mathematically equivalent for a complete symmetric matrix; the current archived observed-pair mask makes the estimate conditional on supplied coverage |
| Value weighting | Product of stock market capitalizations, normalized over pairs; stock caps winsorized at the month's 90th percentile | Same stock-level winsorization and pair-product formula. The cutoff is computed over names present in the archive, which can differ from the complete origin membership universe |
| Return outcome | One-month excess return on the CRSP value-weighted market index | Native Fama–French `mktrf`, already an excess return in decimal units, is the broad-market proxy. Do not subtract RF from it again. Exact equality with the paper's market/RF series is not established |
| Simple regressions | Intercept plus one average-correlation predictor | Implemented separately for EW/VW and each method |
| Multiple regressions | Add eight Welch–Goyal controls: `dp`, `ep`, `bm`, `ntis`, `tbl`, `tms`, `dfy`, `svar` | Not included in the current correlation-only ERP model. These controls must not be described as implemented |
| Predictor scaling | Equation (9) and Table 6 use the raw average correlation. Upstream model-feature standardization is a separate operation | Raw correlation units are retained. No full-sample future standardization is used in the return regression |
| Descriptive sample | Table 6 covers February 2008–December 2020 | Different archive period. Full-sample HAC regression is descriptive and separate from the out-of-sample predictions |
| OOS training | Initial ten-year expanding estimation sample, 2008–2017, predicting 2018; expand annually to forecast 2019 and 2020 | Initial 60-month archive history, followed by annual coefficient refits. This preserves the annual expanding-window idea but changes the training length and calendar sample |
| Mean forecast benchmark | Prevailing historical mean | Uses only already observed target outcomes and updates monthly. Coefficients in the correlation regression remain fixed within the forecast year |
| Standard errors | Table 6 reports OLS predictive-regression t-statistics; the main paper text and table notes do not identify a HAC lag-six implementation | HAC with six monthly lags is an explicit evaluation choice. It is not verified as the paper's exact standard-error convention |
| OOS inference | The paper discusses Diebold–Mariano evidence in its online-appendix OOS exercise | The original evaluation reported MSPE and OOS R². The inference audit adds explicitly described paired-loss HAC and month-block intervals; it does not claim to reproduce an unspecified finite-sample implementation |

The forecast alignment in `saf/evaluation/premium.py` is causal conditional on the supplied predictors: row `t` predicts outcome `t+1`; fitting uses only outcomes whose target month is no later than `t`; a new coefficient fit occurs at the first test month of each year. Monthly updating of the historical-mean benchmark is intentional. Native market excess returns and RF are distinct fields with distinct uses.

Calling the current ERP exercise a **correlation-only adaptation of the paper** is accurate. Calling it an exact replication of all Table 6 and online-appendix specifications would be inaccurate.

### Additional ERP uncertainty

`saf/evaluation/erp_inference_audit.py` compares the same archived monthly forecast paths using

`d_t = (actual - benchmark forecast)^2 - (actual - Corrlib forecast)^2`.

Positive average `d_t` favors Corrlib. The module reports:

- Bartlett/Newey–West HAC uncertainty for the mean loss gain with six monthly lags, normal-approximation two-sided equal-accuracy and one-sided lower-MSPE p-values;
- Holm adjustment across the declared EW/VW benchmark-comparison family;
- paired circular month-block confidence intervals using identical monthly resamples across methods;
- raw loss gains and block intervals for every model against the prevailing mean.

The historical-mean comparison deliberately does not attach a Clark–West p-value. The correlation model refits annually while the prevailing mean updates monthly; their estimation windows differ within the year, so exact standard nested-model assumptions are not established. Raw loss intervals describe achieved forecast performance, not a regression-slope significance test. None of these calculations refits models on bootstrap histories or corrects an upstream availability screen or all previously inspected research choices.

## 2. Risk and trading applications are useful extensions, not exact paper replications

The paper holds the individual variance forecast constant across correlation methods using a HAR variance model. The evaluation instead holds a trailing daily-close sample-variance estimator and its documented short-history prior constant across methods. This isolates the correlation input **conditional on that common variance rule**. It does not reproduce the paper's HAR volatility forecasts.

Section 5.3 in the paper evaluates predetermined strategy weights using the ratio of forecast portfolio variance to subsequent realized variance, with a target ratio of one. Its strategies include long-short anomaly portfolios. The fixed momentum-basket variance diagnostic in the evaluation is a related, useful fixed-weights check, but uses a different stock basket and daily-close realized covariance. QLIKE and variance MSPE are additional diagnostic choices, not the same statistic as the paper's average risk ratio.

The paper's basic GMV solution is the unconstrained inverse-covariance allocation. It also studies a beta-neutral extension and utility gains. The implemented GMV is instead long-only with a capital-weight cap and explicit delayed trading/costs. The paper's inverse solution, beta-neutral portfolio and utility-gain calculations must not be described as implemented by the capped long-only code. A zero-beta constraint is generally not feasible for an ordinary long-only equity universe without additional instruments or shorting.

The ERP-driven index/cash strategy and the three additional stock allocation rules are economic-use extensions. Their Sharpe ratios measure the entire portfolio rule, not the statistical accuracy of an individual pair forecast. A change in stock or factor exposure can change portfolio returns even when expected returns are absent from the optimizer. Factor attribution is retrospective exposure analysis, not proof of causality or a new return-prediction signal.

## 3. Material upstream issue: forecast coverage can depend on future target availability

The checked feature-builder path first selects month-end members, but later filters the row set using next month's observed label. This is a concrete source-code issue for using a scored archive as an investable universe; it is not merely an absence of generic documentation.

| Stage | Source location | Observed behavior |
| --- | --- | --- |
| Origin membership | `data/scripts/build_features.py:114` | Starts from `members_at(seg, tau)`, an origin-date membership set |
| Future label construction | `data/scripts/build_features.py:135–139`; `saf/pairs.py:89–91` | Builds the next month's realized correlation matrix for those securities |
| Coverage requirement | `saf/realized.py:35` | Monthly pair correlations require at least 15 common kept days |
| Target-dependent pair removal | `saf/pairs.py:104–105` | Retains only pairs for which the next month's target is finite |
| Past-feature screen | `saf/model_inputs.py:112–121`; `data/scripts/build_model_inputs.py:70` | Removes rows whose origin-known feature values are incomplete. This can be a legitimate causal eligibility rule if declared separately |
| HMM aggregation universe | `data/scripts/build_model_inputs.py:73,99–102` | Derives a monthly stock set from the already target-filtered pair table and uses it for daily market/HMM aggregate inputs |
| Loader | `saf/corrlib/inputs/loader.py:77–78` | Removes NaN targets globally before creating the panel |
| Test prediction mask | `saf/corrlib/search/grid.py:95` | Correctly requests test rows with `require_y=False`, but cannot restore rows removed earlier |
| Scoring | `saf/corrlib/search/rolling.py:161–163` | Restricts scoring to observed targets, which is appropriate for a statistical loss calculation |
| Prediction export | `analysis/run_corrlib.py:94–97`; `saf/corrlib/evaluation/export.py:36–44` | Exports `runner.predictions()` on its existing index. The exporter does not reconstruct an independent origin universe |

Requiring observed labels for historical **training and validation** is normal supervised learning and is not itself future leakage. Similarly, scoring a statistical forecast only where an outcome is observed is reasonable. The problem is allowing that same future-label availability to determine **test forecast rows, investable membership, or origin feature aggregates**.

If a stock has fewer than the required number of usable sessions in the target month, every target pair involving that stock can disappear. The stock can then vanish from the scored prediction archive even though it was a member at the forecast origin. Accepting the archive's names as investment eligibility can exclude the stock before its adverse event. The source path also allows this target-based stock composition to enter the HMM's input aggregates. This threatens an interpretation of the supplied archive as an independently point-in-time investable dataset.

The HMM's probability code itself uses a hand-written forward filter, reads each origin's state at that origin's month-end, and fits the HMM parameters on its specified historical training interval (`saf/corrlib/regime/hmm.py`). This audit did not find a forward–backward smoothing leak there. The separate issue is the **input universe composition** inherited from the pair builder.

### What is and is not established

The code path demonstrates a mechanism by which future target availability can remove current-origin names. The downloaded archive's previously documented failure-month omissions are consistent with this mechanism. The exact reason for each historical omission still requires the producer's raw build logs, feature panels and source revision. Prediction parquets alone do not prove that the audited checkout produced the files.

An upstream note saying zero NaN target rows were dropped at the loader is insufficient to establish safe eligibility: an earlier target-dependent pair builder can already have removed those rows. All methods sharing the same conditional mask permits a transparent conditional comparison, but does not undo survivorship/availability selection in absolute backtest performance.

The current downstream ledger's strict return checks, terminal-return treatment, source hashes and synthetic future-invariance tests remain valuable. They do not recreate unexported stock forecasts or certify the upstream origin information set. The reports should retain the conditional-archive status until the upstream issue is resolved.

## 4. Minimal producer handoff to make an origin-certified export

1. Export an independent `origin_universe` table with `asof_month, stock, eligibility, reason, source_time` from membership and information known by the origin. Keep the intended membership list even where a model cannot forecast a stock.
2. Construct the origin feature/pair panel independently of `target_RC_next`. Preserve future targets as nullable labels; do not filter origin row identities using target finiteness.
3. Define any feature-history eligibility rule using only origin-known data. For missing origin features or disconnected matrix cells, choose and identify a causal model/fallback policy before evaluating outcomes. Label hybrid forecasts explicitly instead of calling imputed values the original model's predictions.
4. Build market/HMM aggregate features from an independent origin-known stock universe. Do not derive that universe from target-filtered pair rows. Preserve the source and availability convention for each aggregate.
5. Keep finite-label masks in past training/validation and retrospective scoring. Use the full origin-eligible test row set for prediction regardless of whether its later target is missing. The existing `require_y=False` prediction interface and nullable export target are useful building blocks.
6. Export forecasts and nullable realized labels separately, or export both with a distinct `has_target` scoring flag. Include all model/benchmark forecasts and a manifest linking origin-universe, source revision, training end, feature timestamps, target interval and fallback counts.
7. Rebuild/re-export affected forecasts and rerun the evaluation on that origin-certified archive. A downstream fill cannot recover a stock that had no supplied Corrlib forecasts. Changing only the evaluator cannot certify the missing forecasts.

Required producer regression tests should show that, with origin features and membership fixed, deleting or changing **future** returns/labels cannot change forecast-row IDs, origin market/HMM input aggregates, fitted past-only transforms, or portfolio targets. Test a mid-target-month halt/delisting, a new listing, an incomplete target pair, an entirely missing future target month, and a valid origin with unknown future outcomes. Changing target availability may change scoring counts only.

### Window usability and unknown target months also need a deliberate change

An optional unfiltered pair-table flag and removal of the loader's global target drop would not, by themselves, complete an origin-safe forecast path:

- `Panel` can hold missing targets, and its training/validation row masks can require finite labels while test prediction masks use `require_y=False`. Origin feature and split-variable arrays must still satisfy their declared finite-input policy.
- `assess_windows` in `saf/corrlib/inputs/windows.py` currently builds one availability count from a `has_y` mask for all blocks. The loader currently passes an all-true mask after dropping missing labels. A new path must count finite past labels for training/validation, while counting origin-eligible feature rows independently for prediction. Simply marking all retained rows as labeled can falsely declare a poorly labeled training window usable; requiring test labels would again prevent genuine forecasts.
- Label intervals used for purging must be obtainable from the exchange calendar without waiting for future returns. Known/planned session boundaries for an unobserved test target are distinct from proof that its eventual label exists. Missing future data must not prevent a valid origin forecast.
- The existing complete six-month test-block convention is suitable for retrospective archive evaluation. A true current-origin forecast interface may need to operate within a partially available latest test block using the already fitted model, without demanding later origin features or labels. This requires an explicit production forecast/window contract rather than silently changing backtest coverage rules.
- `runner.predictions()` and its exporter can carry the full forecast index with nullable labels; the scoring mask can remain separate. Rebuilding rows alone does not fix HMM inputs derived from a target-selected universe or recreate already missing predictors from an archived forecast matrix.

Accordingly, this audit recommends a producer handoff and independent release contract before claiming an origin-certified archive. Synthetic end-to-end tests can validate the new code path without private data, but repairing the existing historical archive requires the original origin features/daily blocks, independent universes, model artifacts and a rebuild/re-export. Changes in HMM aggregate histories or other fitted inputs may require refitting; re-exporting the same already-filtered rows is insufficient.

## 5. Useful additions with currently available inputs

- Add a prior-month realized **intraday** correlation persistence benchmark from the archive's earlier target labels, with explicit causal fallback for new or previously missing pairs. This better matches the target's measurement frequency than daily-close shrinkage/PCA. It remains conditional on the archive and assumes the origin month's realized intraday measure is available before the next-session execution.
- Add paired ERP loss inference using the archived out-of-sample predictions. Preserve the existing annual fit schedule, all weightings and every benchmark; do not use significance to select a favorable specification.
- Report fixed-basket forecast/realized variance ratios in addition to QLIKE. An average ratio close to one measures calibration; positive/negative errors can cancel, so retain loss and uncertainty measures as well.
- Retain the common variance estimator for clean comparisons. A separate common HAR variance model would be closer to the paper, but requires enough archived stock-level realized variance histories; daily-close sample variances should not be silently relabeled HAR.
- If a paper-control robustness exercise is desired, obtain the eight actual control series with a documented information/release convention. A sum of squared origin-month `sprtrn` daily returns can be labeled a **svar-like** available-data diagnostic, not an exact reproduction of the paper's Welch–Goyal input vintage. Do not substitute FF size/value factors for macro controls.

Further computational checks and honest disclosure can make this work reproducible and defensible. They cannot warrant a claim of “100% correct” data timing or universal investment superiority while the source universe and historical information set remain unresolved.

## 6. Implemented repair and the remaining historical rerun

The source findings above describe the cited **pre-repair revision**. The repair branch changes the default pipeline; it does not retroactively change any downloaded prediction archive or its saved performance tables.

### Plain-language explanation

At the end of January, a forecast may use January information. It cannot decide whether to include a stock using whether that stock will have enough observations in February. A future halt or delisting can make a February correlation impossible to measure. The forecast must still be made for an origin-eligible pair; only its later accuracy score is unavailable. A legitimate missing-feature rule based on January history is a different rule and remains separately documented.

### What the code now does

- `saf.pairs.pair_table` retains every unordered origin-member pair, even when its future target is missing. Pair weights and identities do not depend on the target.
- Feature builders export independent origin membership/capitalization snapshots and a completion record with source/output hashes. The model-input builder rejects legacy filtered pair tables, missing snapshots and partial/stale builds. Its per-pair and per-stock eligibility reports identify incomplete **origin** features, split variables or capitalizations; a missing future target is never a reason to exclude a forecast row.
- Daily market/HMM aggregates use an independent previous-month-end membership/capitalization snapshot. They do not recover membership from scored pairs or substitute a later snapshot. Planned NYSE intervals support purging without requiring an observed future target month.
- The Corrlib loader keeps nullable targets. Training and validation require observed historical labels; test prediction uses origin-feature rows independently of their eventual label. Saved split usability is recomputed from actual labeled training/validation rows and test feature coverage. Full historical test-origin blocks are supported; partial latest live blocks are explicitly unsupported.
- Prediction exports keep the complete eligible forecast index and an explicit `has_target` scoring flag. Finite observed labels are validated. Training/evaluation guards bind saved fits to the frozen input and model-source hashes; old untracked or stale fitted windows must be refitted, not relabeled by re-exporting them.
- The full-universe evaluator retains all supplied valid forecasts for ERP averages and tradable portfolio targets. Only correlation-loss scoring applies the finite-label mask. It records forecast/label coverage separately, leaves wholly unscored months explicit, and does not compress missing-month gaps into a supposedly consecutive bootstrap history. A hindsight correlation oracle is unavailable when its required future correlations are unknown; tradable methods do not acquire fabricated targets.

These are code-level guarantees tested with synthetic missing-label, halt/new-listing, entire-unknown-month and future-mutation cases. They do not certify every source characteristic's release lag, the exact historical producer configuration, or missing realized settlement returns.

### Rebuild from the shared intermediate data

`saf.origin_rebuild` and its thin CLI reuse the team's existing `daily/YYYY-MM.npz` and full `chars_YYYY-MM.parquet` files. They independently reconcile characteristics against committed origin-date membership, regenerate the complete pair feature rows, preserve nullable targets, and write new completion/provenance files. Original source files remain unchanged. A missing entire future block is permitted; missing or truncated required **past/origin** blocks stop the build.

Use fresh directories and supply the preceding month's stock snapshot as well as every requested origin's snapshot:

```sh
python data/scripts/rebuild_origin_features.py \
  --features /path/to/shared/features \
  --out data/features_origin_safe \
  --start 2009-12 --end 2026-05

python data/scripts/build_model_inputs.py \
  --features data/features_origin_safe \
  --daily-dir /path/to/shared/features/daily \
  --out data/model_inputs_origin_safe \
  --start 2009-12 --end 2026-05

python analysis/run_corrlib.py windows --inputs data/model_inputs_origin_safe
```

Next recover and retain the **original producer's** search configuration, seeds and fitting/refit protocol, then fit into a new results directory and export the predictions. The convenience CLI's `fast`, `default` and `smoke` grids must not be assumed equivalent to an independently produced archive. A smoke fit proves that code runs; it does not replace the research model. Changing an input vintage intentionally invalidates the conservative saved-fit fingerprint guard.

Finally rerun the four-section evaluation, added stock strategies and robustness audit against the corrected forecasts and common realized return data. Verify restored members' daily and terminal/OTC/settlement returns first; never invent a zero return, a total loss or a pre-failure liquidation to make the ledger run. Raw HAR/BLT pair predictions and coverage are still needed for definitive same-pair comparisons with those models.

Until those stages are completed, existing numerical results remain **conditional on the old archive**, and a code repair or feature-only pilot must not be described as a completed corrected historical backtest.

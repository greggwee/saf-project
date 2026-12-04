# Decisions (corrlib v3)

Choices made where `SPEC.md` (v3) was silent, ambiguous or in tension with the
feature-side contract (`docs/features_spec.md` on corrforecast's
`feature-spec-model-interface` branch). Each is the simplest option that keeps
the spec's MUST rules; spec gaps are marked **gap**.

## Environment and layout

1. **Python 3.12, not 3.14.** hmmlearn 0.3.3 has no Windows wheel for 3.14 and
   building it needs a C++ compiler, which the build machine lacks. Built and
   tested on Python 3.12.6 with numpy 2.5.5, pandas 3.1.2, scipy 1.18.1,
   scikit-learn 1.9.1, hmmlearn 0.3.3, lightgbm 4.7.0, statsmodels 0.15.0,
   pyarrow 26.0.1. Nothing in the code is 3.12-specific; `requires-python` is `>=3.12`.
2. **Layout.** `corrlib.zip` is unpacked into `corrlib_project/` and removed, and
   the v1 `SPEC.md` (repo root and zip) is replaced by spec v3 in
   `corrlib_project/SPEC.md`, so code and spec live together. On `main` the package
   moved into the shared library as `saf.corrlib` (repo_guidelines.md: reusable logic lives in
   `saf/`), its tests to `tests/corrlib/` and this file, the spec and the README to `docs/corrlib/`.
3. **v1 models.** `PooledLinear`, `SplineVC`, `HybridModel` (and the v1 modules they
   need) live in `corrlib.legacy` on v1's daily `Inputs` API. They are tested
   (`tests/test_legacy.py`) but not part of `SearchSpace`.
4. **corrforecast parity tests** import corrforecast read-only from a checkout
   (`$CORRFORECAST_SRC`, `<repo>/src`, or `../saf-project-feature/src`) and skip if
   none is found. corrlib itself never imports corrforecast: `names.ALL_FEATURES`,
   `value_weights`, `r2_oos` and the cross-stock DM are copied, and tests check
   they agree.

## Inputs, windows, purge

5. **Usable windows and the purge (gap).** features_spec §5.5 counts `n_months`
   after the purge and requires full (12/6-month) validation and test blocks. Read
   literally, any `embargo_months > 0` or any label overlapping the next month
   purges one validation month in every window and makes every window unusable.
   corrlib keeps `n_months` as the post-purge count (never recounted) but judges
   validation/test fullness on availability: purged months are added back
   (`usability_reasons`). Train still needs `n_months >= min_train_months`
   after the purge. To raise with the feature side.
6. **Rows with a NaN target** are dropped by the loader, as `load_pairs` does; the
   number of such rows in usable test blocks is reported (`panel.meta`).
   Forecasting never selects rows by their label (test rows use `require_y=False`).
7. **"windows equal `make_splits`" (gap).** corrforecast's month-based
   `make_splits` (§5.2) is not implemented yet. `inputs.make_windows` implements
   §5.2; the loader test checks the windows round-trip through `splits.json` and
   equal `make_windows`; the team-data test checks 23 windows and their dates.
8. **Without `labels.parquet`** (synthetic panels) label intervals are the first and
   last trading day of each calendar month of `M` (`calendar_labels`), the rule
   corrforecast uses to write the file.
9. **Inner folds** use `TimeSeriesSplit(n_splits=4)` on the purged train target
   months (fewer splits if a fold would hold < 3 months). Ordering is checked
   before and after the purge, so a shuffled splitter fails with a clear error.

## Regime (HMM)

The regime follows the simplified spec (two states on raw daily ρ̄ = `rc_ew`, one fit per
window, month state on the last trading day). An earlier commit on this branch built the
first v3 design (S up to 4, three inputs, restarts, month mix); it was reworked in place.

10. **One fit** with `GaussianHMM(2, "diag", n_iter=200, tol=1e-4, random_state=0)` on the
    finite ρ̄ of the train days; states relabelled so μ_0 < μ_1. Missing ρ̄ days are left
    out of the fit and get the prediction step in the filter.
11. **Filter start.** π₁ ∝ startprob ∘ b(ρ̄₁), hmmlearn's convention, so the filter equals
    hmmlearn's forward variables exactly (test tolerance 1e-10).
12. **d(t)** is the last trading day of month t present in `M`. A tie
    (π_{d(t)}(1) = 0.5) goes to calm, as argmax does.
13. **12-month fallback.** If either state has fewer than 12 train months, the window's
    `regime="hmm2"` configurations run as `regime="off"` (identical forecasts); the
    search table marks them "ok (hmm2 fell back to off)", the selection rule then picks
    `off` (simpler, same R²_rel), and the report lists the window in `regimes` and
    `notes`. Inner-fold HMMs are refitted per fold and used as fitted (no fallback check:
    they cover as few as 12 months).
14. **Refits** agree to ~1e-14 (threaded BLAS), so "identical" in tests means within 1e-9.
15. **The BIC** reported counts 7 free parameters (the 6 of the spec plus the start
    probability); it is never used for selection.
16. **Time clusters are hard only**, as in the spec; soft memberships, the month mix,
    more states and inputs are further work.

16a. **Configurable HMM inputs.** `regime` is "off", "hmm2" (ρ̄ alone, unchanged) or
    "hmm2:<set>", with <set> a key of `regime/inputs.py:INPUT_SETS` (A rc_ew; B +rv_ew; C
    rc_ew, rc_vw, rc_disp; D rc_ew, rc_disp, rv_ew; Dd = D + dvix_5; E all four market columns;
    F rc_ew, pc2_5_share, mkt_vol_21; Fd = F + dvix_5; G = F + rho_res_63) or columns joined by
    "+". One column is fitted as in 10 (raw, diagonal). Several columns are Fisher-transformed
    (correlation-type ones), standardised on the fitting days only, and fitted with full
    covariance; the first column orders the states, so a set starts with a column that rises in
    stress. Filter, month states, the 12-month fallback and the inner-fold refits are unchanged.
    The extra columns come from `features/regime_daily.parquet` (`saf.regime_features`), which the
    loader joins onto `M` without overwriting `market_daily` columns; a missing column raises a
    KeyError naming it. Stage 1 compares every regime of `SearchSpace.regime` on validation R²
    (`analysis/run_corrlib.py --hmm-inputs A,D,Fd`); the best non-fallback HMM regime is the one
    switched "on" in the ablation permutations. BIC counts 2k means + 2 covariances + 3.

## Leg 2

17. **Split variables.** For every `<c>_i`, `<c>_j` pair of Z (beta, size, bm,
    rev, mom, cap_rank) corrlib builds |a_i − a_j| and a_i·a_j, plus
    `same_sector`. Sector codes (categorical) and raw caps (cap_rank covers size)
    are not split on. Thresholds: 32 quantile edges per variable.
18. **Tree growth and pruning.** Splits are chosen by the in-sample reduction of the
    leaves' ridge loss on the Fisher-z target (ridge α = 1e-3 per row, intercept
    unpenalised), best-first up to `max_leaves`; then bottom-up pruning removes
    every split whose children do not lower the inner-fold check loss (relative
    gain 1e-4). Inner-fold rows carry the state weights of the HMM refitted on that
    fold. Minimum leaf size is checked per side (distinct pairs and months), not
    as 2 × minimum at the parent.
19. **Solver (gap: spec names L-BFGS + FISTA).** The penalized NLS uses proximal
    Gauss–Newton (Levenberg–Marquardt damping) with FISTA for the L1 subproblem.
    The cross-leaf variance penalty is an exact quadratic, so a Newton-type step
    handles a large λ_var that would stall L-BFGS; with the identity link and no
    L1 one step is the closed form. λ_var = ∞ is the exact pooled fit. KKT
    residuals at convergence are ~1e-11.
20. **Normalisation.** The data loss is (1/(2N)) Σ w r² over the state's rows, so
    (λ, ρ) mean what they mean in sklearn's `ElasticNet` (tested equal).
21. **Per-leaf tuning** is one coordinate pass over leaves on the inner folds,
    over the same (λ, ρ) grid (λ = 0 once), accepting a change only if the inner
    check loss falls (so never worse than the shared values). Candidate fits
    warm-start from the same fold's shared-penalty solution (same window and
    data). Budget: `per_leaf_budget_frac` (20%) of the window's Leg 2 search
    time so far, shared by all per-leaf fits of the window; when it runs out,
    the remaining leaves keep the shared (λ, ρ) and the fit is labelled
    `partial` or `fallback`.
22. **Per-leaf tuning stayed in the default grid** (`per_leaf=(True, False)`): the
    whole test suite runs well inside 5 minutes with it. In the example run most
    per-leaf fits of the final permutation stage hit the budget and fell back,
    which is the specified behaviour; per-leaf configurations are selected only
    when they beat the shared ones by more than one standard error.
23. **Pair subsampling** (Leg 2 NLS and Leg 1) is stratified by leaf; the tree's
    split search uses all rows (sufficient statistics).

## Leg 1

24. **Features** are X plus the split variables. GBT early stopping uses the
    window's last 12 train target months (rows of the state), with fitting months
    purged against them; with too few rows it falls back to 200 trees. LightGBM
    runs single-threaded so repeated fits are identical.
25. **Both legs on** = equal-weight average of the two forecasts (the spec does
    not say how the legs combine).

## Significance

26. **Leaf-equality reference distribution (gap).** With T = 12 validation months
    the mandated Bartlett bandwidth is 2, and the Driscoll–Kraay variance is
    then too small for F(q, T − 1): on null data with a forced split it rejected
    31–35% at the 5% level. corrlib keeps the mandated HAC and uses Sun's (2014)
    fixed-b F approximation for the Bartlett kernel,
    (ν − q + 1)/ν · W/q ~ F(q, ν − q + 1) with ν = 3T / (2(L + 1)) (ν = 6 at
    T = 12): size 6.7% in 150 replications. The F(q, T − 1) p-value is still
    reported (`p_value_F_T1`). The Wald test uses the intercept plus the
    train-support features with the largest |θ̄|, with q ≤ (T − 1)/3, because the
    Driscoll–Kraay covariance has rank at most T. States with fewer than 6
    validation months are skipped.
27. **Coefficient t-tests keep t(T − 1)** as specified: empirical size is about 10%
    at the 5% level in the simulation (the acceptance test passes); the fixed-b
    t(ν) would give about 7%. Worth revisiting.
28. **Diebold–Mariano** with an identically zero differential returns p = 1.
    HLN factor with horizon h = 1: √((T − 1)/T).
29. **Clark–West** uses the same HAC, HLN factor and t(T − 1); with identical
    forecasts it equals Diebold–Mariano of big against small (tested).

## Search and selection

30. **Selection.** Candidates are every configuration evaluated in the window.
    The 1-SE band is in R²_rel units: T · se(mean monthly loss differential vs the
    best) / Σ_t loss_HAR. "Simplest" = fewest relevant components on (var and
    per-leaf count only with a tree, Leg 2 parts only with Leg 2 on); ties go to
    the higher R²_rel.
31. **Stages.** Stage 1 uses Leg 2 with `max_leaves=1`, λ = 1e-2, ρ = 0.5, tanh.
    In stage 2.2 the penalty grid (λ_var × λ × ρ × link) is sampled at random when
    it exceeds `max_configs_per_stage` (60 by default). The final stage evaluates
    every on/off permutation with each "on" component at its tuned value (if the
    tuned value is "off", the best non-off value from the stages is used).
32. **Ablation pairs.** For each component, the best configuration with it on that
    can be switched off, and the same configuration with it off. The pooled
    Clark–West uses both configurations' forecasts on the concatenated test months
    (reporting only; selection never sees test months).
33. **Benchmarks.** HAR, persistence (`RC_m`) and the sector-pair block constant are
    computed by corrlib. The single-index model is omitted (it needs stock and
    market returns, which corrlib does not read). corrforecast's SHAR, SHAR-F and
    LASSO forecasts can be joined through `evaluate(external=...)`.
34. **Sub-periods** default to corrforecast's BLT list plus 2021–2026.

## Further work

- The spec's regime further work: forecasted month mix, soft memberships, more states or
  inputs, expanding-window fit, hysteresis.
- Data-snooping-robust comparison across the search (SPA, Model Confidence Set).
- A tuned weight for combining the two legs.
- The fixed-b t for coefficient tests (see 27).

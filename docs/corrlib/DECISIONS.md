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

16a. **Configurable HMM inputs.** `regime` is "off", "hmmK" (ρ̄ alone, unchanged) or
    "hmmK:<set>", with <set> a key of `regime/inputs.py:INPUT_SETS` (A rc_ew; B +rv_ew; C
    rc_ew, rc_vw, rc_disp; D rc_ew, rc_disp, rv_ew; Dd = D + dvix_5; E all four market columns;
    F rc_ew, pc2_5_share, mkt_vol_21; Fd = F + dvix_5; G = F + rho_res_63) or columns joined by
    "+". One column is fitted as in 10 (raw, diagonal). Several columns are Fisher-transformed
    (correlation-type ones), standardised on the fitting days only, and fitted with full
    covariance; the first column orders the states, so a set starts with a column that rises in
    stress. Filter, month states, the 12-month fallback (K -> K − 1 with the same input set, down
    to "off") and the inner-fold refits are unchanged. The extra columns come from
    `features/regime_daily.parquet` (`saf.regime_features`), which the loader joins onto `M`
    without overwriting `market_daily` columns; a missing column raises a KeyError naming it.
    Stage 1 compares every regime of `SearchSpace.regime` on validation R²; `analysis/run_corrlib.py
    --hmm-inputs A,D,Fd` expands each K of the space over the sets (`inputs.expand_regimes`). The
    best HMM regime that kept its K is the one switched "on" in the ablation. BIC counts
    K(k + covariance terms) + K(K − 1) + (K − 1) parameters.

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

## v3.1 changes (Dec 2, 2026)

Requested on the draft report: K states tuned on validation, a ranges review with random search
for the fast run, a model tree on the feature space, the PSD constraint inside training, and
self-explanatory result tables. Items 13, 15, 16, 17 and 31 above are superseded where they
conflict.

35. **K is a hyperparameter.** `regime ∈ {off, hmm2, hmm3, hmm4}` (K = 1, 2, 3, 4) is chosen on
    validation in stage 1, like every other value; states are ordered by mean (0 = calmest,
    K − 1 = most stressed) and `p_stress` is the probability of state K − 1. The selection rule
    counts each state beyond two as one more component, so a larger K must beat a smaller one by
    more than one standard error. BIC counts 2K + K(K − 1) + (K − 1) parameters (reported only).
36. **Fallback one state at a time.** If a state of `hmmK` has fewer than 12 train months, the
    window refits with K − 1 states (down to `off`); the search table marks such configurations
    "ok (hmmK fell back to hmmJ)", and the regime summary lists the chain ("hmm4 -> hmm3: …").
    Inner folds use the effective K. Regime input stays ρ̄ = `rc_ew` only; other inputs
    (dispersion, realised volatility) remain further work.
37. **Model tree on the feature space.** Leg 2's tree splits on the 25 raw features x (thresholds
    in feature units, 32 quantile edges each), not on the pair characteristics: the local models
    differ where the correlation dynamics differ (e.g. low vs high recent correlation), and the
    leaf of a pair can change from month to month. `split_on="characteristics"` keeps the v3
    behaviour (not searched). Leg 1 still uses (x, z). Because feature splits are time-varying,
    a leaf also needs `min_leaf_pairs × 12` rows, besides `min_leaf_pairs` distinct pairs and 12
    distinct months. The planted synthetic split is now FRC_m ≥ 0.3. The leaf-equality size test
    uses 120 seeds (size 7.5%): a forced feature split can isolate a small leaf, and 40 seeds
    was too noisy for the 10% bound.
38. **PSD constraint in training (augmented Lagrangian).** `psd=True` adds the constraint
    Ŷ_t(θ) ⪰ εI on every training month of the state to the Leg 2 objective, next to the
    variance and elastic-net penalties: L_μ(θ, Λ) = loss + P(λ; θ) +
    (1/S) Σ_t (‖Π₊(Λ_t − μ(Ŷ_t − εI))‖²_F − ‖Λ_t‖²_F)/(2μ), with multipliers Λ_t ⪰ 0 updated as
    Λ_t ← Π₊(Λ_t − μ(Ŷ_t − εI)) (`penalty/psd.py`). With the identity link the problem is convex
    (Ŷ_t is affine in θ and dist² to the PSD cone is convex). Details:
    - The unconstrained fit is computed first; if it is already PSD it is returned unchanged
      (complementary slackness), so `psd=True` costs one eigen-decomposition per month then.
    - Matrices use at most 150 stocks per month (seeded subset): constraining principal
      submatrices is a relaxation, and it keeps each eigen-decomposition ≈ 150³. Missing pairs
      get the month's mean prediction, held fixed in the derivatives.
    - Curvature: generalised Gauss–Newton along the positive eigenvectors of Λ − μ(Ŷ − εI)
      (at most 20 per month). Outer loop: up to 10 rounds, μ × 10 when the violation did not
      shrink by 4×, tolerance 1e-4 on max_t(ε − λ_min); inner rounds take ≤ 25 Gauss–Newton steps
      from the previous θ. The L1 subproblem under the PSD term is solved by Jacobi-preconditioned
      FISTA to 1e-8 (exact 1e-13 without it); steps are accepted only if the true objective falls.
    - PSD fits never warm-start across windows (`convex` is False with `psd=True`), and per-leaf
      penalty tuning and tree pruning ignore the constraint (they score unconstrained fits).
    - The constraint holds on the training months only. Forecasts are still clipped and projected
      to the nearest correlation matrix (Higham) on validation and test, as before.
    - `psd` is a component: off in every grid, ablated like the others.
39. **Hyperparameter ranges (reviewed on the first full run, `fast`, 23 windows).** Findings and
    changes:
    - λ (elastic net): only 0, 1e-3 and 1e-2 were ever selected; with standardised features and
      the per-row loss, λ ≥ 0.1 zeroes every slope (the lasso threshold exceeds every |∂loss/∂θ|),
      so 1, 10 and 100 were null values in disguise. New range 1e-5 … 1e-1 (grid: decades).
    - λ_var: never kept (0/23 windows, Clark–West p = 0.95), but it only acts with a tree, which
      was kept in 2/23 windows under the old characteristics split. Values below ~1e-2 are
      numerically null (penalty curvature 2λ_var/L against data curvature ≈ 1 per standardised
      feature), so 1e-3 is dropped; range 1e-2 … 1e2.
    - HMM: two states were kept in 3/23 windows and cost 2.4 pp of validation R² on average, which
      motivates tuning K rather than dropping the HMM.
    - Leg 1 (kept 39%) and the net (35%) are the components that matter; the GBT grid widens to
      63 leaves and 5,000 min child rows (1M training rows per window make 500 tiny), RF min leaf
      to 1,000. Per-leaf tuning was never searched in `fast`; it is now.
    - Stage-1 mid-range penalty: λ = 1e-3 (was 1e-2, at the edge of what was ever useful).
    The relevance of every value is now reported each run (`hyperparameters.csv`, item 41).
40. **Two search modes over one space.** `default` = grid (`mode="grid"`): every grid point of
    each stage (no random subsampling, `max_configs_per_stage=None`) and every on/off
    permutation of the components (the spec's full ablation). `fast` = random search
    (`mode="random"`, `fast_space()`): per window, 6 Leg 1 draws (kind, learning rate
    log-uniform 0.02–0.2, leaves 7–127, min child rows 200–20,000; or RF min leaf 20–5,000,
    feature fraction 0.2–0.8), 5 tree draws (leaves from {2, 4, 8, 16}, min pairs log-uniform
    500–10,000) plus the one-leaf tree, and 12 penalty draws (λ log-uniform 1e-5–1e-1 and λ_var
    1e-2–1e2, each null with probability 0.2, ρ uniform, link, PSD) plus the all-null penalty;
    then a one-at-a-time ablation (the best Leg 2, the best Leg 1, both averaged, each with and
    without the HMM, each with every component switched off in turn). Draws are seeded by
    (seed, window, stage), so a window's search never depends on another window. A BLT-style
    pooled lasso (no regime, one leaf, identity, ρ = 1) is evaluated over the λ grid in both modes.
41. **Reports for the tables.** Besides the selected model, each window forecasts the test block
    with the best validated configuration of five restricted families (`rolling.FAMILIES`):
    BLT lasso, Leg 2 without regimes, Leg 1 without regimes, HMM + Leg 1, HMM + Leg 2; they are
    rows of `oos.csv`, scored like the selected model (they were chosen on validation only).
    `oos.csv` adds one-sided normal p-values for BLT's cross-stock DM. `hyperparameters.csv`
    gives, per hyperparameter value, the windows where it was evaluated, the mean best
    validation R² with that value, its gap to the window's best and the share of windows that
    selected it (scale parameters binned by half-decade). Every LaTeX table written by
    `analysis/make_tables.py` ends with notes that define each column and row
    (`saf/report.py`), so it reads without the text.

42. **Leg 2 grid (`leg2` space, coordinate search).** Leg 1 is switched off for this search: on
    v3.1 it won few windows and doubles the search time; Leg 2 is the model we want to read.
    Fixed: tanh link (identity is kept only as the BLT lasso benchmark, which is reported but not
    selectable outside the space), PSD constraint on, `min_leaf_pairs = 500` and `max_leaves =
    100` (a ceiling; the penalized split search and the inner-fold path pick the size), and
    `max_train_pairs = 60,000` (was 20,000: 100 leaves × 500 pairs need 50,000). Searched: HMM
    on/off, tree on/off (off also drops λ_var and per-leaf tuning), per-leaf tuning on/off, and
    25-value grids for λ_var (0, 1e-2 … 1e2) and λ (0, 1e-5 … 1e-1). The ρ grid is 0, 0.04, …, 1,
    i.e. 26 values (the brief asked for 25 values with a 0.04 step; the step was kept). The joint
    grid (~15,000 settings) is too large, so the search is staged: HMM, tree, then coordinate
    sweeps of λ_var, λ, ρ (two passes), then per-leaf, then a one-at-a-time ablation of the five
    searched components; "leg1", "link", "psd" and "leg2" are not components of this space, so
    they are neither ablated nor counted by the simplest-model rule (`SearchSpace.components`).
    Coordinate search can miss interactions between penalties; the second pass limits that.
43. **Penalized splits.** Before this, λ_var was not in the tree's split criterion (ridge on
    Fisher-z with penalty `split_alpha·n`); it only acted in the leaf fit. With
    `penalized_splits=True` the split gain is the penalized local objective of the final fit
    (SPEC grouping/): the variance term is the squared Frobenius norm of the centred leaf
    coefficients, with the size-weighted centre and an unweighted sum over leaves, on the
    standardised design. The ridge part uses N·λ with N the state's total weight (the old search
    used the node's own n). Approximations: the other leaves and the centre are frozen while one
    leaf is split; IRLS surrogate for tanh; the shortlist of 5 for ρ > 0; the penalties are those
    of the configuration that first grows the tree for its regime (in the `leg2` search: λ = 1e-3,
    ρ = 0.5, λ_var = 1), and the partition is reused while λ_var, λ, ρ are swept. That circularity
    is deliberate: regrowing a 100-leaf tree for each of ~150 penalty settings is too slow, and the
    spec tunes the tree before the penalties. The size is chosen on the nested path T₁ ⊂ … ⊂ T_max
    by the inner-fold loss of the shared-penalty fit (fewest leaves within `cv_tol`); a leaf with
    no fitting rows in an early fold is predicted by the size-weighted centre. The default
    (`penalized_splits=False`) is unchanged and reproduces the previous trees exactly.

44. **LW-shrinkage benchmark.** HAR is a regression; a forecaster's natural non-regression
    benchmark is a shrunk sample correlation matrix. We use Ledoit–Wolf's constant-correlation
    target (the month's mean pair correlation) but tune the window k and the intensity δ on the
    validation year with our own loss, instead of LW's analytic δ (which minimises a different,
    covariance-scale loss). The sample correlations are the realized correlations of the last k
    sessions (15-min plus overnight returns, `saf.sample_corr`), consistent with the features and
    the target; k = 1, 5, 21 come free from RC_d/w/m and longer windows from the optional
    `sample_corr` build. Tuning uses unprojected forecasts (a convex combination of a correlation
    matrix and a constant-correlation matrix is already one); the reported forecasts are projected.
    The BLT lasso replication (`blt_lasso` family, item 41) is evaluated in every search space,
    including `leg2`, so the selected model, BLT and LW are compared on the same test rows.
45. **Tree size diagnostics and a 500-leaf ceiling.** On the first real `leg2` window the 100-leaf
    penalized tree scored exactly like one leaf. Every grown tree now logs, per state, its grown
    size, the size kept on the inner-fold path, the best path size and the path losses
    (`trees.csv`; `leaves` per configuration in `selection` tables). The `leg2` space adds a 500-leaf
    ceiling next to 100 to see whether larger trees help; scoring all 500 subtree sizes would be
    too slow, so the path scores every size up to 30 and 30 log-spaced sizes beyond
    (`max_path_evals = 60`), and k* is the fewest leaves within `cv_tol` among the sizes scored.

46. **Denoised features as a Leg 2 feature set.** The team's denoising runs on Drive cover only the
    244-stock balanced panel and store daily correlations, not the point-in-time universe; the
    point-in-time runs (`feature/denoising-pit`) were not available. The 15-minute BMN estimator
    is short (plain sums, rᵀr pilot, Bai–Ng K), so it is ported to `saf/denoise.py` and run on the
    daily return blocks already built for the raw features: same returns, same point-in-time
    universe, no download. Parity with the pipeline's `bmn_factor` is tested on synthetic days.
    Daily matrices are stored per month on that month's stocks (~4.6 GB) instead of one
    union-universe store (~30 GB). The denoised set replaces Leg 2's features only: the target,
    HAR, LW and Leg 1 stay raw, so R² is comparable, and the switch is a searched, ablated
    component. QMLE is not used (noise not identified at 15 minutes, not PSD).
47. **A λ_var grid for the CART growth.** Item 43 grew the tree once per regime at λ_var = 1. On
    the first real `leg2` window that tree never split (1 leaf at 100 and 500 leaves, both
    states): on standardised features the variance penalty's curvature 2Nλ_var/L′ is as large as
    the data's, so every child is pulled back to θ̄ and no gain clears `min_rel_gain`. The λ_var of
    the split search is now a hyperparameter of its own (`Config.split_lam_var`; the leaf fit
    keeps `lam_var`, swept afterwards on the fixed tree), searched in step 2 over
    {0, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1}. Scale: in a leaf with n_l ≈ N/L′ rows of standardised
    features the data curvature is A ≈ N/L′, against the penalty's μ = 2Nλ_var/L′, so the pull
    toward θ̄ is about μ/A ≈ 2λ_var. λ_var = 1 or 10 (a first grid) only blocks splits; below about
    1e-3 (a pull under 0.2%) the growth is the same as at 0; the grid therefore covers pulls from
    0.2% to 20%, in half-decade steps. It is coarse because each value grows a tree (about 40–50 s
    per tree and state on the real panel, so ~10–15 min per window with the 100- and 500-leaf
    ceilings). λ_var = 0 is plain penalized CART (no coupling during growth), the reference that
    shows whether any split helps. The size scorer uses the same growth λ_var.

48. **Let the penalized tree grow.** With the inner-fold path choosing the size, the growth
    threshold `min_rel_gain` (a split must gain that share of its node's loss) only needs to
    stop numerical noise. At the old 1e-4, real window-0 trees stopped at 1–12 leaves even at
    growth λ_var = 0, so the path never saw larger trees. The `leg2` space sets it to 1e-7
    (`SearchSpace.min_rel_gain`; the other spaces keep 1e-4). Growing to 100–500 leaves with
    λ_var > 0 would re-score every leaf after every split (L² node evaluations), so a full
    re-scoring now happens only when L has grown by 10% (`refresh_growth = 1.1`), the two new
    children being scored at every split: L log L evaluations. Between full re-scorings the
    other leaves' gains use a centre θ̄ and L′ that are slightly stale, another block-coordinate
    approximation that the final joint refit corrects. With λ_var = 0 nothing is stale and the
    schedule changes nothing (a test).

49. **Grow the tree without the elastic net.** After item 48 the real trees still stopped at
    1–3 leaves. The penalty sums the elastic net over leaves, so in the split gain every new leaf
    pays a full N·λ‖β‖² (λ = 1e-3 during growth): on the real panel about 0.2% of a node's loss,
    more than most splits gain. That is the objective's logic for a fixed tree, but it turns the
    per-leaf net into a complexity cost during growth, where the inner-fold path already chooses
    the size. The `leg2` space therefore grows at λ = 0 (`SearchSpace.split_lam`), keeps the
    λ_var grid for the coupling, and tunes λ and ρ on the fixed tree in step 3 (the size scorer
    still refits the leaves with the leaf λ). On the synthetic panel growth at λ = 0.01 stops at
    4 and 1 leaves per state, at λ = 0 it reaches 15 and 25 (a test).
    Runs: `modal run --detach` lost the 23-window fit when the local client was killed (the
    parallel map was cancelled). `modal deploy` then `--stage fit --spawn` submits each window to
    the deployed app and returns; the fits run on their own (`make modal-fit`).

50. **Cut the Leg 2 search for cost.** The first full `leg2` run with growing trees (DECISIONS 49)
    took 10 to 30 minutes per tree on 8 CPUs, and after 1h45 each window had fitted only about
    four of its trees; it stopped there on the Modal account's spend limit. Every 100-leaf
    tree that finished kept 4 to 18 leaves on the inner-fold path (once 89 to 100), so a 500-leaf
    ceiling buys little. `leg2_space()` now has max leaves (1, 100) and grows the tree at λ_var
    in {0, 1e-2, 1e-1} (one value per half decade dropped), a third of the stage-2 trees. Both
    are arguments, so the full grid can be restored for one window.

51. **15-value penalty grids.** For the same cost reason, the `leg2` sweeps of stage 3 use
    15 values per penalty instead of 25 (λ_var, λ) and 26 (ρ): 0 and 14 log-spaced values over
    the same ranges (1e-2 … 1e2, 1e-5 … 1e-1; about 0.29 decades apart), and ρ = 0, 1/14, …, 1,
    which keeps 0.5 (stage 1's ρ). The ranges are unchanged, only the spacing is coarser; the
    joint grid drops from ~15,000 to ~3,400 settings and each sweep pass from 76 to 45 fits.

52. **Checkpoint each window's search.** On the Modal accounts used for `leg2_v6`, containers
    were preempted again and again (window 3 restarted five times in one night), and every
    restart threw away hours of tree fits, since a window saved only at the end. The search is
    deterministic given what it has evaluated, so `GridSearch` now appends each new evaluation
    and each grown tree partition to a chunk file every 5 minutes (`search/checkpoint.py`),
    committed to the volume. A restart replays the stages from the chunks and grows only the
    trees it had not grown, losing at most the last few minutes. Fitted models are not saved
    (the window pickles are about 2 GB because of them); a model needed again is refitted on
    its saved partition. Chunks are append-only and written atomically, so an interruption
    during a write leaves the earlier chunks intact. Non-preemptible containers would also
    avoid restarts, but Modal charges more for them.

53. **Why Leg 1 stays off (corrects 42).** Item 42 said Leg 1 "won few windows" on v3.1; it did
    not: v3.1's selected model used Leg 1 in 16 of 23 windows. What it did not do is pay out of
    sample: without regimes it gained 7.68% EW against HAR, below Leg 2 (7.93%) and the BLT lasso
    (8.23%) on the same months. Validation picked it often and the test months did not reward it,
    it doubles each window's search time, and its forecasts cannot be read leaf by leaf, so the
    `leg2` space keeps it off. `make_tables.py --leg1-results <v3.1 run>` (Makefile
    `LEG1_RESULTS`) writes this evidence into the OOS tables' notes and `numbers.tex`
    (`leg1:*`), computed from that run's CSVs (`saf.report.leg1_comparison`).

## Further work

- The spec's regime further work: forecasted month mix, soft memberships, other or several
  inputs, expanding-window fit, hysteresis.
- The PSD constraint on the full month matrices (all stocks) instead of 150-stock submatrices.
- Data-snooping-robust comparison across the search (SPA, Model Confidence Set).
- A tuned weight for combining the two legs.
- The fixed-b t for coefficient tests (see 27).

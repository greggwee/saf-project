# Correlation forecasting library — build spec (v3.2)

Dec 5, 2026.

- v1: the original spec. Its implementation is `corrlib.zip`, the same code as the `Anthony_Model_training` branch of `greggwee/saf-project`.
- v2: the whiteboard brainstorm (two legs per regime, tanh link, cross-leaf variance penalty, ablation, significance tests).
- v3.2 (this version): the HMM can read other daily input sets (`regime="hmmK:<set>"`), with per-window diagnostics before any search; Leg 2's tree can split on the same penalized objective as the leaf fit (penalized CART, size chosen on the nested path of subtrees); a Leg 2-only search space (`leg2`) with fixed settings, 15-value penalty grids (25 until DECISIONS 51) and a staged coordinate search; a second benchmark, LW-style shrinkage of a rolling k-day sample correlation, so every model gets an R²_rel against HAR and against LW; tree-size logging and a 500-leaf ceiling; Leg 2 can be fitted on features rebuilt from BMN-denoised daily covariances (a searched component). Decisions 16a and 42–46 in `DECISIONS.md`.
- v3.1: the number of HMM states K is a hyperparameter chosen on validation; the Leg 2 model tree splits the feature space (not the stock characteristics); Leg 2 training is subject to the PSD constraint (augmented Lagrangian, next to the existing penalties); hyperparameter ranges reviewed on the first full run, with grid search (`default`) and random search (`fast`) over the same ranges; result tables define every row and column. Decisions 35–41 in `DECISIONS.md`.
- v3: consistency with the feature pipeline on the `feature/correlation-forecasting-pipeline` branch (package `corrforecast`). The model now runs on its monthly pair panel, uses a rolling scheme of 4 years train, 1 year validation and 6 months test, and fits the HMM in the train window and tunes it on validation.

What the model code must change is listed in [Changes from v1](#changes-from-v1). What the feature pipeline must change is listed in [Consistency with the feature pipeline](#consistency-with-the-feature-pipeline).

## Purpose and scope

Build the modelling stage of a correlation-forecasting library. It covers regime detection, a two-leg model within each regime (tree models, and local linear models on a supervised partition), penalized pooling across local models, assembly into correlation matrices, evaluation with significance tests, and hyperparameter search with ablation, run over rolling windows.

Out of scope: building features, labels and the HMM input series. They come from `corrforecast` (stage 2, `features/build.py`) and are assumed correct. corrlib only reads them, through a thin loader (`inputs.from_corrforecast`), and checks them.

Deferred ("not for now"): the extension that combines random forests with regression, that is, forests of model trees or a tree ensemble plus local regressions (v1's `HybridModel`). Keep the code but leave it out of the default search.

For the building agent:

- Treat **MUST** rules as hard requirements, especially those in Rolling scheme and Leakage rules. Every one gets a test.
- Follow the build order. Each milestone ends with its tests passing.
- Where this spec is silent, choose the simplest option, record it in `DECISIONS.md` and continue.
- Stack: Python 3.14 (latest stable), numpy, pandas, pyarrow, scipy, scikit-learn, hmmlearn, lightgbm, statsmodels, pytest. Type hints throughout; sklearn-style `fit` / `predict` interfaces.

## Modelling assumptions

The design rests on three assumptions. Each one is tested through ablation (see Hyperparameters and search), not taken on trust.

1. **Regimes exist.** The market moves between a small number of discrete states.
2. **Within a regime, the joint distribution of assets is stable, or at least more stationary than it is unconditionally.** So a model fitted within a state generalizes better than one fitted across states.
3. **An HMM describes the regime process.** The states follow a Markov chain, with Gaussian emissions observed through the daily average realized correlation ρ̄_d (the RC_dᵈ on the whiteboard), alone by default or with a few other daily market series (an input set, see HMM usage). The default assumes ρ̄_d alone identifies the regime; the input sets test that assumption. The number of states K is not assumed: it is a hyperparameter chosen on validation (K = 1 is "no regimes").

Within a regime, a single global regression gives no flexibility for a P(x, Y) that is a mixture of several distributions. The answer is local models: a tree partitions the regime's feature space, and each leaf gets its own regression. The local coefficient vectors should not differ much from each other, and the penalty enforces that.

## Data frequency and timing

The feature pipeline produces a **monthly** pair panel, following Bollerslev, Li & Tang (2026) (BLT). Two clocks are used:

- **Month clock (forecasts).** Row (t, i, j) is a forecast made at the end of month t (the *origin*) for the pair i < j. Its features use data up to the last trading day of month t. Its label is the realized correlation of the **next calendar month**, t + 1 (the *target month*). Labels of consecutive rows cover consecutive calendar months, so **label windows never overlap**.
- **Day clock (regimes).** The HMM runs on the daily average correlation ρ̄_d (d = trading day). Its state is read at the last trading day of each origin month. Four years of monthly data is only 48 observations; the same period has about 1,000 trading days.

Every sample is identified by its **target month**, as in `corrforecast` (`features/panel.load_pairs`). Windows, splits and leakage rules are defined on target months.

## Inputs and notation

| Input | Source in `corrforecast` | Description |
| --- | --- | --- |
| `X` | `features/pairs/year=*/part.parquet`, the 25 columns of `names.ALL_FEATURES` | Features x_ijt ∈ ℝ²⁵: `RC_{d,w,m}`, `RC_{d,w,m}_neg`, `FRC_{d,w,m}`, `ExpRC_{d,w,m,q}`, `ExpRC_{d,w,m,q}_neg`, `ExpScRC_{d,w,m,q}`, `ExpScRC_{d,w,m,q}_neg`. All bounded to [−1, 1]. Indexed by (t, i, j), i < j, t = origin month-end |
| `y` | same file, column `target` | Y_ijt = RC_{ij,t+1}: the correlation of the average daily realized covariance over calendar month t + 1, `corr(mean_d RCov_d)`. Not the average of daily correlations |
| `Z` | same file: `same_sector`, `cap_i`, `cap_j`, plus the new columns listed under [Consistency with the feature pipeline](#consistency-with-the-feature-pipeline) | Split variables for the model tree: sector codes, size, and the stocks' rank-transformed characteristics as of month t. Numeric, except `same_sector`, which is boolean and is cast to 0/1 on load |
| `M` | new file `features/market_daily.parquet` (see [Consistency with the feature pipeline](#consistency-with-the-feature-pipeline)) | HMM input indexed by trading day. corrlib uses only `rc_ew` = ρ̄_d, the average realized correlation across all pairs that day. The file's other columns (`rc_vw`, `rc_disp`, `rv_ew`) are kept for reports and further work |
| `har_cols` | `names.FEATURE_SETS["har"]` | `RC_d`, `RC_w`, `RC_m` |
| `windows` | `models/rolling.make_splits`, in months (see Rolling scheme) | Rolling (train, validation, test) target months |
| `weights` | `evaluation/metrics.value_weights` on `cap_i`, `cap_j` | BLT value weights, for VW metrics only |

| Symbol | Meaning |
| --- | --- |
| t | Origin month (end of month); the target month is t + 1 |
| d | Trading day (HMM clock); d(t) is the last trading day of month t |
| n_t, P_t | Assets and pairs present at origin t (balanced S&P 500 panel, about 420–500 stocks, 88,000–125,000 pairs) |
| s ∈ {0, …, K − 1} | HMM market state, ordered by mean ρ̄: 0 = calmest, K − 1 = most stressed (K = 2: calm, stress) |
| ρ̄_d, π_d, ŝ_t | Daily average pair correlation; filtered state probabilities on day d; month t's state ŝ_t = argmax π_d(t) |
| l ∈ {1 … L}, bin⁽ˡ⁾, θ⁽ˡ⁾ | Leaf (local model) index, its region of the split-variable space, and its coefficients |
| Ŷ_t, Y_t | n_t×n_t predicted and realized correlation matrices for target month t + 1 |
| τ | Number of training months in a window (48) |

- Rows where `y` is NaN (the last origin month, which has no target yet) are dropped from training and scoring.
- Predicted matrices are returned as `dict[t, np.ndarray]` with an asset index per t.

## Rolling scheme

MUST, and consistent with `corrforecast.models.rolling`, which is extended from years to months (see [Consistency with the feature pipeline](#consistency-with-the-feature-pipeline)):

| Block | Length (target months) | Used for |
| --- | --- | --- |
| Train | 48 (4 years) | Fitting every object: HMM, model trees, leaf regressions, tree models, inner-fold penalty tuning |
| Validation | 12 (1 year) | Tuning: regime on or off, Leg 1 and Leg 2 hyperparameters, the ablation choices; selection |
| Test | 6 (half a year) | Out-of-sample forecasts, scored only after all windows are done |

- Windows advance by 6 months, so the test blocks of usable windows never overlap, and each test block is forecast by the most recent window. They tile the out-of-sample period without gaps unless a window is dropped (see Short blocks); a dropped window leaves a gap that every model shares.
- With the team's data (2008-01 to 2026-06, 500-day burn-in for `ExpRC`), the first window trains on target months 2010-01 to 2013-12, validates on 2014, and tests 2015-01 to 2015-06. The last tests 2026-01 to 2026-06. That makes 23 windows and 138 out-of-sample months, matching `first_test_month: "2015-01"` in `corrforecast`'s config (`docs/features_spec.md`).
- **Short blocks.** `splits.json` records `n_months` per block: the number of target months left in the block after purged rows are dropped, as defined in `corrforecast`'s `docs/features_spec.md`. corrlib uses that same count and never recounts. It also reads the `usable` flag and `reason` per window and fits only usable windows (`min_train_months: 36`). If missing data pushes the burn-in past 2009-12, window 0's train block is short. A train block with at least 36 months is accepted, with a warning in the report; validation and test blocks must be full. A window that fails this is dropped. Out-of-sample metrics then use only the test months corrlib forecast, for every model, HAR and `corrforecast`'s benchmarks included (Leakage rule 7).
- Blocks are contiguous and ordered: every train target month < every validation target month < every test target month. A row belongs to a block by its **target month only**, never by its origin month. The purging rule below shows why no gap is needed today.

### Purging and embargo

**Rule (MUST, enforced in code, not only by construction).** Every row carries a label interval L(row) = [first trading day, last trading day] of its target month, read from `corrforecast`'s `features/labels.parquet`. That file is the only place label intervals are defined, so a change of label horizon there flows through to corrlib unchanged. For each window, with an embargo of `embargo_months` (default 0):

- **Purge.** A train row is removed if L(row) ends on or after the first day of the first validation label interval minus the embargo. The same applies to validation rows against the test block, and to inner-fold fitting rows against their checking rows.
- **Embargo.** `embargo_months` moves the purge cut-off earlier by that many months, exactly as in `corrforecast`, where it does the same for the two cut-off dates before validation and before test. Blocks stay contiguous; the embargo only drops rows. corrlib applies the same cut-off rule to its inner folds, which `corrforecast` does not have. Both packages read one `embargo_months` value from `splits.json`, so they drop the same rows.
- `validate_inputs` joins every row to its label interval in `labels.parquet` and raises an error if any fitting row's interval reaches the cut-off of a block it is checked against. It re-checks this itself rather than trusting the dropped-row counts in `splits.json`, and also checks that its own drops equal those counts.

**Why the purge removes nothing today.** The label is one calendar month and consecutive target months do not overlap. The last train row (target month B) has its label inside month B. The first validation row (origin B, target B + 1) has its label inside month B + 1. The intervals are disjoint, so the purge is empty and the windows can stay contiguous. The rule exists so that a future change purges automatically instead of leaking: a 21-day forward label sampled daily, or a quarterly label sampled monthly, would make labels overlap by up to h − 1 periods, and the purge would then drop the last h − 1 train periods.

**Why a gap is not needed even though `RC_m` equals the previous label.** The first validation row's feature `RC_m` (month B's correlation) is exactly the last train row's label. That is not leakage: at the forecast date, the end of month B, that value is known, as it would be in real time. Leakage would only arise if a row's label fed a fitting row dated earlier than it, which the time ordering rules out. For the same reason, inner folds MUST be time-ordered (walk-forward), never shuffled or K-fold: in a shuffled fold, a fitting row's feature `RC_m` would reveal a checking row's label.

**Leakage audit of the rolling scheme.** Every channel through which validation or test labels could reach a fitted object:

| Channel | Status | Why |
| --- | --- | --- |
| Label windows across blocks | Safe | Calendar-month labels, disjoint; purge check above |
| Features of early validation rows | Safe | Built only from data up to their origin month (`corrforecast` guarantee) |
| HMM parameters | Safe | Fitted on daily M up to the last day of the last train target month, which is before the first validation label starts |
| HMM transform moments | Safe | Train days only |
| Month states on validation and test | Safe | Forward filter; ρ̄ up to d(t) only |
| Inner folds (tree splits, per-leaf penalties, GBT early stopping) | Safe | Walk-forward on train months, with the HMM refitted per inner fold |
| Feature standardisation | Safe | Train-row moments |
| HAR for test | Safe | Train + validation labels all end before the first test label |
| Selection | Safe | Uses validation only; test blocks are scored once, after all windows |
| Next window reusing this window's test months | Safe | They become validation or train months for later windows only after their forecasts are frozen |
| **Warm starts across windows** | **Fixed in v3** | Warm-starting a non-convex fit (tanh NLS, EM, tree growth) from the previous window's solution can change the result, which would make window k + 1 depend on window k's path. Warm starts are therefore allowed only for convex steps (ridge, lasso and elastic net with the identity link). The tanh fits warm-start from the same window's Fisher-z ridge, and the HMM uses a fixed seed. A test checks that a window fitted cold equals the same window fitted warm. |
| Which windows are usable (`n_months`) | Benign | Depends on data availability, not on label values |
| Universe (balanced panel) | **Known limitation, out of scope** | Stocks present on almost every day of 2008–2026 are chosen knowing the future (survivorship), as in BLT. This is not a label leak, but it biases results upward. `corrforecast`'s `universe_rule: all` avoids it; corrlib supports unbalanced panels (`to_matrix` fills missing pairs). |
| Dropping rows with NaN targets | Benign in a balanced panel | In an unbalanced panel, a pair whose stock delists in the target month has no label and drops out of scoring. Report how many test rows this removes. |
- **The HMM is fitted on the train window and tuned on validation.** Its six parameters (two means, two standard deviations, two stay probabilities) are estimated on daily ρ̄ from the first trading day of the first train origin month to the last trading day of the last train target month. Validation decides only whether the regime split is used at all. The forward filter then runs on through validation and test with these train-fitted parameters, using ρ̄ only up to each day. Details in [HMM usage](#hmm-usage).
- **No refit after selection.** The configuration chosen on validation is used on the test block exactly as it was fitted on the train window. This keeps the selected model identical to the one that was validated, and matches `corrforecast`'s `refit_on_train_plus_val: false`. A `refit_on_train_plus_val=True` option refits everything except the HMM on train plus validation (record its use in the report).
- **HAR benchmark.** During validation, HAR is OLS on `har_cols` fitted on the train window, the same information as the candidates. On test it is the OLS on train plus validation, as BLT and `corrforecast` do, so corrlib's test-window HAR equals `corrforecast`'s published HAR forecast.

## HMM usage

The HMM has one job: label every month with a market state, using no future information. Each regime then gets its own models. The design is deliberately simple: one input by default (other input sets are options), K states (K tuned on validation), and the state on the forecast day.

**Diagrams:** [HMM Regime Pipeline](https://claude.ai/artifact/6NPdEgFGV2Hdo6BYAps1C8) (source `hmm_pipeline.html` in this folder) draws the data flow, one rolling window, and how months become time clusters.

```
daily ρ̄_d (rc_ew)        train days only           every day, causal            last day of month t
average pair      ──►  fit K-state HMM   ──►   forward filter π_d    ──►   ŝ_t = argmax π_d(t)
correlation            (μ, σ per state; P)      (frozen parameters)          state 0 … K − 1
                                                                                    │
                                     train months with ŝ = s  ──►  fit state s's legs  │
                                     test month t             ──►  forecast with f_ŝ_t ◄┘
```

### Model

```latex
\bar\rho_d \mid s_d = s \sim \mathcal{N}(\mu_s, \sigma_s^2), \quad \mu_0 < \dots < \mu_{K-1},
\qquad
\Pr(s_{d+1} = j \mid s_d = i) = P_{ij}, \quad P \in \mathbb{R}^{K\times K}
```

With an input set of k ≥ 2 columns the emission is multivariate, on the transformed and standardised observation o_d (see Input sets):

```latex
o_d \mid s_d = s \sim \mathcal{N}_k(m_s, \Sigma_s), \qquad m_{0,1} < \dots < m_{K-1,1}\ \text{(the first column orders the states)}
```

| Item | Specification |
| --- | --- |
| Input | Default (set A): ρ̄_d = `rc_ew` from `features/market_daily.parquet`: the average realized correlation across all stock pairs on trading day d, ρ̄_d = 2/(n(n−1)) Σ_{i<j} ρ_{ij,d}. Raw values; no transform. Other input sets: `regime="hmmK:<set>"` (see Input sets). |
| States | K ∈ {2, 3, 4} (`regime="hmmK"`), a hyperparameter chosen on validation; labelled after fitting so that μ_0 < … < μ_{K−1}. `regime="off"` is K = 1. |
| Parameters | K means, K standard deviations, the K × K transition matrix (K = 2: μ_0, μ_1, σ_0, σ_1, p_00, p_11). With k inputs: K mean vectors and K full covariance matrices; BIC counts K(k + k(k+1)/2) + K(K − 1) + (K − 1) parameters (K(k + 1) + … for k = 1). |
| Fitting | `hmmlearn.GaussianHMM(n_components=K, covariance_type="diag"` (one input) or `"full"` (an input set)`, n_iter=200, tol=1e-4, random_state=0)` (maximum likelihood by EM) on the window's train days: from the first day of the first train origin month to the last day of the last train target month. Fitted once per window and K, then frozen. |
| Filter | Forward filter, hand-written, run once per window, continuously from the first train day to the last test day, with the frozen parameters. It MUST equal hmmlearn's forward pass. Forward-backward (`predict_proba`) and Viterbi (`predict`) are forbidden, because both use later days. |
| Month label | ŝ_t = argmax_s π_{d(t)}(s), read on d(t), the last trading day of origin month t (K = 2: stress if π_{d(t)}(1) > 0.5). `p_stress` = π_{d(t)}(K − 1). |
| No-regime baseline | `regime="off"`: no HMM, every month in one cluster. Compared on validation with every `hmmK`. |

The filter, each day:

```latex
\pi_d(s) \propto \mathcal{N}(\bar\rho_d;\, \mu_s, \sigma_s^2) \sum_{r=0}^{K-1} \pi_{d-1}(r)\, P_{rs}
```

If ρ̄_d is missing on a day, only the prediction step applies: π_d = π_{d−1}P.

### Why this input

- **The level of average correlation is what the regimes are about.** It is the cross-sectional average of the quantity being forecast, and it jumps in stress, when diversification fails. This is the RC_tᵈ on the whiteboard, assumed to be enough to identify the regime (assumption 3).
- **Market-level, because regimes are market-wide** (assumption 1). Pair-level detail is left to the model trees inside each regime.
- **Daily, not monthly.** A window has 48 train months but about 1,000 trading days, so the parameters are well estimated even for K = 4, and the filter notices a switch within days.
- **Raw daily values, not a rolling average.** The HMM assumes days are independent given the state. A rolling average breaks that assumption: the HMM would read the smoothing as regime persistence and every switch would come late. The noise in single days is handled by P, which makes states persistent.

### Input sets (v3.2)

The default uses one series. To test whether the regimes are identified better with more information, `regime="hmmK:<set>"` fits the same K-state HMM on a set of daily columns of `M` (`regime/inputs.py`; DECISIONS 16a). The sets are:

| Set | Columns |
| --- | --- |
| A (default, `hmmK`) | `rc_ew` |
| B | `rc_ew`, `rv_ew` |
| C | `rc_ew`, `rc_vw`, `rc_disp` |
| D | `rc_ew`, `rc_disp`, `rv_ew` |
| Dd | D + `dvix_5` |
| E | `rc_ew`, `rc_vw`, `rc_disp`, `rv_ew` |
| F | `rc_ew`, `pc2_5_share`, `mkt_vol_21` |
| Fd | F + `dvix_5` |
| G | F + `rho_res_63` |

or any columns joined by "+" (`hmm2:rc_ew+rv_ew`). `rc_vw`, `rc_disp`, `rv_ew` come from `market_daily.parquet`; the others from the optional `features/regime_daily.parquet` (`saf.regime_features`, all causal): PCA shares of the 21-session correlation spectrum, 63-session correlations of daily returns before and after the Fama–French factors, market and style factor volatility, and 5- and 21-session VIX log changes (the VIX level is deliberately excluded).

Transform. With one column the observation is the raw value (the original model). With k ≥ 2 columns, correlation-type columns (`rc_ew`, `rc_vw`, `rho_63`, `rho_res_63`) are Fisher-transformed, z = atanh(clip(x, ±(1 − 1e-6))), so their emissions are closer to Gaussian; then every column is standardised with the mean and standard deviation of the **fitting days only**, stored with the model and re-applied by the filter:

```latex
o_{d,c} = \frac{g_c(x_{d,c}) - \hat m_c}{\hat s_c}, \qquad \hat m_c, \hat s_c \text{ from the fitting days }[d_0, d_1],
\qquad g_c = \operatorname{atanh}\ \text{(correlation columns) or identity}
```

so a later day never changes an earlier probability. The first column of a set orders the states, so every set starts with a column that rises in stress (`rc_ew`). The filter, month states, 12-month rule and inner-fold refits are unchanged; a state that falls back keeps the input set (`hmm3:D` → `hmm2:D` → `off`). `analysis/run_corrlib.py --hmm-inputs A,D,Fd` expands every K of the search space over the sets (`inputs.expand_regimes`), and stage 1 compares them on validation; the best HMM regime that kept its K is the one switched "on" in the ablation.

**Diagnostics before the search** (`regime/diagnostics.py`, `analysis/hmm_diagnostics.py`, `make hmm-diagnostics`). Per window and regime, the HMM is fitted exactly as in the pipeline and summarised by: state separation, the smallest adjacent gap of the ordering column's state means in pooled state standard deviations, min_s |m_{s+1} − m_s| / √((σ_s² + σ_{s+1}²)/2); the share of fitting days whose largest filtered probability is below 0.8; expected durations 1/(1 − P_ss) in trading days; train months per state and whether the 12-month rule would drop a state; BIC per observation; and, given a 0/1 stress indicator (a column above its fitting-day q-quantile, so causal), the agreement of the top state with it and the correlation of its probability with it. These are read before an expensive search: v3.1 showed overlapping states (separation ≈ 2 sd), durations shorter than a month and falls back in every window.

### Why the state on the forecast day

The models use monthly rows (features at month-end t, label = month t + 1), so each month needs one label, known at month-end.

| Option | Point-in-time? | Used? |
| --- | --- | --- |
| Most likely state on the last day of month t | Yes | **Yes**: the most recent information, and the simplest rule |
| Majority of daily states during month t | Yes | No: smoother, but lags up to a month |
| Majority of daily states during month t + 1 | **No**: those days are in the future | Never |

Known cost: after a short stress spike at month-end, the next month is labelled stress even if stress usually fades within weeks. A forecast of next month's mix (π_d(t)Pᵏ averaged over the month) would correct this; it is listed as further work.

### From labels to time clusters

1. **Month table.** `RegimeModel.month_table(window)` returns one row per origin month t of the window (train, validation, test): `p_stress` = π_{d(t)}(1) and `state` = ŝ_t.
2. **Join.** It is joined to the pair panel on t, so all pairs of a month share its state.
3. **Clusters.** For s ∈ {0, …, K − 1}, the training set of state s is the pair rows of the train months with ŝ_t = s: D_s = {(x_ijt, z_ijt, y_ijt) : t a train month, ŝ_t = s}. Every train row is in exactly one cluster.
4. **Fit.** Each state's Leg 1 and Leg 2 are fitted on its own cluster, unweighted. Feature standardisation uses one set of train moments for the whole window.
5. **Size check.** Each cluster needs at least 12 train months. If a state of `hmmK` (or `hmmK:<set>`) has fewer, the window refits with K − 1 states and the same inputs, down to `regime="off"`, and the report says so ("hmm3 -> hmm2: …").
6. **Forecast.** A validation or test row of month t uses its state's model: ŷ_ijt = f_{ŝ_t}(x_ijt, z_ijt), then clipping and the PSD projection.

Train months are labelled with the same filtered probabilities that are used at forecast time, never smoothed ones, so the state models are trained on regimes as noisy as the ones they face out of sample. Labels depend only on ρ̄ up to d(t), never on y (Leakage rule 3). The state is not a feature in X or Z.

### Example

μ_0 = 0.25, σ_0 = 0.06, μ_1 = 0.50, σ_1 = 0.10, p_00 = 0.99, p_11 = 0.93. Yesterday π = (0.95, 0.05).

| Today's ρ̄_d | Calm: prior × fit | Stress: prior × fit | π_d (calm, stress) | ŝ if d is a month-end |
| --- | --- | --- | --- | --- |
| 0.35 | 0.944 × 4.16 = 3.93 | 0.056 × 3.25 = 0.18 | (0.96, 0.04) | calm |
| 0.45 | 0.944 × 0.06 = 0.06 | 0.056 × 8.82 = 0.49 | (0.11, 0.89) | stress |

The prior favours calm because states persist (p_00 = 0.99). A moderately high day does not switch the state; a day far into stress territory does.

### Tuning and inner folds

- The HMM choice tuned on validation is `regime` ∈ {`off`, `hmm2`, `hmm3`, `hmm4`}, i.e. the number of states K (K = 1 is off), optionally crossed with input sets (`hmmK:<set>`): does splitting months into regimes improve the forecast, and into how many? It is chosen by downstream validation R²_rel; the selection rule counts each state beyond two as one more component, so a larger K must beat a smaller one by more than one standard error. The Clark–West test of on against off is in the ablation table.
- Inner folds (model-tree splits, per-leaf penalties) refit the HMM on each inner fold's fitting days, so an inner check never uses an HMM that has seen its checking months.
- One small in-sample effect remains: train months are labelled with parameters fitted on the whole train window, including later train days. This never reaches validation or test, and is standard practice.

### Further work

- **Forecasted month mix:** label month t by argmax of (1/21) Σ_{k=1}^{21} π_{d(t)}Pᵏ instead of π_{d(t)}, to handle short spikes.
- **Soft memberships:** weight each month into both states by its probability and blend the forecasts.
- **Input sets, remaining ideas** (the sets themselves are built, see Input sets): a trailing z-score of drifting inputs (`pc2_5_share`, the level of `rc_ew`), averaging the last 5–10 days of the month instead of reading one day, several EM restarts for 4+ inputs, Winsorising `dvix_5` at the fitting-day 1st/99th percentiles.
- **Expanding-window fit:** fit the HMM on all days up to the train cut-off, for more regime switches and stable absolute levels.
- **Hysteresis:** keep last month's label unless the new state's probability exceeds a threshold such as 0.6.

## Pipeline overview

```
corrforecast stage 2 (not built here): pair panel X, y, Z; daily M; monthly windows
  │
  ▼  for each rolling window (train 48 m → validation 12 m → test 6 m, step 6 m):
  │   ┌──── grid search: steps 1–5 per configuration, fitted on train, scored on validation ────┐
  │   0. Benchmarks        HAR (OLS on RC_d,w,m, fitted on train); LW shrinkage ((k, δ) tuned on validation)
  │   1. Regime HMM        fit K-state HMM on daily ρ̄ (or an input set) in the train window (K tuned)
  │                        → forward filter → ŝ_t at each month-end
  │   2. Per state, two legs:
  │        Leg 1 tree fit      GBT / RF fitted within the state
  │        Leg 2 local linear  CART model tree on the features x (ridge on Fisher-z, or the penalized
  │                            local objective with the size picked on the nested path) → tanh-link
  │                            regression per leaf, with the penalty P(λ; θ), subject to
  │                            Ŷ_t ⪰ εI on the training months (augmented Lagrangian)
  │      Each month uses its assigned state's model (ŝ_t = argmax π_d(t))
  │   3. Assembly           clip, mirror, nearest correlation matrix (PSD)
  │   4. Evaluate           relative R² vs HAR (selection) and vs LW (reported) on the validation months
  │   5. Significance       Clark–West for ablation pairs; coefficient and leaf-equality
  │                         tests on the validation months (Leg 2)
  │   └──────────────────────────────────────────────────────────────────────────────────────────┘
  │   6. Ablate and select  simplest configuration within 1 SE of the best on validation
  │   7. Forecast the test block once with the selected, train-fitted configuration
  ▼
8. Out-of-sample evaluation, once, on the 138 concatenated test months:
   R²_OOS (EW and VW) vs HAR and vs LW, for the selected model, the BLT lasso replication and the
   restricted families; Diebold–Mariano; BLT's cross-stock DM; reports (trees.csv, lw_benchmark.csv, …)
```

## Modules

Nine packages under `corrlib/`; each has one responsibility and a sklearn-style interface.

| Package | Main classes / functions | Responsibility |
| --- | --- | --- |
| `inputs/` | `from_corrforecast`, `validate_inputs`, `Window`, `Panel.features` | Loads `corrforecast` artifacts (no feature building); checks index alignment, i < j, no duplicates, window ordering and lengths |
| `regime/` | `RegimeModel`, `forward_filter`, `month_table`, `inputs`, `diagnostics` | K-state HMM on daily ρ̄ or an input set; filtered probabilities; month-end states; `regime="off"` is the no-regime case; per-window diagnostics of input sets |
| `grouping/` | `ModelTree`, `Partition`, `penalized_fit` | CART partition of the feature space within each regime, chosen by leaf-regression loss (ridge on Fisher-z, or the penalized local objective) |
| `models/` | `HARModel`, `LWShrinkage`, `TreeLeg` (GBT / RF), `LocalLinearTree` | The two benchmarks and the two legs |
| `penalty/` | `Penalty`, `cross_leaf_variance`, `PSDConstraint` | P(λ; θ): cross-leaf variance plus per-leaf elastic net; the PSD constraint's augmented-Lagrangian term |
| `assembly/` | `to_matrix`, `nearest_correlation` | Pair predictions to valid n×n correlation matrices |
| `evaluation/` | `frobenius_loss`, `relative_r2`, `report`, `write_corrforecast_predictions` | Metrics against HAR and LW; per-regime, per-leaf, per-window breakdowns; predictions written in `corrforecast`'s format |
| `significance/` | `diebold_mariano`, `clark_west`, `coefficient_tests`, `leaf_equality_test` | Statistical tests on validation and out-of-sample performance and on coefficients |
| `search/` | `GridSearch`, `SearchResult`, `ablation_table`, `RollingRunner`, `leg2_space` | Grid, random or coordinate search per window over HMM, Leg 1 and Leg 2 hyperparameters, with caching and ablation; loop over windows |

A top-level `pipeline.py` exposes `CorrelationForecaster` with `fit`, `predict` and `evaluate`, and runs the rolling loop.

### inputs/

- `from_corrforecast(run_dir, windows=None)` reads `features/pairs`, `features/market_daily.parquet`, `features/labels.parquet` (label intervals) and `forecasts/splits.json` (or builds the windows itself with the lengths above), and returns `X`, `y`, `Z`, `M`, `windows`, `cap_i`, `cap_j`. It never computes features. Optional files: `features/regime_daily.parquet` (extra daily HMM inputs, joined onto `M` without overwriting its columns) and `features/sample_corr/` (SC_<k> sample correlations, `Panel.bench`: benchmark inputs, never features).
- `validate_inputs` checks: unique (t, i, j) with i < j; `X`, `y` and `Z` aligned; feature names equal to `names.ALL_FEATURES`; `M` daily with the sort column present; windows of lengths 48/12/6 months (train ≥ 36 allowed, see Short blocks), ordered and non-overlapping, with test blocks of usable windows disjoint and gaps only where a window was dropped; and for each window, daily `M` covering its train period.

### regime/

Implements [HMM usage](#hmm-usage).

- `RegimeModel(regime="hmmK" | "hmmK:<set>")` (K-state fit with a fixed seed, states sorted so μ_0 < … < μ_{K−1} on the first input), `forward_filter` (hand-written), `month_table` (`p_stress`, `state` per origin month). `inputs.parse_regime`, `expand_regimes`; `diagnostics.window_diagnostics`, `regime_diagnostics`.
- `regime="off"` MUST be supported as the "no HMM" ablation: one cluster, no fit.

### grouping/ (used by Leg 2)

- `ModelTree(split_vars, max_leaves, min_leaf_pairs, min_leaf_months=12)` is fitted within each regime on the train window. Its size is limited by `max_leaves`, the number of local models wanted.
- CART criterion: the target to minimize is the loss of the fitted regression in each leaf, not the variance of y. A candidate split is scored by the reduction in the leaves' penalized regression loss.
- For speed, the split search uses closed-form ridge on the Fisher-z target, atanh(clip(y, −0.999, 0.999)). It is computed from running sums of XᵀX and Xᵀy over the sorted values of each split variable. This is exact for `link="identity"` and a proxy for `link="tanh"`; the final leaf models are refitted with the true link and penalty (see models/).
- **Penalized splits** (`penalized_splits=True`, used by the `leg2` search space): the split gain is the penalized local objective of the final leaf fit, on the correlation scale, and the size is chosen on the nested path of subtrees. Theory below; the PSD constraint is never used inside the tree.
- A split is kept only if it lowers loss on inner walk-forward folds within the train window (Leakage rule 4). Then the tree grows to `max_leaves` and is pruned by inner-fold loss (bottom-up by default, on the nested path with penalized splits).
- **Splits use the features x** (the 25 raw features, thresholds in feature units), never the stock characteristics z: the local models should differ where the correlation dynamics differ, for example between pairs with low and high recent correlation. A pair's leaf can therefore change from month to month. Minimum leaf size: `min_leaf_pairs` distinct pairs, 12 distinct target months, and `min_leaf_pairs × 12` rows. (`split_on="characteristics"` keeps the v3 split on z; it is not searched.)
- Output: a `Partition` mapping each row to (state, leaf), so that f_ij,t = f⁽ˡ⁾(x_ij,t) when x_ij,t ∈ bin⁽ˡ⁾, plus the tree hierarchy.
- Diagnostics: `ModelTree.report()` gives the grown size, the kept size and the inner-fold path; every grown tree is logged and written to `trees.csv`.

#### Penalized split criterion (theory, v3.2)

*Why.* With the default criterion the tree is grown on a proxy (ridge on Fisher-z with penalty `split_alpha·n`), then the leaves are fitted on a different objective (tanh link, cross-leaf variance, elastic net). λ^var, the coupling between leaves, never enters the split search, so the tree cannot know that two candidate children would be shrunk back together. Penalized splits score a split by the decrease of the objective that is actually minimised.

*Objective of one state.* With N = Σ_r w_r (the state's total fit weight), θ ∈ ℝ^{L×p} the leaf coefficients (intercept first) on the standardised design F, and P(λ; θ) as in penalty/:

```latex
J(\theta) = \frac{1}{2N}\sum_r w_r\big(y_r - f(F_r\theta_{l_r})\big)^2 + \frac{\lambda^{\text{var}}}{L}\sum_l\lVert\theta_l-\bar\theta\rVert^2
  + \lambda\sum_l\Big(\rho\lVert\beta_l\rVert_1 + \tfrac{1-\rho}{2}\lVert\beta_l\rVert^2\Big),\qquad \theta_l = (\alpha_l, \beta_l)
```

*Leaf value.* Freeze every other leaf and the centre c = θ̄ (size-weighted, `penalty.theta_bar`, over the current leaves). Multiplying by 2N, the part of J that depends on one leaf with sufficient statistics A = FᵀWF, b = FᵀWy, yy = yᵀWy is

```latex
V(\theta; c, L') = \underbrace{yy - 2b^\top\theta + \theta^\top A\theta}_{\text{SSE}} + \mu\lVert\theta - c\rVert^2
  + N\lambda(1-\rho)\lVert\beta\rVert^2 + 2N\lambda\rho\lVert\beta\rVert_1,\qquad \mu = \frac{2N\lambda^{\text{var}}}{L'}
```

with L′ the number of leaves after the split. The gain of splitting node P into children ℓ and r is

```latex
G = \min_\theta V_P(\theta) - \min_\theta V_\ell(\theta) - \min_\theta V_r(\theta)
```

all three under the same (c, L′). The root has L = 1 and c = θ_root, so it carries no variance term; its children are scored with L′ = 2. The variance term is the squared Frobenius norm of the centred coefficient matrix, tr(θᵀQθ) with Q = DᵀD/L, D = I − 1wᵀ (`penalty.variance_matrix`): every coefficient counts equally, which is why F must be the standardised design. As λ^var → ∞ every child is pulled to c and G → 0, so the tree stays at one leaf; at λ^var = 0 and ρ = 0 with the identity link, G is the ridge-loss gain with penalty Nλ (the old search used `split_alpha·n`, the node's own n).

*Minimisers.* ρ = 0 (or λ = 0) has a closed form; ρ > 0 is solved by coordinate descent on the Gram matrix, warm-started from the parent's θ (`grouping/ridge.py:penalized_fit`):

```latex
\theta^* = \big(A + \mu I + N\lambda J\big)^{-1}(b + \mu c),\quad J = \operatorname{diag}(0,1,\dots,1);
\qquad
\theta_j \leftarrow \frac{S\big(b_j - \sum_{k\ne j}A_{jk}\theta_k + \mu c_j,\ N\lambda\rho[j>0]\big)}{A_{jj} + \mu + N\lambda(1-\rho)[j>0]}
```

S is the soft-threshold operator. Every threshold of every split variable (31 bins × 25 features) is scored with the batched ρ = 0 closed form from running sums of the binned statistics; for ρ > 0 only the best 5 per node (`enet_shortlist`) are re-scored by coordinate descent.

*tanh link: IRLS surrogate.* The SSE on the correlation scale is not quadratic in θ. At the node's current θ₀ (the fit that created the node), u = Fθ₀, f′ = max(1 − tanh²u, 10⁻³), the Gauss–Newton (IRLS) working data

```latex
\tilde y = u + \frac{y - \tanh u}{f'},\qquad \tilde w = w f'^2,\qquad
\sum_r \tilde w_r(\tilde y_r - F_r\theta)^2 \approx \sum_r w_r\big(y_r - \tanh(F_r\theta)\big)^2 \ \text{near}\ \theta_0
```

replace (y, w) in A, b, yy. They are built once per node, not per candidate. The root's θ₀ is the penalized fit on Fisher-z statistics. The identity link is exact.

*Growth.* Best-first: split the leaf with the largest gain, if it exceeds `min_rel_gain`·|V_P| and both children meet the size floors. `min_rel_gain` is only a numerical floor when the size is chosen on the path (1e-7 in `leg2`; 1e-4, the old default, stopped real trees after one or two splits): growth runs to the ceiling and the inner-fold path picks the size. A split moves c and L′, so every remaining leaf's best candidate is recomputed after each accepted split (from cached per-bin statistics; with λ^var = 0 nothing moves and only the two children are scored). With `refresh_growth` = g > 1 (1.1 in `leg2`) the full re-scoring happens only when the number of leaves has grown by the factor g since the last one, and only the two new children are scored in between; the number of node evaluations then grows like L log L instead of L², which makes 500-leaf ceilings affordable. Best-first growth then yields nested trees T₁ ⊂ T₂ ⊂ … ⊂ T_max, recorded by the index of the split that created each node's children.

*Size on the nested path.* For each size k, the k-leaf subtree's leaf map is scored on the inner walk-forward folds: `fit_leaves` with the shared penalty and the true link (no PSD) refitted on the fold's fitting rows (pairs subsampled as in the final fit), squared error on the checking rows; a leaf with no fitting rows in an early fold is predicted by the size-weighted θ̄ of the others. The tree keeps

```latex
k^* = \min\{k : \mathrm{CV}(k) \le (1 + \text{cv\_tol})\,\min_{k'}\mathrm{CV}(k')\}
```

the fewest leaves within `cv_tol` (default 0) of the best. All k up to the grown size are scored, or, above `max_path_evals` sizes (60 in `leg2`), every k up to 30 and log-spaced sizes beyond. This replaces bottom-up pruning.

*Approximations*, all corrected by the final joint refit of every leaf: the other leaves and θ̄ are frozen while one leaf is split (block-coordinate); the IRLS surrogate for tanh; the shortlist for ρ > 0; λ^var, λ, ρ are fixed during growth. The tree is cached per (regime, max leaves, min leaf pairs, split rule, λ^var of growth) and reused while the leaf-fit penalties are swept. The λ^var of the split search is its own hyperparameter, `split_lam_var` (`Config.growth_lam_var`; default: the leaf fit's λ^var): in `leg2`, step 2 grows one tree per value of the CART grid {0, 1e-2, 1e-1} (the 6-value grid {0, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1} is `SearchSpace`'s default; DECISIONS 50) (at λ = 1e-3, ρ = 0.5) and keeps the best on validation; step 3 then sweeps the leaf fit's λ^var on that fixed tree. The inner-fold size scorer uses the growth λ^var too. Separating the two follows the spec's order (tree before penalties, set 2.2) and keeps the search tractable: a variance penalty strong enough to help the leaf fit can stop the tree from splitting at all (window 0 of the first real `leg2` run grew one leaf at λ^var = 1). The penalty's pull relative to the data in a leaf is about μ/A ≈ (2Nλ^var/L′)/(N/L′) = 2λ^var on standardised features, so the grid stops at 0.1 (a 20% pull), and below 1e-3 the growth equals λ^var = 0.

### models/

All models implement `fit(X, y, Z, partition=None)` and `predict(X, Z) → pd.Series` indexed by (t, i, j). Predictions are on the correlation scale. All losses and metrics are computed on the correlation scale.

| Model | Leg | Description |
| --- | --- | --- |
| `HARModel` | benchmark | Pooled OLS on `RC_d, RC_w, RC_m`, identity link, predictions clipped to [−1, 1] (BLT endnote 10). Equals `corrforecast`'s `HAR` on the same rows (see Rolling scheme for its fitting sample). |
| `LWShrinkage` | benchmark | Rolling k-day sample correlation shrunk toward its cross-sectional mean, (k, δ) tuned on validation (see LW shrinkage benchmark below). |
| `TreeLeg(kind="gbt" \| "rf")` | 1 | Within each state s, a LightGBM model or random forest on `X` and `Z`, trained on that state's time cluster D_s. Prediction ŷ = f_{ŝ_t}(x, z), clipped to [−0.999, 0.999]. With `regime="off"` it is one global tree model. GBT early stopping uses the last 12 train months, never validation. RF out-of-bag scores are not used. |
| `LocalLinearTree` | 2 | Within each state, a `ModelTree` partition of the feature space, then one regression per leaf, f⁽ˡ⁾(x) = tanh(θ⁽ˡ⁾·x), fitted jointly across the leaves under the penalty P(λ; θ) and, with `psd=True`, the PSD constraint, on that state's time cluster D_s. Each month uses its assigned state's model. With `max_leaves=1` it is one regression per state; with `regime="off"` as well, it is one global regression on the 25 features, a tanh-link analogue of BLT's pooled LASSO. |

**Feature scaling.** Features are standardised with train-window moments only, as `corrforecast`'s LASSO does, so penalties treat all 25 features alike. Coefficients are reported on both the standardised and the original scale.

**Link.** `LocalLinearTree(link="tanh")` is the default: f⁽ˡ⁾(x) = tanh(θ⁽ˡ⁾·x), so predictions of ρ_ijt stay inside [−1, 1]. Fitting is penalized nonlinear least squares on the correlation scale: smooth terms by L-BFGS, the L1 term by proximal gradient (FISTA), warm-started from the Fisher-z ridge solution. `link="identity"` (plain linear, closed form, then clipped like BLT) is a grid option and the ablation of the link.

**Retained from v1, not in the default search:** `PooledLinear` with `augmented` / `credibility` pooling, `SplineVC`, and `HybridModel` (deferred extension). They stay importable and tested, but `GridSearch` does not run them unless asked.

Scale (MUST for n = 500, about 125,000 pairs per month, 48 train months):

- Training subsamples pairs, stratified by (state, leaf) so every leaf keeps at least `min_pairs_per_pool` pairs (default 500). Subsampling is by pair, not by row, so each sampled pair keeps its full history. Sample size is a setting (default 20,000 pairs, about 1 million rows per window; 60,000 in the `leg2` space, where 100 leaves × 500 pairs need 50,000).
- Prediction, assembly and scoring run in chunks of months, so memory stays bounded by one chunk.
- Ridge-based steps (the `ModelTree` split search, identity-link leaves, warm starts) use running sums of XᵀX and Xᵀy per leaf over all pairs. Tanh-link gradients are accumulated over month chunks.

#### Denoised feature set for Leg 2 (theory, v3.2)

*Why.* Every feature is an aggregate of daily realized covariances, each built from 26 fifteen-minute returns (plus the overnight return) for about 500 stocks. With n = 26 ≪ p ≈ 500, the daily rᵀr has rank at most 26 and its correlations are noisy; microstructure noise and asynchronous quotes add bias. If a better daily estimator gives better features, the forecast should improve with the same model.

*Estimator* (Bollerslev, Meddahi and Nyawa, 2019; the 15-minute path of the denoising pipeline's `bmn_factor`, `saf/denoise.py`). On day d, with r (n × p) the intraday returns of the stocks kept that day:

```latex
K_d = \arg\min_{1\le k\le k_{\max}} \log\frac{\operatorname{tr}(r^\top r) - \sum_{j\le k}\lambda_j}{np} + k\,\frac{n+p}{np}\log\frac{np}{n+p}
\quad\text{(Bai–Ng IC}_{p1}\text{)},\qquad W = \text{top-}K \text{ eigenvectors of } r^\top r,\quad f = rW/p
```

```latex
V_k = \sum_t f_{kt}^2,\quad b_{ik} = \frac{\sum_t r_{it}f_{kt}}{V_k},\quad e = r - f b^\top,\quad D_i = \sum_t e_{it}^2,
\qquad \Sigma_d = b\,\operatorname{diag}(V)\,b^\top + \operatorname{diag}(D)
```

k_max = 10 (and K ≤ min(n − 1, p − 1)). Σ_d is positive definite and full rank, unlike rᵀr; comovement runs through K common factors and the rest is idiosyncratic. At n = 26 the variances and covariances are plain sums (pre-averaging needs n ≥ 100). The daily matrix adds the overnight return after the estimator, Cov_d = 252(Σ_d + r_on r_onᵀ); the semicovariance is never denoised (252 R⁻ᵀR⁻ over the day's rows). Each day is estimated once, on the cross-section of its month's return block.

*Features.* The 25 features are rebuilt from Cov_d with the raw build's horizons, weights, sector means and FRC (`saf.pairs`, through `saf.daily_store.MatrixWindow`), on exactly the raw panel's pairs: RC_h, ExpRC_h, ExpScRC_h and FRC_h change; RC_h_neg, ExpRC_h_neg, ExpScRC_h_neg do not. With `estimator="rcov"` (Σ_d = rᵀr) the rebuild equals the raw features (a test). The target is unchanged (raw next-month realized correlation), as are HAR, LW and Leg 1, so every R² compares forecasts of the same quantity on the same rows.

*In the model.* `Panel.Xd` (`features/denoised/`, missing values take the raw feature) is Leg 2's alternative feature set, `Config.features ∈ {raw, denoised}`, a searched component (`denoised`): in the `leg2` coordinate search it is chosen right after the HMM (stage 1b) and the tree, penalties and per-leaf tuning are then tuned on it; the one-at-a-time ablation switches it back to raw. The tree and leaf fits are cached per feature set. `leg2_denoised` is reported as a family.

#### LW shrinkage benchmark (theory, v3.2)

HAR is a regression on three lagged correlations. A natural non-regression benchmark is a shrunk sample correlation matrix (Ledoit and Wolf, 2004, "Honey, I shrunk the sample covariance matrix"), which corrects the noise in a sample estimate by pulling it toward a structured target. For pair (i, j) and origin month t:

```latex
\hat Y^{\text{LW}}_{ij,t} = (1-\delta)\,\hat\rho^{(k)}_{ij,t} + \delta\,\bar\rho^{(k)}_t,
\qquad \bar\rho^{(k)}_t = \frac{1}{|\mathcal P_t|}\sum_{(i,j)\in\mathcal P_t}\hat\rho^{(k)}_{ij,t}
```

ρ̂^(k) is the realized correlation over the last k trading days up to month t's end (15-min plus overnight returns, as the features and the target); ρ̄^(k)_t is the constant-correlation target, the month's mean over its pairs. The matrix form is (1 − δ)R̂ + δ[(1 − ρ̄)I + ρ̄11ᵀ], a convex combination of a correlation matrix and a constant-correlation matrix, hence itself a correlation matrix when R̂ is one.

*Tuning differs from LW.* LW's δ is the analytic minimiser of an expected Frobenius loss on the covariance scale under i.i.d. returns. Here (k, δ) are chosen on the validation months by the loss every model is selected on:

```latex
(k^*, \delta^*) = \arg\min_{k\in\mathcal K,\ \delta\in\{0, 0.05, \dots, 1\}} \sum_{t\in\text{val}}\big\lVert \hat Y^{\text{LW}}_t(k,\delta) - Y_t\big\rVert_F^2
```

then frozen for the test block. 𝒦 = {1, 5, 21} from RC_d, RC_w, RC_m, plus {10, 42, 63, 126, 252} from `features/sample_corr/` when built (`data/scripts/build_sample_corr.py`; a pair needs 60% of k common kept days). δ = 0 is the plain sample correlation (persistence at horizon k), δ = 1 the cross-sectional mean. Tuning scores unprojected forecasts (the convex combination is already almost a correlation matrix); the reported forecasts are projected like every other model's. A missing ρ̂ takes the month's mean. LW uses no fitted coefficients and never reads y when predicting.

### penalty/

The training objective for Leg 2 (see Objective) adds P(λ; θ) over the leaf coefficients θ = {θ⁽¹⁾, θ⁽²⁾, …, θ⁽ᴸ⁾} within a state:

```latex
P(\lambda;\theta) = \lambda^{\text{var}}\,\widehat{\operatorname{Var}}\big(\theta^{(1)},\dots,\theta^{(L)}\big)
  + \sum_{l=1}^{L} \lambda_l \Big( \rho_l \lVert \theta^{(l)} \rVert_1 + \tfrac{1-\rho_l}{2} \lVert \theta^{(l)} \rVert_2^2 \Big),
\qquad
\widehat{\operatorname{Var}}(\theta) = \frac{1}{L}\sum_{l=1}^{L} \lVert \theta^{(l)} - \bar\theta \rVert_2^2,
\qquad
\bar\theta = \sum_{l=1}^{L} w_l\, \theta^{(l)},\quad w_l = \frac{n_l}{\sum_k n_k}
```

n_l is the size of leaf l: its number of training rows (pair-months) within the state's cluster D_s.

- **Cross-leaf variation** (λ^var): keeps local models from differing much from each other. λ^var → ∞ gives one shared θ per state (the "no tree" fit on the same rows); λ^var = 0 gives independent leaves.
- **Per-leaf elastic net** (λ_l, ρ_l): each θ⁽ˡ⁾ gets its own lasso, ridge or elastic-net penalty. ρ = 1 is lasso, ρ = 0 is ridge. The intercept is excluded from the elastic net but included in the variance term.
- **Per-leaf tuning is the target design.** Leaves differ in size and noise, so one (λ, ρ) cannot suit them all. The shared (λ, ρ) chosen on validation is the starting point. Each leaf's (λ_l, ρ_l) is then tuned in one coordinate pass on the inner walk-forward folds of the train window (Leakage rule 4), holding the other leaves fixed and searching the same λ and ρ grids. Tuning stays within a state, because the variance term couples only the leaves of one state.
- **Runtime fallback.** Per-leaf tuning has a time budget (`per_leaf_budget_s`, default 20% of the Leg 2 search time per window). If the run with per-leaf tuning does not fit within the 5-minute test limit or the budget, ship the shared (λ, ρ) only. Then set `per_leaf_penalty=False` as the default, keep the code path behind the flag if it exists, and record per-leaf tuning under "Further work" in `DECISIONS.md`.
- **θ̄ is weighted by leaf size**, so the centre the leaves shrink toward is dominated by the leaves with the most evidence. A small, noisy leaf cannot drag the centre. The variance term itself stays unweighted (1/L): the data loss for leaf l grows with n_l but its penalty does not, so small leaves are shrunk toward θ̄ relatively more than large ones. That is the credibility behaviour we want.

**PSD constraint (`psd=True`).** The predicted training matrices must be valid correlation matrices, Ŷ_t(θ) ⪰ εI for every training month t of the state. The constraint is added to the objective by the augmented Lagrangian of a semidefinite constraint, next to the variance and elastic-net terms:

```latex
\mathcal{L}_\mu(\theta, \Lambda) = \frac{1}{2N}\sum_r w_r\big(y_r - f(\theta^{(l_r)}\cdot x_r)\big)^2 + P(\lambda;\theta)
  + \frac{1}{S}\sum_t \frac{1}{2\mu}\Big(\big\lVert \Pi_+\big(\Lambda_t - \mu(\hat Y_t(\theta) - \varepsilon I)\big)\big\rVert_F^2 - \lVert\Lambda_t\rVert_F^2\Big),
\qquad \Lambda_t \leftarrow \Pi_+\big(\Lambda_t - \mu(\hat Y_t - \varepsilon I)\big)
```

Π₊ keeps the positive eigenvalues; S is the number of off-diagonal entries (so the term is per pair, like the loss); Λ_t ⪰ 0 are the Lagrange multipliers. With Λ = 0 the term is (μ/2S) Σ_t dist²(Ŷ_t, PSD), so with the identity link (Ŷ_t affine in θ) the constrained problem is convex. At the solution Ŷ_t ⪰ εI, Λ_t ⪰ 0 and ⟨Λ_t, Ŷ_t − εI⟩ = 0. If the unconstrained fit is already PSD it is the solution. Matrices are built on at most 150 stocks per month (principal submatrices; a relaxation that keeps the eigen-decompositions small). Forecasts are still projected to the nearest correlation matrix on validation and test (the constraint holds on training months only). Solver details in `DECISIONS.md` (38).

### assembly/

- `to_matrix(pred, t) → Ŷ_t`: clip to [−0.999, 0.999], fill the upper triangle, mirror it, set the diagonal to 1.
- `nearest_correlation(A, eig_floor=1e-6)`: Higham (2002) alternating projections to the nearest correlation matrix (PSD, unit diagonal).
- Must handle n = 500 in under 2 seconds per matrix.

### evaluation/

- `frobenius_loss(Ŷ, Y)`: squared Frobenius norm over off-diagonal entries, averaged over target months.
- `relative_r2(model, har)` = 1 − SSE_model / SSE_HAR, on the same rows. Each pair appears twice in the Frobenius norm, so equal-weighted (EW) R²_rel equals BLT's EW R²_OOS (eq. 4) computed on the PSD-projected pair predictions.
- The value-weighted (VW) version uses `corrforecast.evaluation.metrics.value_weights` (eq. 5); it is reported, but selection uses EW.
- `report` breaks results down by regime, leaf, sector pair, window and BLT sub-period (`evaluation.subperiods`).
- `write_corrforecast_predictions(out_dir)` writes the projected test predictions in `corrforecast`'s §5.4 format to corrlib's **own** folder (default `artifacts/corrlib/<run>/forecasts/predictions/year=<Y>/part-<YYYY-MM>.parquet`, one file per test block): `month, target_month, i, j, target, cap_i, cap_j, window` and one column per model. It never writes into the `corrforecast` run's folder. `corrforecast` reads the files through its `external` model type (`params.path` = `out_dir`). This way `corrforecast`'s `r2_table`, `dm_table` and applications (pairs trading, equity premium, risk targeting, GMV) run unchanged on corrlib's models.
- **Second benchmark: LW-style shrinkage** (`models/shrinkage.py`, DECISIONS 44). Ŷ = (1 − δ)·ρ̂^(k) + δ·ρ̄^(k)_t, the pair's k-day realized correlation shrunk toward its cross-sectional mean of the month (the constant-correlation target of Ledoit and Wolf, 2004); k ∈ {1, 5, 21} from RC_d/w/m plus 10 … 252 days from `features/sample_corr/` when built, δ ∈ {0, 0.05, …, 1}, both tuned per window on the validation months by the Frobenius loss, then frozen for test. Every model gets a second R²_rel with LW in place of HAR (`R2_EW_LW`, `R2_VW_LW` in `oos.csv`; `r2_rel_lw` on validation). Selection still uses R²_rel against HAR (the ranking is the same).
- Outputs of `RollingRunner.evaluate()` (CSV files of `run_corrlib.py evaluate`): `oos` (R²_rel vs HAR and vs LW, DM tests, by sub-period), `breakdown`, `selection`, `ablation`, `coefficients`, `coefficient_stability`, `leaf_equality`, `regimes`, `hyperparameters`, `families`, `trees` (per window, grown tree and state: grown and kept leaves, the inner-fold path), `lw_benchmark` (per window: k, δ and LW's validation R² against HAR), `monthly_loss`, `regime_path`.
- Benchmarks reported alongside HAR: persistence (`RC_m`, this month's correlation), block constant correlation by sector pair, single-index model, and `corrforecast`'s SHAR, SHAR-F and LASSO forecasts read from the same run.

### significance/

The tests answer two questions: is a forecast really better (performance tests), and is the structure behind it real (coefficient tests)? Each choice below follows from four features of the data:

- **Monthly, non-overlapping labels, but persistent errors.** Each label is one calendar month and consecutive labels do not overlap, so there is no built-in moving-average structure. Correlation regimes are persistent, though, so forecast errors and loss differentials are still autocorrelated over a few months.
- **Cross-sectional dependence.** All pairs in a month react to the same market shocks, and pairs that share a stock are directly linked. With about 88,000–125,000 pairs per month there are far fewer independent observations than rows. The month, not the row, is the effective unit.
- **Short time series per window.** Validation has 12 months and each test block 6. Only the 138 concatenated out-of-sample months give a usable time series.
- **Search and selection.** Hundreds of configurations are compared in each window, the tree and lasso support are chosen from the data, and the candidates nest HAR and each other. Naive p-values for the winner would be too optimistic.

So every time-series standard error MUST be HAC (Newey–West with bandwidth ⌊4(T/100)^{2/9}⌋, at least 1, and Bartlett kernel). Small-T tests MUST use Student-t critical values with T − 1 degrees of freedom. Tests MUST be computed on months the tested object was not fitted or selected on.

**`diebold_mariano(loss_model_t, loss_har_t)`.** This tests equal predictive accuracy on the monthly loss differential d_t = ‖Ŷ_t − Y_t‖²_F − ‖Ŷᴴᴬᴿ_t − Y_t‖²_F, with a one-sided p-value for "model beats HAR". The confirmatory test is run once, on the 138 concatenated test months. Per-window validation values are reported as descriptive only.
- *Why Diebold–Mariano.* It tests exactly the quantity we train and select on, the Frobenius loss after PSD projection, so a significant result means the model is better at the job itself. It treats every model as a black box, so one test covers Leg 1, Leg 2 and the benchmarks alike. It needs only that d_t is covariance-stationary. Collapsing each month to one number deals with cross-sectional dependence, because all pairs in a month enter as one observation.
- *Why HAC with a data-driven bandwidth.* Labels no longer overlap, so the 21-lag rule of v2 is gone. A Newey–West bandwidth that grows with T covers the autocorrelation from persistent regimes. The Harvey–Leybourne–Newbold small-sample correction is applied because T is at most 138.
- *Why it is read as a Giacomini–White test.* The forecasts come from estimated models on rolling windows, and several are nested (HAR's columns are inside `X`). Read as Giacomini and White's (2006) unconditional test, it asks whether the model *as estimated on these rolling windows* forecasts better. That is the question that matters, and with rolling (fixed-length) windows the test is valid for nested models too.
- *Why the test blocks are the confirmatory sample.* Validation p-values belong to the configuration that won a search, so they are optimistic (data snooping). The concatenated test months were never used for fitting or selection, so they give the honest result (Leakage rule 5).
- *BLT's cross-stock DM, alongside.* `corrforecast.evaluation.metrics.dm_test` (BLT eq. 6, EW and VW) averages each stock's pair loss differentials and then runs a t-test across stocks. It is reported for comparability with the paper. It is not the primary test, because it treats stocks as independent, while the pairs that make up each stock's average overlap across stocks and share market shocks.

**`clark_west(loss_small_t, loss_big_t, pred_small, pred_big)`.** Used in the ablation table for each "component off" (small model) against "component on" (big model) pair, on the validation months of each window and on the concatenated test months.
- *Why.* In an ablation pair the small model is the big one with a component switched off, so the two are nested. When the extra component is useless, the big model still pays for estimating parameters whose true value is zero, so its loss is slightly higher in expectation. Diebold–Mariano then under-rejects and tends to wrongly keep components switched off. Clark and West (2007) add back the term ‖Ŷ_small,t − Ŷ_big,t‖²_F to correct this. The loss is a sum of squared errors, so the correction applies directly. Same HAC.

**`coefficient_tests(model, window)`.** For each leaf: θ⁽ˡ⁾, Driscoll–Kraay standard errors grouped by month, t-statistics with t(T − 1) critical values, and p-values. On the tanh link, the covariance uses the NLS Jacobian (sandwich form).
- *Why Driscoll–Kraay.* The panel has correlation across pairs within a month and serial correlation across months from persistent regimes. Clustering by pair ignores the first. Clustering by month ignores the second. Two-way clustering misses correlation between different pairs in different months, which persistent market shocks create. Driscoll and Kraay (1998) first average the score across all pairs in each month, then apply Newey–West to that monthly series. This is robust to any form of cross-sectional dependence.
- *Why t(T − 1) critical values.* Driscoll–Kraay's standard theory needs a long time series. Validation has only 12 months. Treating the 12 monthly average scores as the effective sample, with fixed-b style t(T − 1) critical values, keeps the test's size honest at small T, at the cost of power.
- *Why sample splitting.* The tree splits and the lasso support are chosen on the train window. Testing coefficients on those same months is post-selection inference, and the p-values would be too small. So the structure (tree, support) is fixed from the train window, θ is refitted without penalty on the window's validation months, and the test is run there (Wasserman and Roeder, 2009). This is valid because the structure is independent of the data used to test it. Unpenalized, because ridge, variance and lasso shrinkage bias θ toward zero or toward θ̄, and the standard errors would then not be centred on the estimate.
- *Why also a stability summary across windows.* Twelve months give limited power in any single window. `coefficient_tests` therefore also reports, for each feature, the share of the 23 windows in which it is significant and in which its sign agrees with the majority. This is the counterpart of BLT's coefficient shares by year (their Figure 4, `rolling.feature_contributions`).
- *Robustness check.* A moving-block bootstrap over months (block = 3) with `bootstrap=True`. It does not rely on the asymptotics of the sandwich estimator, which helps for small leaves.

**`leaf_equality_test(model, state, window)`.** Wald test, using the Driscoll–Kraay covariance and an F(q, T − 1) reference distribution, that all leaves in a state share one θ. Run on the validation-month refit, like the coefficient tests.
- *Why.* It tests the modelling assumption behind Leg 2 directly: within a regime P(x, Y) is a mixture, so local models are needed. Ablation measures whether the tree *helps forecasts*; this test measures whether the leaves *differ in structure*. If the leaves differ but forecasts do not improve, the variance penalty is pooling them correctly. If forecasts improve but the leaves do not differ, the gain probably comes from something else, such as leaf intercepts acting as a level shift. Sample splitting matters most here, because a tree always finds leaves that differ on the data it was grown on.

**Why there is no in-sample test of one state against two.** A likelihood-ratio test of one HMM state against two has a non-standard distribution: the second state's parameters are not identified when the null is true (Hansen, 1992). The regime assumption is therefore tested by its out-of-sample value instead: `regime` is chosen on validation, `off` against `hmm2` is compared by Clark–West, and Diebold–Mariano runs on the test months.

Further work: data-snooping-robust comparison across the whole search (Hansen's SPA test, or the Model Confidence Set of Hansen, Lunde and Nason, 2011).

### search/

- `RollingRunner(windows)` runs `GridSearch` once per window, then forecasts that window's test block with the selected configuration and stores the forecasts. After the last window it calls the out-of-sample evaluation once.
- `GridSearch(space, window)` fits every configuration on the train months and scores it on the validation months. It returns R²_rel on validation, its standard error, and the Clark–West p-values for the ablation pairs.
- Caches by key: regime fits per (window, regime), partitions per (window, regime, tree config). Models reuse cached partitions. Neighbouring windows share 42 of 48 train months, so convex steps (identity-link ridge, lasso, elastic net) warm-start from the previous window's solutions. Non-convex fits never do (see the leakage audit under Purging and embargo); a window fitted cold must equal the same window fitted warm.
- **Checkpoints (`search/checkpoint.py`).** A window's search can resume after an interruption (a preempted container restarts the same call from scratch). `GridSearch(checkpoint=Checkpoint(folder))` appends what is new since the last write to a chunk file at most every 5 minutes: each `Evaluated` (validation loss and predictions) and each grown tree partition, plus the Leg 2 timings, per-leaf status and tree report. A restarted search loads the chunks and replays its stages: configurations already scored come from the checkpoint, and new ones reuse the saved trees, so only the work since the last chunk is lost. Fitted models are not saved; one needed again (test forecasts) is refitted on its saved partition, a leaf fit rather than a tree. A fingerprint of the window and the search space guards the folder: a checkpoint from another search is cleared. `fit_window` checkpoints to `<run>/checkpoints/window_NNN` and deletes it once the window's result is saved; on Modal each chunk is committed to the volume (DECISIONS 52).
- **Three modes.** `mode="coordinate" (the `leg2` space, v3.2) is described under Hyperparameters and search. `mode="grid"` (the `default` run) evaluates every grid point of each stage and, in the final stage, every on/off permutation of the components. `mode="random"` (the `fast` run) draws a fixed number of points per stage from the continuous ranges (log-uniform for scale parameters; each penalty is null with probability 0.2), then ablates the best configurations one component at a time. Draws are seeded by (seed, window, stage).
- **Ablation (MUST).** Every grid includes the zero or "off" setting of every component, and the search runs over all permutations of on and off (grid mode; one at a time in random mode), so it shows whether any stage is unnecessary. The components are: `regime="off"` (no HMM), `max_leaves = 1` (no tree), λ^var = 0, λ = 0 (no elastic net), `link="identity"`, per-leaf tuning off, `psd=False`, and each leg alone. A space lists its own components (`SearchSpace.components`): the `leg2` space ablates only hmm, tree, var, enet and per_leaf, because link, PSD and the legs are fixed there; the selection rule counts only those, and configurations outside the space (the BLT lasso, with the identity link and no PSD) are reported but never selected. `ablation_table()` reports, per window and pooled over windows, for each component: the best configuration with it off and with it on, the difference in R²_rel, the Clark–West p-value, and the share of windows in which the component was kept.

By default the search in each window runs in stages, following the hyperparameter groups:

1. **HMM (set 1):** `regime` ∈ {`off`, `hmm2`, `hmm3`, `hmm4`} (K), using Leg 2 with `max_leaves=1` and mid-range penalties. Keep the best on validation, and always keep `off` for the ablation.
   A BLT-style pooled lasso (no regime, one leaf, identity link, ρ = 1, λ over the grid) is also evaluated, as a candidate and as the "BLT lasso" row of the results.
2. **Leg 1 (set 2.1):** with the HMM fixed, the tree-model grid.
3. **Leg 2 (set 2.2):** with the HMM fixed, first the tree size (max leaves, min leaf pairs), then the penalty coefficients, link and PSD constraint, then per-leaf tuning.
4. **Final:** compare the best configuration of each leg and of each ablation on validation, then apply the selection rule.

A `full_grid=True` setting runs the joint grid instead, for small universes.

## Objective, constraints and metric

Models are trained on the squared Frobenius loss plus the penalty, subject (Leg 2, `psd=True`) to the PSD constraint on the training matrices. The PSD projection is also applied after prediction. Models are selected by relative R² against HAR on validation, backed by significance tests.

Training objective, with τ = 48 training months:

```latex
\mathcal{L}(\theta) = \frac{1}{\tau}\sum_{t=1}^{\tau} \big\lVert f(X_t;\theta) - Y_t \big\rVert_F^2 + P(\lambda;\theta)
\quad\text{s.t.}\quad \hat Y_t = f(X_t;\theta) \in \mathrm{PSD}_{n\times n},
\qquad
f_{ij}(x_{ij,t}) = f^{(l)}(x_{ij,t}) \ \text{if}\ x_{ij,t} \in \text{bin}^{(l)},\quad f^{(l)}(x) = \tanh(\theta^{(l)} \cdot x)
```

- The norm is squared, so the loss splits into per-pair squared errors on the correlation scale. Each leaf's tanh-link regression optimizes its share of the objective exactly; no Fisher-z approximation is involved in the final fit. This is the same pooled squared-error loss as BLT's eq. (3), with local models and a different penalty.
- P(λ; θ) is defined in penalty/. Leg 1 tree models carry their own regularization (leaf size, learning rate, early stopping) instead.
- Constraint: Ŷ_t must be a valid correlation matrix: symmetric, unit diagonal, all eigenvalues ≥ ε (default ε = 1e-6). The tanh link guarantees entries in [−1, 1], but not PSD. Leg 2 enforces it during training by the augmented Lagrangian of penalty/ (`psd=True`, a searched component); Leg 1 cannot. Because a constraint on training months does not guarantee it on new months, `assembly.nearest_correlation` also applies it to every predicted matrix before scoring.
- Metric, on the same rows for both models (validation months for selection, concatenated test months for the final result):

```latex
R^2_{\text{rel}} = 1 - \frac{\sum_t \lVert \hat Y_t - Y_t \rVert_F^2}{\sum_t \lVert \hat Y^{\text{HAR}}_t - Y_t \rVert_F^2}
```

R²_rel > 0 means the model beats HAR; the Diebold–Mariano p-value says whether the gap is significant. The same ratio with the LW benchmark in the denominator, on the same rows, is reported next to it (selection uses HAR; with a fixed benchmark the ranking of candidates is the same):

```latex
R^2_{\text{rel,LW}} = 1 - \frac{\sum_t \lVert \hat Y_t - Y_t \rVert_F^2}{\sum_t \lVert \hat Y^{\text{LW}}_t - Y_t \rVert_F^2}
```

## Hyperparameters and search

Grouped as on the whiteboard: 1 = HMM, 2.1 = Leg 1 (tree models), 2.2 = Leg 2 (model tree and local regressions). All are fitted on the train window and tuned on the validation year of each window. Values in **bold** are the "off" settings used for ablation.

| Set | Parameter | Grid (`default`) | Random range (`fast`) |
| --- | --- | --- | --- |
| 1. HMM | Number of states K (`regime`) | **off** (K = 1), hmm2, hmm3, hmm4 | same (all evaluated) |
| 1. HMM | Input set (`regime="hmmK:<set>"`, DECISIONS 16a) | rc_ew alone (set A); others with `--hmm-inputs A,D,Fd` | same |
| 2.1 Leg 1 | Kind | gbt, rf, **off** | gbt or rf, 6 draws |
| 2.1 Leg 1 | GBT: learning rate; num leaves; min child rows | 0.03 / 0.1; 15 / 63; 500 / 5,000 | log-uniform 0.02–0.2; 7–127; 200–20,000 |
| 2.1 Leg 1 | RF: min samples per leaf; max features | 50 / 1,000; 0.3 / 0.6 | log-uniform 20–5,000; uniform 0.2–0.8 |
| 2.2 Leg 2 | Max leaves per state (number of local models) | **1**, 2, 4, 8, 16 | 1, and 5 draws from 2, 4, 8, 16 |
| 2.2 Leg 2 | Min leaf size (distinct pairs; floors of 12 months and pairs × 12 rows) | 1,000, 5,000 | log-uniform 500–10,000 |
| 2.2 Leg 2 | Cross-leaf variance λ^var | **0**, 1e-2, 1e-1, 1, 10, 100 | **0** (p = 0.2) or log-uniform 1e-2–1e2 |
| 2.2 Leg 2 | Elastic net strength λ | **0**, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1 | **0** (p = 0.2) or log-uniform 1e-5–1e-1 |
| 2.2 Leg 2 | Elastic net mix ρ (0 = ridge, 1 = lasso) | 0, 0.2, 0.5, 0.8, 1 | uniform 0–1 |
| 2.2 Leg 2 | Per-leaf penalty tuning | True (see the runtime fallback in penalty/), **False** | same |
| 2.2 Leg 2 | Link | tanh, **identity** | either |
| 2.2 Leg 2 | PSD constraint in training | True, **False** | either |
| 2.2 Leg 2 | Leg on/off | on, **off** | same |

**Leg 2 search (`leg2` space, `leg2_space()`, DECISIONS 42).** Leg 1 is off; link tanh, PSD constraint on, max leaves 100 (ceiling: penalized splits and the inner-fold path decide the size; DECISIONS 45), min leaf 500 pairs, 60,000 training pairs. Searched: HMM (off / hmm2, or more regimes with `--hmm-inputs`), tree on (100) / off (1), per-leaf tuning on / off, and three penalty grids, each rounded to 2 significant digits.

| Parameter | Grid (`leg2`) |
| --- | --- |
| λ^var (tree on only) | **0** and 14 log-spaced values 1e-2 … 1e2 (15; DECISIONS 51) |
| λ | **0** and 14 log-spaced values 1e-5 … 1e-1 (15) |
| ρ (λ > 0 only) | 0, 1/14, …, 1 (15; includes 0.5) |
| Per-leaf (λ_l, ρ_l) | the same λ and ρ grids per leaf, within the per-leaf time budget |
| Tree growth floor `min_rel_gain`; full re-scoring every ×`refresh_growth` leaves | 1e-7; 1.1 (fixed) |
| Elastic net λ while growing the tree (`split_lam`) | 0 (fixed; λ is tuned on the fixed tree in step 3) |
| λ^var of the tree growth (`split_lam_var`, penalized splits) | 0, 1e-2, 1e-1 (3; one tree each; DECISIONS 50) |

The joint grid has about 3,400 penalty settings (15 × 15 × 15), so the search is staged (coordinate search): 1. HMM on/off at λ = 1e-3, ρ = 0.5, one leaf; 2. tree on/off: one tree per λ_var of growth in {0, 1e-2, 1e-1} (`split_lam_var`), the best one then fixed; 3. sweeps of λ_var, then λ, then ρ over their whole grids, the others at the current best, twice; 4. per-leaf tuning on/off; 5. one-at-a-time ablation of hmm, tree, var, enet, per_leaf, then the selection rule below, counting only those five components.

Ranges were reviewed on the first full run (DECISIONS 39): λ ≥ 0.1 zeroes every slope on standardised features and λ_var < 1e-2 has no effect, so those values were null in disguise; the relevance of every value is reported after each run (`hyperparameters.csv`: best validation R² with the value, gap to the window's best, share of windows selecting it).

- At least one leg is always on.
- Selection rule, per window: highest validation R²_rel. Among the configurations within one standard error of the best, choose the simplest, meaning the most components switched off. The standard error is the HAC standard error of the mean monthly loss differential against the best configuration over the 12 validation months. A component is kept only if switching it off costs more than one standard error.
- The chosen configuration forecasts its 6-month test block without refitting (see Rolling scheme). The selected configuration may differ between windows; the report lists it per window.
- The out-of-sample report, computed once after the last window, includes R²_rel (EW and VW) overall and by BLT sub-period, the Diebold–Mariano test and BLT's cross-stock DM (with one-sided p-values) against HAR, the ablation table, the hyperparameter relevance table, and (for Leg 2) the per-window coefficient and leaf-equality tests with the stability summary across windows.
- Besides the selected model, five restricted families are forecast on test with their best validated configuration and reported as rows: BLT lasso, Leg 2 without regimes, Leg 1 without regimes, HMM + Leg 1, HMM + Leg 2.
- **Tables for an audience.** Every table written for the paper and slides ends with notes that define each column (metric, sign convention, test, units) and each row (model or component), so it can be read without the text.

## Leakage rules and invariants

The inputs from `corrforecast` are trusted to be causal (features at origin t use data up to the end of month t; characteristics are lagged by the data team). These rules cover what corrlib itself does; every one is a MUST with its own test.

1. Every fitted object (HMM, model tree, leaf models, tree models, feature standardisation, penalty tuning) is fitted on the current window's train months only. For the HMM this means daily M up to the last trading day of the last train target month, and its input transform uses train moments only.
2. Regime probabilities come from the forward filter. No Viterbi, no forward-backward smoothing. ŝ_t uses ρ̄ only up to d(t), the last trading day of origin month t.
3. Group assignment at prediction time uses only `X` at t (leaf) and `M` up to d(t) (state), never `y` or residuals.
4. Model-tree splits, per-leaf penalty tuning and GBT early stopping use inner walk-forward folds built from the current window's train months only (`TimeSeriesSplit(n_splits=4)` on target months). The HMM used inside an inner fold is refitted on that fold's fitting days only. In every inner fold, every fitting target month is before every checking target month. Calendar-month labels do not overlap, so no gap is needed.
5. Validation months are used only for selection and for the sample-split coefficient tests. Each test block is forecast once, by its window's selected configuration, and the out-of-sample metrics and tests are computed once, after the last window.
6. Every predicted matrix is symmetric, has unit diagonal and minimum eigenvalue ≥ ε.
7. HAR and each candidate are scored on identical rows, and Diebold–Mariano and Clark–West differentials use those same months.
8. Windows follow the Rolling scheme: 48/12/6 target months (train ≥ 36 allowed), step 6, train < validation < test, test blocks tiling the out-of-sample period. Rows are assigned to blocks by target month, and the label-interval purge check of [Purging and embargo](#purging-and-embargo) passes for every window and inner fold.
9. Time-cluster assignment comes from ŝ_t = argmax π_d(t) only, which depends on ρ̄ up to d(t), never on y. Non-convex fits never warm-start across windows.

## Tests and acceptance criteria

All tests run on synthetic data with known structure, so correctness can be checked without market data. A separate smoke test runs `from_corrforecast` on the artifacts of `corrforecast synthetic` + `corrforecast run configs/synthetic_demo.yaml`.

**Synthetic generator** (`tests/synth.py`): produces a monthly pair panel `X` (25 columns named as in `names.ALL_FEATURES`), `y`, `Z`, a daily `M`, and windows with the 48/12/6 scheme. It plants a two-state Markov regime visible in daily `M`, and coefficients of y on x that differ by regime and by a known threshold on one column of `Z`. Labels are generated through the tanh link, y = tanh(θ·x) + noise, clipped to (−1, 1). A `null=True` option plants no regime and no split, for the ablation and significance tests. Test-scale default: about 13 years of months, 40 stocks.

| Test | Pass condition |
| --- | --- |
| Input validation | Misaligned indexes, i ≥ j rows, duplicates, wrong feature names, or windows with wrong lengths, order or overlap raise clear errors |
| corrforecast loader | `from_corrforecast` reproduces `load_pairs` rows and `target` exactly; windows equal `make_splits` (months) |
| Rolling scheme | 48/12/6 months, step 6; test blocks tile the out-of-sample period with no gap or overlap; with 2010-01 to 2026-06 target months there are 23 windows |
| HMM fitted on train | Changing ρ̄ after the last train day leaves the six HMM parameters unchanged |
| HMM fit and order | The same data gives an identical fit; μ_0 < μ_1 after every fit |
| Continuous filter | π_d on validation and test days equals one uninterrupted forward pass from the first fitting day |
| Filtered assignment in training | Train months are assigned by the causal π_d(t), never smoothed probabilities; ŝ_t is identical for all pairs in a month and is not a column of X or Z |
| Time clusters | Each train month is in exactly one cluster (stress if π_d(t)(1) > 0.5, else calm); D_s holds exactly that cluster's rows; the prediction uses f_{ŝ_t}; a window with under 12 train months in either state falls back to `regime="off"` and the report says so |
| Purge check | Label intervals read from `labels.parquet` never reach a cut-off across train/validation/test or inner folds; corrlib's dropped rows equal the counts in `splits.json`; with calendar-month labels the purge removes no rows; a planted 2-month label horizon makes it drop exactly the last train month |
| Walk-forward only | Inner folds are time-ordered; a shuffled split raises an error |
| Warm start | Each window fitted cold equals the same window fitted with cross-window warm starts |
| Inner-fold HMM | Changing ρ̄ on an inner fold's checking days leaves that fold's HMM unchanged |
| Forward filter | Equals hmmlearn forward variables; changing future days of ρ̄ leaves π_d unchanged; a missing day applies only π_d = π_{d−1}P |
| Month state | ŝ_t equals argmax π_d(t) on the last trading day of month t |
| Regime recovery | Filtered states match planted states with accuracy ≥ 0.85 |
| State ordering | State labels identical across refits on overlapping windows |
| No-regime case | `regime="off"` runs end to end with one cluster |
| Model tree recovery | Finds the planted split feature (FRC_m) and threshold within 5% |
| K states | K-state fits order the means; `p_stress` is the top state's probability; fallback steps down one state at a time and inner folds use the effective K |
| PSD constraint | Gradient of the augmented-Lagrangian term matches finite differences (both links, nonzero multipliers); on data whose unconstrained fit is far from PSD the constrained fit is PSD (violation ≤ 1e-5), no feasible grid point has lower loss, and the constraint binds; an inactive constraint changes nothing |
| Random search | Draws stay inside the ranges, a window's search is reproducible, the one-at-a-time ablation runs |
| Relevance and families | `hyperparameters` and the family rows are reported; shares selected sum to ≤ 1 per hyperparameter |
| Sufficient statistics | Ridge from running sums matches sklearn `Ridge` to 1e-8 |
| Tanh link | Predictions lie in (−1, 1); on noise-free synthetic data the fit recovers θ within 1e-3; the gradient matches finite differences |
| Variance penalty | λ^var → ∞ makes all leaf θ equal (within 1e-6) to the size-weighted pooled fit; λ^var = 0 reproduces independent leaf fits; θ̄ equals the n_l-weighted mean, with n_l the leaf's row count in D_s |
| Per-leaf tuning | Uses inner folds of the train window only; never worse than the shared (λ, ρ) on the inner folds; respects `per_leaf_budget_s` and falls back to the shared values when the budget runs out |
| Elastic net | ρ = 1 with large λ zeroes coefficients exactly; ρ = 0 matches ridge; λ = 0 matches unpenalized NLS |
| Tree leg | With `regime="off"`, `TreeLeg` equals a plain global LightGBM / RF fit on the same rows |
| HAR parity | `HARModel` fitted on train + validation equals `corrforecast`'s `HAR` OLS forecast on the test rows to 1e-10 |
| No y at prediction | `predict` gives identical output when `y` is removed |
| No refit after selection | Test-block forecasts equal the selected configuration's train-window fit applied to test rows |
| Assembly | Output symmetric, unit diagonal, min eigenvalue ≥ ε; n = 500 in < 2 s |
| Metric | Relative R² of HAR against itself = 0; EW R²_rel equals `corrforecast`'s `r2_oos` on the same projected predictions |
| Prediction export | `write_corrforecast_predictions` output is read by `corrforecast`'s `external` model type and `load_predictions` without changes, and nothing is written inside the `corrforecast` run folder |
| Diebold–Mariano | HAR against itself gives p ≈ 1 (no rejection); empirical size ≤ 0.10 at the 5% level on null synthetic data; uses the Newey–West bandwidth rule and the Harvey–Leybourne–Newbold correction |
| Clark–West | On nested null data (the extra component is useless) size ≤ 0.10; rejects when the planted component is switched on; equals Diebold–Mariano when the two forecasts are identical |
| Coefficient tests | On planted data, true nonzero coefficients reject at 5% and planted zeros do not, in ≥ 80% of 50 seeds; the tests use only validation months; on the identity link, Driscoll–Kraay matches statsmodels OLS with `cov_type="hac-groupsum"` (grouped by month) to 1e-8 |
| Leaf equality | Rejects in the planted-split state; on null data with a tree forced to grow, size ≤ 0.10 (this checks the sample splitting) |
| Ablation | On null data the selection switches off the HMM and the tree in most windows; on planted data it keeps both; `ablation_table` has a row per component |
| End-to-end | On synthetic data, `LocalLinearTree` beats `HARModel` out of sample (R²_rel > 0, Diebold–Mariano p < 0.05) |
| Inner fold order | In every inner fold, every fitting target month is before every checking target month, all inside the train window |
| Scale | Every leaf keeps at least `min_pairs_per_pool` sampled pairs; chunked prediction equals unchunked prediction exactly |
| HMM input sets (v3.2) | Set A equals the original model bit for bit; multi-column fits standardise on fitting days only and stay causal; a fallback keeps the input set; a missing column raises a clear error |
| HMM diagnostics | Separation, uncertain share, durations, months per state and BIC equal the fitted model's; the stress indicator's threshold ignores later days |
| Penalized splits | `penalty=None` reproduces the previous trees exactly; the coordinate-descent fit satisfies the KKT conditions and matches the closed form as ρ → 0; the variance term equals 2N·`Penalty.value`; λ^var → ∞ keeps one leaf; identity-link gain equals the ridge gain with Nλ; ρ = 1 gives sparse children; the IRLS gain ranks splits like a brute-force refit; the planted split is recovered and no-structure data keeps one leaf; leaf maps are nested; rows outside the fit and the folds never move the tree |
| Leg 2 grid | Grid sizes and rounding; the coordinate search runs every stage with Leg 1 off; λ^var is irrelevant without the tree; ablation and selection count only the space's components |
| Denoised features | The BMN port equals the denoising pipeline's `bmn_factor` (15-min path) to 1e-10; Bai–Ng recovers planted factors; Σ is PD and full rank; `rcov` rebuilds all 25 raw features; BMN changes the covariance features but not the semicovariance ones; the loader aligns `features/denoised/` to X and fills gaps with raw values; stage 1b scores both sets with separate fits |
| LW benchmark | δ = 0 / 1 give the sample correlation / the month's mean; tuning recovers a planted (k, δ); SC_<k> columns join the candidates; every model gets R²_rel against both benchmarks and the BLT lasso row is present |

Done means: all tests pass, `pytest` runs in under 5 minutes, and `examples/run_synthetic.py` prints the per-window selection table, the ablation table and the out-of-sample report with significance tests.

## Build order

Six milestones; each ends with its tests passing before the next starts.

1. **Foundations**: package layout, monthly synthetic generator (tanh labels, daily M, null option), `inputs/` (`from_corrforecast`, windows, validation), `evaluation/` (including `corrforecast` export), `assembly/`, `HARModel`.
2. **Regime**: everything in [HMM usage](#hmm-usage): the two-state `RegimeModel` on daily ρ̄ fitted on the train window, state sorting, continuous forward filter, month-end states and `month_table`, the 12-month fallback, and `regime="off"`.
3. **Leg 2 core**: `penalty/` (variance and elastic net), tanh-link penalized NLS, sufficient-statistics ridge, train-moment standardisation; `LocalLinearTree` with `max_leaves=1`.
4. **Model tree**: `ModelTree` with leaf-regression CART splits, inner-fold validation and pruning; full `LocalLinearTree` per time cluster; per-leaf penalty tuning.
5. **Leg 1 and significance**: `TreeLeg` (GBT, RF) per state; `significance/` (Diebold–Mariano, Clark–West, Driscoll–Kraay coefficient tests with sample splitting and the window stability summary, leaf equality).
6. **Search and rolling**: `GridSearch` with caching and ablation per window; `RollingRunner` over 23 windows; `CorrelationForecaster`; out-of-sample report; a full-size (n = 500) run on synthetic data.
7. **v3.2 extensions**: HMM input sets and diagnostics; penalized split criterion with nested-path size selection; the `leg2` space and coordinate search; the LW-shrinkage benchmark and the sample-correlation build; tree-size reports; the BMN-denoised feature set for Leg 2.

## Consistency with the feature pipeline

Checked against `feature/correlation-forecasting-pipeline` (`corrforecast`).

**Already consistent (no change needed):**

| Topic | `corrforecast` | This spec |
| --- | --- | --- |
| Label | Next calendar month's realized correlation, `corr(mean RCov)` (`features/build.py`) | Same; v2's "average daily correlation over 21 days" is corrected |
| Features | 25 BLT features, bounded to [−1, 1] (`features/names.py`) | `X` = all 25; HAR = `RC_d, RC_w, RC_m` |
| Indexing | Samples identified by target month (`load_pairs`) | Same; windows and leakage rules on target months |
| Train/validation lengths | 4 years train, 1 year validation (`ModelConfig.train_years`, `val_years`) | 48 and 12 months |
| Final model | Fitted on train, penalty chosen on validation (`refit_on_train_plus_val: false`) | Same, for every component including the HMM |
| HAR benchmark | OLS on train + validation | Same on test; train-only HAR during validation |
| Standardisation | Train-sample moments (`Lasso`) | Same |
| Insanity filter | Clip to [−1, 1] | tanh link, then clip to ±0.999 and PSD projection |
| Metrics | EW/VW R²_OOS, cross-stock DM (`evaluation/metrics.py`) | Reused for comparability; corrlib adds the monthly Frobenius DM as primary |

**Changes needed in `corrforecast`:**

1. **Rolling windows in months** (`config.ModelConfig`, `models/rolling.make_splits`, `run_rolling`). Replace `train_years`, `val_years`, `refit_frequency_years` with `train_months: 48`, `val_months: 12`, `test_months: 6`, `step_months: 6`. `Split` holds target-month ranges, and predictions are partitioned by test block. The default is the 4/1/0.5-year scheme, and the existing LASSO, SHAR and other models also refit every 6 months, so all benchmarks share corrlib's test blocks. Write the windows to `forecasts/splits.json` so both packages use identical windows. `evaluation.subperiods` can stay in years.
2. **Daily HMM input** (`features/build.py`). Write `features/market_daily.parquet` with one row per trading day: `date`, `rc_ew` (mean off-diagonal daily RC, from the same clipped `cov_to_corr` of the daily RCov), `rc_vw` (cap-weighted mean, previous month-end caps), `rc_disp` (cross-sectional standard deviation of off-diagonal RC), `rv_ew` (mean log daily RV). The data is already in the daily store loop; only the per-day summaries are new. Today only month-level matrices are saved, which gives the HMM 48 observations per window. corrlib's HMM uses only `rc_ew`; the other columns are for reports and further work.
3. **Split variables Z** (`features/build.py`, pair frame). Today the pair frame has `cap_i, cap_j, same_sector`. Add `sector_i`, `sector_j` (GICS 2-digit as integers), and for each stock the characteristics already loaded in `month_inputs`, as of month t: `beta_i, beta_j` (raw) and `size_i, size_j, bm_i, bm_j, rev_i, rev_j, mom_i, mom_j` (rank-transformed to [−1, 1], as in `loading_matrix`), plus `cap_rank_i, cap_rank_j`. Order the two stocks of a pair consistently (i < j already does this), and let corrlib build symmetric pair functions (|a_i − a_j|, a_i·a_j) itself.
4. **Optional:** a `models.specs` entry type `external` that reads corrlib's exported predictions, so `corrforecast run` reports corrlib's models next to BLT's in `r2_oos.csv` and `dm_{ew,vw}.csv` and feeds them to the applications.

## Changes from v1

For the agent updating the existing code in `corrlib.zip` (v1 module and class names in brackets):

| Area | v1 | v3 |
| --- | --- | --- |
| Data frequency | Daily rows, 21-day average label | Monthly rows from `corrforecast` (origin month-end, next calendar month's RC); daily M for the HMM only |
| Inputs | Caller-built `X, y, Z, M, folds` (`inputs.py`) | `from_corrforecast` loader; `X` = BLT's 25 features; Z and M from new `corrforecast` outputs |
| Splits | Walk-forward folds, mean across folds | Rolling windows 48/12/6 months, step 6; selection per window on validation; no refit; out-of-sample evaluated once over all test blocks |
| Assumptions | Implicit | Stated explicitly; each tested by ablation |
| HMM | S ∈ {2, 3, 4}; "S is never 1"; π̃ = π·P²¹ | Simple two-state HMM (calm, stress) on the daily average pair correlation ρ̄_d, raw values, fitted on the train window with a fixed seed; refitted inside inner folds; each month labelled by the most likely state on its last trading day; those labels form hard time clusters that select each state's training rows and pick the prediction model, never a feature; validation chooses only `regime` ∈ {off, hmm2}; month mix, soft memberships, more states or inputs are further work (`regime.py`, `search.py`) |
| Model structure | Seven parallel families | Two legs per state: Leg 1 tree models, Leg 2 local linear model tree |
| GBT / RF | Global, regime probabilities as a feature (`GBTModel`, `RFModel`) | Fitted per state on its time cluster; each month uses its assigned state's model (`TreeLeg`) |
| Local regressions | Linear, `target_space` raw or fisher_z (`ModelTreeRegressor`, `PooledLinear`) | f⁽ˡ⁾(x) = tanh(θ⁽ˡ⁾·x) by default, fitted by penalized NLS on the correlation scale; `link="identity"` as an option. `target_space` / `to_fisher_z` are removed from the public API; Fisher-z is used only inside the split search and warm start |
| Leaf size | Distinct days | Distinct pairs, with a 12-month floor; n_l for θ̄ in rows within the state's cluster |
| Pooling across leaves | Parent shrinkage, augmented levels, credibility | Cross-leaf variance penalty λ^var·Var̂(θ). Augmented and credibility pooling are kept but leave the default search |
| Penalties | Ridge / lasso α, l1 ratio, level multipliers, κ | λ^var with a leaf-size-weighted θ̄; elastic net (λ, ρ) tuned per leaf by default (shared values as the runtime fallback); every grid includes 0 |
| `HybridModel`, `SplineVC` | In the default search | Not in the default search (Hybrid is the deferred RF + regression extension) |
| Inner folds | `TimeSeriesSplit(n_splits=4, gap=21)` on days | `TimeSeriesSplit(n_splits=4)` on target months inside the train window; no gap needed; explicit label-interval purge and `embargo_months` check on every split; warm starts only for convex steps |
| Significance | None | New `significance/` package: monthly Frobenius Diebold–Mariano (Newey–West, HLN) on the concatenated test months, BLT's cross-stock DM for comparison, Clark–West for nested ablation pairs, Driscoll–Kraay coefficient tests and a leaf-equality test on validation months with small-T critical values, stability across windows |
| Search | Three stages: grouping, model and penalty, final | Per window, stages follow sets 1 / 2.1 / 2.2; ablation over every on/off permutation; `ablation_table`; selection prefers fewer components; `RollingRunner` over windows |
| Output | corrlib-only reports | Also `corrforecast`-format predictions, so BLT's evaluation and applications run on corrlib's models |
| Tests | 24 | New tests: loader, rolling scheme, HMM fitted on train, month state, no-regime case, tanh link, variance penalty, per-leaf tuning, elastic net, tree leg, HAR parity, no refit, prediction export, Diebold–Mariano, Clark–West, coefficient tests, leaf equality, ablation |
| Dependencies | — | Adds statsmodels (HAC covariance) and pyarrow (reading `corrforecast` parquet) |

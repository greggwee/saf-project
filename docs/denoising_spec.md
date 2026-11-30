# Denoising specification

**Status:** source of truth for the denoising step. Read this before changing anything under
`src/corrforecast/realized/`. If the code and this document disagree, this document wins: fix
the code, or change this document in the same pull request.

**Scope:** only the step that turns one day of intraday prices into one daily covariance matrix.
Features, models and evaluation are covered in `docs/methodology.md`.

**Papers implemented**

| Short name | Paper | Code |
|---|---|---|
| **QMLE** | Aït‑Sahalia, Fan & Xiu (2010), *High‑Frequency Covariance Estimates with Noisy and Asynchronous Financial Data*, JASA 105(492) | `realized/estimators/qmle.py` (`qmle_afx`) |
| **BMN** | Bollerslev, Meddahi & Nyawa (2019), *High‑Dimensional Multivariate Realized Volatility Estimation*, J. Econometrics 212(1) | `realized/estimators/bmn.py` (`bmn_factor`) |
| Baseline | Bollerslev, Li & Tang (2026), eq. (1): plain realized covariance on 15‑minute returns | `realized/estimators/realized_cov.py` (`realized_cov`) |

---

## 1. Where denoising sits

```
intraday prices (one day) ──► [DENOISING: daily covariance estimator] ──► + overnight ──► daily matrix store ──► features ──► models
                               realized_cov | qmle_afx | bmn_factor          return        daily/cov/<year>.npy
```

- Denoising runs **once per trading day**, **before** any feature is built.
- Everything downstream is identical whichever estimator is chosen. A difference in forecasts
  therefore comes only from how the daily covariance was measured.
- The estimator is chosen in the run config (`realized.estimator`). Nothing else changes.

## 2. The problems being solved

A daily covariance matrix is estimated from the returns of one day. Three things can make
that estimate wrong. Which one dominates depends on how finely the prices are sampled.

| Problem | What happens | Worst at | Fixed by |
|---|---|---|---|
| **A. Microstructure noise** | Each observed price = true price + a small error (bid‑ask bounce, rounding). The error does not shrink with the interval, so it dominates short returns. Variances are overstated; correlations are pulled toward 0. | fine data (seconds, 1‑min) | QMLE (models the noise); BMN (pre‑averaging) |
| **B. Asynchronous trading (Epps effect)** | Stocks quote at different moments. News moves A in one interval and B in the next, so their returns look unrelated. Correlations are pulled toward 0. | fine data, illiquid stocks | QMLE (pairwise refresh time); BMN (refresh time across all stocks) |
| **C. Too few returns per day** | With n returns per day and N stocks, the daily matrix is built from n numbers per stock. At 15 minutes, n = 26 and N is 250–500, so the intraday matrix of hundreds of stocks has rank ≤ 26, and each pair's estimate is very noisy. | coarse data (15‑min) | BMN (factor structure: estimate a few factors well, build every pair from them) |

What each paper does to the data, in one sentence:

- **QMLE** writes down what i.i.d. noise does to returns. It then lets a likelihood split each
  stock's return variance into a true part and a noise part, and throws the noise away. For
  each pair, it gets the correlation from the variances of the sum and the difference of the
  two price series.
- **BMN** assumes most comovement runs through a few common factors. It lines all stocks up in
  time, extracts those factors, and measures factor variances and each stock's loadings in a
  noise-robust way. It then rebuilds the whole covariance matrix as a factor part plus a
  stock-specific part.

### What our simulations show

These were run with the repo's estimators on data from `corrforecast.data.synthetic` (a
factor model with known true covariance), over 19–42 simulated days.

Each figure is the average absolute error of the estimated correlation against the true one.
Lower is better.

| Setting | Plain RCov at that grid | QMLE | BMN |
|---|---|---|---|
| Noisy asynchronous ticks (~1,300 quotes per stock per day, 8 stocks) | 0.157 at 15‑min; 0.214 at 5‑sec | **0.066** (pairwise refresh) | 0.101 |
| Clean 15‑min grid, 30 stocks, little noise | 0.148 | 0.247 (worse: n too small) | 0.250 as implemented (broken, see §8); **0.103** as specified here (factor RCov) |
| Clean 1‑min grid, 30 stocks, little noise | **0.041** | 0.066 | 0.060 (current implementation) |

What follows from these numbers:

1. Denoising is not free. When noise is small relative to the signal per interval, plain
   realized covariance at the same grid can be best. **Always run plain RCov at the same grid as a
   control.**
2. At 15 minutes, problem C dominates. Expect gains from BMN's factor structure, not from
   noise correction. Expect QMLE to roughly reproduce RCov at best.
3. Noise-robustness pays off on fine and asynchronous data. That is the reason for phases 2 and 3
   in §9.

## 3. Inputs

### 3.1 Intraday prices (one file per month, or per stock)

One row per (stock, observation time). The **same schema** carries every granularity: 15‑min
grid, 1‑min grid, or raw quotes. Granularity is a property of the data, not of the code.

| Column (contract name) | Source column in team data | Type | Units / rules |
|---|---|---|---|
| `asset_id` | `permno` | int64 | CRSP PERMNO |
| `timestamp` | `grid_time` | datetime64, tz `America/New_York` (tz‑naive local is also accepted) | time the price applies to; 09:30 ≤ t ≤ session close |
| `price` | `mid` | float64 > 0 | NBBO midquote `(bid + ask) / 2` in $. Rows with null price are dropped |

The mapping is set in the config (`data.intraday_columns`). Extra columns are ignored.

Example: team file `data/taq/wrds_15min/with_overnight/2016-06.parquet`. Values are
illustrative; the extra columns shown are part of the file but not used here.

```
permno  grid_time                   mid      ret_overnight_raw  stale_sec
14593   2016-06-01 09:30:00-04:00   99.87    -0.0031            1.2
14593   2016-06-01 09:45:00-04:00   99.95     NaN               0.4
14593   2016-06-01 10:00:00-04:00   99.71     NaN               2.9
...     (27 rows per stock on a full day: 09:30, 09:45, ..., 16:00)
14593   2016-06-01 16:00:00-04:00  100.12     NaN               0.1
```

Same layout at 1 minute (`data/taq/wrds_1min/with_overnight/`) with 391 rows per stock per full
day. With raw quotes, the times are irregular and differ across stocks.

Requirements by source:

| Source | Rows per stock per full day | Produced by |
|---|---|---|
| 15‑min grid | 27 | `data_getter.py` (default) |
| 5‑min grid | 79 | `data_getter.py --freq 5min` |
| 1‑min grid | 391 | `data_getter.py --freq 1min` |
| raw quotes | hundreds to thousands, irregular | no script yet |

Half‑day sessions end at 13:00, so the grid has fewer rows.

Data quality required before the 1‑minute run (open issues in `data_getter.py`, §8):

- No grid point may use a quote time later than the grid time (`stale_sec ≥ 0`).
- Outlier and wide-spread quotes must be removed.
- Long runs of stale quotes (`stale_sec` of several minutes) should be rare.

### 3.2 Overnight returns (daily table)

These are **not denoised**. They are added to the denoised intraday matrix (§6). They come from
`data/processed/daily.parquet`, built by `corrforecast prepare-saf`.

```
date        asset_id  ret_overnight
2016-06-01  14593     -0.0029        # log(price 09:30 / previous close), dividend-adjusted; NaN on split days
```

### 3.3 Universe and day

- `assets`: sorted array of `asset_id`. This fixes the row and column order of every matrix.
- The trading day being processed, and its session close (16:00, or 13:00 on half days).

### 3.4 In-memory input to an estimator: `DayObservations`

The reader converts one day of the table above into this object (`realized/sampling.py`):

| Field | Type | Meaning |
|---|---|---|
| `date` | Timestamp | trading day |
| `assets` | int64[N] | universe order |
| `times[i]` | float64[n_i] | seconds since 09:30, sorted, unique (the last price wins on duplicate times) |
| `logp[i]` | float64[n_i] | natural log of price at `times[i]` |
| `session_seconds` | float | 23,400 for 09:30–16:00 |

Example for one stock on the 15‑minute grid:

```
times = [0, 900, 1800, ..., 23400]     # 27 values
logp  = [4.58014, 4.58666, 4.58619, ...]
```

A stock with no data that day has empty arrays.

### 3.5 Configuration

```yaml
realized:
  estimator:
    name: bmn_factor                 # realized_cov | qmle_afx | bmn_factor
    params: {sync: native, n_factors: auto, k_max: 10, preaverage: auto}
  semicov_estimator: {name: realized_cov, params: {sampling: 15min}}   # always 15-min, see §7
  include_overnight: true
  annualization: 252
```

`sync: native` and `preaverage: auto` are specified in this document but not built yet (§8,
gaps 1 and 3). Until then, use `sync: 15min` / `sync: 1min` explicitly.

## 4. Outputs

### 4.1 Per day, from the estimator: `DailyEstimate`

| Field | Type | Meaning |
|---|---|---|
| `cov` | float64[N, N] | Intraday integrated covariance for 09:30–close, in log‑return² per day. Not annualised. Overnight not included. |
| `semicov_neg` | float64[N, N] or None | Negative realized semicovariance. Only `realized_cov` provides it (§6). |
| `diagnostics` | dict | See §4.3 |

Invariants every estimator must satisfy (and tests must check):

1. Symmetric. Diagonal > 0 for every stock with usable data.
2. A stock without usable data that day has an **all-NaN row and column**. No other NaN.
3. Correlations implied by `cov` lie in [−1, 1]. Estimators that can violate this must clip.
4. `bmn_factor` and `realized_cov` are positive semi-definite. `qmle_afx` may not be, and says so
   in diagnostics.

Example: 3 stocks, one day, 15‑minute grid. Simulated numbers produced by our code; the true
covariance is shown for reference.

```
realized_cov (15min)                          true covariance
[[ 5.900e-04 -4.064e-05  1.877e-04]            [[4.798e-04 3.821e-05 1.843e-04]
 [-4.064e-05  1.401e-04 -1.508e-05]             [3.821e-05 1.408e-04 2.667e-05]
 [ 1.877e-04 -1.508e-05  3.946e-04]]            [1.843e-04 2.667e-05 4.160e-04]]

qmle_afx (15min grid)
[[ 5.900e-04 -4.831e-05  1.877e-04]
 [-4.831e-05  1.428e-05  4.671e-05]            <- stock 2: 90% of its variance was classed as "noise"
 [ 1.877e-04  4.671e-05  3.946e-04]]              with only 26 returns (problem C; see §5.4)
```

### 4.2 After assembly, on disk: the daily matrix store

`artifacts/<run>/daily/` (`realized/store.py`):

```
assets.npy                 int64[N]                 universe order
meta.json                  estimator name + params, semicov estimator, include_overnight, annualization
cov/<year>.npy             float32[n_days, N, N]    252 × (intraday cov + r_on r_on')
semicov/<year>.npy         float32[n_days, N, N]    252 × (intraday semicov + r_on⁻ r_on⁻')
dates/<year>.npy           datetime64[D][n_days]
diagnostics/<year>.parquet (to build, §8)           one row per (date, asset_id), see 4.3
```

`meta.json` example:

```json
{"estimator": {"name": "bmn_factor", "params": {"sync": "native", "n_factors": "auto"}},
 "semicov_estimator": {"name": "realized_cov", "params": {"sampling": "15min"}},
 "include_overnight": true, "annualization": 252.0}
```

Downstream code only ever reads `cov` and `semicov`. It turns them into correlations with
`cov_to_corr` (correlation = cov_ij / √(cov_ii · cov_jj)).

### 4.3 Diagnostics (per day; per stock where marked)

| Key | Estimators | Meaning | Healthy range |
|---|---|---|---|
| `n_returns` | all | returns per series after synchronisation | 26 (15‑min) … thousands |
| `granularity` | all | detected median spacing of the input, in seconds | 900, 60, … |
| `noise_var` (per stock) | qmle_afx | estimated noise variance a² | small vs IV/n |
| `noise_share` (per stock) | qmle_afx | 2·n·a² / RV: share of RV attributed to noise | near 0 at 15‑min; grows with finer data |
| `at_boundary` (per stock) | qmle_afx | noise estimate hit its lower bound (noise ≈ 0) | common at 15‑min |
| `psd` | qmle_afx | whether the matrix was PSD before any projection | — |
| `n_factors` | bmn_factor | K used that day | 1–5 |
| `preaveraging` | bmn_factor | whether pre-averaging was applied, and `k_n` | off when n < 100 |

## 5. QMLE: Aït‑Sahalia, Fan & Xiu (2010)

### 5.1 Problems addressed

A (i.i.d. noise) and B (asynchronous trading), one pair of stocks at a time.

### 5.2 Idea

Assume observed log price = true log price + independent noise with variance a². Then observed
returns have a known pattern: each return's variance is σ²Δ + 2a², neighbouring returns have
covariance −a², and returns two or more apart are uncorrelated (an MA(1)). Fit σ²Δ and a² by
maximum likelihood. Keep the true part, and throw the noise part away.

### 5.3 Algorithm (per day)

**Step 1. Variances, per stock.** Take returns `y_1..y_n` of one stock, on its own observations
(`variance_source: own`) or on the synchronised grid (`sync`).

```
Ω = v·I + w·T,   T = tridiag(−1, 2, −1),   v = σ²Δ (true variance per return),  w = a² (noise variance)
z = DST-I(y)  (orthonormal discrete sine transform; it diagonalises T exactly)
λ_k = v + w·c_k,   c_k = 2 − 2·cos(kπ/(n+1)),   k = 1..n
minimise  ½ Σ_k [ log λ_k + z_k² / λ_k ]   over v > 0, w ≥ 0
IV = n · v̂         (integrated variance for the day)
```

Solve with vectorised Fisher scoring in log-parameters (`qmle_batch`). The starting values come
from regressing z_k² on (1, c_k), because E[z_k²] = v + w·c_k. This is a two-parameter problem
per series, and many series are solved at once.

**Step 2. Synchronise each pair.**
- On a grid (`sync: native`): the grid already lines up all stocks; use it as is.
- On raw quotes (`sync: pairwise_refresh`): use refresh times. Take a sampling point only when
  both stocks have quoted since the previous one; each stock's price at that point is its last
  quote.

**Step 3. Correlation by polarisation, per pair.** On the synchronised returns, scale each stock to
unit variance with its step‑1 IV on the same data (`ã = y_A/√(IV_A/n)`, likewise `b̃`), then:

```
ρ_AB = [ IV(ã + b̃) − IV(ã − b̃) ] / (4n),   each IV from step 1 (QMLE),   clipped to [−1, 1]
cov_AB = ρ_AB · √(IV_A · IV_B)              IV_A, IV_B from step 1 on each stock's own data (variance_source: own)
```

The DST is linear, so on a shared grid the transform of ã ± b̃ is computed from each stock's
transform. All N(N−1)/2 pairs are solved in batches.

**Step 4. Optional PSD projection.** Clip the correlation matrix's eigenvalues at ε, then rescale
to a unit diagonal (`psd: true`).

### 5.4 Behaviour by granularity

| Input | n per series | What to expect |
|---|---|---|
| 15‑min grid | 26 | Noise is tiny relative to the signal, so â² usually hits its bound and IV ≈ RV. When it doesn't, 26 returns cannot reliably separate noise from signal: the variance estimate becomes unstable (example in §4.1) and the correlation error *rises* (0.247 vs 0.148 for RCov in simulation). Treat it as a **sanity check**, not an improvement. |
| 5‑min grid | 78 | Usable; the noise estimate is still imprecise. |
| 1‑min grid | 390 | Noise is identifiable. Gains depend on how noisy the real midquotes are. |
| raw quotes | hundreds to thousands | The setting the paper was designed for. `pairwise_refresh` is the most data-efficient. |

Extension, not in the paper (to build only if phase 1 shows QMLE is worth keeping): estimate a²
per stock over a whole month (noise is stable across days), then estimate v per day with a² held
fixed. This stabilises QMLE at 15 minutes.

### 5.5 Parameters

| Param | Default | Meaning |
|---|---|---|
| `sync` | `native` on grids, `pairwise_refresh` on quotes | how pairs are lined up |
| `variance_source` | `own` | data used for the diagonal |
| `min_obs` | 10 | a stock with fewer observations that day is NaN |
| `psd` | false | project the matrix to PSD |
| `chunk` | 4096 | pairs per batch (memory) |

No tuning parameters in the estimator itself.

### 5.6 Cost

- Shared grid: one batched solve per day, which is cheap.
- `pairwise_refresh`: about 1 ms per pair, so about 86,000 pairs a day for 417 stocks, or
  roughly 90 s per day per core. Parallelise over days (`realized.n_jobs`).

## 6. BMN: Bollerslev, Meddahi & Nyawa (2019)

### 6.1 Problems addressed

A (including noise that is shared across stocks, `u_it = c_i·g_t + η_it`), B, and above all C
(many stocks, few returns).

### 6.2 Idea

Most comovement runs through a few common factors (market, sectors). Estimate K factors and
each stock's exposure to them carefully. Every pair's covariance then follows from those few
quantities, instead of from 26 noisy cross-products. The result is positive definite by
construction.

### 6.3 Algorithm (per day)

**Step 1. Synchronise all stocks:** native grid, or refresh time across all valid stocks on raw
quotes. This gives returns `r` (n × p), where p = stocks with ≥ `min_obs` observations that day.

**Step 2. Choose K**, if `n_factors: auto`: Bai & Ng (2002) IC_p1 on returns at
`ic_sampling`. **Never sample finer than the input.** On a 15‑minute grid, use the native
returns, with `k_max ≤ min(10, n−1, p−1)`.

**Step 3. Pilot and rotation.** Compute a pilot covariance (realized kernel `mrker`; Parzen
kernel, jittered end points, BNHLS bandwidth). Let `W` (p × K) be the eigenvectors of its K
largest eigenvalues. Factors are `f_t = W′ r_t / p` (n × K).

**Step 4. Factor variances and loadings.**

```
V_k   = Var(f_k)                       variance of factor k over the day
b_ik  = Cov(r_i, f_k) / V_k            loading of stock i on factor k
e_it  = r_it − Σ_k b_ik f_kt           residual
D_i   = Var(e_i)                       stock-specific variance
Σ     = b · diag(V) · b′ + diag(D)     daily covariance (p × p)
```

How `Var` and `Cov` are computed depends on the number of returns (§6.4).

**Step 5.** Put Σ back into the N × N universe order. Stocks dropped in step 1 get NaN rows and
columns.

### 6.4 Behaviour by granularity: the pre-averaging rule

Pre-averaging averages returns over short overlapping windows so that up‑and‑down noise
cancels. It needs enough returns per window, which coarse data does not have.

**Rule** (by n = returns per day after step 1, so it works for any granularity):

| n | Var / Cov in step 4 | Name |
|---|---|---|
| n < `preaverage_min_n` (default 100): 15‑min, 5‑min | plain realized (co)variance: `Var(x) = Σ x_t²`, `Cov(x,y) = Σ x_t y_t` | **factor RCov** |
| n ≥ 100: 1‑min, quotes | pre-averaged: PRV for variances, MRC for covariances, window `k_n = max(3, ⌈θ√n⌉)`, θ = 1/3 | **BMN as in the paper** |

Why this rule:

- With n = 26 and θ = 1/3, the window is k_n = 2. The textbook bias correction then subtracts
  exactly the whole signal, and MRC is identically 0. This is verified, see §8.
- More generally, the correction `ψ1/(2k_n²ψ2)·Σ r r′` also removes a share of the *true*
  variance. That share is 1.0 at k_n = 2, 0.5 at k_n = 3 and 0.11 at k_n = 7 (1‑min).

So for n ≥ 100, the noise term must be estimated in a way that contains no signal. Use the
first-order autocovariance of returns, which is zero for the true price and equals −Ω for i.i.d.
noise:

```
Ω̂ = −1/(2(n−1)) · Σ_t (r_t r_{t+1}′ + r_{t+1} r_t′)            noise covariance estimate
MRC = n/(n−k_n+2) · 1/(ψ2 k_n) · Σ_i Ȳ_i Ȳ_i′  −  (ψ1/(θ_eff² ψ2)) · Ω̂ ,   θ_eff = k_n/√n
Ȳ_i = Σ_{j=1}^{k_n−1} g(j/k_n) r_{i+j},   g(x) = min(x, 1−x)
ψ1 = k_n Σ_{j=1}^{k_n} (g(j/k_n) − g((j−1)/k_n))²,   ψ2 = (1/k_n) Σ_{j=1}^{k_n−1} g(j/k_n)²
PRV = diagonal of MRC
```

At 15 minutes, BMN is therefore a **factor-regularised realized covariance**. It addresses
problem C, which is the main problem there: 0.103 against 0.148 for plain RCov in simulation.

### 6.5 Parameters

| Param | Default | Meaning |
|---|---|---|
| `sync` | `native` on grids, `refresh` on quotes | how stocks are lined up |
| `n_factors` | `auto` | K, or a fixed integer |
| `k_max` | 10 | upper bound for `auto`, also capped at n−1 and p−1 |
| `ic_sampling` | `native` | grid for the Bai–Ng criterion (never finer than the input) |
| `pilot` | `auto` | pilot covariance for the rotation: `auto` = `mrker` if n ≥ 100, else `rcov`; or force `mrker` / `rcov` |
| `preaverage` | `auto` | `auto` (the rule above), `on` or `off` |
| `preaverage_min_n` | 100 | threshold of the rule |
| `theta` | 1/3 | pre-averaging window constant |
| `min_obs` | 10 (grids), 195 (quotes, as in BMN) | stocks below this are dropped for the day |

### 6.6 Cost

About one eigendecomposition and a few matrix products per day. This is cheap at any
granularity. With raw quotes, all-stock refresh time is limited by the least active stock, so
raise `min_obs` to drop illiquid names.

## 7. What is not denoised

- **Overnight return.** It is one number per stock per day, so there is no intraday noise to
  remove. It is added after the estimator: `cov_day = 252·(cov_intraday + r_on r_on′)`. NaN
  overnight (for example on split days) counts as 0.
- **Negative semicovariance** (11 of the 25 features). Neither paper defines a noise-robust
  version, so it always comes from `realized_cov` on the 15‑minute grid. On finer input, the
  15‑minute prices are sampled from the finer grid by previous tick. Building a pre-averaged
  semicovariance is a possible extension; if built, it must state its definition here first.
- **The target** (next month's realized correlation) is built from the same daily matrices, so a
  denoised run also has a denoised target. To score against the 15‑minute target, set
  `models.target_run`, or use `corrforecast compare --target-run`.

## 8. Implementation status against this spec

Already implemented:

- the estimator registry;
- `DayObservations` and `DailyEstimate`;
- refresh time;
- QMLE (batched Fisher scoring, polarisation, pairwise or shared grid, PSD option);
- realized kernel, PRV and MRC;
- Bai–Ng factor count;
- BMN steps 1–5 with pre-averaging always on;
- the daily matrix store;
- overnight assembly.

Gaps to close before relying on denoised runs, in priority order:

| # | Gap | Spec section | Evidence |
|---|---|---|---|
| 1 | BMN always pre-averages. At n < 100 MRC collapses to 0 (verified: `mrc` returns all zeros for n = 26), so `bmn_factor` returns zero variances on 15‑min data. Implement `preaverage: auto`, the factor RCov path and `pilot: auto`. | 6.4 | simulation: var ratio 0.00 |
| 2 | Bias correction uses `Σ r r′`, which removes true variance (about 11% at 1‑min). Replace with the autocovariance-based Ω̂ and enforce k_n ≥ 3. | 6.4 | simulation: variance ratio 0.88 at 1‑min |
| 3 | `sync: native` and `ic_sampling: native` do not exist yet. Detect the input spacing (median gap between a stock's timestamps) and use it; never resample finer than the input. | 3.4, 6.5 | `ic_sampling: 5min` on 15‑min data creates zero returns |
| 4 | The grid always runs to 16:00. On half days the 13:00–16:00 part becomes zero returns. Harmless for RCov, but it distorts QMLE's noise fit and pre-averaging. Use the day's actual last timestamp as the session end. | 3.3 | code review |
| 5 | Diagnostics are not persisted. Write `diagnostics/<year>.parquet` with the §4.3 fields. | 4.2 | — |
| 6 | Defaults in `configs/saf_wrds_1min_*.yaml` and `configs/denoised_*` predate this spec. Update them to the §5.5 and §6.5 defaults. | 5.5, 6.5 | — |
| 7 | Input quality, in team code: `data_getter.py` can stamp a grid point with a later quote at the open, and applies no outlier or spread filter. Fix before the 1‑minute pull. | 3.1 | `stale_sec < 0` reproduced with `build_day_grid` |

Tests to add with these changes:

- MRC at n = 26 equals plain RCov when pre-averaging is off.
- `bmn_factor` on 15‑min synthetic data has PSD output and variance ratio ≈ 1.
- The pre-averaged estimator with Ω̂ is unbiased (within 5%) without noise at 1‑min.
- Half-day sessions produce no trailing zero returns.

## 9. How to run the experiments

| Phase | Input | Runs (all on the same universe and dates) | Question answered |
|---|---|---|---|
| **1. 15‑min** (now) | `data/taq/wrds_15min` | `realized_cov` (paper), `bmn_factor` (= factor RCov), `qmle_afx` (sanity check) | Does factor regularisation (problem C) improve forecasts? |
| **2. 1‑min** | `data_getter.py --freq 1min` | `realized_cov` 1‑min (control), `realized_cov` 15‑min, `qmle_afx`, `bmn_factor` | Does noise-robust use of finer data beat both the 15‑min baseline and naive 1‑min? |
| **3. raw quotes** | new pull from TAQ `complete_nbbo` | as phase 2, with `pairwise_refresh` / `refresh` | Only if phase 2 shows gains |

Rules for every comparison:

- **Same target.** Score all runs against one realized target: `corrforecast compare <runs…>
  --target-run <run>`. Do this once with the 15‑min baseline as target and once with the best
  denoised run as target.
- **Check the daily layer before the forecasts.**
  - Signature plot: average daily RV and correlation against the sampling interval. It should
    flatten for the denoised estimators.
  - Distribution of `noise_share` and `n_factors`.
  - Share of QMLE matrices that are not PSD.
  - Correlation between denoised and plain daily correlations. It should be high at 15‑min and
    lower at 1‑min.
- **Keep the config of each run.** It is written to `artifacts/<run>/config.resolved.yaml`.

## 10. Code interface (for implementers)

```python
# realized/estimators/base.py
class CovEstimator(ABC):
    name: ClassVar[str]                      # registry key used in configs
    provides_semicov: ClassVar[bool] = False
    def estimate(self, obs: DayObservations) -> DailyEstimate: ...

@register
class MyEstimator(CovEstimator):
    name = "my_estimator"
    def __init__(self, **params): ...        # every param must appear in this spec's parameter tables
```

- One estimator = one module in `realized/estimators/`, registered with `@register`.
- Estimators never read files, never add overnight returns, and never annualise. Those steps
  happen in `realized/compute.py` and are shared by all estimators.
- Every new parameter or behaviour is documented here first, in the same pull request.

## Notation

| Symbol | Meaning |
|---|---|
| n | returns per series per day after synchronisation |
| N, p | stocks in the universe, and stocks with usable data that day |
| RV, RCov | realized variance / covariance: sums of squared / cross-multiplied returns |
| IV | integrated variance: the true variance of the efficient price over the day |
| a², Ω | noise variance (one stock) / noise covariance matrix |
| K | number of factors |
| k_n, θ | pre-averaging window length, and the constant setting it |
| refresh time | a sampling time at which every stock involved has quoted since the previous one |

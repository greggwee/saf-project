# Denoising specification

Source of truth for the denoising step: one trading day of intraday prices in, one daily
covariance matrix out. Code lives in `src/corrforecast/realized/`. If code and this document
disagree, fix one of them in the same pull request.

Methods:

- **QMLE**: Aït‑Sahalia, Fan & Xiu (2010), JASA 105(492). Estimator `qmle_afx`.
- **BMN**: Bollerslev, Meddahi & Nyawa (2019), J. Econometrics 212(1). Estimator `bmn_factor`.
- **Baseline**: plain realized covariance, Bollerslev, Li & Tang (2026) eq. (1). Estimator `realized_cov`.

---

## 1. Inputs

### 1.1 Intraday prices

One row per stock per observation time. One schema for every granularity.

| Column | Team column | Type | Rule |
|---|---|---|---|
| `asset_id` | `permno` | int64 | CRSP PERMNO |
| `timestamp` | `grid_time` | datetime, America/New_York | 09:30 ≤ t ≤ session close |
| `price` | `mid` | float64 > 0 | NBBO midquote; rows with null price are dropped |

Example (`data/taq/wrds_15min/with_overnight/2016-06.parquet`, illustrative values):

```
permno  grid_time                   mid
14593   2016-06-01 09:30:00-04:00   99.87
14593   2016-06-01 09:45:00-04:00   99.95
14593   2016-06-01 10:00:00-04:00   99.71
...
14593   2016-06-01 16:00:00-04:00  100.12
```

| Granularity | Rows per stock per full day | Source |
|---|---|---|
| 15‑min grid | 27 | `data_getter.py` |
| 5‑min grid | 79 | `data_getter.py --freq 5min` |
| 1‑min grid | 391 | `data_getter.py --freq 1min` |
| raw quotes | irregular, hundreds to thousands | new TAQ pull |

Requirements:

- No price may come from a quote time later than its timestamp.
- Outlier and wide-spread quotes are removed upstream.
- The session ends at the day's last timestamp across stocks, rounded up to the minute and
  capped at the configured close: 16:00, or 13:00 on half days. No returns are created after it.

### 1.2 Overnight returns, calendar and universe

The overnight return is log(09:30 price / previous close), one value per stock-day. It is not
denoised; it is added after the estimator (§5); a missing value adds nothing. It comes, with
the trading calendar and the universe, from the daily panel or from the intraday files:

| Source | Config | Overnight return | Calendar and universe |
|---|---|---|---|
| intraday files, adjusted (default) | `data.intraday: data/taq/wrds_15min/adjusted`, `data.daily` unset, `data.overnight_column: ret_overnight_adj` | first non-null value of that column per stock-day: adjusted for splits and distributions, `ret_overnight_raw + log(dlyfacprc) + log((1+dlyret)/(1+dlyretx))` from CRSP `dsf_v2` (`data/scripts/adjust_overnight.py`) | days with at least two prices per stock (monthly membership of the files) |
| intraday files, raw | `data.intraday: data/taq/wrds_15min/with_overnight`, `data.daily` unset, `data.overnight_column: ret_overnight_raw` | not dividend-adjusted; NaN on split days if `data_getter.py` ran with `--crsp-dsf-dir` | as above |
| daily panel | `data.daily: data/processed/daily.parquet` (built by `corrforecast prepare-saf` from CRSP) | `ret_overnight`: dividend-adjusted, NaN on split days | days and stocks of the panel (daily S&P 500 membership) |

The intraday prices of `adjusted/` and `with_overnight/` are identical; only the overnight
columns differ.

```
date        asset_id  ret_overnight
2016-06-01  14593     -0.0029       # log(09:30 price / previous close); NaN on split days
```

The universe is then all stocks (`universe_rule: all`) or those present on at least
`balanced_min_coverage` of the days (`balanced`), unless `data.universe` lists them.

### 1.3 Config

```yaml
data:
  intraday: data/taq/wrds_15min/adjusted
  intraday_columns: {asset_id: permno, timestamp: grid_time, price: mid}
  overnight_column: ret_overnight_adj   # or ret_overnight_raw, or daily: data/processed/daily.parquet
  universe_rule: balanced
  balanced_min_coverage: 0.99
realized:
  estimator:
    name: bmn_factor          # realized_cov | qmle_afx | bmn_factor
    params: {sync: native}
  semicov_estimator: {name: realized_cov, params: {sampling: 15min}}
  include_overnight: true
  annualization: 252
```

### 1.4 What the estimator receives: `DayObservations`

| Field | Type | Meaning |
|---|---|---|
| `date` | Timestamp | trading day |
| `assets` | int64[N] | universe order (row/column order of every matrix) |
| `times[i]` | float64[n_i] | seconds since 09:30, sorted, unique |
| `logp[i]` | float64[n_i] | log price at `times[i]` (empty if no data) |
| `session_seconds` | float | seconds from 09:30 to the session end |

---

## 2. Outputs

### 2.1 Daily covariance matrix (`DailyEstimate`)

| Field | Type | Meaning |
|---|---|---|
| `cov` | float64[N, N] | intraday covariance for 09:30 to close; log‑return² per day; no overnight, not annualised |
| `semicov_neg` | float64[N, N] or None | negative semicovariance (`realized_cov` only) |
| `diagnostics` | dict | §2.3 |

Rules:

- Symmetric, with a positive diagonal.
- A stock with no usable data has an all‑NaN row and column; there is no other NaN. After
  the overnight term is added, a stock whose daily variance is not positive (for example a
  constant price all day and no overnight return) counts as having no usable data.
- Implied correlations lie in [−1, 1].
- `realized_cov` and `bmn_factor` are PSD. `qmle_afx` may not be unless `psd: true`.

Example (3 stocks, illustrative):

```
[[ 5.90e-04  -4.06e-05   1.88e-04]
 [-4.06e-05   1.40e-04  -1.51e-05]
 [ 1.88e-04  -1.51e-05   3.95e-04]]
```

### 2.2 Files: `artifacts/<run>/daily/`

| File | Content |
|---|---|
| `assets.npy` | int64[N], universe order |
| `dates/<year>.npy` | datetime64[D][n_days] |
| `cov/<year>.npy` | float32[n_days, N, N] = 252 · (intraday `cov` + r_on r_onᵀ) |
| `semicov/<year>.npy` | float32[n_days, N, N] = 252 · (intraday `semicov_neg` + r_on⁻ r_on⁻ᵀ), where r_on⁻ = min(r_on, 0) |
| `diagnostics/<year>.parquet` | one row per (date, asset_id) with intraday data that day, with the fields in §2.3 that the estimator reports (`DailyMatrixStore.load_diagnostics`) |
| `meta.json` | estimator name and params, semicov estimator, overnight flag, source of the overnight returns (`inputs_source`), annualisation, git revision |

Downstream code reads only `cov` and `semicov`. Correlation = cov_ij / √(cov_ii · cov_jj).

### 2.3 Diagnostics

| Field | Estimator | Meaning |
|---|---|---|
| `n_returns` | all | returns per series after synchronisation |
| `granularity_s` | all | detected input spacing, in seconds |
| `noise_var` | qmle_afx | noise variance a² per stock |
| `noise_share` | qmle_afx | 2·n·a² / RV per stock |
| `at_boundary` | qmle_afx | noise estimate is exactly 0 (the bound w ≥ 0 binds, so IV = RV) |
| `psd` | qmle_afx | matrix was PSD before projection |
| `n_factors` | bmn_factor | K used that day |
| `k_n` | bmn_factor | pre-averaging window (1 = off) |

---

## 3. Where denoising sits

```
intraday prices ─► estimator (one day) ─► + overnight, ×252 ─► daily store ─► features ─► models
```

- Runs once per day, before any feature is built.
- Only the estimator changes between runs; everything downstream is identical.

The three problems:

| Problem | Effect | Worst at | Addressed by |
|---|---|---|---|
| **A. Microstructure noise:** observed price = true price + error (bid‑ask bounce, rounding) | variances too high, correlations pulled to 0 | fine data | QMLE, BMN |
| **B. Asynchronous trading:** stocks quote at different times | correlations pulled to 0 | fine data | QMLE, BMN (refresh time) |
| **C. Few returns per day:** n returns for N stocks; at 15‑min, n = 26 for hundreds of stocks | noisy, rank-deficient matrix | coarse data | BMN (factor structure) |

---

## 4. Methods

### 4.1 QMLE (Aït‑Sahalia, Fan & Xiu 2010)

**Solves** A and B, one pair of stocks at a time.

**Does:**

- Assumes observed price = true price + i.i.d. noise.
- A likelihood splits each return series' variance into a true part and a noise part, and keeps
  the true part.
- Each pair's correlation comes from the variances of the sum and the difference of the two
  scaled price series.

**Steps:**

1. **Variance of one series** (returns y₁…yₙ):

   ```
   Var(y) = Ω = v·I + w·T,   T = tridiag(−1, 2, −1),   v = true variance per return,  w = a² (noise)
   z = orthonormal DST-I of y,   c_k = 2 − 2cos(kπ/(n+1)),   λ_k = v + w·c_k
   minimise ½ Σ_k [ log λ_k + z_k²/λ_k ]   over v > 0, w ≥ 0
   IV = n·v̂
   ```

   Start from the regression of z_k² on (1, c_k). Solve with batched Fisher scoring. If the
   boundary w = 0 fits at least as well (there v̂ = mean z_k², so IV = RV exactly), use it and
   flag `at_boundary`.

2. **Synchronise** each pair. On a grid, use the grid. On raw quotes, use refresh times: a
   sampling point when both stocks have quoted since the previous point; each stock's price
   there is its last quote.

3. **Correlation** on the synchronised returns, with each stock scaled to unit variance by its
   step‑1 IV on the same data:

   ```
   ρ_AB = [ IV(ã + b̃) − IV(ã − b̃) ] / (4n),   clipped to [−1, 1]
   cov_AB = ρ_AB · √(IV_A · IV_B)
   ```

   `IV_A` and `IV_B` come from each stock's own observations (`variance_source: own`) or from
   the synchronised data (`sync`).

4. **Optional** (`psd: true`): clip the correlation matrix's eigenvalues at ε, then rescale to a
   unit diagonal.

**By granularity:**

- **15‑min (n = 26):** noise is negligible and hard to identify, so the result is ≈ RCov at
  best. Use it as a check. When i, j and both scaled sums/differences sit at the boundary,
  ρ_AB equals the realized correlation exactly; otherwise the polarisation adds noise (on
  simulated noise-free days the median |ρ − realized ρ| is about 0.03, the 90th percentile
  about 0.2) and the matrix is usually not PSD.
- **1‑min and raw quotes:** the intended use.
- **Optional extension:** estimate a² per stock over a month, then v per day with a² fixed.

**Parameters:**

| Param | Default | Meaning |
|---|---|---|
| `sync` | `native` | pair synchronisation: `native` for gridded input; `pairwise_refresh` for raw quotes; also `refresh` (one grid for all stocks) or an interval such as `1min` |
| `variance_source` | `own` | data used for the diagonal |
| `min_obs` | 10 | fewer observations → stock is NaN that day |
| `psd` | false | project to PSD |
| `chunk` | 4096 | pairs per vectorised batch (memory only; no effect on results) |

**Cost:**

- Shared grid: one batched solve per day.
- Pairwise refresh: ~1 ms per pair, which is O(N²) per day.

### 4.2 BMN (Bollerslev, Meddahi & Nyawa 2019)

**Solves** A (including noise shared across stocks), B and C.

**Does:** assumes comovement runs through a few common factors. It estimates the factors and
each stock's loadings robustly, then rebuilds the matrix as factor part + stock-specific part.
The result is PSD by construction.

**Steps:**

1. **Synchronise all stocks:** native grid, or refresh time across stocks on raw quotes. This
   gives returns r (n × p), where p = stocks with ≥ `min_obs` observations.

2. **Number of factors K:**
   - fixed, or Bai–Ng (2002) IC_p1 on returns at `ic_sampling`;
   - never sample finer than the input;
   - K ≤ min(`k_max`, n−1, p−1).

3. **Pilot and factors.** Pilot covariance: realized kernel (Parzen, jittered end points) if
   n ≥ 100, else rᵀr. W = eigenvectors of its K largest eigenvalues. Factors f_t = Wᵀ r_t / p.

4. **Loadings and covariance:**

   ```
   V_k  = Var(f_k)
   b_ik = Cov(r_i, f_k) / V_k
   e_it = r_it − Σ_k b_ik f_kt
   D_i  = Var(e_i)
   Σ    = b · diag(V) · bᵀ + diag(D)
   ```

5. **Place Σ** into the N × N universe order; stocks dropped in step 1 are NaN.

**How Var and Cov are computed in step 4** (by n, so it works for any granularity):

| n | Var(x), Cov(x, y) |
|---|---|
| n < 100 (15‑min, 5‑min) | plain: Σ x_t², Σ x_t y_t ("factor RCov") |
| n ≥ 100 (1‑min, quotes) | pre-averaged, as below |

Pre-averaged estimator:

```
k_n  = max(3, ⌈θ√n⌉),  θ = 1/3,  θ_eff = k_n/√n,  g(x) = min(x, 1−x)
Ȳ_i  = Σ_{j=1}^{k_n−1} g(j/k_n) · r_{i+j}                     (local weighted average of returns)
ψ1   = k_n Σ_{j=1}^{k_n} (g(j/k_n) − g((j−1)/k_n))²,   ψ2 = (1/k_n) Σ_{j=1}^{k_n−1} g(j/k_n)²
Ω̂    = −1/(2(n−1)) · Σ_t (r_t r_{t+1}ᵀ + r_{t+1} r_tᵀ)           (noise covariance)
MRC  = n/(n−k_n+2) · 1/(ψ2 k_n) · Σ_i Ȳ_i Ȳ_iᵀ − (ψ1/(θ_eff² ψ2)) · Ω̂
PRV  = diagonal of MRC
```

Why the threshold:

- With few returns, k_n is tiny (k_n = 2 at n = 26). The standard correction, which uses
  Σ r rᵀ in place of Ω̂, then cancels the whole estimate.
- Ω̂ from first-order autocovariances contains no true-price variance.

**Parameters:**

| Param | Default | Meaning |
|---|---|---|
| `sync` | `native` | synchronisation: `native` for gridded input; `refresh` for raw quotes; also an interval such as `1min` |
| `n_factors` | `auto` | K, or a fixed integer |
| `k_max` | 10 | upper bound on K |
| `ic_sampling` | `native` | grid for the Bai–Ng criterion |
| `preaverage` | `auto` | `auto` (n ≥ 100), `on`, `off` |
| `preaverage_min_n` | 100 | threshold for `auto` |
| `theta` | 1/3 | pre-averaging window constant |
| `pilot` | `auto` | `mrker` if n ≥ 100, else `rcov` (also `mrc`: MRC without bias correction) |
| `bandwidth` | none | realized kernel bandwidth H; none = Barndorff-Nielsen et al. (2011) rule of thumb |
| `min_obs` | 10 (grid), 195 (quotes) | fewer observations → stock dropped that day |

**Cost:** one eigendecomposition and a few matrix products per day. With raw quotes, refresh
time across all stocks is set by the least active stock, so raise `min_obs` if needed.

### 4.3 Baseline (BLT eq. 1)

Plain realized covariance r̃ᵀr̃ and negative semicovariance (r̃⁻)ᵀ(r̃⁻), r̃⁻ = min(r̃, 0), on
previous-tick returns r̃. Not denoised; the reference the other estimators are compared to.

| Param | Default | Meaning |
|---|---|---|
| `sampling` | `15min` | grid interval (never finer than the input), `native`, or `refresh` |
| `min_obs` | 2 | fewer observations → stock is NaN that day (one price gives no return) |

---

## 5. Granularity rules

`native` = the input's own spacing: the median gap between a stock's timestamps (median over
stocks). It requires gridded input (99% of timestamps on multiples of the spacing); raw quotes
use refresh time instead. The pipeline never resamples finer than the input: a requested
interval below the input's spacing is raised to it.

| Input | n per day | Synchronisation | QMLE | BMN |
|---|---|---|---|---|
| 15‑min grid | 26 | native grid | runs; check only | factor RCov, pilot rᵀr |
| 5‑min grid | 78 | native grid | runs | factor RCov, pilot rᵀr |
| 1‑min grid | 390 | native grid | runs | pre-averaged, k_n = 7, realized kernel pilot |
| raw quotes | varies | refresh time (pairwise for QMLE, all stocks for BMN) | runs | pre-averaged |

Assembly, identical for every estimator:

```
cov_day     = 252 · (cov_intraday + r_on r_onᵀ)            NaN r_on counts as 0
semicov_day = 252 · (semicov_intraday + r_on⁻ r_on⁻ᵀ)
```

## 6. Not denoised

- **Overnight return:** one value per stock per day, added after the estimator.
- **Negative semicovariance:** always `realized_cov` at 15‑min. On finer input, the 15‑min
  prices are taken from it by previous tick.
- **The forecast target** uses the same daily matrices. Use `models.target_run` to forecast
  another run's target.

## 7. Implementation contract

```python
class CovEstimator(ABC):                          # realized/estimators/base.py
    name: ClassVar[str]                           # key used in configs
    provides_semicov: ClassVar[bool] = False
    def estimate(self, obs: DayObservations) -> DailyEstimate: ...
```

- One estimator per module in `realized/estimators/`, registered with `@register`.
  `preaveraging.py` (PRV, MRC, Ω̂) and `kernel.py` (realized kernel) hold BMN building blocks
  and register no estimator.
- Estimators do not read files, add overnight returns or annualise; `realized/compute.py` does
  that for all of them.
- Every parameter appears in this document's parameter tables.

## Notation

| Symbol | Meaning |
|---|---|
| n | returns per series per day after synchronisation |
| N, p | stocks in the universe / with usable data that day |
| RV, RCov | sum of squared / cross-multiplied returns |
| IV | true (integrated) variance over the day |
| a², Ω | noise variance (one stock) / noise covariance |
| K | number of factors |
| k_n, θ | pre-averaging window, and its constant |
| refresh time | a time at which every stock involved has quoted since the previous one |

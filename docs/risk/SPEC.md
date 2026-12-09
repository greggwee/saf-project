# Risk management for a simulated market-neutral book: build spec (v1)

Dec 8, 2026. Source: *Simulating α with a Target Information Coefficient and How to Use Simulated
α to Model a Market-Neutral Book* (team writeup, Dec 2026). Section numbers below (W§n, eq. n)
refer to that writeup.

Decisions where the writeup is silent, ambiguous or leaves an open item are recorded in
[DECISIONS.md](DECISIONS.md).

## Purpose and scope

`saf.risk` turns a correlation forecast into a risk-managed, market-neutral book and checks
that the risk targets are hit. The module:

1. simulates an alpha signal with a chosen, time-varying information coefficient IC_t (W§1–3),
   so the book can be run without a real alpha model;
2. builds the forward-looking risk model, Σ̂ = D C D: fast monthly vol forecasts D from
   daily returns and a slow monthly correlation forecast C (for example corrlib's), W§5;
3. solves the daily Markowitz problem under hedge-fund constraints with an in-optimizer vol
   target (W§4);
4. runs a daily backtest that ties 1–3 together;
5. validates the risk model: bias ratio, covariance horse race, fundamental-law check (W§6).

Out of scope: forecasting the correlation C_t itself (corrlib, `docs/corrlib/SPEC.md`), real
alpha models, and execution and market-impact models beyond a linear cost.

## Layout

```
saf/risk/
  constants.py    # 21 days/month, 252 days/year, default targets: the only place they are defined
  factors.py      # factor loadings B̂ (OLS), residual returns, true alpha (eq. 1, 4)
  alpha.py        # IC_t OU fit and path (eq. 10-12), AR(1) error (eq. 6-8), scores (eq. 5), α̂ (eq. 9)
  vol.py          # lag-adjusted EWMA monthly vol (eq. 19-20), GARCH(1,1) monthly vol (eq. 21)
  covariance.py   # correlation checks, Σ̂ = D C D (eq. 18), correlation providers, spike blend
  optimizer.py    # the SOCP (eq. 13-17), solved by ADMM with numpy/scipy only
  backtest.py     # daily loop: signal -> risk model -> optimizer -> P&L ledger
  validation.py   # bias ratio, covariance horse race, transfer coefficient, fundamental law
  synthetic.py    # synthetic factor market with a known covariance and stress regimes, for tests
analysis/run_risk_simulation.py   # thin CLI: synthetic run -> results/risk/<run>/
tests/risk/                       # pytest, synthetic data only
```

## Notation and units

| Symbol | Meaning | Unit |
| --- | --- | --- |
| t | trading day; the book is rebalanced at the close of t and held over t → t+1 | |
| N, K | assets, factors | |
| R_t ∈ ℝ^{T×N} | daily simple excess returns (row t = return over day t) | decimal |
| f_t ∈ ℝ^{T×K} | factor returns | decimal |
| B̂ ∈ ℝ^{N×K} | estimated factor loadings, known at t | |
| α^true_t | R_{t+1} − B̂ f_{t+1}: next-day residual return (eq. 4); known only to the simulator | decimal/day |
| z_t | unit-variance simulated score (eq. 5) | |
| α̂_t | IC_t σ̂_t z_t: optimizer input, expected residual return (eq. 9) | decimal/day |
| σ^month_{i,t} | monthly vol forecast of asset i, known at t | decimal/month |
| C_t | monthly correlation forecast, known at t | |
| Σ̂^month_t, Σ̂^daily_t | D C D with D = diag(σ^month) and diag(σ^month/√21) | |
| w_t | weights as a fraction of NAV | |

Constants (`saf.risk.constants`): `DAYS_PER_MONTH = 21`, `DAYS_PER_YEAR = 252`,
`VOL_TARGET_ANNUAL = 0.10`, so the monthly target is 0.10/√12 ≈ 2.89% and the daily one
≈ 0.63%.

## 1. Factor model and true alpha (`factors.py`)

- `estimate_loadings(returns, factors, intercept=True)` → (B̂, â): per-asset OLS of eq. 1 on a
  trailing window that ends at t. MUST use only rows ≤ t.
- `residual_returns(returns, factors, loadings)` → R − f B̂ᵀ.
- `true_alpha(next_returns, next_factors, loadings)` is eq. 4. It is the only function that reads
  t+1 data, and only the simulator calls it.

## 2. Simulated alpha (`alpha.py`)

**IC_t process (W§3).** `ICProcess.from_interval(ic_min, ic_max, half_life, n_sd=2.5)` gives
μ_IC = (min+max)/2, s = (max−min)/(2·n_sd), θ = ln 2 / half_life and σ_IC = s√(2θ) (eq. 12).
`remove_luck(s_obs, mu_ic, n)` gives s² = s_obs² − (1−μ_IC²)/N for intervals calibrated on
observed daily ICs. `simulate(n_days, rng)` uses the exact discretization (eq. 11):
IC_{t+1} = μ + e^{−θ}(IC_t − μ) + s√(1−e^{−2θ}) ξ. The path starts from the stationary
distribution unless `ic0` is given.

MUST: reproduce W Table 1 for [−0.04, 0.08] at half-lives 5, 10 and 15.

**Error process (eq. 6–8).** `ErrorProcess(n_assets, phi=0.9, n_factors=0, factor_share=0, rng)`
carries a raw state η̃ = √ψ·γᵀg/√K + √(1−ψ)·u, where g and u are AR(1) with autocorrelation φ and
unit stationary variance, and γ has i.i.d. N(0, 1) loadings, fixed per run. `step()` advances
the raw state and returns η_t, demeaned and standardized cross-sectionally (population sd).

MUST: each day's η has mean 0 and sd 1; the raw state, not η, is carried forward; the lag-1
autocorrelation of η is ≈ φ.

**Scores (eq. 5).** `simulate_scores(alpha_true, ic, eta, orthogonalize=False)` returns z_t, with
μ_t and σ_{t+1} as the cross-sectional mean and population sd of α^true_t. The luck term is
kept by default. `orthogonalize=True` regresses η on α^true first, so the realized IC equals
IC_t exactly; it exists only as a side check. `simulated_alpha(z, sigma_target, mu)` gives
α^sim = σ_t z + μ_t.

MUST: across many draws, corr(z, α^true) averages IC_t; with `orthogonalize=True` it equals
IC_t for every draw.

**Optimizer input (eq. 9).** `expected_residual_return(z, ic, sigma_hat)` = IC·σ̂·z. σ̂_t is
`dispersion_forecast(past_residuals, half_life)`, an EWMA of the cross-sectional variance of
past residual returns (rows ≤ t). The optimizer never sees α^sim or α^true.

## 3. Vol forecasts (`vol.py`)

**Lag-adjusted EWMA (default, eq. 19–20).** δ = 2^{−1/h}. The weighted autocovariances γ̂(k),
k = 0..L, use weights δ^{t−s} normalized to sum to one over the observations available. Then
(σ^month)² = 21 [γ̂(0) + 2 Σ_{k=1..L} (1 − k/(L+1)) γ̂(k)], with the bracket floored at
`floor_frac`·γ̂(0). Defaults: h = 15 days, L = 3, floor_frac = 0.1. `LagEwmaVol` is a streaming
version, O(N·L) per day, used by the backtest; `lag_ewma_monthly_vol(returns, ...)` is the batch
version.

MUST: the streaming and batch versions agree; with L = 0 the result is √21 × the EWMA daily vol;
for an AR(1) return series with negative autocorrelation the monthly vol is below √21 × daily.

**GARCH(1,1) (alternative, eq. 21).** `fit_garch11(r)` uses Gaussian quasi-maximum likelihood
with variance targeting, ω = σ̄²(1−a−b), so only a and b are optimized (a, b ≥ 0, a + b < 1).
`garch_monthly_variance(params, sigma2_next, days=21)` is eq. 21.
`GarchVol(refit_every=252)` refits each asset on its trailing history, filters daily and returns
monthly vols. MUST: eq. 21 tends to 21·σ̄² when σ²_{t+1} = σ̄².

## 4. Covariance (`covariance.py`)

- `check_correlation(C, tol=1e-8)` MUST raise if C is not square, finite, symmetric, unit-diagonal
  and PSD (min eigenvalue ≥ −tol). `repair_correlation` (reused from `saf.evaluation.gmv`)
  is applied only when the caller passes `repair=True`; the writeup assumes a valid C.
- `monthly_covariance(sigma_month, C)` = D C D; `daily_covariance(sigma_month, C)` = that / 21
  (eq. 18). Vols come from the monthly forecast, never daily vol × √21.
- `blend_correlation_spike(C, rho_short, threshold, weight)`: when the short-window realized average
  correlation exceeds the average off-diagonal of C by more than `threshold`, return
  (1−w)C + w·CC(ρ_short), where CC is the constant-correlation matrix. This keeps C PSD for
  ρ_short ≥ 0. Off by default (W§5, "fast vols, slow correlations").
- Correlation providers, `provider(date, assets) -> C` (known at `date`):
  - `TrailingCorrelation(window=252, refresh=21, estimator)`: correlation of past returns,
    re-estimated every `refresh` days. `estimator` is `"shrunk"` (Ledoit-Wolf, reusing
    `saf.evaluation.risk_estimators`), `"sample"` (raw) or `"pca"` (k principal components
    plus a diagonal, `pca_factor_correlation`);
  - `MonthlyForecastCorrelation(forecasts)`: a mapping target month → correlation DataFrame,
    for example corrlib's forecasts made at the previous month-end. On day d it MUST return the
    forecast whose target month contains d. It fails rather than falling back when that is missing;
  - `pairs_to_correlation(pairs, assets, value)` builds a full matrix from corrlib's pair rows
    (i < j). It MUST fail on missing pairs;
  - `synthetic.OracleCorrelation`: the true correlation of the synthetic market.

## 5. Optimizer (`optimizer.py`)

Each day solve (eq. 13–17)

    max_w  α̂ᵀw − (λ/2) wᵀ Σ̂^daily w − tc ‖w − w_prev‖₁
    s.t.   1ᵀw = 0                    dollar neutrality        (optional)
           B̂ᵀw = 0                    factor neutrality        (optional)
           ‖w‖₁ ≤ L                    gross leverage
           wᵀ Σ̂^month w ≤ σ²_target    monthly vol target

with `RiskConfig` defaults λ = 1, tc = 2 bp per unit traded, L = 4, σ_target = 0.10/√12.

**Solver.** ADMM on the splitting w = z₁ (L1 cost + leverage ball), Gw = z₂ (Euclidean ball of
radius σ_target, where GᵀG = Σ̂^month). The w-step is an equality-constrained quadratic whose KKT
matrix is factored once per ρ. The z₁-step is an exact prox, computed per coordinate over all
candidate kinks, with bisection on the leverage multiplier. The z₂-step is a projection onto a
ball. ρ adapts by residual balancing. Stopping uses Boyd's primal and dual residual tolerances.
The returned weights come from the w-step, so the equality constraints hold to machine
precision. They are then scaled by min(1, L/‖w‖₁, σ_target/vol(w)), which preserves neutrality
and makes leverage and the vol target hold exactly.

MUST:
- returned weights satisfy every active constraint to 1e-8 (neutrality) and exactly (leverage, vol);
- with tc = 0 and loose leverage/vol, w = Σ⁻¹(α − Aᵀy)/λ (closed form);
- with tc = 0, loose leverage and a binding vol target, w is the closed form scaled to σ_target;
- on small problems, the objective matches an independent SLSQP solve to 1e-6 relative;
- it reports `converged`, `iterations`, and whether leverage and the vol constraint bind.

The vol target lives inside the optimizer, never as an after-the-fact rescale (W§4.2).

## 6. Backtest (`backtest.py`)

`run_backtest(market, config, correlation_provider, ic_process, error_process, rng)` loops over
days t = warmup … T−2. Each day:

1. update the vol model with R_t (rows ≤ t);
2. every `loading_refresh` days, re-estimate B̂ on the trailing `loading_window` rows ≤ t;
3. σ̂_t from past residuals (rows ≤ t), IC_t from the path, η_t from the error process;
4. α^true_t = R_{t+1} − B̂ f_{t+1} (simulator only), z_t (eq. 5), α̂_t (eq. 9);
5. C_t from the provider, σ^month_t from the vol model, Σ̂ = D C D;
6. w_t = optimizer(α̂_t, Σ̂_t, w_{t−1}, B̂);
7. P&L over t → t+1: gross = w_tᵀR_{t+1}, cost = tc‖w_t − w_{t−1}‖₁, net = gross − cost.

**Changing universe (`universe` mask, DECISIONS 20).** With a point-in-time membership matrix the
loop is unchanged except that steps 2–6 run over the *tradable* assets of day t: members with a
complete 252-day return window (`saf.risk.universe.eligibility_matrix`). Positions in assets that
stop being tradable are closed at that day's rebalance and charged as turnover (`forced_turnover`);
a held asset with no return on t+1 earns 0 (`n_no_return_next`) and its simulated signal is
uninformative. Correlation providers receive `assets=` (positions of the tradable assets) and
`PITForecastCorrelation` returns the sub-matrix of that month's forecast, raising rather than
falling back when an asset is not in it. With an all-True membership the result equals the fixed
universe's.

MUST (leakage): steps 1–3, 5 and 6 read only rows ≤ t; only step 4 and the P&L read row t+1.
A test perturbs every row > t+1 and checks that w_t is unchanged.

Output: `BacktestResult` with a daily frame (date, ic_target, ic_realized, gross, expected = α̂ᵀw,
surprise = gross − expected, cost, net,
turnover, gross_leverage, ex_ante_vol_month, vol_binding, leverage_binding, net_exposure,
max_factor_exposure, solver_iterations, converged) and optionally the weights.

## 7. Validation (`validation.py`)

- `bias_ratio(pnl, forecast_vol_month, regime=None)`: non-overlapping 21-day blocks. The
  standardized block return is b = Σ_block pnl / σ̂^month at the block start. The bias statistic
  is sd(b), with the approximate 95% band 1 ± 1.96/√(2·n_blocks). It is reported overall and per
  regime label (calm/stressed). A value persistently above 1 means the risk model is too low.
  The application reports it on the total P&L and on its surprise, gross − α̂ᵀw: a persistent IC_t
  moves the expected return over a month, and a risk model is not meant to forecast that
  (DECISIONS 18).
- `stress_labels(market_returns, quantile=0.8)`: a block is stressed when its realized market vol
  is in the top quantile.
- `covariance_horse_race(returns, builders, start, refresh=21)`: each builder maps history
  (rows ≤ t) to a covariance. A fully invested minimum-variance portfolio Σ⁻¹1/1ᵀΣ⁻¹1 is held
  for `refresh` days; the table reports realized annualized vol, and the lowest wins. Standard
  builders: raw daily sample × 21, smoothed monthly (lag-EWMA vols + provider C), blended.
- `transfer_coefficient(alpha, weights, sigma)`: the cross-sectional corr(α_i/σ_i, w_i σ_i).
- `fundamental_law_check(daily)`: expected IR = mean IC × √(N·252) × mean TC against the realized
  annualized IR (net and gross); also reports their ratio.

## 8. Application (`analysis/run_risk_simulation.py`)

`python analysis/run_risk_simulation.py --assets 200 --years 4 --seed 0` runs the synthetic market
end to end (`make risk-sim`). It writes `results/risk/<run>/`: `daily.csv`, `summary.json`
(Sharpe, realized vol against target, mean IC, turnover, leverage, bias ratio, fundamental law),
`bias_ratio.csv` and `horse_race.csv`. Flags expose every `RiskConfig` and alpha parameter
(`--leverage`, `--tc-bps`, `--ic-min/--ic-max`, `--ic-half-life`, `--phi`, `--error-factors`,
`--vol-model {ewma,garch}`, `--correlation {pca,shrunk,sample,oracle}`).

## 9. Real data (`saf/risk/real_data.py`, `analysis/run_risk_book.py`)

Inputs from the team Drive `Data` folder, copied under `data/` (gitignored):
`data/forecasts_har_blt_leg2/year=*/part-*.parquet` (corrlib forecasts; models `HAR`,
`blt_lasso`, `leg2_no_regime`; `i`, `j` are PERMNOs; `target` is the realized correlation),
`data/crsp/crsp_dsf_v2_YYYY.parquet` (2014 on, for the warm-up) and
`data/ff/ff_factors_daily.parquet`. `python analysis/run_risk_book.py` (`make risk-book`) runs
the book with `leg2_no_regime` as C_t and races every model against trailing estimates and the
realized correlation (hindsight).

`--universe pit` (default) trades the point-in-time S&P 500: `monthly_correlations` builds each
target month's (members, C) from the pair file (assets with a missing pair are dropped),
`membership_matrix` turns them into the (T, N) membership mask, `pit_forecast_provider` serves C_t.
`--universe fixed` keeps only the PERMNOs present in every month with complete returns (survivors).
`--min-eig` (default 0.1, pit only) floors each month's eigenvalues first (DECISIONS 21); the horse
race also shows the matrices as delivered. `--correlation` switches the book's C_t; `--start/--end`
choose target months. The summary reports
the tradable count per day, forced turnover and days a held stock had no return.

## Build order and tests

1. constants, factors, alpha (Table 1, η moments and persistence, IC in expectation);
2. vol, covariance (streaming = batch, L = 0 identity, GARCH limit, provider timing, checks);
3. optimizer (closed forms, SLSQP parity, feasibility, binding flags);
4. backtest (leakage perturbation test, neutrality every day, realized vol near target on the
   oracle risk model);
5. validation (bias ≈ 1 with the true covariance, > 1 when vols are understated by half);
6. analysis script and `make risk-sim`.

Run the tests with `pytest tests/risk` (about 30 s); `-m "not slow"` skips the vol-target run.

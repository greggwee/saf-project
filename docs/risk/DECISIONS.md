# Decisions (saf.risk v1)

These are choices made where the writeup or [SPEC.md](SPEC.md) is silent, ambiguous or open.
Each one is the simplest option that keeps the spec's MUST rules. Open items from the writeup
are marked **open**: they stay configurable, and the team should confirm them.

1. **Leverage L = 4 by default (open).** The writeup's notes give both 4× and 6×. `RiskConfig.leverage`
   and `--leverage` make it a parameter. 4× is the more conservative choice for a market-neutral
   equity book, and with a 10% vol target the leverage constraint rarely binds at either value.
2. **φ = 0.9 and IC half-life 5–15 days, default 10 (open).** Both are uncited in the writeup.
   They are parameters (`--phi`, `--ic-half-life`).
3. **Factor structure of η: none by default (open).** `ErrorProcess(n_factors=0)` gives the
   writeup's base case. `--error-factors K --error-factor-share ψ` turns on eq. 8. The run's
   summary reports the fundamental-law gap, so the breadth assumption can be judged.
4. **IC used in α̂ = IC σ̂ z.** Following eq. 9, the optimizer uses the simulated IC_t
   (`alpha_ic="target"`). This assumes the trader knows the current skill level.
   `alpha_ic="mean"` uses μ_IC instead, a realistic trader who only knows the long-run IC.
5. **Clipping IC.** The OU path is clipped to [−0.99, 0.99] so √(1 − IC²) exists. With realistic
   intervals the clip never binds.
6. **Population moments.** The cross-sectional mean and sd in eq. 5 and eq. 7 use ddof = 0, so
   Var(z) = 1 holds exactly in-sample.
7. **EWMA weights normalized over available history.** Eq. 19's (1 − δ) Σ δ^{t−s} equals one only
   with infinite history. The streaming estimator divides by the realized weight sum, which
   removes the start-up bias. Defaults: vol half-life h = 15 (inside the writeup's 10–20),
   L = 3 (inside 2–5), floor 10% of γ̂(0).
8. **GARCH with variance targeting.** ω = σ̄²(1 − a − b), with σ̄² the sample variance of the fit
   window, so only (a, b) are fitted (Gaussian QMLE, L-BFGS-B, a + b ≤ 0.999). This is faster and
   more stable across 500 assets than a 3-parameter fit. Refits every 252 days on a trailing window
   of up to 1,000 days.
9. **Cost and risk-aversion defaults.** tc = 2 bp per unit of notional traded (one-way, liquid
   S&P 500 names) and λ = 1. The writeup gives no values. With the vol target binding, λ mostly
   sets how the book trades off alpha against risk below the target.
10. **No-trade weights carry forward.** w_prev is the previous target weights, not weights drifted
    by one day's returns. At daily rebalancing the difference is second order. The ledger charges
    cost on ‖w_t − w_{t−1}‖₁.
11. **Solver: ADMM in numpy/scipy, not cvxpy.** The repo's runtime has no conic solver. The ADMM
    splitting makes every step closed form, and the final feasibility scaling (SPEC §5) makes the
    constraints hold exactly even at loose tolerances. Tests check it against closed forms and SLSQP.
12. **Loadings.** B̂ comes from OLS with an intercept on the trailing 252 days, refreshed every
    21 days. Dollar and factor neutrality use the same B̂ the simulator uses for α^true (eq. 4).
13. **Residual dispersion σ̂_t.** An EWMA (half-life 21 days) of the cross-sectional variance of
    past residual returns, using B̂ as of t. Before 21 days of residuals exist, the backtest has
    not started (warm-up).
14. **Warm-up.** The backtest starts after max(loading_window, correlation window, 63) days, so
    every estimator has a full history on day one.
15. **Bias statistic.** The writeup says "realized/forecast monthly vol". We use the standard
    bias statistic, sd(R_block/σ̂_block), on non-overlapping 21-day blocks. The ratio of means
    can hide the timing of misses, and this statistic does not.
16. **Horse-race portfolio.** The minimum-variance portfolio is fully invested (1ᵀw = 1), the
    classic test that isolates covariance quality. A dollar-neutral minimum-variance portfolio is
    w = 0 and tests nothing.
17. **Correlation estimate for synthetic runs.** The book is only as good as C. On a 100-asset
    synthetic market over 2 years, the ratio of true to ex-ante monthly vol of the chosen books was
    1.08 with the oracle C, 1.10 with a trailing 3-factor PCA C, and 1.38 with the Ledoit-Wolf
    sample C. The raw sample was worse still: the optimizer loads on the noisy small
    eigen-directions (error maximization at T/N = 2.5). `run_risk_simulation.py` therefore
    defaults to `--correlation pca`. The writeup's intended C, corrlib's monthly forecast, plugs in
    through `MonthlyForecastCorrelation`. The 8% left with the oracle C comes from noise in the
    EWMA vols, which the optimizer also exploits.
18. **Bias ratio on the surprise.** IC_t is persistent (OU half-life 10 days), so the expected daily
    P&L drifts and monthly P&L variance exceeds 21× the daily risk even with a perfect risk model.
    The application reports the bias statistic on the total P&L (the writeup's literal check) and
    on gross − α̂ᵀw (the risk the model forecasts).
19. **Solver dust.** At the default tolerances (eps_abs = 1e-8) the w-step leaves trades of about
    1e-7 per name that an exact solver would not make (cost: ~tc × 1e-5 of NAV per day). The
    weights come from the w-step so that neutrality is exact; tighten `eps_abs` / `eps_rel` in
    `RiskConfig` for more precision.
20. **Fixed universe on real data.** corrlib's forecasts follow the point-in-time S&P 500, so
    membership changes monthly, but the backtest holds a fixed asset set (vol state, signal error
    and previous weights are per asset). `real_data.fixed_universe` keeps the PERMNOs in the
    forecast universe in every target month of the run that also have a CRSP return on every day
    from the warm-up on: 310 names for 2015-01 to 2026-06. This is survivorship-biased (no
    entrants, no delistings); a changing universe is future work. `--max-assets` takes a
    reproducible random subset for quick runs. Excess returns are `dlyret - rf` (FF daily), and B̂
    uses mktrf, smb, hml and umd. Forecast months that miss PSD on the sub-universe (float32
    rounding) are repaired and counted.
21. **Python.** The code runs on Python ≥ 3.10 with numpy, pandas and scipy only. Tested on
    Python 3.14 with numpy 2.4 and scipy 1.18.

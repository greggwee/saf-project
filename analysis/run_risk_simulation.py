"""Run the simulated-alpha, risk-managed market-neutral book end to end (docs/risk/SPEC.md §8).

Synthetic factor market -> IC_t OU path and AR(1) signal error -> alpha_hat -> D C D risk model ->
constrained optimizer with a 10% vol target -> daily ledger, then validation (bias ratio, covariance
horse race, fundamental law). Writes results/risk/<run>/:

    daily.csv        one row per decision day
    summary.json     headline numbers and the fundamental-law check
    bias_ratio.csv   bias statistic overall / calm / stressed, of the total P&L and of its surprise
                     (gross - alpha_hat'w: the part the risk model is meant to forecast)
    horse_race.csv   out-of-sample min-variance vol per covariance estimate

Example:
    python analysis/run_risk_simulation.py --assets 200 --years 4 --seed 0
    python analysis/run_risk_simulation.py --correlation sample --vol-model garch --leverage 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from saf.risk import BacktestConfig, ErrorProcess, ICProcess, RiskConfig, run_backtest
from saf.risk.constants import DAYS_PER_YEAR, VOL_TARGET_ANNUAL
from saf.risk.covariance import TrailingCorrelation
from saf.risk.synthetic import OracleCorrelation, make_market
from saf.risk.validation import (bias_ratio, covariance_horse_race, raw_daily_builder,
                                 smoothed_monthly_builder, stress_labels, summarize)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--assets", type=int, default=200)
    p.add_argument("--years", type=float, default=4.0, help="trading years after the 1-year warm-up")
    p.add_argument("--factors", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ic-min", type=float, default=-0.04)
    p.add_argument("--ic-max", type=float, default=0.08)
    p.add_argument("--ic-half-life", type=float, default=10.0)
    p.add_argument("--alpha-ic", choices=["target", "mean"], default="target")
    p.add_argument("--phi", type=float, default=0.9)
    p.add_argument("--error-factors", type=int, default=0)
    p.add_argument("--error-factor-share", type=float, default=0.0)
    p.add_argument("--leverage", type=float, default=4.0)
    p.add_argument("--tc-bps", type=float, default=2.0)
    p.add_argument("--risk-aversion", type=float, default=1.0)
    p.add_argument("--vol-target", type=float, default=VOL_TARGET_ANNUAL, help="annual, decimal")
    p.add_argument("--vol-model", choices=["ewma", "garch"], default="ewma")
    p.add_argument("--correlation", choices=["pca", "shrunk", "sample", "oracle"], default="pca",
                   help="trailing 252-day 3-factor PCA, Ledoit-Wolf or raw sample; or the true correlation")
    p.add_argument("--spike-blend", action="store_true", help="blend 21-day realized avg corr on spikes")
    p.add_argument("--run", default=None, help="output folder name (default from the settings)")
    p.add_argument("--out", type=Path, default=Path("results/risk"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    warmup = DAYS_PER_YEAR
    n_days = warmup + int(round(a.years * DAYS_PER_YEAR)) + 1
    market = make_market(a.assets, n_days, a.factors, seed=a.seed)
    rng = np.random.default_rng(a.seed + 1)
    ic = ICProcess.from_interval(a.ic_min, a.ic_max, a.ic_half_life)
    err = ErrorProcess(a.assets, rng, phi=a.phi, n_factors=a.error_factors, factor_share=a.error_factor_share)
    provider = (OracleCorrelation(market) if a.correlation == "oracle"
                else TrailingCorrelation(estimator=a.correlation, n_factors=a.factors))
    risk = RiskConfig(risk_aversion=a.risk_aversion, tc=a.tc_bps * 1e-4, leverage=a.leverage,
                      vol_target_monthly=a.vol_target / np.sqrt(12))
    cfg = BacktestConfig(risk=risk, vol_model=a.vol_model, alpha_ic=a.alpha_ic, warmup=warmup,
                         spike_blend=(0.10, 0.5) if a.spike_blend else None)

    t0 = time.time()

    def progress(t, rec):
        if (t - warmup) % 63 == 0:
            print(f"  {rec['date'].date()}  gross {rec['gross_leverage']:.2f}  "
                  f"vol {rec['ex_ante_vol_month']:.4f}  iters {rec['solver_iterations']}", flush=True)

    print(f"backtest: {a.assets} assets, {n_days - warmup - 1} days, correlation={a.correlation}, "
          f"vol={a.vol_model}")
    res = run_backtest(market.dates, market.returns, market.factors, provider, ic, err, rng, cfg, progress)
    daily = res.daily
    print(f"done in {time.time() - t0:.0f}s")

    labels = stress_labels(market.market_returns()[warmup:warmup + len(daily)])
    vol_fc = daily["ex_ante_vol_month"].to_numpy()
    bias = pd.concat({"total": bias_ratio(daily["gross"].to_numpy(), vol_fc, labels),
                      "surprise": bias_ratio(daily["surprise"].to_numpy(), vol_fc, labels)}, names=["pnl"])
    builders = {"raw_daily": raw_daily_builder(),
                "smoothed_monthly_sample": smoothed_monthly_builder(TrailingCorrelation(estimator="sample")),
                "smoothed_monthly_pca": smoothed_monthly_builder(TrailingCorrelation(estimator="pca",
                                                                                   n_factors=a.factors)),
                "smoothed_monthly_shrunk": smoothed_monthly_builder(TrailingCorrelation()),
                "blended_shrunk": smoothed_monthly_builder(TrailingCorrelation(), spike_blend=(0.10, 0.5)),
                "oracle_correlation": smoothed_monthly_builder(OracleCorrelation(market))}
    race = covariance_horse_race(market.dates, market.returns, builders, start=warmup)

    summary = summarize(daily, a.assets, risk.vol_target_monthly)
    summary["bias_ratio_total"] = float(bias.loc[("total", "all"), "bias"])
    summary["bias_ratio_surprise"] = float(bias.loc[("surprise", "all"), "bias"])
    summary["settings"] = vars(a) | {"out": str(a.out)}

    run = a.run or f"n{a.assets}_y{a.years:g}_{a.correlation}_{a.vol_model}_L{a.leverage:g}_s{a.seed}"
    out = a.out / run
    out.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out / "daily.csv")
    bias.to_csv(out / "bias_ratio.csv")
    race.to_csv(out / "horse_race.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    s = summary
    print(f"\nnet Sharpe {s['sharpe_net']:.2f} (gross {s['sharpe_gross']:.2f}), realized vol "
          f"{s['annual_vol_realized']:.2%} vs target {s['annual_vol_target']:.2%}, "
          f"gross leverage {s['mean_gross_leverage']:.2f}, turnover {s['mean_daily_turnover']:.3f}/day")
    print(f"\nbias ratio\n{bias.round(3).to_string()}\n\ncovariance horse race\n{race.round(4).to_string()}")
    print(f"\nfundamental law: {json.dumps(s['fundamental_law'], indent=1, default=float)}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

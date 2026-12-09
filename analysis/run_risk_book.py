"""Run the simulated-alpha, risk-managed book on real data with corrlib's correlation forecasts.

Inputs (team Drive "Data" folder, copied under data/, gitignored):
    data/forecasts_har_blt_leg2/year=*/part-*.parquet   corrlib forecasts (C_t)
    data/crsp/crsp_dsf_v2_YYYY.parquet                   CRSP daily returns
    data/ff/ff_factors_daily.parquet                     FF daily factors (B_hat, rf)

The book trades a fixed universe: the PERMNOs in every target month's forecast universe with
complete daily returns (saf.risk.real_data). C_t for a day in month m is the forecast made at the
end of month m-1. Writes results/risk/<run>/: daily.csv, summary.json, bias_ratio.csv,
horse_race.csv (corrlib forecast against trailing estimates and the realized-correlation hindsight
benchmark).

Examples:
    python analysis/run_risk_book.py --list-models
    python analysis/run_risk_book.py --max-assets 150 --start 2016-01 --end 2017-12
    python analysis/run_risk_book.py --correlation pca          # same book, trailing PCA C_t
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
from saf.risk.real_data import (align_inputs, fixed_universe, forecast_models, forecast_provider,
                                load_crsp_daily, load_ff_daily, load_forecasts)
from saf.risk.validation import (bias_ratio, covariance_horse_race, raw_daily_builder,
                                 smoothed_monthly_builder, stress_labels, summarize)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--forecasts", type=Path, default=None, help="default <data>/forecasts_har_blt_leg2")
    p.add_argument("--model", default=None,
                   help="forecast column for the book (default: leg2_no_regime, else the first model)")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--start", default=None, help="first target month YYYY-MM (default: first available)")
    p.add_argument("--end", default=None, help="last target month YYYY-MM (default: last available)")
    p.add_argument("--max-assets", type=int, default=None, help="random subset of the universe, for speed")
    p.add_argument("--correlation", choices=["forecast", "realized", "pca", "shrunk", "sample"],
                   default="forecast", help="C_t of the book; realized = hindsight benchmark")
    p.add_argument("--warmup", type=int, default=DAYS_PER_YEAR)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ic-min", type=float, default=-0.04)
    p.add_argument("--ic-max", type=float, default=0.08)
    p.add_argument("--ic-half-life", type=float, default=10.0)
    p.add_argument("--phi", type=float, default=0.9)
    p.add_argument("--leverage", type=float, default=4.0)
    p.add_argument("--tc-bps", type=float, default=2.0)
    p.add_argument("--vol-target", type=float, default=VOL_TARGET_ANNUAL)
    p.add_argument("--vol-model", choices=["ewma", "garch"], default="ewma")
    p.add_argument("--no-horse-race", action="store_true")
    p.add_argument("--run", default=None)
    p.add_argument("--out", type=Path, default=Path("results/risk"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    root = a.forecasts or a.data / "forecasts_har_blt_leg2"
    models = forecast_models(root)
    if a.list_models:
        print("\n".join(models))
        return 0
    model = a.model or ("leg2_no_regime" if "leg2_no_regime" in models else models[0])
    if model not in models:
        raise SystemExit(f"--model {model!r} not in {models}")

    t0 = time.time()
    fc = load_forecasts(root, models, a.start, a.end)
    first, last = fc["target_month"].min(), fc["target_month"].max()
    trade_start = first.start_time
    load_start = trade_start - pd.offsets.BDay(int(a.warmup * 1.6))  # enough calendar room for holidays
    returns = load_crsp_daily(a.data / "crsp", str(load_start.date()), str(last.end_time.date()))
    ff = load_ff_daily(a.data / "ff" / "ff_factors_daily.parquet")

    pre = returns.index[returns.index < trade_start]
    if len(pre) < a.warmup:
        raise SystemExit(f"only {len(pre)} return days before {first}; need {a.warmup}")
    returns = returns.loc[pre[-a.warmup]:]
    assets = fixed_universe(fc, returns, a.max_assets)
    dates, excess, factors = align_inputs(returns, ff, assets)
    warmup = int((dates < trade_start).sum())
    print(f"model {model}: target months {first}..{last}, {len(assets)} assets, "
          f"{len(dates) - warmup - 1} trading days (loaded in {time.time() - t0:.0f}s)")

    model_providers, repaired = {}, {}
    for m in models:
        model_providers[m], repaired[m] = forecast_provider(fc, assets, m)
    provider_fc = model_providers[model]
    provider_real, _ = forecast_provider(fc, assets, "realized")
    providers = {"forecast": provider_fc, "realized": provider_real,
                 "pca": TrailingCorrelation(estimator="pca", n_factors=len(factors[0])),
                 "shrunk": TrailingCorrelation(), "sample": TrailingCorrelation(estimator="sample")}
    if any(repaired.values()):
        print(f"  forecast months repaired to PSD on this universe: {repaired}")

    rng = np.random.default_rng(a.seed)
    ic = ICProcess.from_interval(a.ic_min, a.ic_max, a.ic_half_life)
    err = ErrorProcess(len(assets), rng, phi=a.phi)
    risk = RiskConfig(tc=a.tc_bps * 1e-4, leverage=a.leverage, vol_target_monthly=a.vol_target / np.sqrt(12))
    cfg = BacktestConfig(risk=risk, vol_model=a.vol_model, warmup=warmup)

    def progress(t, rec):
        if (t - warmup) % 63 == 0:
            print(f"  {rec['date'].date()}  gross {rec['gross_leverage']:.2f}  "
                  f"vol {rec['ex_ante_vol_month']:.4f}  iters {rec['solver_iterations']}", flush=True)

    t1 = time.time()
    res = run_backtest(dates, excess, factors, providers[a.correlation], ic, err, rng, cfg, progress)
    daily = res.daily
    print(f"backtest done in {time.time() - t1:.0f}s")

    mkt = pd.Series(factors[:, 0], index=dates).loc[daily.index].to_numpy()
    labels = stress_labels(mkt)
    vol_fc = daily["ex_ante_vol_month"].to_numpy()
    bias = pd.concat({"total": bias_ratio(daily["gross"].to_numpy(), vol_fc, labels),
                      "surprise": bias_ratio(daily["surprise"].to_numpy(), vol_fc, labels)}, names=["pnl"])
    summary = summarize(daily, len(assets), risk.vol_target_monthly)
    summary.update(model=model, correlation=a.correlation, n_assets=len(assets), psd_repaired_months=repaired,
                   bias_ratio_total=float(bias.loc[("total", "all"), "bias"]),
                   bias_ratio_surprise=float(bias.loc[("surprise", "all"), "bias"]),
                   settings=vars(a) | {"data": str(a.data), "forecasts": str(root), "out": str(a.out)})

    race = None
    if not a.no_horse_race:
        builders = {f"corrlib_{m}": smoothed_monthly_builder(p) for m, p in model_providers.items()}
        builders |= {"realized_hindsight": smoothed_monthly_builder(provider_real),
                    "trailing_pca": smoothed_monthly_builder(providers["pca"]),
                    "trailing_shrunk": smoothed_monthly_builder(providers["shrunk"]),
                    "trailing_sample": smoothed_monthly_builder(providers["sample"]),
                    "raw_daily": raw_daily_builder()}
        race = covariance_horse_race(dates, excess, builders, start=warmup)

    run = a.run or f"real_{model}_{a.correlation}_n{len(assets)}_{first}_{last}_s{a.seed}"
    out = a.out / run
    out.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out / "daily.csv")
    bias.to_csv(out / "bias_ratio.csv")
    if race is not None:
        race.to_csv(out / "horse_race.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    s = summary
    print(f"\nnet Sharpe {s['sharpe_net']:.2f} (gross {s['sharpe_gross']:.2f}), realized vol "
          f"{s['annual_vol_realized']:.2%} vs target {s['annual_vol_target']:.2%}, "
          f"gross leverage {s['mean_gross_leverage']:.2f}, turnover {s['mean_daily_turnover']:.3f}/day")
    print(f"\nbias ratio\n{bias.round(3).to_string()}")
    if race is not None:
        print(f"\ncovariance horse race\n{race.round(4).to_string()}")
    print(f"\nfundamental law: {json.dumps(s['fundamental_law'], indent=1, default=float)}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

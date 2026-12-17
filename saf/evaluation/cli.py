"""Run four evaluations: python -m saf.evaluation.cli --output-dir artifacts/evaluation_demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from saf.evaluation.corrlib import load_corrlib_run
from saf.evaluation.data import simulate_inputs
from saf.evaluation.suite import EvaluationConfig, run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corrlib-run", type=Path, help="Saved corrlib result folder; models are not retrained"
    )
    parser.add_argument(
        "--stock-returns", type=Path, help="Decimal daily total returns, CSV or parquet"
    )
    parser.add_argument(
        "--market-returns",
        type=Path,
        help="Monthly market/RF returns, CSV or parquet; not HMM market_daily",
    )
    parser.add_argument("--market-units", choices=["decimal", "percent"], default="decimal")
    parser.add_argument(
        "--assets", nargs="+", help="Explicit prespecified stable IDs (native i/j are PERMNOs)"
    )
    parser.add_argument(
        "--eligibility", type=Path, help="Origin-known asof_month,stock universe CSV/parquet"
    )
    parser.add_argument(
        "--forecast-start", help="First target month, INCLUDING earlier ERP training history"
    )
    parser.add_argument("--forecast-end", help="Last target month")
    parser.add_argument(
        "--spy-prices", type=Path, help="CSV: date,adjusted_close (SPY total-return adjusted)"
    )
    parser.add_argument(
        "--models", nargs="+", help="Archived team forecast columns, e.g. HAR LASSO"
    )
    parser.add_argument(
        "--forecast-csv", type=Path, help="Replace all pair forecasts with the long-format contract"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/evaluation_demo"))
    parser.add_argument(
        "--first-test-year",
        type=int,
        help="Default: 2016 for the demo; after at least 60 training months for a team run",
    )
    parser.add_argument("--min-train-months", type=int, default=60)
    parser.add_argument("--benchmark", default=None)
    parser.add_argument("--cost-bps", type=float, default=5)
    parser.add_argument("--risk-aversion", type=float, default=3)
    parser.add_argument("--max-stock-weight", type=float, default=0.25)
    parser.add_argument("--variance-lookback", type=int, default=252)
    parser.add_argument("--n-stocks", type=int, default=20)
    parser.add_argument("--n-months", type=int, default=240)
    parser.add_argument("--first-target", default="2006-01")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--pdf", type=Path, help="Optional PDF report; requires pip install -e '.[reports]'"
    )
    args = parser.parse_args()
    if args.corrlib_run:
        if not all([args.spy_prices, args.stock_returns, args.market_returns, args.models]):
            parser.error(
                "--corrlib-run requires --models, --stock-returns, --market-returns and --spy-prices."
            )
        if args.forecast_csv:
            parser.error(
                "With --corrlib-run, supply forecasts as native wide parquet model columns."
            )
        inputs = load_corrlib_run(
            args.corrlib_run,
            args.stock_returns,
            args.market_returns,
            args.spy_prices,
            args.models,
            assets=args.assets,
            start_month=args.forecast_start,
            end_month=args.forecast_end,
            eligibility=args.eligibility,
            market_units=args.market_units,
        )
        benchmark = args.benchmark or ("HAR" if "HAR" in args.models else args.models[0])
        benchmark = inputs.metadata["model_aliases"].get(benchmark, benchmark)
    else:
        if any(
            [
                args.spy_prices,
                args.models,
                args.stock_returns,
                args.market_returns,
                args.assets,
                args.eligibility,
                args.forecast_start,
                args.forecast_end,
            ]
        ):
            parser.error(
                "External data options require --corrlib-run; otherwise the mode is explicitly simulated data."
            )
        inputs = simulate_inputs(args.n_stocks, args.n_months, args.first_target, args.seed)
        if args.forecast_csv:
            inputs.forecasts = pd.read_csv(args.forecast_csv)
            inputs.metadata["forecast_source"] = str(args.forecast_csv.resolve())
            inputs.metadata["placeholder"] = (
                "Supplied forecasts on simulated returns; not the built-in EWMA demo"
            )
        benchmark = args.benchmark or "historical"
    first_test_year = args.first_test_year
    if first_test_year is None:
        if args.corrlib_run:
            first_eligible = (
                pd.PeriodIndex(inputs.forecasts.target_month, freq="M").min()
                + args.min_train_months
            )
            first_test_year = first_eligible.year + int(first_eligible.month > 1)
        else:
            first_test_year = 2016
    cfg = EvaluationConfig(
        first_test_year=first_test_year,
        min_train_months=args.min_train_months,
        benchmark=benchmark,
        variance_lookback=args.variance_lookback,
        cost_bps=args.cost_bps,
        risk_aversion=args.risk_aversion,
        max_stock_weight=args.max_stock_weight,
        seed=args.seed,
    )
    tables = run_evaluation(inputs, args.output_dir, cfg)
    for name in ("accuracy_summary", "premium_scores", "market_summary", "gmv_summary"):
        print(f"\n{name}\n{tables[name].to_string(index=False)}")
    if args.pdf:
        from saf.evaluation.report import export_report

        export_report(args.output_dir, args.pdf)
        print(f"\nReport: {args.pdf.resolve()}")
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

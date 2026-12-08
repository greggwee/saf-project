"""Evaluate actual archived corrlib forecasts against explicit persistence.

The default eight stocks were specified before the forecast files arrived.
Ticker/PERMNO mappings are verified in data/universe/sp500_pit_identifiers_segments.csv.
This is an exploratory survivor sample, not a point-in-time S&P 500 backtest.
"""

import argparse
from pathlib import Path

from saf.evaluation.shared_run import run_shared_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--stock-prices", type=Path, required=True)
    parser.add_argument("--spy-prices", type=Path, required=True)
    parser.add_argument("--market-returns", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--first-target", default="2015-01")
    parser.add_argument("--last-target", default="2025-12")
    parser.add_argument("--first-test-year", type=int, default=2021)
    parser.add_argument(
        "--stock-map",
        nargs="+",
        default=[
            "AAPL=14593",
            "MSFT=10107",
            "AMZN=84788",
            "COST=87055",
            "CSCO=76076",
            "JPM=47896",
            "PG=18163",
            "TXN=15579",
        ],
        help="Explicit ticker=PERMNO mappings, selected before examining performance",
    )
    args = parser.parse_args()
    try:
        mapping = dict(item.split("=", maxsplit=1) for item in args.stock_map)
    except ValueError:
        parser.error("--stock-map entries must have the form TICKER=PERMNO")
    if len(mapping) != len(args.stock_map):
        parser.error("Duplicate ticker in --stock-map")
    args.stock_map = mapping
    tables = run_shared_comparison(**vars(args))
    for name in ["accuracy_summary", "premium_scores", "market_summary", "gmv_summary"]:
        print(f"\n{name}\n{tables[name].to_string(index=False)}")
    print(f"\nReport: {(args.output_dir / 'comparison.pdf').resolve()}")


if __name__ == "__main__":
    main()

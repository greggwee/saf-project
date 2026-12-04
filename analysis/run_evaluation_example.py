"""Run four evaluations from cached real prices and placeholder correlations.

No market-data download or corrlib model training occurs. Run from the repo root.
"""

import argparse
from pathlib import Path

from saf.evaluation.demo import run_price_example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-prices", required=True, type=Path)
    parser.add_argument("--spy-prices", required=True, type=Path)
    parser.add_argument("--market-returns", required=True, type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/corrlib_evaluation_example")
    )
    parser.add_argument("--first-target", default="2006-01")
    parser.add_argument("--last-target", default="2025-12")
    parser.add_argument("--first-test-year", type=int, default=2016)
    args = parser.parse_args()
    tables = run_price_example(**vars(args))
    for name in ["accuracy_summary", "premium_scores", "market_summary", "gmv_summary"]:
        print(f"\n{name}\n{tables[name].to_string(index=False)}")
    print(f"\nReport: {(args.output_dir / 'comparison.pdf').resolve()}")


if __name__ == "__main__":
    main()

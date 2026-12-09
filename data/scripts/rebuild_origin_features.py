"""Rebuild origin-complete features from shared daily NPZ blocks and full monthly chars.

Example (creates new outputs; never changes source data or existing forecasts):
    python data/scripts/rebuild_origin_features.py --features /path/to/shared_features \
        --out /tmp/origin_features --start 2023-02 --end 2023-02
    python data/scripts/build_model_inputs.py --features /tmp/origin_features \
        --daily-dir /path/to/shared_features/daily --out /tmp/origin_inputs --start 2023-02
"""
import argparse
import json
from pathlib import Path

from saf.origin_rebuild import rebuild_origin_features

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", required=True, help="shared features containing daily/ and chars_*.parquet")
    parser.add_argument("--out", required=True, help="new or empty rebuilt feature directory")
    parser.add_argument("--start", required=True, help="first origin month, YYYY-MM")
    parser.add_argument("--end", help="last origin month; defaults to start")
    parser.add_argument("--segments", default=str(ROOT / "data/universe/sp500_pit_identifiers_segments.csv"))
    args = parser.parse_args()
    result = rebuild_origin_features(args.features, args.out, args.start, args.end, segments_path=args.segments)
    print(json.dumps({"build_status": result["build_status"], "counts": result["origin_month_counts"]}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Drop the excluded share-class segments (saf.universe.EXCLUDED_TRADING_SYMBOLS) from raw monthly
grid files already on disk, and update their YYYY-MM_coverage.csv. Idempotent.

New pulls (data_getter.py) and convert_teammate.py already skip these segments; this is for files
written before the rule existed (2018+ pulls).

Usage
  python data/scripts/apply_exclusions.py --start 2018-01 --end 2026-06
"""
import argparse
from pathlib import Path

import pandas as pd

from saf.universe import drop_excluded, load_segments

DATA_DIR = Path(__file__).resolve().parents[1]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--dir", default=DATA_DIR / "taq" / "wrds_15min", type=Path)
    a.add_argument("--segments", default=DATA_DIR / "universe" / "sp500_pit_identifiers_segments.csv", type=Path)
    a.add_argument("--start", default="2018-01")
    a.add_argument("--end", default="2026-06")
    args = a.parse_args()
    seg = load_segments(args.segments)
    total = 0
    for month in [str(p) for p in pd.period_range(args.start, args.end, freq="M")]:
        f = args.dir / f"{month}.parquet"
        if not f.exists():
            continue
        x = pd.read_parquet(f)
        kept, n = drop_excluded(x, seg)
        if n == 0:
            continue
        removed = x.drop(kept.index)
        tmp = f.with_suffix(".tmp.parquet")
        kept.reset_index(drop=True).to_parquet(tmp, index=False, compression="snappy")
        tmp.replace(f)
        cf = args.dir / f"{month}_coverage.csv"
        if cf.exists():
            cov = pd.read_csv(cf, parse_dates=["date"])
            day = lambda d: d.groupby(pd.to_datetime(d["date"]).dt.normalize())  # noqa: E731
            r_all = day(removed)["permno"].nunique()
            r_mid = day(removed[removed["mid"].notna()])["permno"].nunique()
            r_crsp = day(removed[removed["map_source"] == "crsp"])["permno"].nunique()
            for col, r in (("permno_expected", r_all), ("permno_with_mid", r_mid), ("n_crsp_fallback", r_crsp)):
                cov[col] = cov[col] - cov["date"].map(r).fillna(0).astype("int64")
            cov["date"] = cov["date"].dt.date
            cov.to_csv(cf, index=False)
        total += n
        print(f"{month}: dropped {n:,} rows ({removed['permno'].nunique()} PERMNO)")
    print(f"total dropped: {total:,} rows")


if __name__ == "__main__":
    main()

"""Write corrlib's model inputs from the feature panel (no TAQ, no WRDS needed).

Inputs (data/features/, from build_features.py): pairs_YYYY-MM.parquet, chars_YYYY-MM.parquet,
daily/YYYY-MM.npz. Output (data/model_inputs/, gitignored), read by corrlib.from_corrforecast:

    features/pairs/year=<Y>/part.parquet   pair rows with corrlib's column names and split variables
    features/columns.json
    features/market_daily.parquet          daily rc_ew (HMM input), rc_vw, rc_disp, rv_ew
    features/labels.parquet                first / last session of every target month
    features/dropped_rows.csv              rows dropped per month for a missing feature

    python data/scripts/build_model_inputs.py                       # origin months 2009-12 -> last
    python data/scripts/build_model_inputs.py --features /path/to/features --out /tmp/model_inputs
"""
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from saf.model_inputs import (FIRST_ORIGIN_MONTH, complete_rows, label_table, market_daily,
                              pair_frame, write_manifest)
from saf.realized import DailyBlock, block_path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

log = logging.getLogger("build_model_inputs")


def read_month(features, kind, month):
    """``features/<kind>_<month>.parquet`` or None."""
    p = Path(features) / f"{kind}_{month}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def members(pairs):
    """Sorted PERMNOs appearing in a pair table."""
    return np.unique(np.r_[pairs["permno_i"].to_numpy(np.int64), pairs["permno_j"].to_numpy(np.int64)])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--features", default=str(DATA / "features"))
    a.add_argument("--out", default=str(DATA / "model_inputs"))
    a.add_argument("--start", default=FIRST_ORIGIN_MONTH, help="first origin month (target = month + 1)")
    a.add_argument("--end", default=None, help="last origin month (default: last pairs file)")
    args = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    src, fdir = Path(args.features), Path(args.out) / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    have = sorted(p.stem[len("pairs_"):] for p in src.glob("pairs_*.parquet"))
    if not have:
        raise SystemExit(f"no pairs_*.parquet in {src}")
    end = args.end or have[-1]
    months = [str(m) for m in pd.period_range(args.start, end, freq="M")]
    t0 = time.time()

    by_year, universe, caps, n_rows, dropped = {}, {}, {}, 0, []
    for m in months:
        pairs = read_month(src, "pairs", m)
        if pairs is None:
            log.warning("%s: no pairs file, skipped", m)
            continue
        chars = read_month(src, "chars", m)
        if chars is None:
            log.warning("%s: no chars file, characteristic split variables are NaN", m)
        df, n_drop = complete_rows(pair_frame(pairs, chars))
        dropped.append({"month": m, "rows": len(df) + n_drop, "dropped_nan_features": n_drop})
        by_year.setdefault(m[:4], []).append(df)
        universe[m] = members(pairs)
        caps[m] = (chars.set_index("permno")["mcap"] if chars is not None
                   else pd.concat([pairs.set_index("permno_i")["mcap_i"], pairs.set_index("permno_j")["mcap_j"]]))
        caps[m] = caps[m][~caps[m].index.duplicated()]
        caps[m].index = caps[m].index.astype(np.int64)
        n_rows += len(df)
        if m[5:] == "12" or m == months[-1]:
            part = fdir / "pairs" / f"year={m[:4]}"
            part.mkdir(parents=True, exist_ok=True)
            pd.concat(by_year.pop(m[:4]), ignore_index=True).to_parquet(part / "part.parquet", index=False,
                                                                       compression="zstd")
            log.info("pairs %s written (%.0f s)", m[:4], time.time() - t0)
    write_manifest(fdir)
    drops = pd.DataFrame(dropped)
    drops.to_csv(fdir / "dropped_rows.csv", index=False)
    log.info("dropped %s rows with a missing feature (%.3f%%), per month in dropped_rows.csv",
             f"{drops['dropped_nan_features'].sum():,}", 100 * drops['dropped_nan_features'].sum() / max(drops['rows'].sum(), 1))

    # daily HMM input over every session of the origin and target months
    daily = []
    for m in [str(x) for x in pd.period_range(months[0], pd.Period(end, freq="M") + 1, freq="M")]:
        p = block_path(src / "daily", m)
        if not p.exists():
            log.warning("%s: no daily block, no market_daily rows", m)
            continue
        prev = str(pd.Period(m, freq="M") - 1)
        perm = universe.get(m, universe.get(prev))
        if perm is None:
            continue
        daily.append(market_daily(DailyBlock.load(p), perm, caps.get(prev, caps.get(m))))
    M = pd.concat(daily, ignore_index=True)
    M["date"] = M["date"].astype("datetime64[s]")
    M.to_parquet(fdir / "market_daily.parquet", index=False)
    label_table(M["date"]).to_parquet(fdir / "labels.parquet", index=False)
    log.info("done: %s pair rows, %d sessions, %.0f s -> %s", f"{n_rows:,}", len(M), time.time() - t0, fdir)


if __name__ == "__main__":
    main()

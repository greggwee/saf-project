"""Write the candidate daily HMM inputs (PCA spectrum, FF factor series, residual correlation).

Reads data/features/ (daily/YYYY-MM.npz; pairs_YYYY-MM.parquet gives the month's members, without
it every stock of the daily block is used),
data/ff/factors_daily.parquet and data/fred/vixcls.csv (both optional). Writes data/model_inputs/features/regime_daily.parquet
(date + the columns of saf.regime_features.REGIME_COLS). Nothing in corrlib reads it yet; it sits
beside market_daily.parquet so the HMM can be fed any subset.

    python data/scripts/build_regime_features.py                  # 2009-12 -> last daily block
    python data/scripts/build_regime_features.py --warmup 4 --no-ff
"""
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from saf.model_inputs import FIRST_ORIGIN_MONTH
from saf.realized import DailyBlock, block_path
from saf.regime_features import FRED_VIX, read_fred, regime_daily
from saf.wrds_pull import read_table

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

log = logging.getLogger("build_regime_features")


def month_members(features, month):
    """Sorted PERMNOs of the pairs of ``month`` (YYYY-MM), or None if there is no pairs file."""
    p = Path(features) / f"pairs_{month}.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p, columns=["permno_i", "permno_j"])
    return np.unique(np.r_[d["permno_i"].to_numpy(np.int64), d["permno_j"].to_numpy(np.int64)])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--features", default=str(DATA / "features"))
    a.add_argument("--out", default=str(DATA / "model_inputs"))
    a.add_argument("--start", default=FIRST_ORIGIN_MONTH, help="first month written (as build_model_inputs)")
    a.add_argument("--end", default=None, help="last month (default: last daily block)")
    a.add_argument("--warmup", type=int, default=4, help="months read before --start to fill the windows")
    a.add_argument("--no-ff", action="store_true", help="skip the FF series and the residual correlation")
    a.add_argument("--no-vix", action="store_true", help="skip the VIX changes")
    args = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    src = Path(args.features)
    have = sorted(p.stem for p in (src / "daily").glob("????-??.npz"))
    if not have:
        raise SystemExit(f"no daily blocks in {src / 'daily'}")
    end = args.end or have[-1]
    months = [str(m) for m in pd.period_range(pd.Period(args.start, "M") - args.warmup, end, freq="M")]
    ff = None
    if not args.no_ff:
        try:
            ff = read_table(DATA, "ff_factors_daily").assign(date=lambda d: pd.to_datetime(d["date"]).dt.normalize())
            ff = ff.drop_duplicates("date").set_index("date").sort_index()
            log.info("FF factors: %s", ", ".join(ff.columns))
        except FileNotFoundError:
            log.warning("no data/ff/factors_daily.parquet (python data/scripts/pull_wrds.py): FF columns are NaN")

    vix = {}
    if not args.no_vix:
        for key, sid in FRED_VIX.items():
            f = DATA / "fred" / f"{sid.lower()}.csv"
            if f.exists():
                vix[key] = read_fred(f)
            else:
                log.warning("no %s (python data/scripts/pull_fred_vix.py): the dvix columns are NaN", f)
    members, in_block = {}, {}

    def permnos_of(month):
        """The month's members from its pairs file, else the previous month's, else the block's stocks."""
        if month < args.start:
            return None
        if month not in members:
            m = month_members(src, month)
            if m is None:
                m = members.get(str(pd.Period(month, "M") - 1))
            members[month] = m if m is not None else in_block.get(month)
        return members[month]

    def blocks():
        for m in months:
            p = block_path(src / "daily", m)
            if p.exists():
                b = DailyBlock.load(p)
                in_block[m] = b.permnos
                yield m, b
            else:
                log.warning("%s: no daily block", m)

    t0 = time.time()
    M = regime_daily(blocks(), permnos_of, ff, vix=vix.get("vix"))
    M["date"] = M["date"].astype("datetime64[s]")
    fdir = Path(args.out) / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    M.to_parquet(fdir / "regime_daily.parquet", index=False)
    log.info("done: %d sessions, %s non-missing cells per column (%.0f s) -> %s", len(M),
             M.drop(columns="date").notna().sum().to_dict(), time.time() - t0, fdir / "regime_daily.parquet")


if __name__ == "__main__":
    main()

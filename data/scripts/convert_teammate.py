#!/usr/bin/env python3
"""Convert the teammate's 2008-2017 TAQ 15-min grid to the raw monthly format of data_getter.py.

Writes data/taq/wrds_15min/YYYY-MM.parquet (+ YYYY-MM_coverage.csv) and CONVERT_REPORT.md, so that
2008-2026 is one homogeneous panel. Logic in saf.teammate_grid; the 09:30 opens come from
`data_getter.py --opens` (data/taq/wrds_opens/). Existing months are skipped (2018+ files are never
touched); --overwrite redoes the requested months only.

Usage
  python data/scripts/convert_teammate.py --in ~/Downloads/2008_2017.parquet
  python data/scripts/convert_teammate.py --in 2008_2017.parquet --start 2012-06 --end 2012-06 --overwrite
"""
import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

from saf.grid import nyse_sessions
from saf.teammate_grid import convert_month, open_coverage, split_by_month
from saf.universe import load_segments

DATA_DIR = Path(__file__).resolve().parents[1]
log = logging.getLogger("convert_teammate")


def parse_args():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--in", dest="inp", required=True,
                   help="teammate parquet (single file) or folder of YYYY-MM.parquet")
    a.add_argument("--opens", default=DATA_DIR / "taq" / "wrds_opens", type=Path)
    a.add_argument("--segments", default=DATA_DIR / "universe" / "sp500_pit_identifiers_segments.csv", type=Path)
    a.add_argument("--out", default=DATA_DIR / "taq" / "wrds_15min", type=Path)
    a.add_argument("--start", default="2008-01")
    a.add_argument("--end", default="2017-12")
    a.add_argument("--overwrite", action="store_true", help="redo months already in --out")
    a.add_argument("--keep-split", action="store_true", help="keep <out>/_teammate_split/ at the end")
    return a.parse_args()


def main():
    args = parse_args()
    inp, out = Path(args.inp).expanduser(), args.out
    if inp.resolve() == out.resolve():
        sys.exit("--in and --out must be different folders")
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "convert_teammate.log")])
    seg = load_segments(args.segments)
    split = inp.is_file()
    if split:
        inp = split_by_month(inp, out / "_teammate_split")

    report, t_all = [], time.time()
    for month in [str(p) for p in pd.period_range(args.start, args.end, freq="M")]:
        src = inp / month if split else inp / f"{month}.parquet"
        dst = out / f"{month}.parquet"
        if not src.exists():
            report.append({"month": month, "status": "MISSING in teammate data"})
            log.error("%s missing from the teammate data", month)
            continue
        if dst.exists() and not args.overwrite:
            report.append({"month": month, "status": "skip (exists)"})
            continue
        t0 = time.time()
        opath = args.opens / f"{month}.parquet"
        opens = pd.read_parquet(opath) if opath.exists() else None
        if opens is None:
            log.warning("%s: no opens file -> 09:30 is NaN (no overnight, no first return)", month)
        full, cov, st = convert_month(month, pd.read_parquet(src), opens, seg, nyse_sessions(month))
        tmp = dst.with_suffix(".tmp.parquet")
        full.to_parquet(tmp, index=False, compression="snappy")
        tmp.replace(dst)
        cov.to_csv(out / f"{month}_coverage.csv", index=False)
        oc = cov.merge(open_coverage(full), on="date", how="left").fillna({"permno_with_open": 0})
        st.update(month=month, status="ok", rows_out=len(full), seconds=round(time.time() - t0, 1),
                  cov_min=round((cov.permno_with_mid / cov.permno_expected).min(), 4),
                  open_min=round((oc.permno_with_open / oc.permno_expected).min(), 4))
        report.append(st)
        log.info("%s: %s rows, cov_min %.3f, open_min %.3f, %d tickers unmapped, %.1fs", month,
                 f"{len(full):,}", st["cov_min"], st["open_min"], len(st["tickers_unmapped"]), st["seconds"])

    r = pd.DataFrame(report)
    r = r[["month", "status"] + [c for c in r.columns if c not in ("month", "status")]]
    for c in ("tickers_unmapped", "sessions_missing", "opens_days_missing"):
        if c in r:
            r[c] = r[c].map(lambda v: " ".join(v) if isinstance(v, list) else v)
    r.to_csv(out / "convert_report.csv", index=False)
    with open(out / "CONVERT_REPORT.md", "w") as f:
        f.write(f"# Teammate grid conversion {args.start} -> {args.end}\n\n"
                f"Produced by `data/scripts/convert_teammate.py`. Total time {time.time() - t_all:.0f} s.\n\n")
        f.write(r.to_markdown(index=False))
        f.write("\n")
    if split and not args.keep_split:
        shutil.rmtree(out / "_teammate_split")
    log.info("done in %.0f s -> %s", time.time() - t_all, out / "CONVERT_REPORT.md")


if __name__ == "__main__":
    main()

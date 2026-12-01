#!/usr/bin/env python3
"""WRDS checks of the converted 2008-2017 grid -> data/taq/wrds_15min/CONVERT_REPORT_WRDS.md.

Check 4: every NYSE session 2008-2017 has a WRDS table taqm_YYYY.complete_nbbo_YYYYMMDD.
Check 8: rebuild a few random sessions with data_getter.get_nbbo_day (the 2018+ pipeline) and
compare the mids with the converted files, row by row on (permno, grid_time). With --teammate,
differences are classified: a row is "explained by fix #4" when the teammate had an invalid quote
for that PERMNO earlier the same day or at that point (the converted file carries the previous
valid point, WRDS has the last valid quote of the bucket).

One WRDS connection (Duo push on connect); ~2 min per rebuilt session.

Usage
  python data/scripts/check_teammate_wrds.py --wrds-user USER --teammate path/to/2008_2017.parquet
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_getter as dg  # noqa: E402

from saf.grid import TZ, nyse_sessions  # noqa: E402
from saf.taq_checks import compare_mids, missing_nbbo_tables  # noqa: E402
from saf.teammate_grid import (map_permno, normalize_teammate, opens_symmap,  # noqa: E402
                               segment_symmap)
from saf.universe import get_monthly_universe, load_segments  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[1]
log = logging.getLogger("check_teammate_wrds")


def ensure_connected():
    if dg._session is None:
        dg.connect()


def nbbo_tables(years, cache_dir=None):
    cache = cache_dir / "nbbo_tables.csv" if cache_dir else None
    if cache is not None and cache.exists():
        return pd.read_csv(cache)["t"].tolist()
    ensure_connected()
    schemas = ", ".join(f"'taqm_{y}'" for y in years)
    t = dg.sql("SELECT table_schema || '.' || table_name AS t FROM information_schema.tables "
               f"WHERE table_schema IN ({schemas}) AND table_name LIKE 'complete_nbbo_%%'")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(cache, index=False)
    return t["t"].tolist()


def invalid_points(teammate_path, day, seg):
    """(permno, grid_time) of the teammate's invalid quotes on ``day`` (same mapping as the conversion)."""
    month = f"{day:%Y-%m}"
    lo = pd.Timestamp(day).tz_localize(TZ)
    t = pd.read_parquet(teammate_path, filters=[("timestamp", ">=", lo), ("timestamp", "<", lo + pd.Timedelta(days=1))])
    t, _ = normalize_teammate(t)
    opens = pd.read_parquet(DATA_DIR / "taq" / "wrds_opens" / f"{month}.parquet")
    sm = opens_symmap(opens)
    m, _ = map_permno(t, sm[sm["date"] == day], segment_symmap(seg, month, pd.DatetimeIndex([day])))
    bad = ~((m["bid"] > 0) & (m["ask"] >= m["bid"]))
    return m.loc[bad, ["permno", "grid_time"]]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--wrds-user", required=True)
    a.add_argument("--dir", default=DATA_DIR / "taq" / "wrds_15min", type=Path)
    a.add_argument("--segments", default=DATA_DIR / "universe" / "sp500_pit_identifiers_segments.csv", type=Path)
    a.add_argument("--teammate", default=None, help="teammate parquet, to classify the differences")
    a.add_argument("--start", default="2008-01")
    a.add_argument("--end", default="2017-12")
    a.add_argument("--days", type=int, default=2, help="number of random sessions to rebuild")
    a.add_argument("--dates", nargs="*", default=None, help="explicit sessions instead of random ones")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--cache-dir", type=Path, default=None, help="keep rebuilt sessions here (reruns skip WRDS)")
    args = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    dg.WRDS_USER = args.wrds_user
    seg = load_segments(args.segments)

    months = [str(p) for p in pd.period_range(args.start, args.end, freq="M")]
    sessions = pd.concat([nyse_sessions(m) for m in months])
    out = [f"# WRDS checks of the {args.start} -> {args.end} conversion\n",
           "Produced by `data/scripts/check_teammate_wrds.py` (logic in `saf/taq_checks.py`).\n"]

    # ---- check 4: NBBO tables on WRDS
    years = range(int(args.start[:4]), int(args.end[:4]) + 1)
    tables = nbbo_tables(years, args.cache_dir)
    miss = missing_nbbo_tables(sessions.index, tables)
    conv = pd.read_csv(args.dir / "convert_report.csv", dtype={"sessions_missing": str})
    tm_miss = sorted(d for s in conv["sessions_missing"].dropna() for d in s.split())
    out += ["## 4. NYSE sessions vs WRDS NBBO tables\n",
            f"- NYSE sessions: {len(sessions)}; `complete_nbbo_*` tables found in taqm_{years[0]}..taqm_{years[-1]}: {len(tables)}",
            f"- sessions without a WRDS table: {len(miss)} {' '.join(miss)}",
            f"- sessions missing from the teammate data: {len(tm_miss)} {' '.join(tm_miss)}\n"]

    # ---- check 8: rebuild random sessions
    days = ([pd.Timestamp(d) for d in args.dates] if args.dates else
            sorted(pd.Series(sessions.index).sample(args.days, random_state=args.seed)))
    rows, details = [], []
    for d in days:
        month = f"{d:%Y-%m}"
        close = sessions.loc[d, "close"].strftime("%H:%M:%S")
        cache = args.cache_dir / f"wrds_{d:%Y-%m-%d}.parquet" if args.cache_dir else None
        if cache is not None and cache.exists():
            wrds_day = pd.read_parquet(cache)
        else:
            ensure_connected()
            sm = dg.get_symbol_map(month, get_monthly_universe(seg, month), pd.DatetimeIndex([d]))
            log.info("rebuilding %s (%d PERMNO, close %s)", d.date(), len(sm), close)
            wrds_day = dg.get_nbbo_day(d, sm, dg.FREQ, close)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                wrds_day.to_parquet(cache, index=False)
        conv_day = pd.read_parquet(args.dir / f"{month}.parquet", filters=[("date", "==", d)])
        s, diff = compare_mids(conv_day, wrds_day)
        s["date"] = str(d.date())
        if args.teammate and len(diff):
            bad = invalid_points(args.teammate, d, seg)
            first_bad = bad.groupby("permno")["grid_time"].min().rename("first_bad").reset_index()
            fb = diff[["permno"]].merge(first_bad, on="permno", how="left")["first_bad"]
            diff["fix4"] = (fb.notna() & (fb <= diff["grid_time"])).to_numpy()
            s["explained_by_fix4"] = int(diff["fix4"].sum())
        s["max_abs_rel_diff"] = float(np.nanmax(np.abs(diff["mid_conv"] / diff["mid_wrds"] - 1))) \
            if diff[["mid_conv", "mid_wrds"]].notna().all(axis=1).any() else 0.0
        rows.append(s)
        if len(diff):
            show = diff.head(30).copy()
            for c in show.columns:
                if c.startswith("quote_time"):
                    show[c] = show[c].dt.strftime("%H:%M:%S.%f")
            show["grid_time"] = show["grid_time"].dt.strftime("%H:%M")
            details += [f"\n### {d.date()}: first {len(show)} of {len(diff)} differing rows\n",
                    show.round(4).to_markdown(index=False)]
    res = pd.DataFrame(rows)
    out += ["## 8. Spot check: sessions rebuilt from WRDS with `data_getter.get_nbbo_day`\n",
            res[["date"] + [c for c in res.columns if c != "date"]].to_markdown(index=False) + "\n"] + details
    (args.dir / "CONVERT_REPORT_WRDS.md").write_text("\n".join(out) + "\n")
    print(f"-> {args.dir / 'CONVERT_REPORT_WRDS.md'}")


if __name__ == "__main__":
    main()

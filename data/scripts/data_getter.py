#!/usr/bin/env python3
"""
15-min grid of NBBO midquotes (WRDS TAQ millisecond) for the point-in-time S&P 500 universe.
Script version of data_getter.ipynb, to run unattended on a VM.

Method (Bollerslev, Li & Tang, Management Science 2026): NBBO midquote, 27 points per session
(09:30 -> 16:00 ET; 15 points on half days), plus an overnight return.
No name filter is applied (share code 10/11, price $1-1000, >= 100 trades/day).

Prompt-free WRDS connection: the script requires ~/.pgpass (see --init-pgpass) and never opens a
prompt. If the connection drops, it reconnects and retries ONCE.

Usage
  # once, interactively on the VM (creates ~/.pgpass, chmod 600)
  python data_getter.py --init-pgpass --wrds-user USER
  # check the TAQ schemas / CRSP-TAQM link
  python data_getter.py --check --wrds-user USER
  # one-month test
  python data_getter.py --start 2016-06 --end 2016-06 --wrds-user USER
  # full run, detached from the SSH session
  nohup python data_getter.py --start 2008-01 --end 2026-06 --wrds-user USER > run.log 2>&1 &
  # 09:30 opens only (e.g. 2008-2017), after a one-session test
  python data_getter.py --opens --test-day 2012-06-15 --wrds-user USER
  python data_getter.py --opens --start 2008-01 --end 2017-12 --wrds-user USER   # -> data/taq/wrds_opens/
  # overnight returns (after the download; no WRDS needed)
  python data_getter.py --overnight-only --crsp-dsf-dir crsp_dsf_v2
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from saf.returns import (OVERNIGHT_COL, attach_overnight, daily_open_close, load_price_factor_days,
                         overnight_returns)
from saf.universe import crsp_to_taq_symbol, get_monthly_universe, load_segments
from saf.wrds import PGPASS_HOST, PGPASS_PORT, WrdsSession, init_pgpass, pgpass_ok  # noqa: F401

log = logging.getLogger("data_getter")
DATA_DIR = Path(__file__).resolve().parents[1]                     # the repo's data/ folder
SEGMENTS = DATA_DIR / "universe" / "sp500_pit_identifiers_segments.csv"
conn = None
_session = None
WRDS_USER = None


# ---------------------------------------------------------------- WRDS connection
def connect():
    """Prompt-free WRDS connection (see saf.wrds.WrdsSession)."""
    global conn, _session
    if _session is None or _session.user != WRDS_USER:
        _session = WrdsSession(WRDS_USER, log=log)
    conn = _session.connect()
    return conn


def sql(query, params=None, date_cols=None, retries=1):
    """raw_sql with ONE reconnect + retry if the connection drops.
    If the second attempt fails, the error propagates (the day is recorded in failed.csv)."""
    global conn
    out = _session.sql(query, params=params, date_cols=date_cols, retries=retries)
    conn = _session.conn
    return out


# ---------------------------------------------------------------- universe
# 1. PIT universe (output of build_sp500_pit_ids.py). No name filter is applied here.
#    The paper's filters (documented, NOT applied): NYSE/NASDAQ/AMEX, share code 10/11,
#    price $1-1000, >= 100 trades/day, full 2000-2020 history.

# ---------------------------------------------------------------- symbols
# 4. PERMNO -> (sym_root, sym_suffix) mapping, day by day.
#    Main source: the WRDS CRSP-TAQM link table (PIT). Fallback: the segment's CRSP tickers.
LINK_TABLE = "wrdsapps_link_crsp_taqm.taqmclink"
LINK_DATE, LINK_PERMNO, LINK_ROOT, LINK_SUFFIX = "date", "permno", "sym_root", "sym_suffix"
LINK_MATCH = "match_lvl"          # None if the column does not exist
USE_LINK = True


def get_symbol_map(month, universe, trading_days):
    """DataFrame [date, permno, sym_root, sym_suffix, map_source] for the days of the month."""
    permnos = tuple(int(p) for p in universe["permno"].unique())
    start, end = min(trading_days), max(trading_days)
    link = pd.DataFrame()
    if USE_LINK:
        cols = f"{LINK_DATE} AS date, {LINK_PERMNO} AS permno, {LINK_ROOT} AS sym_root, {LINK_SUFFIX} AS sym_suffix"
        if LINK_MATCH:
            cols += f", {LINK_MATCH} AS match_lvl"
        try:
            link = sql(
                f"SELECT {cols} FROM {LINK_TABLE} "
                f"WHERE {LINK_DATE} BETWEEN %(s)s AND %(e)s AND {LINK_PERMNO} IN %(p)s",
                params={"s": start.date(), "e": end.date(), "p": permnos}, date_cols=["date"])
        except Exception as e:
            log.warning("CRSP-TAQ link unavailable (%s) -> falling back to CRSP tickers", e)
            link = pd.DataFrame()
    if not link.empty:
        link["sym_root"] = link["sym_root"].str.strip()
        link["sym_suffix"] = link["sym_suffix"].fillna("").str.strip()
        if "match_lvl" in link:
            link = link.sort_values("match_lvl")
        link = link.drop_duplicates(["date", "permno"]).assign(map_source="link")

    # fallback for (day, PERMNO) missing from the link
    rows = []
    for r in universe.itertuples():
        root, suffix = crsp_to_taq_symbol(r.crsp_ticker, r.crsp_tradingsymbol, r.shareclass)
        for d in trading_days:
            if r.valid_from <= d <= r.valid_to:
                rows.append((d, int(r.permno), root, suffix))
    fb = pd.DataFrame(rows, columns=["date", "permno", "sym_root", "sym_suffix"]).assign(map_source="crsp")
    out = pd.concat([link[fb.columns] if not link.empty else fb.iloc[:0], fb], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out = out[out["date"].isin(trading_days)]
    return out.drop_duplicates(["date", "permno"], keep="first").reset_index(drop=True)


# ---------------------------------------------------------------- NBBO
# 5. 15-min grid of NBBO midquotes for one day.
#    Points: 09:30, 09:45, ..., close (16:00, or 13:00 on half days) -> 27 points on a normal day.
#    09:30 = first valid NBBO quote from the open (OPEN_WINDOW window).
#    t > 09:30 = last valid NBBO strictly before t, carried forward while the NBBO is unchanged.
FREQ = "15min"
OPEN_WINDOW = "00:05:00"      # look for the opening quote in [09:30, 09:35)
BATCH_SIZE = 1000             # symbols per query (1000 = the whole universe in one query per day)


def _nbbo_query(table, roots, seconds, market_close):
    """ONE query per day (a single read of the table):
    - last valid NBBO of each 15-min bucket, labelled with the bucket end;
    - first valid NBBO of [09:30, 09:30 + OPEN_WINDOW), labelled bucket_end = -1."""
    sql_ = f"""
        WITH q AS (
            SELECT sym_root, sym_suffix, time_m,
                   best_bid::float8 AS bid, best_ask::float8 AS ask,
                   (FLOOR(EXTRACT(EPOCH FROM time_m) / %(seconds)s) + 1) * %(seconds)s AS bucket_end
            FROM {table}
            WHERE sym_root IN %(roots)s
              AND time_m >= '09:30:00' AND time_m < %(close)s
              AND best_bid > 0 AND best_ask >= best_bid
        )
        (SELECT DISTINCT ON (sym_root, sym_suffix, bucket_end)
                sym_root, sym_suffix, bucket_end, time_m AS quote_time, bid, ask
         FROM q
         ORDER BY sym_root, sym_suffix, bucket_end, time_m DESC)
        UNION ALL
        (SELECT DISTINCT ON (sym_root, sym_suffix)
                sym_root, sym_suffix, -1 AS bucket_end, time_m AS quote_time, bid, ask
         FROM q
         WHERE time_m < %(open_end)s
         ORDER BY sym_root, sym_suffix, time_m ASC)
    """
    params = {"roots": roots, "seconds": seconds, "close": market_close,
              "open_end": str(pd.Timedelta("09:30:00") + pd.Timedelta(OPEN_WINDOW))[-8:]}
    return sql_, params


def build_day_grid(date, symmap_day, last, opn, freq, market_close):
    """Assemble one day's grid from the two SQL results (testable without WRDS)."""
    date = pd.Timestamp(date).normalize()
    close_ts = date + pd.Timedelta(market_close)
    grid_times = pd.date_range(date + pd.Timedelta("09:30:00"), close_ts, freq=freq)
    for d in (last, opn):
        d["sym_root"] = d["sym_root"].str.strip()
        d["sym_suffix"] = d["sym_suffix"].fillna("").str.strip()
    last = last.assign(grid_time=date + pd.to_timedelta(last["bucket_end"].astype(float), unit="s"))
    opn = opn.assign(grid_time=grid_times[0])
    q = pd.concat([opn, last.drop(columns="bucket_end")], ignore_index=True)
    q["quote_time"] = date + pd.to_timedelta(q["quote_time"].astype(str))
    q[["bid", "ask"]] = q[["bid", "ask"]].astype(float)      # TAQ NUMERIC -> Decimal otherwise

    sm = symmap_day[["permno", "sym_root", "sym_suffix", "map_source"]]
    q = q.merge(sm, on=["sym_root", "sym_suffix"], how="inner")
    full = (sm.assign(_k=1).merge(pd.DataFrame({"grid_time": grid_times, "_k": 1}), on="_k").drop(columns="_k"))
    full = full.merge(q[["permno", "grid_time", "quote_time", "bid", "ask"]], on=["permno", "grid_time"], how="left")
    full = full.sort_values(["permno", "grid_time"])
    # the NBBO stays valid until it changes: carry forward within the day
    full[["quote_time", "bid", "ask"]] = full.groupby("permno")[["quote_time", "bid", "ask"]].ffill()
    full["date"] = date
    full["stale_sec"] = (full["grid_time"] - full["quote_time"]).dt.total_seconds()
    full["mid"] = (full["bid"] + full["ask"]) / 2
    full["spread"] = full["ask"] - full["bid"]
    full["ret_15m"] = np.log(full["mid"]).groupby(full["permno"]).diff()
    full["grid_time"] = full["grid_time"].dt.tz_localize("America/New_York")
    full["quote_time"] = full["quote_time"].dt.tz_localize("America/New_York")
    return full.reset_index(drop=True)


def get_nbbo_day(date, symmap_day, freq=FREQ, market_close="16:00:00"):
    date = pd.Timestamp(date)
    table = f"taqm_{date.year}.complete_nbbo_{date:%Y%m%d}"
    seconds = int(pd.Timedelta(freq).total_seconds())
    roots_all = sorted(symmap_day["sym_root"].unique())
    parts = []
    for i in range(0, len(roots_all), BATCH_SIZE):
        query, params = _nbbo_query(table, tuple(roots_all[i:i + BATCH_SIZE]), seconds, market_close)
        parts.append(sql(query, params=params))
    res = pd.concat(parts, ignore_index=True)
    res["bucket_end"] = res["bucket_end"].astype(float)
    is_open = res["bucket_end"] < 0
    return build_day_grid(date, symmap_day, res[~is_open].copy(),
                          res[is_open].drop(columns="bucket_end").copy(), freq, market_close)


# ---------------------------------------------------------------- opens-only mode
OPENS_SUBDIR = "wrds_opens"            # under data/taq/ (local); the Modal volume uses its own name


def _open_query(table, roots):
    """First valid NBBO of [09:30, 09:30 + OPEN_WINDOW) per symbol: one row per symbol.
    Reads only the first minutes of the table (WRDS columnar storage)."""
    q = f"""
        SELECT DISTINCT ON (sym_root, sym_suffix)
               sym_root, sym_suffix, time_m AS quote_time,
               best_bid::float8 AS bid, best_ask::float8 AS ask
        FROM {table}
        WHERE sym_root IN %(roots)s
          AND time_m >= '09:30:00' AND time_m < %(open_end)s
          AND best_bid > 0 AND best_ask >= best_bid
        ORDER BY sym_root, sym_suffix, time_m ASC
    """
    return q, {"roots": roots,
               "open_end": str(pd.Timedelta("09:30:00") + pd.Timedelta(OPEN_WINDOW))[-8:]}


def get_open_day(date, symmap_day):
    """The 09:30 point of one session, same rule as build_day_grid, keyed by PERMNO."""
    date = pd.Timestamp(date).normalize()
    table = f"taqm_{date.year}.complete_nbbo_{date:%Y%m%d}"
    roots_all = sorted(symmap_day["sym_root"].unique())
    parts = []
    for i in range(0, len(roots_all), BATCH_SIZE):
        q, params = _open_query(table, tuple(roots_all[i:i + BATCH_SIZE]))
        parts.append(sql(q, params=params))
    o = pd.concat(parts, ignore_index=True)
    o["sym_root"] = o["sym_root"].str.strip()
    o["sym_suffix"] = o["sym_suffix"].fillna("").str.strip()
    sm = symmap_day[["permno", "sym_root", "sym_suffix", "map_source"]]
    out = sm.merge(o, on=["sym_root", "sym_suffix"], how="left")      # PERMNO without an open -> NaN
    out["date"] = date
    out["grid_time"] = (date + pd.Timedelta("09:30:00")).tz_localize("America/New_York")
    qt = pd.to_timedelta(out["quote_time"].astype(str), errors="coerce")
    out["quote_time"] = (date + qt).dt.tz_localize("America/New_York")
    out[["bid", "ask"]] = out[["bid", "ask"]].astype(float)
    out["stale_sec"] = (out["grid_time"] - out["quote_time"]).dt.total_seconds()   # <= 0
    out["mid"] = (out["bid"] + out["ask"]) / 2
    out["spread"] = out["ask"] - out["bid"]
    return out


def download_opens(df, start, end, out_dir):
    """09:30 opens only, one parquet per month (resumable). Same universe and same
    PERMNO -> symbol mapping as download()."""
    import pandas_market_calendars as mcal
    nyse = mcal.get_calendar("NYSE")
    failed = {}
    for month in pd.period_range(start, end, freq="M"):
        month_str = str(month)
        filepath = out_dir / f"{month_str}.parquet"
        if filepath.exists():
            continue
        t0 = time.time()
        try:
            universe = get_monthly_universe(df, month_str)
            schedule = nyse.schedule(start_date=month.start_time.date(), end_date=month.end_time.date())
            days = pd.DatetimeIndex(schedule.index).normalize()
            symmap = get_symbol_map(month_str, universe, days)
            parts, coverage = [], []
            for d in days:
                sm = symmap[symmap["date"] == d]
                t_day = time.time()
                try:
                    o = get_open_day(d, sm)
                except Exception as e:
                    failed[str(d.date())] = str(e)[:200]
                    log.error("open %s: %s", d.date(), e)
                    continue
                got = int(o["mid"].notna().sum())
                log.info("  open %s: %d/%d PERMNO, %.1fs", d.date(), got, len(sm), time.time() - t_day)
                coverage.append((d.date(), len(sm), got))
                parts.append(o)
            if not parts:
                raise ValueError("no session retrieved")
            out = pd.concat(parts, ignore_index=True)
            tmp = filepath.with_suffix(".tmp.parquet")
            out.to_parquet(tmp, index=False, compression="snappy")
            tmp.replace(filepath)
            pd.DataFrame(coverage, columns=["date", "permno_expected", "permno_with_open"]) \
              .to_csv(out_dir / f"{month_str}_coverage.csv", index=False)
            log.info("%s opens: %d sessions, %.0fs", month_str, len(parts), time.time() - t0)
        except Exception as e:
            failed[month_str] = str(e)[:200]
            log.error("month %s: %s", month_str, e)
    if failed:
        ff = out_dir / f"failed_{start}_{end}.csv"
        pd.Series(failed, name="error").to_csv(ff, index_label="period")
        log.warning("%d failures -> %s", len(failed), ff)
    return failed


def test_day(df, day, opens):
    """Time a single session (opens only or full grid); writes nothing."""
    import pandas_market_calendars as mcal
    d = pd.Timestamp(day).normalize()
    sched = mcal.get_calendar("NYSE").schedule(start_date=d.date(), end_date=d.date())
    if sched.empty:
        sys.exit(f"{d.date()} is not an NYSE session")
    universe = get_monthly_universe(df, d.strftime("%Y-%m"))
    sm = get_symbol_map(d.strftime("%Y-%m"), universe, pd.DatetimeIndex([d]))
    t0 = time.time()
    if opens:
        out = get_open_day(d, sm)
        got = int(out["mid"].notna().sum())
    else:
        close = sched["market_close"].iloc[0].tz_convert("America/New_York").strftime("%H:%M:%S")
        out = get_nbbo_day(d, sm, FREQ, close)
        got = out.dropna(subset=["mid"])["permno"].nunique()
    dt_ = time.time() - t0
    log.info("TEST %s (%s): %d/%d PERMNO, %.1fs -> ~%.1f h for 2,520 sessions on 1 container",
             d.date(), "opens" if opens else "full grid", got, len(sm), dt_, dt_ * 2520 / 3600)
    return out


# ---------------------------------------------------------------- overnight
# 7. Overnight return (previous 16:00/13:00 close -> 09:30), month by month, carrying a month's
#    last close into the next. Raw: NOT adjusted for splits / dividends.
#    Recommended: keep it raw and adjust afterwards with adjust_overnight.py.
#    If CRSP_DSF_DIR is set, split days (dlyfacprc != 1) are set to NaN.
CRSP_DSF_DIR = DATA_DIR / "crsp"   # crsp_dsf_v2_*.parquet (pull_wrds.py); change with --crsp-dsf-dir


# ---------------------------------------------------------------- monthly loop
def download(df, start, end, out_dir):
    import pandas_market_calendars as mcal
    nyse = mcal.get_calendar("NYSE")
    failed = {}
    for month in pd.period_range(start, end, freq="M"):
        month_str = str(month)
        filepath = out_dir / f"{month_str}.parquet"
        if filepath.exists():
            continue
        t0 = time.time()
        try:
            universe = get_monthly_universe(df, month_str)
            schedule = nyse.schedule(start_date=month.start_time.date(), end_date=month.end_time.date())
            days = pd.DatetimeIndex(schedule.index).normalize()
            symmap = get_symbol_map(month_str, universe, days)
            log.info("%s: %d PERMNO, %d sessions, CRSP-TAQ link %d/%d (day, PERMNO)", month_str,
                     universe["permno"].nunique(), len(days), int((symmap["map_source"] == "link").sum()), len(symmap))
            monthly, coverage = [], []
            for date, session in schedule.iterrows():
                d = pd.Timestamp(date).normalize()
                market_close = session["market_close"].tz_convert("America/New_York").strftime("%H:%M:%S")
                sm = symmap[symmap["date"] == d]
                t_day = time.time()
                try:
                    day = get_nbbo_day(d, sm, FREQ, market_close)
                except Exception as e:
                    failed[str(d.date())] = str(e)[:200]
                    log.error("day %s: %s", d.date(), e)
                    continue
                got = day.dropna(subset=["mid"])["permno"].nunique()
                log.info("  %s: %d/%d PERMNO with a mid, %.0fs", d.date(), got, len(sm), time.time() - t_day)
                coverage.append((d.date(), len(sm), got, int((sm["map_source"] == "crsp").sum())))
                monthly.append(day)
            if not monthly:
                raise ValueError("no day retrieved")
            out = pd.concat(monthly, ignore_index=True)
            tmp = filepath.with_suffix(".tmp.parquet")
            out.to_parquet(tmp, index=False, compression="snappy")
            tmp.replace(filepath)
            cov = pd.DataFrame(coverage, columns=["date", "permno_expected", "permno_with_mid", "n_crsp_fallback"])
            cov.to_csv(out_dir / f"{month_str}_coverage.csv", index=False)
            log.info("%s: %d PERMNO, %d days, %s rows, min coverage %.1f%%, %.0fs",
                     month_str, universe["permno"].nunique(), len(monthly), f"{len(out):,}",
                     100 * (cov["permno_with_mid"] / cov["permno_expected"]).min(), time.time() - t0)
        except Exception as e:
            failed[month_str] = str(e)[:200]
            log.error("month %s: %s", month_str, e)
    if failed:
        ff = out_dir / f"failed_{start}_{end}.csv"     # one file per range: no collision in parallel runs
        pd.Series(failed, name="error").to_csv(ff, index_label="period")
        log.warning("%d failures -> %s", len(failed), ff)
    return failed


def overnight(out_dir):
    """Overnight returns over the whole panel in out_dir (logic in saf.returns):
    pass 1 = open/close per (PERMNO, day) over every month, pass 2 = write
    out_dir/with_overnight/YYYY-MM.parquet. Days with a CRSP price factor -> NaN."""
    files = sorted(out_dir.glob("????-??.parquet"))
    fac = load_price_factor_days(CRSP_DSF_DIR) if CRSP_DSF_DIR else None
    if fac is None or fac.empty:
        log.warning("no CRSP dsf_v2 files in %s: split days not masked", CRSP_DSF_DIR)
    daily = pd.concat([daily_open_close(pd.read_parquet(f, columns=["permno", "date", "grid_time", "mid"]))
                       for f in files], ignore_index=True)
    import pandas_market_calendars as mcal
    sched = mcal.get_calendar("NYSE").schedule(start_date=daily["date"].min(), end_date=daily["date"].max())
    on = overnight_returns(daily, fac, pd.DatetimeIndex(sched.index).normalize())
    final_dir = out_dir / "with_overnight"
    final_dir.mkdir(exist_ok=True)
    for f in files:
        m = attach_overnight(pd.read_parquet(f), on)
        tmp = final_dir / f"{f.stem}.tmp.parquet"
        m.to_parquet(tmp, index=False, compression="snappy")
        tmp.replace(final_dir / f.name)
        log.info("%s: %s overnight returns", f.name, f"{m[OVERNIGHT_COL].notna().sum():,}")


def check():
    print(sql("SELECT table_name FROM information_schema.tables "
              "WHERE table_schema = 'wrdsapps_link_crsp_taqm'"))
    print(conn.describe_table("wrdsapps_link_crsp_taqm", "taqmclink"))
    print(conn.describe_table("taqm_2008", "complete_nbbo_20080102"))
    # View or table? (a view hides the underlying table's indexes in pg_indexes)
    print(sql("SELECT c.relname, c.relkind FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
              "WHERE n.nspname = 'taqm_2018' AND c.relname = 'complete_nbbo_20180102'"))
    # Decisive test: query plan + duration for ONE symbol on one day.
    q = ("SELECT time_m, best_bid, best_ask FROM taqm_2018.complete_nbbo_20180102 "
         "WHERE sym_root = 'AAPL' AND time_m >= '09:30:00' AND time_m < '16:00:00'")
    plan = sql("EXPLAIN " + q)
    print("\n".join(plan.iloc[:, 0].astype(str).tolist()))
    t0 = time.time()
    n = len(sql(q))
    print(f"AAPL 2018-01-02: {n:,} rows in {time.time() - t0:.1f}s "
          "(a few seconds = index used; ~100 s = full table scan)")


def main():
    global WRDS_USER, CRSP_DSF_DIR, FREQ, BATCH_SIZE
    a = argparse.ArgumentParser()
    a.add_argument("--segments", default=str(SEGMENTS))
    a.add_argument("--start", default="2008-01")
    a.add_argument("--end", default="2026-06")
    a.add_argument("--out", default=None, help="default data/taq/wrds_<freq>")
    a.add_argument("--freq", default=FREQ)
    a.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    a.add_argument("--wrds-user", default=os.environ.get("WRDS_USERNAME"))
    a.add_argument("--crsp-dsf-dir", default=str(CRSP_DSF_DIR))
    a.add_argument("--init-pgpass", action="store_true")
    a.add_argument("--check", action="store_true")
    a.add_argument("--overnight-only", action="store_true")
    a.add_argument("--no-overnight", action="store_true")
    a.add_argument("--opens", action="store_true",
                   help="09:30 opens only -> data/taq/wrds_opens/ (no overnight)")
    a.add_argument("--test-day", default=None, help="YYYY-MM-DD: time one session, write nothing")
    args = a.parse_args()

    FREQ, BATCH_SIZE, CRSP_DSF_DIR = args.freq, args.batch_size, args.crsp_dsf_dir
    out_dir = Path(args.out or DATA_DIR / "taq" / (OPENS_SUBDIR if args.opens else f"wrds_{FREQ}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "data_getter.log")])

    if args.overnight_only:
        overnight(out_dir)
        return
    WRDS_USER = args.wrds_user
    if not WRDS_USER:
        sys.exit("--wrds-user or WRDS_USERNAME required")
    if args.init_pgpass:
        init_pgpass(WRDS_USER)
        return
    connect()
    if args.check:
        check()
        return
    df = load_segments(args.segments)
    if args.test_day:
        test_day(df, args.test_day, args.opens)
        return
    log.info("%d segments, %d PERMNO; %s -> %s%s", len(df), df["permno"].nunique(), args.start, args.end,
             " (opens only)" if args.opens else "")
    if args.opens:
        download_opens(df, args.start, args.end, out_dir)
        return
    download(df, args.start, args.end, out_dir)
    if not args.no_overnight:
        overnight(out_dir)


if __name__ == "__main__":
    main()
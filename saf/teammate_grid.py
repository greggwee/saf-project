"""Convert the teammate's 2008-2017 TAQ grid to the raw monthly format of ``data_getter.py``.

The teammate built 2008-2017 with an older notebook (``get_nbbo_batch``). Input columns:
``timestamp`` (bucket end, tz-aware), ``sym_root``, ``sym_suffix``, ``quote_time`` ("HH:MM:SS.ffffff"),
``bid``, ``ask``, ``ticker``, ``midprice``. Differences fixed here:

1. no 09:30 point (grid starts 09:45)  -> merge the opens of ``data_getter.py --opens``
2. keyed by ticker                     -> PERMNO; see :func:`map_permno`
3. no forward fill                     -> full PERMNO x grid, NBBO carried forward within the day
                                          (a PERMNO-day absent from the teammate data keeps only
                                          its 09:30 open: no open carried to the close)
4. validity tested after picking the last quote of the bucket
                                       -> invalid quote dropped and the last valid grid point carried
                                          (approximation: the last *valid* quote of that bucket is
                                          not recoverable without a new download)
5. all-empty rows                      -> dropped
6. tickers silently dropped            -> unmapped tickers counted and listed
7. no failure log                      -> sessions missing vs the NYSE calendar listed (and dropped)
8. different schema                    -> :data:`saf.grid.RAW_COLUMNS` / ``RAW_DTYPES``,
                                          ``map_source = "teammate"``

Expected PERMNOs per day and their TAQ symbols come from the opens file, which was built with the
same universe and CRSP-TAQ link as 2018+ (``data_getter.get_symbol_map``), so both halves of the
panel have the same cross-section per day.
"""
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from saf.grid import COVERAGE_COLUMNS, SESSION_OPEN, TZ, finalize_raw, sessions_grid
from saf.universe import drop_excluded, get_monthly_universe

log = logging.getLogger(__name__)

MAP_SOURCE = "teammate"
# Same ticker rule as the teammate notebook's get_monthly_tickers(): crsp_tradingsymbol, with
# the two share-class tickers written the Nasdaq way.
TEAMMATE_TICKER_FIX = {"BRKB": "BRK.B", "BFB": "BF.B"}
SYMMAP_COLUMNS = ["date", "permno", "sym_root", "sym_suffix", "map_source"]
QUOTE_COLUMNS = ["permno", "grid_time", "quote_time", "bid", "ask"]


# ---------------------------------------------------------------- input
def _to_ny(ts):
    ts = pd.to_datetime(ts)
    return ts.dt.tz_localize(TZ) if ts.dt.tz is None else ts.dt.tz_convert(TZ)


def split_by_month(path, split_dir, batch_rows=2_000_000):
    """Split one large teammate parquet into ``split_dir/YYYY-MM/part-XXXXX.parquet``.

    Reads by batches (bounded memory); months follow New York time. Rows without a timestamp
    are skipped. Does nothing if ``split_dir/_DONE`` exists. Returns ``split_dir``.
    """
    import pyarrow.parquet as pq
    split_dir = Path(split_dir)
    if (split_dir / "_DONE").exists():
        log.info("split already done: %s", split_dir)
        return split_dir
    split_dir.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(path)
    log.info("splitting %s: %s rows", path, f"{pf.metadata.num_rows:,}")
    t0 = time.time()
    for k, batch in enumerate(pf.iter_batches(batch_size=batch_rows)):
        b = batch.to_pandas()
        month = _to_ny(b["timestamp"]).dt.strftime("%Y-%m")
        for m, g in b.groupby(month):
            (split_dir / m).mkdir(exist_ok=True)
            g.to_parquet(split_dir / m / f"part-{k:05d}.parquet", index=False)
        log.info("  batch %d: %s rows (%.0fs)", k, f"{len(b):,}", time.time() - t0)
    (split_dir / "_DONE").write_text("ok\n")
    return split_dir


def normalize_teammate(t):
    """Clean one month of teammate rows.

    Returns ``(df, stats)``. ``df`` has grid_time (tz NY), date (naive midnight), sym_root,
    sym_suffix ("" if none), ticker, quote_time (tz NY), bid, ask; all-empty rows and rows without
    timestamp/symbol are dropped, duplicates on (ticker, grid_time) keep the last row.
    """
    n0 = len(t)
    t = t.dropna(how="all").dropna(subset=["timestamp", "sym_root"])
    n_empty = n0 - len(t)
    t = t.assign(grid_time=_to_ny(t["timestamp"]))
    t["date"] = t["grid_time"].dt.tz_localize(None).dt.normalize()
    t["sym_root"] = t["sym_root"].astype(str).str.strip()
    t["sym_suffix"] = t["sym_suffix"].fillna("").astype(str).str.strip()
    t["ticker"] = t["ticker"].astype(str).str.strip()
    qt = pd.to_timedelta(t["quote_time"].astype(str), errors="coerce")
    t["quote_time"] = (t["date"] + qt).dt.tz_localize(TZ)
    t[["bid", "ask"]] = t[["bid", "ask"]].astype(float)
    dup = int(t.duplicated(["ticker", "grid_time"]).sum())
    t = t.drop_duplicates(["ticker", "grid_time"], keep="last")
    cols = ["date", "grid_time", "ticker", "sym_root", "sym_suffix", "quote_time", "bid", "ask"]
    return t[cols].reset_index(drop=True), {"rows_in": n0, "empty_rows": n_empty, "duplicates": dup}


def read_teammate_month(path):
    """Read one month (a parquet file or a folder of parts) and normalize it."""
    return normalize_teammate(pd.read_parquet(path))


# ---------------------------------------------------------------- universe / symbols
def teammate_tickers(seg):
    """Segments with the teammate's ticker (``nb_ticker``): crsp_tradingsymbol + fixes."""
    return seg.assign(nb_ticker=seg["crsp_tradingsymbol"].str.strip().replace(TEAMMATE_TICKER_FIX))


def segment_symmap(seg, month, days):
    """Fallback [date, permno, nb_ticker] for ``days``: segments of the month valid that day
    (same universe rule as ``data_getter``)."""
    u = teammate_tickers(get_monthly_universe(seg, month))
    rows = [(d, int(r.permno), r.nb_ticker) for r in u.itertuples() for d in days
            if r.valid_from <= d <= r.valid_to]
    return (pd.DataFrame(rows, columns=["date", "permno", "nb_ticker"])
            .drop_duplicates(["date", "permno"]).reset_index(drop=True))


def opens_symmap(opens):
    """Expected (date, permno) and TAQ symbol from an opens file (one row per PERMNO and day)."""
    o = opens[SYMMAP_COLUMNS].copy()
    o["date"] = pd.to_datetime(o["date"]).dt.normalize()
    o["permno"] = o["permno"].astype("int64")
    o["sym_suffix"] = o["sym_suffix"].fillna("")
    return o.drop_duplicates(["date", "permno"]).reset_index(drop=True)


def map_permno(t, symmap, seg_map):
    """Attach a PERMNO to teammate rows, restricted to the PERMNOs expected that day.

    1. by TAQ symbol: (date, sym_root, sym_suffix) in ``symmap`` (CRSP-TAQ link, as 2018+);
    2. else by the teammate's ticker rule: (date, ticker) = (date, nb_ticker) in ``seg_map``.
    Returns ``(mapped, stats)``: ``mapped`` = rows with a PERMNO (column ``how`` = "symbol" or
    "ticker"); one row per (permno, grid_time), symbol matches first.
    """
    key = symmap.drop_duplicates(["date", "sym_root", "sym_suffix"], keep=False)
    a = t.merge(key[["date", "sym_root", "sym_suffix", "permno"]], on=["date", "sym_root", "sym_suffix"],
                how="left")
    by_ticker = seg_map[seg_map.set_index(["date", "permno"]).index
                        .isin(symmap.set_index(["date", "permno"]).index)]
    expected_ticker_days = by_ticker[["date", "nb_ticker"]].drop_duplicates()
    by_ticker = by_ticker.drop_duplicates(["date", "nb_ticker"], keep=False)
    b = a[a["permno"].isna()].drop(columns="permno").merge(
        by_ticker.rename(columns={"nb_ticker": "ticker"}), on=["date", "ticker"], how="left")
    hit_a = a.dropna(subset=["permno"]).assign(how="symbol")
    hit_b = b.dropna(subset=["permno"]).assign(how="ticker")
    miss = b[b["permno"].isna()]
    # unmapped rows whose ticker belongs to a PERMNO expected that day (true misses; else the
    # ticker is outside the universe that day, e.g. before index entry or after exit)
    miss_expected = miss.merge(expected_ticker_days, left_on=["date", "ticker"],
                               right_on=["date", "nb_ticker"], how="inner")
    m = pd.concat([hit_a, hit_b], ignore_index=True)
    m["permno"] = m["permno"].astype("int64")
    n = len(m)
    m = m.drop_duplicates(["permno", "grid_time"], keep="first")
    stats = {"rows_by_symbol": len(hit_a), "rows_by_ticker": len(hit_b), "rows_unmapped": len(miss),
             "rows_unmapped_expected": len(miss_expected),
             "tickers_unmapped": sorted(miss["ticker"].unique().tolist()),
             "permno_conflicts": n - len(m)}
    return m.reset_index(drop=True), stats


# ---------------------------------------------------------------- grid
def build_month_grid(quotes, symmap, sessions, intraday_days=None):
    """Full grid for a month: every expected (date, permno) x every grid point of its session.

    ``quotes``: [permno, grid_time, quote_time, bid, ask] (09:30 opens and later grid points, NaN
    for dropped quotes); ``symmap``: [date, permno, sym_root, sym_suffix, map_source];
    ``sessions``: output of :func:`saf.grid.nyse_sessions`, restricted to the days to write;
    ``intraday_days``: optional [permno, date] pairs present in the teammate data. Other
    (permno, date) keep their 09:30 open but are NaN from 09:45 on: the teammate has no data for
    them, and carrying the open all day would create fake zero returns.
    Returns the frame in the raw schema, NBBO carried forward within each (permno, date).
    """
    grid = sessions_grid(sessions)
    full = symmap[symmap["date"].isin(sessions.index)].merge(grid, on="date", how="inner")
    full = full.merge(quotes[QUOTE_COLUMNS], on=["permno", "grid_time"], how="left")
    full = full.sort_values(["permno", "grid_time"])
    g = full.groupby([full["permno"], full["date"]])
    full[["quote_time", "bid", "ask"]] = g[["quote_time", "bid", "ask"]].ffill()
    if intraday_days is not None:
        key = pd.MultiIndex.from_frame(full[["permno", "date"]])
        has = key.isin(pd.MultiIndex.from_frame(intraday_days[["permno", "date"]]))
        is_open = full["grid_time"].dt.strftime("%H:%M:%S") == SESSION_OPEN
        full.loc[~has & ~is_open.to_numpy(), ["quote_time", "bid", "ask"]] = np.nan
    full["map_source"] = MAP_SOURCE
    return finalize_raw(full)


def coverage(full, symmap):
    """Per-day coverage in the ``data_getter`` format (:data:`saf.grid.COVERAGE_COLUMNS`).

    ``n_crsp_fallback`` counts the PERMNOs whose TAQ symbol comes from the CRSP fallback in
    ``symmap`` (not from the CRSP-TAQ link).
    """
    has = full.loc[full["mid"].notna(), ["date", "permno"]].drop_duplicates()
    sm = symmap[symmap["date"].isin(full["date"].unique())]
    cov = pd.DataFrame({
        "permno_expected": sm.groupby("date")["permno"].nunique(),
        "permno_with_mid": has.groupby("date")["permno"].nunique(),
        "n_crsp_fallback": sm[sm["map_source"] == "crsp"].groupby("date")["permno"].nunique(),
    }).fillna(0).astype("int64").reset_index()
    cov["date"] = cov["date"].dt.date
    return cov[COVERAGE_COLUMNS]


def open_coverage(full):
    """Per-day count of PERMNOs with a 09:30 mid: [date, permno_with_open]."""
    o = full[(full["grid_time"].dt.strftime("%H:%M:%S") == SESSION_OPEN) & full["mid"].notna()]
    out = o.groupby("date")["permno"].nunique().rename("permno_with_open").reset_index()
    out["date"] = out["date"].dt.date
    return out


# ---------------------------------------------------------------- month
def convert_month(month, teammate, opens, seg, sessions):
    """Convert one month.

    ``teammate``: raw teammate rows of the month; ``opens``: opens file of the month (or None);
    ``seg``: segments (saf.universe.load_segments); ``sessions``: saf.grid.nyse_sessions(month).
    Returns ``(full, cov, stats)``; days absent from the teammate data are dropped and listed in
    ``stats["sessions_missing"]``.
    """
    days = sessions.index
    t, stats = normalize_teammate(teammate)
    seg_map = segment_symmap(seg, month, days)
    if opens is not None and len(opens):
        symmap, stats["permno_days_excluded"] = drop_excluded(opens_symmap(opens), seg)
        o_days = set(symmap["date"])
        stats["opens_days_missing"] = [str(d.date()) for d in days if d not in o_days]
        o = drop_excluded(opens.assign(date=pd.to_datetime(opens["date"]).dt.normalize(),
                                       permno=opens["permno"].astype("int64")), seg)[0][QUOTE_COLUMNS]
    else:
        symmap, o = None, None
        stats["opens_days_missing"] = [str(d.date()) for d in days]
    # days without opens: expected PERMNOs from the segments, symbols unknown (CRSP fallback)
    no_open = [d for d in days if symmap is None or d not in o_days]
    if no_open:
        fb = seg_map[seg_map["date"].isin(no_open)].assign(sym_root=None, sym_suffix="", map_source="crsp")
        symmap = pd.concat([symmap, fb[SYMMAP_COLUMNS]], ignore_index=True) if symmap is not None \
            else fb[SYMMAP_COLUMNS]

    off_grid = t["grid_time"].dt.tz_localize(None) > t["date"].map(sessions["close"])
    stats["rows_after_close"] = int(off_grid.sum())
    m, mstats = map_permno(t[~off_grid], symmap, seg_map)
    stats.update(mstats)
    # 4. invalid quote dropped: the last valid grid point is carried forward instead
    bad = ~((m["bid"] > 0) & (m["ask"] >= m["bid"]))
    stats["invalid_quotes"] = int(bad.sum())
    m.loc[bad, ["quote_time", "bid", "ask"]] = np.nan
    quotes = pd.concat([x for x in (o, m[QUOTE_COLUMNS]) if x is not None], ignore_index=True)

    present = set(t["date"])
    stats["sessions_missing"] = [str(d.date()) for d in days if d not in present]
    intraday = m[["permno", "date"]].drop_duplicates()
    sm_days = symmap[symmap["date"].isin(present)][["permno", "date"]].drop_duplicates()
    stats["permno_days_no_teammate_rows"] = int(
        (~pd.MultiIndex.from_frame(sm_days).isin(pd.MultiIndex.from_frame(intraday))).sum())
    full = build_month_grid(quotes, symmap, sessions[sessions.index.isin(present)], intraday)
    cov = coverage(full, symmap)
    return full, cov, stats

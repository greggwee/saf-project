"""15-minute NBBO midquote grid: method constants, session grids and the raw monthly schema.

The raw monthly files ``data/taq/wrds_15min/YYYY-MM.parquet`` (written by
``data/scripts/data_getter.py`` for 2018+ and by ``data/scripts/convert_teammate.py`` for
2008-2017) hold one row per (PERMNO, grid point) with the columns of :data:`RAW_COLUMNS`.

Grid (Bollerslev, Li & Tang 2026): 09:30, 09:45, ..., market close (16:00, or 13:00 on half-day
sessions) -> 27 points on a normal day, 15 on a half day. All timestamps are ``America/New_York``.
09:30 is the first valid NBBO in [09:30, 09:30 + OPEN_WINDOW); t > 09:30 is the last valid NBBO
strictly before t, carried forward within the day when the NBBO did not change.
"""
import pandas as pd

TZ = "America/New_York"
GRID_FREQ = "15min"
SESSION_OPEN = "09:30:00"
OPEN_WINDOW = "00:05:00"
POINTS_FULL_DAY = 27
POINTS_HALF_DAY = 15

RAW_COLUMNS = ["permno", "sym_root", "sym_suffix", "map_source", "grid_time", "quote_time", "bid",
               "ask", "date", "stale_sec", "mid", "spread", "ret_15m"]
RAW_DTYPES = {
    "permno": "Int64", "sym_root": "object", "sym_suffix": "object", "map_source": "object",
    "grid_time": f"datetime64[ns, {TZ}]", "quote_time": f"datetime64[ns, {TZ}]",
    "bid": "float64", "ask": "float64", "date": "datetime64[ns]", "stale_sec": "float64",
    "mid": "float64", "spread": "float64", "ret_15m": "float64",
}
COVERAGE_COLUMNS = ["date", "permno_expected", "permno_with_mid", "n_crsp_fallback"]


def nyse_sessions(month):
    """NYSE sessions of ``month`` ("YYYY-MM").

    Returns a DataFrame indexed by session date (tz-naive midnight) with column ``close``,
    the market close as a tz-naive New York ``Timestamp`` (16:00 or 13:00).
    """
    import pandas_market_calendars as mcal
    m = pd.Period(month, freq="M")
    sched = mcal.get_calendar("NYSE").schedule(start_date=m.start_time.date(), end_date=m.end_time.date())
    out = pd.DataFrame({"close": sched["market_close"].dt.tz_convert(TZ).dt.tz_localize(None).values},
                       index=pd.DatetimeIndex(sched.index).normalize())
    out.index.name = "date"
    return out


def session_grid(date, close):
    """Grid points of one session as a tz-aware (New York) ``DatetimeIndex``.

    ``date``: session date; ``close``: tz-naive New York close timestamp (or "HH:MM:SS").
    """
    date = pd.Timestamp(date).normalize()
    close = pd.Timestamp(close) if not isinstance(close, str) else date + pd.Timedelta(close)
    return pd.date_range(date + pd.Timedelta(SESSION_OPEN), close, freq=GRID_FREQ).tz_localize(TZ)


def sessions_grid(sessions):
    """Long table [date, grid_time] of every grid point of ``sessions`` (output of nyse_sessions)."""
    parts = [pd.DataFrame({"date": d, "grid_time": session_grid(d, c)})
             for d, c in sessions["close"].items()]
    if not parts:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"),
                             "grid_time": pd.Series(dtype=RAW_DTYPES["grid_time"])})
    return pd.concat(parts, ignore_index=True)


def finalize_raw(full):
    """Add stale_sec, mid, spread and ret_15m and return the frame in the raw schema.

    ``full`` holds one row per (permno, grid_time) with quote_time/bid/ask already carried
    forward. ``ret_15m`` is the log mid change within the (permno, date) day (NaN at 09:30).
    Rows are sorted by (date, permno, grid_time) and cast to :data:`RAW_DTYPES`.
    """
    import numpy as np
    full = full.sort_values(["date", "permno", "grid_time"]).reset_index(drop=True)
    full["stale_sec"] = (full["grid_time"] - full["quote_time"]).dt.total_seconds()
    full["mid"] = (full["bid"] + full["ask"]) / 2
    full["spread"] = full["ask"] - full["bid"]
    full["ret_15m"] = np.log(full["mid"]).groupby([full["permno"], full["date"]]).diff()
    return full[RAW_COLUMNS].astype(RAW_DTYPES)

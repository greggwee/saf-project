"""Overnight returns on the 15-min grid, and CRSP price-factor days.

The overnight return of (permno, d) is ``log mid(d, 09:30) - log mid(d_prev, close)``, where
``d_prev`` is the previous session of the panel (not of the PERMNO): a PERMNO absent from the grid
on ``d_prev`` gets NaN rather than a multi-session jump. It is stored as ``ret_overnight_raw`` on
the 09:30 row of each (permno, d); other rows are NaN. "Raw": not adjusted for dividends; on days
with a CRSP price factor (split, reverse split, spin-off: ``dlyfacprc != 1`` on the ex-date) it is
set to NaN when a price-factor table is passed, since mids are not adjusted.

``ret_overnight_adj`` (:func:`adjust_overnight`) is the raw return corrected with CRSP: split
factor and distributions on the ex-date (:func:`load_overnight_adjustment`), so split days need
not be masked. This is the overnight return the feature pipeline uses (return k = 0 of each day).
"""
from pathlib import Path

import numpy as np
import pandas as pd

OVERNIGHT_COL = "ret_overnight_raw"
CRSP_FACTOR_COL = "dlyfacprc"


def load_price_factor_days(crsp_dir):
    """[permno, date] of CRSP ``dsf_v2`` ex-dates with a price factor != 1.

    Reads ``crsp_dir/crsp_dsf_v2_*.parquet`` (output of ``pull_wrds.py``). In CRSP CIZ, ``dlyfacprc``
    is 1 on days without an event (e.g. 7 for a 7:1 split). Returns an empty frame if no file.
    """
    parts = []
    for f in sorted(Path(crsp_dir).glob("crsp_dsf_v2_*.parquet")):
        d = pd.read_parquet(f, columns=["permno", "dlycaldt", CRSP_FACTOR_COL])
        fac = pd.to_numeric(d[CRSP_FACTOR_COL], errors="coerce")
        parts.append(d.loc[fac.notna() & (fac != 1), ["permno", "dlycaldt"]])
    if not parts:
        return pd.DataFrame({"permno": pd.Series(dtype="int64"), "date": pd.Series(dtype="datetime64[ns]")})
    s = pd.concat(parts, ignore_index=True)
    return pd.DataFrame({"permno": s["permno"].astype("int64"),
                         "date": pd.to_datetime(s["dlycaldt"]).dt.normalize()}).drop_duplicates()


def daily_open_close(df):
    """Per (permno, date): log mid at the first grid point (``open``) and at the last (``close``).

    ``df``: raw grid rows (permno, date, grid_time, mid). NaN when the mid is missing at that
    point (no fallback to another point). Returns [permno, date, open, close].
    """
    x = df[["permno", "date", "grid_time", "mid"]].sort_values(["permno", "grid_time"])
    x = x.assign(permno=x["permno"].astype("int64"), date=pd.to_datetime(x["date"]).dt.normalize(),
                 logmid=np.log(x["mid"]))
    g = x.groupby(["permno", "date"], sort=False)
    first, last = g.head(1), g.tail(1)
    out = first[["permno", "date"]].assign(open=first["logmid"].to_numpy())
    close = last[["permno", "date"]].assign(close=last["logmid"].to_numpy())
    return out.merge(close, on=["permno", "date"], how="left").reset_index(drop=True)


def overnight_returns(daily, factor_days=None, sessions=None):
    """``ret_overnight_raw`` per (permno, date) from :func:`daily_open_close` rows of the whole panel.

    ``sessions``: exchange calendar (e.g. all NYSE sessions of the span); the previous session is
    taken from it, so a session or month missing from the files gives NaN on the next day instead
    of a multi-day return. Default: the dates present in ``daily``. Returns
    [permno, date, ret_overnight_raw]; NaN when the PERMNO has no row on the previous session, a
    mid is missing, or (permno, date) is in ``factor_days``.
    """
    sessions = np.sort(pd.DatetimeIndex(daily["date"].unique() if sessions is None else sessions)
                       .normalize().unique().to_numpy())
    prev = pd.Series(np.r_[np.datetime64("NaT"), sessions[:-1]], index=sessions)
    d = daily.assign(prev_date=daily["date"].map(prev))
    pc = daily[["permno", "date", "close"]].rename(columns={"date": "prev_date", "close": "prev_close"})
    d = d.merge(pc, on=["permno", "prev_date"], how="left")
    d[OVERNIGHT_COL] = d["open"] - d["prev_close"]
    if factor_days is not None and len(factor_days):
        hit = pd.MultiIndex.from_frame(d[["permno", "date"]]).isin(
            pd.MultiIndex.from_frame(factor_days[["permno", "date"]]))
        d.loc[hit, OVERNIGHT_COL] = np.nan
    return d[["permno", "date", OVERNIGHT_COL]]


def attach_overnight(df, overnight):
    """Add the overnight columns of ``overnight`` (every column but permno/date, e.g.
    ``ret_overnight_raw`` and ``ret_overnight_adj``) to raw grid rows: the value on the first grid
    point of each (permno, date), NaN elsewhere. Rows are returned sorted by (permno, grid_time)."""
    m = df.sort_values(["permno", "grid_time"]).reset_index(drop=True)
    key = pd.DataFrame({"permno": m["permno"].astype("int64"), "date": pd.to_datetime(m["date"]).dt.normalize()})
    vals = key.merge(overnight, on=["permno", "date"], how="left")
    is_first = ~key.duplicated().to_numpy()
    for col in [c for c in overnight.columns if c not in ("permno", "date")]:
        m[col] = np.where(is_first, vals[col].to_numpy(), np.nan)
    return m


ADJ_COL = "ret_overnight_adj"


def load_overnight_adjustment(crsp_dir):
    """Log adjustment of the overnight return per (permno, ex-date) from CRSP ``dsf_v2``.

    ``log_adj = log(dlyfacprc) + log((1 + dlyret) / (1 + dlyretx))``: the first term undoes a split
    (``dlyfacprc`` = 10 for a 10:1 split), the second adds the distribution (dividend) yield, since
    ``1 + dlyret = (P_t * fac + D_t) / P_{t-1}`` and ``1 + dlyretx = P_t * fac / P_{t-1}``.
    A missing or non-positive factor counts as 1; a missing return ratio as no distribution.
    Reads ``crsp_dir/crsp_dsf_v2_*.parquet``; returns [permno, date, log_adj] for rows with
    ``log_adj != 0`` only.
    """
    parts = []
    for f in sorted(Path(crsp_dir).glob("crsp_dsf_v2_*.parquet")):
        d = pd.read_parquet(f, columns=["permno", "dlycaldt", "dlyret", "dlyretx", CRSP_FACTOR_COL])
        fac = pd.to_numeric(d[CRSP_FACTOR_COL], errors="coerce").astype("float64").to_numpy()
        ret = pd.to_numeric(d["dlyret"], errors="coerce").astype("float64").to_numpy()
        retx = pd.to_numeric(d["dlyretx"], errors="coerce").astype("float64").to_numpy()
        log_adj = overnight_log_adjustment(fac, ret, retx)
        keep = log_adj != 0
        parts.append(pd.DataFrame({"permno": d.loc[keep, "permno"].astype("int64").to_numpy(),
                                   "date": pd.to_datetime(d.loc[keep, "dlycaldt"]).dt.normalize().to_numpy(),
                                   "log_adj": log_adj[keep]}))
    if not parts:
        return pd.DataFrame({"permno": pd.Series(dtype="int64"), "date": pd.Series(dtype="datetime64[ns]"),
                             "log_adj": pd.Series(dtype="float64")})
    return pd.concat(parts, ignore_index=True).drop_duplicates(["permno", "date"])


def overnight_log_adjustment(fac, ret, retx):
    """Vectorized ``log(fac) + log((1 + ret) / (1 + retx))`` with the fallbacks of
    :func:`load_overnight_adjustment` (arrays of equal length, float64)."""
    fac = np.where(np.isfinite(fac) & (fac > 0), fac, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        div = np.log((1 + ret) / (1 + retx))
    div = np.where(np.isfinite(div), div, 0.0)
    return np.log(fac) + div


def adjust_overnight(overnight, adj):
    """Add ``ret_overnight_adj = ret_overnight_raw + log_adj`` to :func:`overnight_returns` rows.

    ``adj``: output of :func:`load_overnight_adjustment`; (permno, date) absent from it get
    ``log_adj = 0``. NaN raw returns stay NaN.
    """
    out = overnight.merge(adj[["permno", "date", "log_adj"]], on=["permno", "date"], how="left")
    out[ADJ_COL] = out[OVERNIGHT_COL] + out["log_adj"].fillna(0.0)
    return out.drop(columns="log_adj")

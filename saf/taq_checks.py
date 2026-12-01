"""Checks on the raw monthly 15-min grid files (``data/taq/wrds_15min/YYYY-MM.parquet``).

All functions take frames in the raw schema (:data:`saf.grid.RAW_COLUMNS`) and return small
DataFrames or dicts suitable for a markdown report. No WRDS access.
"""
import pandas as pd

from saf.grid import SESSION_OPEN


def schema_diff(df, ref):
    """Differences in column names/order and dtypes between ``df`` and ``ref`` (empty = identical)."""
    issues = []
    if list(df.columns) != list(ref.columns):
        issues.append(f"columns {list(df.columns)} != {list(ref.columns)}")
    for c in ref.columns.intersection(df.columns):
        if str(df[c].dtype) != str(ref[c].dtype):
            issues.append(f"{c}: {df[c].dtype} != {ref[c].dtype}")
    return issues


def n_duplicates(df):
    """Number of duplicated (permno, grid_time) rows."""
    return int(df.duplicated(["permno", "grid_time"]).sum())


def points_per_day(df):
    """Per (permno, date): ``n_points`` (grid rows), ``n_mid`` (rows with a mid) and ``has_open``."""
    is_open = df["grid_time"].dt.strftime("%H:%M:%S") == SESSION_OPEN
    x = df.assign(has_mid=df["mid"].notna(), open_mid=is_open & df["mid"].notna())
    return (x.groupby(["permno", "date"])
            .agg(n_points=("grid_time", "size"), n_mid=("has_mid", "sum"), has_open=("open_mid", "any"))
            .reset_index())


def day_coverage(df):
    """Per date: expected PERMNOs, with any mid, with a 09:30 mid, and the two ratios."""
    p = points_per_day(df)
    c = p.groupby("date").agg(permno_expected=("permno", "nunique"),
                              permno_with_mid=("n_mid", lambda s: int((s > 0).sum())),
                              permno_with_open=("has_open", "sum")).reset_index()
    c["cov"] = c["permno_with_mid"] / c["permno_expected"]
    c["open"] = c["permno_with_open"] / c["permno_expected"]
    return c


def missing_permnos(df, date, open_only=False):
    """PERMNOs without any mid (or without a 09:30 mid if ``open_only``) on ``date``."""
    p = points_per_day(df[df["date"] == pd.Timestamp(date)])
    miss = ~p["has_open"] if open_only else p["n_mid"] == 0
    return sorted(int(x) for x in p.loc[miss, "permno"])


def seam_moves(before, after, threshold=0.10):
    """Close-to-open move per PERMNO across a seam between two files.

    ``before``: raw frame whose last session gives the close (last grid point);
    ``after``: raw frame whose first session gives the 09:30 open.
    Returns [permno, close_mid, open_mid, log_move] for |log_move| > ``threshold``, sorted, and
    the number of PERMNOs compared.
    """
    import numpy as np
    last = before[before["date"] == before["date"].max()]
    close = last.sort_values("grid_time").groupby("permno")["mid"].last().rename("close_mid")
    first = after[after["date"] == after["date"].min()]
    opn = first[first["grid_time"].dt.strftime("%H:%M:%S") == SESSION_OPEN].set_index("permno")["mid"]
    m = pd.concat([close, opn.rename("open_mid")], axis=1, join="inner").dropna()
    m["log_move"] = np.log(m["open_mid"] / m["close_mid"])
    big = m[m["log_move"].abs() > threshold].sort_values("log_move", key=abs, ascending=False)
    return big.reset_index(), len(m)


def daily_abs_ret(df):
    """Per date: cross-sectional mean of |ret_15m| and of the relative spread (spread / mid)."""
    x = df.assign(abs_ret=df["ret_15m"].abs(), rel_spread=df["spread"] / df["mid"])
    return x.groupby("date")[["abs_ret", "rel_spread"]].mean().reset_index()


def missing_nbbo_tables(days, tables):
    """Session dates without a WRDS ``taqm_YYYY.complete_nbbo_YYYYMMDD`` table.

    ``days``: iterable of dates; ``tables``: iterable of "schema.table" names. Returns the sorted
    list of missing dates as "YYYY-MM-DD".
    """
    have = {t.split(".")[-1] for t in tables}
    return sorted(f"{pd.Timestamp(d):%Y-%m-%d}" for d in days
                  if f"complete_nbbo_{pd.Timestamp(d):%Y%m%d}" not in have)


def compare_mids(converted, rebuilt, tol=1e-9):
    """Compare two raw frames of the same day on (permno, grid_time).

    Returns ``(summary, diff)``: summary = dict of counts (rows in both, both NaN, identical mids,
    only one side NaN, different mids); diff = the rows whose mid differs or is NaN on one side
    only, with both mids and quote times.
    """
    k = ["permno", "grid_time"]
    cols = ["mid", "quote_time", "bid", "ask"]
    m = converted[k + cols].merge(rebuilt[k + cols], on=k, how="outer",
                                  suffixes=("_conv", "_wrds"), indicator=True)
    both = m["_merge"] == "both"
    a, b = m["mid_conv"], m["mid_wrds"]
    nan_a, nan_b = a.isna(), b.isna()
    same = both & ((nan_a & nan_b) | ((a - b).abs() <= tol))
    one_nan = both & (nan_a != nan_b)
    differ = both & ~nan_a & ~nan_b & ((a - b).abs() > tol)
    summary = {"rows_converted_only": int((m["_merge"] == "left_only").sum()),
               "rows_wrds_only": int((m["_merge"] == "right_only").sum()),
               "rows_both": int(both.sum()), "identical": int(same.sum()),
               "both_nan": int((both & nan_a & nan_b).sum()),
               "nan_converted_only": int((one_nan & nan_a).sum()),
               "nan_wrds_only": int((one_nan & nan_b).sum()), "different_mid": int(differ.sum())}
    diff = m[one_nan | differ].drop(columns="_merge").sort_values(k).reset_index(drop=True)
    return summary, diff

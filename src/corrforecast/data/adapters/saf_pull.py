"""Bridge from the team's data pulls (``data/``, built by ``data/scripts``) to the pipeline inputs.

The data workstream delivers (see ``data/README.md``):

* ``data/taq/wrds_15min/with_overnight/YYYY-MM.parquet`` (or the Databento alternative
  ``data/taq/databento_mid15m/<permno>.parquet``): the 15-minute NBBO midquote grid with columns
  ``permno, grid_time`` (tz-aware America/New_York), ``mid`` and ``ret_overnight_raw`` (log
  return from the previous close to 09:30; not adjusted for splits/dividends; on the 09:30 row);
* raw WRDS tables under ``data/crsp``, ``data/compustat``, ``data/ff`` (``saf.wrds_pull``).

The intraday files are read in place by :class:`corrforecast.data.loaders.IntradayReader`
with the column mapping :data:`TAQ_COLUMNS`. This module builds the three low-frequency tables
of ``docs/data_contract.md``:

* ``daily.parquet``: CRSP ``dsf_v2`` rows on (permno, day) pairs that have intraday data and,
  by default, S&P 500 membership that day; ``ret_overnight`` is the TAQ overnight return
  adjusted for cash dividends (``log(1+dlyret) - log(1+dlyretx)``), NaN on split days.
* ``monthly.parquet``: CRSP ``msf_v2`` returns and market caps, GICS sector (CCM link +
  ``co_hgic``) and the characteristics that can be computed from the pull: ``beta`` (60-month
  CAPM on FF ``mktrf``), ``size``, ``bm``, ``rev``, ``mom``. Other anomalies can be merged from
  an external file with columns ``month, asset_id, <characteristics>``.
* ``market.parquet``: FF monthly ``mktrf`` and ``rf`` (Welch–Goyal controls are not pulled).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

log = logging.getLogger(__name__)

TAQ_COLUMNS = {"asset_id": "permno", "timestamp": "grid_time", "price": "mid"}
CHARACTERISTICS_FROM_PULL = ("beta", "size", "bm", "rev", "mom")


def _month_end(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()


def _read_table(data_dir: Path, name: str, columns: Sequence[str]) -> pd.DataFrame:
    from saf.wrds_pull import read_table  # shared team library

    return read_table(data_dir, name, columns=list(columns))


# ---------------------------------------------------------------- intraday-derived
def intraday_days(taq_dir: Path, min_mids: int = 2) -> pd.DataFrame:
    """One row per (asset_id, date) with intraday data: ``n_mid`` and the raw overnight return.

    Reads only ``permno, grid_time, mid, ret_overnight_raw`` file by file (memory-light).
    """
    dset = ds.dataset(Path(taq_dir), format="parquet")
    cols = ["permno", "grid_time", "mid", "ret_overnight_raw"]
    missing = [c for c in cols if c not in dset.schema.names]
    if missing:
        raise ValueError(f"{taq_dir}: missing columns {missing}; got {dset.schema.names}")
    parts = []
    for frag in dset.get_fragments():
        df = frag.to_table(columns=cols).to_pandas()
        t = df["grid_time"]
        if getattr(t.dt, "tz", None) is not None:
            t = t.dt.tz_convert("America/New_York").dt.tz_localize(None)
        df["date"] = t.dt.normalize()
        g = df.groupby(["permno", "date"])
        parts.append(
            pd.DataFrame(
                {
                    "n_mid": g["mid"].count(),
                    "ret_overnight_raw": g[
                        "ret_overnight_raw"
                    ].first(),  # only the 09:30 row is non-null
                }
            ).reset_index()
        )
    out = pd.concat(parts, ignore_index=True)
    out = out.groupby(["permno", "date"], as_index=False).agg(
        {"n_mid": "sum", "ret_overnight_raw": "first"}
    )
    out = out[out["n_mid"] >= min_mids].rename(columns={"permno": "asset_id"})
    out["asset_id"] = out["asset_id"].astype("int64")
    return out.reset_index(drop=True)


def membership_mask(days: pd.DataFrame, segments: pd.DataFrame) -> pd.Series:
    """True where ``asset_id`` is an S&P 500 member on ``date`` (segments ``member_from/to``)."""
    mem = segments[["permno", "member_from", "member_to"]].dropna(subset=["member_from"]).copy()
    mem["member_to"] = mem["member_to"].fillna(pd.Timestamp.max.normalize())
    m = days[["asset_id", "date"]].reset_index().merge(mem, left_on="asset_id", right_on="permno")
    hit = m[(m["date"] >= m["member_from"]) & (m["date"] <= m["member_to"])]["index"].unique()
    return days.index.isin(hit)


# ---------------------------------------------------------------- daily
def build_daily(data_dir: Path, days: pd.DataFrame) -> pd.DataFrame:
    dsf = _read_table(
        data_dir,
        "crsp_dsf_v2",
        ["permno", "dlycaldt", "dlyret", "dlyretx", "dlyprc", "dlycap", "dlyfacprc"],
    )
    dsf = dsf.rename(
        columns={
            "permno": "asset_id",
            "dlycaldt": "date",
            "dlyret": "ret",
            "dlyprc": "price",
            "dlycap": "mktcap",
        }
    )
    dsf["asset_id"] = dsf["asset_id"].astype("int64")
    dsf["date"] = pd.to_datetime(dsf["date"]).dt.normalize()
    out = days.merge(dsf, on=["asset_id", "date"], how="inner")
    n_lost = len(days) - len(out)
    if n_lost:
        log.warning("%d (permno, day) with intraday data have no CRSP dsf_v2 row; dropped", n_lost)
    div = np.log1p(out["ret"].astype(float)) - np.log1p(out["dlyretx"].astype(float))
    split = out["dlyfacprc"].notna() & (out["dlyfacprc"].astype(float) != 1.0)
    out["ret_overnight"] = (out["ret_overnight_raw"] + div.fillna(0.0)).where(~split)
    out["ret"] = out["ret"].astype(float).fillna(0.0)
    out["mktcap"] = out["mktcap"].astype(float).where(lambda x: x > 0)
    out["price"] = out["price"].astype(float).abs()
    return (
        out[["date", "asset_id", "ret", "ret_overnight", "price", "mktcap", "n_mid"]]
        .sort_values(["date", "asset_id"])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------- monthly
def gics_sector(
    data_dir: Path, months: pd.DataFrame, segments: pd.DataFrame | None = None
) -> pd.Series:
    """GICS 2-digit sector per (month, asset_id) via CCM links and ``co_hgic`` history."""
    ccm = _read_table(
        data_dir, "crsp_ccmxpf_lnkhist", ["gvkey", "lpermno", "linkprim", "linkdt", "linkenddt"]
    )
    hg = _read_table(data_dir, "comp_co_hgic", ["gvkey", "indfrom", "indthru", "gsector"])
    ccm = ccm.dropna(subset=["lpermno"]).assign(asset_id=lambda d: d["lpermno"].astype("int64"))
    ccm["linkenddt"] = pd.to_datetime(ccm["linkenddt"]).fillna(pd.Timestamp.max.normalize())
    ccm["prio"] = ccm["linkprim"].map({"P": 0, "C": 1, "J": 2}).fillna(3)
    m = months[["month", "asset_id"]].merge(ccm, on="asset_id", how="left")
    m = m[(m["month"] >= pd.to_datetime(m["linkdt"])) & (m["month"] <= m["linkenddt"])]
    m = m.sort_values("prio").drop_duplicates(["month", "asset_id"])[["month", "asset_id", "gvkey"]]
    if segments is not None and "gvkey" in segments.columns:  # fallback: gvkey on the segments file
        seg = segments[["permno", "gvkey"]].dropna().drop_duplicates("permno")
        seg = seg.rename(columns={"permno": "asset_id"}).assign(
            asset_id=lambda d: d["asset_id"].astype("int64")
        )
        miss = months[["month", "asset_id"]].merge(m, how="left", on=["month", "asset_id"])
        miss = miss[miss["gvkey"].isna()].drop(columns="gvkey").merge(seg, on="asset_id")
        m = pd.concat([m, miss], ignore_index=True)
    hg["indthru"] = pd.to_datetime(hg["indthru"]).fillna(pd.Timestamp.max.normalize())
    x = m.merge(hg, on="gvkey", how="left")
    x = x[(x["month"] >= pd.to_datetime(x["indfrom"])) & (x["month"] <= x["indthru"])]
    x = x.drop_duplicates(["month", "asset_id"]).set_index(["month", "asset_id"])["gsector"]
    idx = pd.MultiIndex.from_frame(months[["month", "asset_id"]])
    return x.reindex(idx).astype("string").fillna("NA").str.replace(r"\.0$", "", regex=True)


def rolling_beta(
    ret: pd.DataFrame, mkt: pd.Series, rf: pd.Series, window: int = 60, min_obs: int = 24
) -> pd.DataFrame:
    """CAPM beta from rolling OLS of monthly excess returns (month x asset) on ``mkt`` excess."""
    ex = ret.sub(rf.reindex(ret.index), axis=0)
    m = mkt.reindex(ret.index)
    mm = m.rolling(window, min_periods=min_obs).mean()
    cov = (ex.mul(m, axis=0)).rolling(window, min_periods=min_obs).mean() - ex.rolling(
        window, min_periods=min_obs
    ).mean().mul(mm, axis=0)
    var = (m**2).rolling(window, min_periods=min_obs).mean() - mm**2
    beta = cov.div(var, axis=0)
    n = ex.notna().astype(float).mul(m.notna(), axis=0).rolling(window, min_periods=1).sum()
    return beta.where(n >= min_obs)


def book_to_market(
    data_dir: Path, months: pd.DataFrame, mktcap: pd.Series, lag_months: int = 6
) -> pd.Series:
    """Book-to-market: Compustat ``ceq`` (positive only) of the latest fiscal year-end known at least
    ``lag_months`` earlier, over month-end market cap. Units cancel after the rank transform."""
    fa = _read_table(data_dir, "comp_funda", ["gvkey", "datadate", "ceq"])
    ccm = _read_table(
        data_dir, "crsp_ccmxpf_lnkhist", ["gvkey", "lpermno", "linkprim", "linkdt", "linkenddt"]
    )
    ccm = ccm.dropna(subset=["lpermno"]).assign(asset_id=lambda d: d["lpermno"].astype("int64"))
    ccm["linkenddt"] = pd.to_datetime(ccm["linkenddt"]).fillna(pd.Timestamp.max.normalize())
    fa["avail"] = _month_end(pd.to_datetime(fa["datadate"]) + pd.DateOffset(months=lag_months))
    fa = fa.merge(ccm, on="gvkey")
    fa = fa[
        (pd.to_datetime(fa["datadate"]) >= pd.to_datetime(fa["linkdt"]))
        & (pd.to_datetime(fa["datadate"]) <= fa["linkenddt"])
    ]
    fa = fa.sort_values(["asset_id", "avail", "datadate"]).drop_duplicates(
        ["asset_id", "avail"], keep="last"
    )
    left = months[["month", "asset_id"]].sort_values("month")
    right = fa[["avail", "asset_id", "ceq"]].sort_values("avail")
    merged = pd.merge_asof(
        left,
        right,
        left_on="month",
        right_on="avail",
        by="asset_id",
        tolerance=pd.Timedelta(days=550),
    ).set_index(["month", "asset_id"])
    be = merged["ceq"].astype(float).where(lambda x: x > 0)
    return (be / mktcap.reindex(be.index)).reindex(
        pd.MultiIndex.from_frame(months[["month", "asset_id"]])
    )


def build_monthly(
    data_dir: Path,
    assets: np.ndarray,
    segments: pd.DataFrame | None = None,
    start: str = "1999-01-01",
) -> pd.DataFrame:
    msf = _read_table(data_dir, "crsp_msf_v2", ["permno", "mthcaldt", "mthret", "mthcap"])
    msf = msf.rename(columns={"permno": "asset_id", "mthret": "ret", "mthcap": "mktcap"})
    msf["asset_id"] = msf["asset_id"].astype("int64")
    msf = msf[msf["asset_id"].isin(assets)]
    msf["month"] = _month_end(msf["mthcaldt"])
    msf = msf[msf["month"] >= start].drop_duplicates(["month", "asset_id"], keep="last")
    msf["ret"] = msf["ret"].astype(float)
    msf["mktcap"] = msf["mktcap"].astype(float).where(lambda x: x > 0)
    msf = msf.dropna(subset=["mktcap"]).sort_values(["month", "asset_id"]).reset_index(drop=True)

    ff = _read_table(data_dir, "ff_factors_monthly", ["date", "mktrf", "rf"])
    ff["month"] = _month_end(ff["date"])
    ff = ff.drop_duplicates("month").set_index("month")
    R = msf.pivot(index="month", columns="asset_id", values="ret")
    beta = rolling_beta(R, ff["mktrf"].astype(float), ff["rf"].astype(float))
    mom = (1 + R).shift(1).rolling(11, min_periods=8).apply(np.prod, raw=True) - 1  # t-11..t-1
    key = ["month", "asset_id"]
    msf = msf.merge(beta.stack().rename("beta").reset_index(), on=key, how="left")
    msf = msf.merge(mom.stack().rename("mom").reset_index(), on=key, how="left")
    msf["size"] = np.log(msf["mktcap"])
    msf["rev"] = msf["ret"]
    mcap = msf.set_index(key)["mktcap"]
    try:
        msf["bm"] = book_to_market(data_dir, msf, mcap).to_numpy()
    except FileNotFoundError as e:
        log.warning("book-to-market not computed: %s", e)
        msf["bm"] = np.nan
    try:
        msf["sector"] = gics_sector(data_dir, msf, segments).to_numpy()
    except FileNotFoundError as e:
        log.warning("GICS sector not available (%s); every stock gets sector 'NA'", e)
        msf["sector"] = "NA"
    return msf[["month", "asset_id", "ret", "mktcap", "sector", *CHARACTERISTICS_FROM_PULL]]


def build_market(data_dir: Path) -> pd.DataFrame:
    ff = _read_table(data_dir, "ff_factors_monthly", ["date", "mktrf", "rf"])
    ff["month"] = _month_end(ff["date"])
    out = ff.rename(columns={"mktrf": "mkt_excess"})[["month", "mkt_excess", "rf"]]
    return (
        out.drop_duplicates("month")
        .astype({"mkt_excess": float, "rf": float})
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------- orchestration
def prepare(
    data_dir: Path,
    taq_dir: Path,
    out_dir: Path,
    segments_path: Path | None = None,
    membership: bool = True,
    characteristics: Path | None = None,
    min_mids: int = 2,
) -> dict[str, Path]:
    """Write ``daily/monthly/market.parquet`` and ``universe.csv`` into ``out_dir``."""
    data_dir, taq_dir, out_dir = Path(data_dir), Path(taq_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    segments = None
    if segments_path is not None and Path(segments_path).exists():
        from saf.universe import load_segments

        segments = load_segments(segments_path)
    days = intraday_days(taq_dir, min_mids)
    if membership:
        if segments is None:
            raise FileNotFoundError(
                "membership filter needs the segments file (or pass membership=False)"
            )
        keep = membership_mask(days, segments)
        log.info("membership filter keeps %d of %d (permno, day) rows", keep.sum(), len(days))
        days = days[keep].reset_index(drop=True)
    daily = build_daily(data_dir, days)
    assets = np.sort(daily["asset_id"].unique())
    monthly = build_monthly(data_dir, assets, segments)
    if characteristics is not None:
        ext = (
            pd.read_parquet(characteristics)
            if str(characteristics).endswith(".parquet")
            else pd.read_csv(characteristics)
        )
        ext["month"] = _month_end(ext["month"])
        overlap = [
            c for c in ext.columns if c in monthly.columns and c not in ("month", "asset_id")
        ]
        monthly = monthly.drop(columns=overlap).merge(ext, on=["month", "asset_id"], how="left")
        log.info(
            "merged external characteristics %s",
            [c for c in ext.columns if c not in ("month", "asset_id")],
        )
    market = build_market(data_dir)
    paths = {k: out_dir / f"{k}.parquet" for k in ("daily", "monthly", "market")}
    daily.to_parquet(paths["daily"], index=False)
    monthly.to_parquet(paths["monthly"], index=False)
    market.to_parquet(paths["market"], index=False)
    paths["universe"] = out_dir / "universe.csv"
    pd.DataFrame({"asset_id": assets}).to_csv(paths["universe"], index=False)
    log.info(
        "prepared %d assets, %d days, %d months",
        len(assets),
        daily["date"].nunique(),
        monthly["month"].nunique(),
    )
    return paths

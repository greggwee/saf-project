"""Bridge from the team's data pulls (``data/``, built by ``data/scripts``) to the pipeline inputs.

The data workstream delivers (see ``data/README.md``):

* ``data/taq/wrds_15min/with_overnight/YYYY-MM.parquet`` (or the Databento alternative
  ``data/taq/databento_mid15m/<permno>.parquet``): the 15-minute NBBO midquote grid with columns
  ``permno, grid_time`` (tz-aware America/New_York), ``mid`` and ``ret_overnight_raw`` (log
  return from the previous close to 09:30; not adjusted for splits/dividends; on the 09:30 row);
* raw WRDS tables under ``data/crsp`` (``saf.wrds_pull``).

The intraday files are read in place by :class:`corrforecast.data.loaders.IntradayReader`
with the column mapping :data:`TAQ_COLUMNS`. This module builds the daily table of
``docs/data_contract.md``:

* ``daily.parquet``: CRSP ``dsf_v2`` rows on (permno, day) pairs that have intraday data and,
  by default, S&P 500 membership that day; ``ret_overnight`` is the TAQ overnight return
  adjusted for cash dividends (``log(1+dlyret) - log(1+dlyretx)``), NaN on split days.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from corrforecast.data.loaders import parquet_dataset

log = logging.getLogger(__name__)

TAQ_COLUMNS = {"asset_id": "permno", "timestamp": "grid_time", "price": "mid"}


def _read_table(data_dir: Path, name: str, columns: Sequence[str]) -> pd.DataFrame:
    from saf.wrds_pull import read_table  # shared team library

    return read_table(data_dir, name, columns=list(columns))


# ---------------------------------------------------------------- intraday-derived
def intraday_days(taq_dir: Path, min_mids: int = 2) -> pd.DataFrame:
    """One row per (asset_id, date) with intraday data: ``n_mid`` and the raw overnight return.

    Reads only ``permno, grid_time, mid, ret_overnight_raw`` file by file (memory-light).
    """
    dset = parquet_dataset(Path(taq_dir))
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


# ---------------------------------------------------------------- orchestration
def prepare(
    data_dir: Path,
    taq_dir: Path,
    out_dir: Path,
    segments_path: Path | None = None,
    membership: bool = True,
    min_mids: int = 2,
) -> dict[str, Path]:
    """Write ``daily.parquet`` and ``universe.csv`` into ``out_dir``."""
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
    paths = {"daily": out_dir / "daily.parquet", "universe": out_dir / "universe.csv"}
    daily.to_parquet(paths["daily"], index=False)
    pd.DataFrame({"asset_id": assets}).to_csv(paths["universe"], index=False)
    log.info("prepared %d assets, %d days", len(assets), daily["date"].nunique())
    return paths

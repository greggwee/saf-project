"""Readers for the cleaned input data of the denoising step.

All readers validate their output against :mod:`corrforecast.data.schemas` and
restrict to the configured date range and stock universe.  Intraday data are
streamed month by month so that tick-level data never has to fit in memory.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from corrforecast.config import DataConfig
from corrforecast.data.schemas import DAILY, INTRADAY, DataContractError, validate

log = logging.getLogger(__name__)


def parquet_dataset(path: Path) -> ds.Dataset:
    """A Parquet file or directory (hive partitions allowed) as a pyarrow dataset.

    In a directory only ``*.parquet`` files are read (names starting with ``.`` or ``_`` are
    skipped), so reports stored next to the data, such as ``OVERNIGHT_REPORT.md`` in
    ``data/taq/wrds_15min/adjusted``, are ignored.
    """
    path = Path(path)
    if not path.is_dir():
        return ds.dataset(path, format="parquet", partitioning="hive")
    files = sorted(
        f.as_posix() for f in path.rglob("*.parquet") if not f.name.startswith((".", "_"))
    )
    if not files:
        raise FileNotFoundError(f"no .parquet files under {path}")
    return ds.dataset(
        files, format="parquet", partitioning="hive", partition_base_dir=path.as_posix()
    )


def _read_table(path: Path) -> pd.DataFrame:
    """Read a Parquet file/directory (hive partitions allowed) or a CSV file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".csv":
        df = pd.read_csv(path)
        for c in ("date", "month", "timestamp"):
            if c in df.columns:
                df[c] = pd.to_datetime(df[c])
        return df
    return parquet_dataset(path).to_table().to_pandas()


def _ts_scalar(ts_type: pa.DataType, t: pd.Timestamp) -> pa.Scalar:
    """``t`` (naive = exchange-local) as a scalar of the dataset's timestamp type."""
    tz = getattr(ts_type, "tz", None)
    if tz is not None:
        t = t.tz_localize(tz) if t.tzinfo is None else t.tz_convert(tz)
    return pa.scalar(t, type=ts_type)


@dataclass
class DenoiseInputs:
    """What the denoising step needs besides the intraday prices."""

    assets: np.ndarray  # sorted universe of asset ids; defines matrix row/column order
    trading_days: pd.DatetimeIndex
    overnight: pd.DataFrame | None  # (date x asset) overnight log returns, NaN where unknown
    source: str = "daily"  # where calendar, universe and overnight returns came from

    @property
    def n_assets(self) -> int:
        return len(self.assets)


def load_daily(cfg: DataConfig) -> pd.DataFrame:
    if cfg.daily is None:
        raise ValueError("data.daily is not set")
    df = _read_table(cfg.daily)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    validate(df, DAILY)
    df = df[(df["date"] >= cfg.start) & (df["date"] <= cfg.end)]
    return df.sort_values(["date", "asset_id"]).reset_index(drop=True)


def resolve_universe(cfg: DataConfig, daily: pd.DataFrame) -> np.ndarray:
    """Return the sorted array of asset ids that make up the panel.

    Priority: an explicit universe file; otherwise ``universe_rule``:
    ``balanced`` keeps assets observed on every trading day in the sample (BLT's
    417-stock balanced panel); ``all`` keeps every asset (unbalanced panel, BLT §6.3).
    """
    if cfg.universe is not None:
        u = _read_table(cfg.universe)
        if "asset_id" not in u.columns:
            raise DataContractError("universe file must contain an `asset_id` column")
        assets = np.sort(u["asset_id"].unique())
        unknown = np.setdiff1d(assets, daily["asset_id"].unique())
        if len(unknown):
            log.warning("%d universe assets never appear in the daily panel", len(unknown))
        return assets
    if cfg.universe_rule == "all":
        return np.sort(daily["asset_id"].unique())
    n_days = daily["date"].nunique()
    counts = daily.groupby("asset_id")["date"].nunique()
    keep = counts >= np.ceil(cfg.balanced_min_coverage * n_days - 1e-9)
    return np.sort(counts.index[keep].to_numpy())


def intraday_stock_days(cfg: DataConfig, min_obs: int = 2) -> pd.DataFrame:
    """One row per (date, asset_id) with at least ``min_obs`` intraday prices in the session.

    Columns ``date, asset_id, n_obs`` and, when ``cfg.overnight_column`` is set,
    ``ret_overnight`` (the first non-null value of that column on the day). Restricted to
    ``cfg.start``..``cfg.end``; the files are read one fragment at a time.
    """
    cols = {c: cfg.intraday_columns.get(c, c) for c in ("asset_id", "timestamp", "price")}
    if cfg.overnight_column:
        cols["ret_overnight"] = cfg.overnight_column
    dset = parquet_dataset(cfg.intraday)
    missing = [c for c in cols.values() if c not in dset.schema.names]
    if missing:
        raise DataContractError(
            f"[intraday] missing columns {missing} (mapping {cols}); available: {dset.schema.names}"
        )
    ts_type = dset.schema.field(cols["timestamp"]).type
    ts = ds.field(cols["timestamp"])
    flt = (ts >= _ts_scalar(ts_type, pd.Timestamp(cfg.start))) & (
        ts < _ts_scalar(ts_type, pd.Timestamp(cfg.end) + pd.Timedelta(days=1))
    )
    lo, hi = pd.Timedelta(cfg.session_open + ":00"), pd.Timedelta(cfg.session_close + ":00")
    agg: dict[str, tuple[str, str]] = {"n_obs": ("price", "size")}
    if "ret_overnight" in cols:
        agg["ret_overnight"] = ("ret_overnight", "first")
    parts = []
    for frag in dset.get_fragments(filter=flt):
        df = frag.to_table(columns=list(cols.values()), filter=flt).to_pandas()
        df = df.rename(columns={v: k for k, v in cols.items()})
        df = df[df["price"].notna()]
        t = df["timestamp"]
        if getattr(t.dt, "tz", None) is not None:
            t = t.dt.tz_localize(None)
        day = t.dt.normalize()
        df = df[((t - day) >= lo) & ((t - day) <= hi)].assign(date=day)
        parts.append(df.groupby(["date", "asset_id"]).agg(**agg).reset_index())
    if not parts:
        return pd.DataFrame(columns=["date", "asset_id", *agg])
    out = pd.concat(parts, ignore_index=True)
    how = {"n_obs": "sum", **({"ret_overnight": "first"} if "ret_overnight" in agg else {})}
    out = out.groupby(["date", "asset_id"], as_index=False).agg(how)
    out["asset_id"] = out["asset_id"].astype("int64")
    out = out[out["n_obs"] >= min_obs]
    return out.sort_values(["date", "asset_id"]).reset_index(drop=True)


def load_denoise_inputs(cfg: DataConfig, include_overnight: bool = True) -> DenoiseInputs:
    """Trading calendar, universe and overnight returns.

    From the daily panel when ``cfg.daily`` is set; otherwise from the intraday files
    (days with at least two prices, overnight return from ``cfg.overnight_column``).
    """
    if cfg.daily is not None:
        panel, source = load_daily(cfg), "daily"
    else:
        panel, source = intraday_stock_days(cfg), f"intraday:{cfg.overnight_column}"
    assets = resolve_universe(cfg, panel)
    if len(assets) < 2:
        raise DataContractError(f"universe has {len(assets)} assets; need at least 2")
    panel = panel[panel["asset_id"].isin(assets)]
    overnight = None
    if include_overnight:
        if "ret_overnight" not in panel.columns:
            raise DataContractError(
                "no overnight returns: the daily panel lacks `ret_overnight` or "
                "data.overnight_column is not set (see docs/data_contract.md); or set "
                "realized.include_overnight: false"
            )
        overnight = panel.pivot(index="date", columns="asset_id", values="ret_overnight").reindex(
            columns=assets
        )
    days = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    log.info("loaded %d assets, %d trading days (from %s)", len(assets), len(days), source)
    return DenoiseInputs(assets=assets, trading_days=days, overnight=overnight, source=source)


class IntradayReader:
    """Stream cleaned intraday prices one trading day at a time.

    Parameters
    ----------
    path:
        Parquet file or directory (optionally hive-partitioned, e.g. ``year=2010/month=03``).
    assets:
        Universe; observations for other assets are dropped.
    session_open, session_close:
        Regular trading hours (exchange-local, ``HH:MM``). Observations outside are dropped.
    """

    def __init__(
        self,
        path: Path,
        assets: np.ndarray,
        session_open: str = "09:30",
        session_close: str = "16:00",
        columns: dict[str, str] | None = None,
    ):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.dataset = parquet_dataset(self.path)
        # contract name -> source column name (identity by default)
        self.cols = {c: (columns or {}).get(c, c) for c in ("asset_id", "timestamp", "price")}
        missing = [src for src in self.cols.values() if src not in self.dataset.schema.names]
        if missing:
            raise DataContractError(
                f"[intraday] missing required columns {missing} (mapping {self.cols}); "
                f"available: {self.dataset.schema.names}"
            )
        self.assets = np.asarray(assets)
        self.session_open = pd.Timedelta(session_open + ":00")
        self.session_close = pd.Timedelta(session_close + ":00")
        self._ts_type = self.dataset.schema.field(self.cols["timestamp"]).type
        self._tz = getattr(self._ts_type, "tz", None)

    @classmethod
    def from_config(cls, cfg: DataConfig, assets: np.ndarray) -> IntradayReader:
        return cls(cfg.intraday, assets, cfg.session_open, cfg.session_close, cfg.intraday_columns)

    def _scalar(self, t: pd.Timestamp) -> pa.Scalar:
        return _ts_scalar(self._ts_type, t)

    def _read_range(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        ts = ds.field(self.cols["timestamp"])
        flt = (ts >= self._scalar(start)) & (ts < self._scalar(end))
        tbl = self.dataset.to_table(columns=list(self.cols.values()), filter=flt)
        df = tbl.to_pandas().rename(columns={v: k for k, v in self.cols.items()})
        df = df[df["price"].notna()]
        if self._tz is not None:
            df["timestamp"] = df["timestamp"].dt.tz_localize(None)
        df = df[df["asset_id"].isin(self.assets)]
        tod = df["timestamp"] - df["timestamp"].dt.normalize()
        df = df[(tod >= self.session_open) & (tod <= self.session_close)]
        return df

    def iter_days(
        self, days: Sequence[pd.Timestamp]
    ) -> Iterator[tuple[pd.Timestamp, pd.DataFrame]]:
        """Yield ``(date, frame)`` for every requested trading day (empty frame if no data)."""
        idx = pd.DatetimeIndex(days).normalize()
        for _, month_days in pd.Series(idx, index=idx).groupby(idx.to_period("M")):
            lo, hi = month_days.iloc[0], month_days.iloc[-1] + pd.Timedelta(days=1)
            chunk = self._read_range(lo, hi)
            validate(chunk, INTRADAY)
            chunk = chunk.sort_values(["asset_id", "timestamp"])
            groups = dict(tuple(chunk.groupby(chunk["timestamp"].dt.normalize())))
            for d in month_days:
                yield d, groups.get(d, chunk.iloc[0:0])

"""Readers for the cleaned input data.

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
from corrforecast.data.schemas import DAILY, INTRADAY, MARKET, MONTHLY, DataContractError, validate

log = logging.getLogger(__name__)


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
    return ds.dataset(path, format="parquet", partitioning="hive").to_table().to_pandas()


def _normalize_month(s: pd.Series) -> pd.Series:
    """Map any date within a month to that calendar month-end (the panel's month key)."""
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()


@dataclass
class InputData:
    """Container for the low-frequency inputs (everything except intraday prices)."""

    daily: pd.DataFrame
    monthly: pd.DataFrame
    market: pd.DataFrame | None
    assets: np.ndarray  # sorted universe of asset ids; defines matrix row/column order

    @property
    def n_assets(self) -> int:
        return len(self.assets)

    @property
    def trading_days(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(np.sort(self.daily["date"].unique()))


def load_daily(cfg: DataConfig) -> pd.DataFrame:
    df = _read_table(cfg.daily)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    validate(df, DAILY)
    df = df[(df["date"] >= cfg.start) & (df["date"] <= cfg.end)]
    return df.sort_values(["date", "asset_id"]).reset_index(drop=True)


def load_monthly(cfg: DataConfig, characteristics: Sequence[str] = ()) -> pd.DataFrame:
    df = _read_table(cfg.monthly)
    df["month"] = _normalize_month(df["month"])
    df["sector"] = df["sector"].astype(str)
    validate(df, MONTHLY, extra_required=tuple(characteristics))
    df = df[
        (df["month"] >= pd.Timestamp(cfg.start) - pd.offsets.MonthEnd(1)) & (df["month"] <= cfg.end)
    ]
    return df.sort_values(["month", "asset_id"]).reset_index(drop=True)


def load_market(cfg: DataConfig, controls: Sequence[str] = ()) -> pd.DataFrame | None:
    if cfg.market is None:
        return None
    df = _read_table(cfg.market)
    df["month"] = _normalize_month(df["month"])
    validate(df, MARKET, extra_required=tuple(c for c in controls if c in df.columns))
    missing = [c for c in controls if c not in df.columns]
    if missing:
        log.warning(
            "market file lacks equity-premium controls %s; those regressions will skip them",
            missing,
        )
    return df.sort_values("month").reset_index(drop=True)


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


def load_inputs(
    cfg: DataConfig, characteristics: Sequence[str] = (), market_controls: Sequence[str] = ()
) -> InputData:
    daily = load_daily(cfg)
    assets = resolve_universe(cfg, daily)
    if len(assets) < 2:
        raise DataContractError(f"universe has {len(assets)} assets; need at least 2")
    daily = daily[daily["asset_id"].isin(assets)].reset_index(drop=True)
    monthly = load_monthly(cfg, characteristics)
    monthly = monthly[monthly["asset_id"].isin(assets)].reset_index(drop=True)
    market = load_market(cfg, market_controls)
    log.info("loaded %d assets, %d trading days", len(assets), daily["date"].nunique())
    return InputData(daily=daily, monthly=monthly, market=market, assets=assets)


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
        self.dataset = ds.dataset(self.path, format="parquet", partitioning="hive")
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
        if self._tz is not None:
            t = t.tz_localize(self._tz) if t.tzinfo is None else t.tz_convert(self._tz)
        return pa.scalar(t, type=self._ts_type)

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

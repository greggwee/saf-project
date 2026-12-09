"""Real inputs for the risk-managed book: corrlib forecasts, CRSP daily returns, FF factors.

* corrlib forecasts (`<root>/year=YYYY/part-YYYY-MM.parquet`, saf.corrlib.evaluation.export):
  one row per (origin month, i < j) with i, j = PERMNOs, the realized `target` correlation of
  the target month and one column per model. The forecast for target month m is made at the
  end of month m-1, so a day in month m may use it (SPEC §4, MonthlyForecastCorrelation).
* CRSP `crsp/crsp_dsf_v2_YYYY.parquet` (saf.wrds_pull): permno, dlycaldt, dlyret (total return).
* FF `ff/ff_factors_daily.parquet`: date, mktrf, smb, hml, umd, rf (decimal, daily).

The book needs a fixed asset set: `fixed_universe` keeps the PERMNOs that are in the forecast
universe in every target month of the run and have a return on every trading day from the
warm-up to the end (DECISIONS 20).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .covariance import MonthlyForecastCorrelation, pairs_to_correlation

FORECAST_META = {"month", "target_month", "i", "j", "target", "has_target", "cap_i", "cap_j", "window"}
FF_FACTORS = ("mktrf", "smb", "hml", "umd")


def forecast_files(root: Path) -> list[Path]:
    """Every part-*.parquet under the forecast root, in order."""
    files = sorted(Path(root).glob("year=*/part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no year=*/part-*.parquet under {root}")
    return files


def forecast_models(root: Path) -> list[str]:
    """Model columns of the forecast files (everything that is not metadata)."""
    import pyarrow.parquet as pq

    names = pq.read_schema(forecast_files(root)[0]).names
    return [c for c in names if c not in FORECAST_META and not c.startswith("__")]


def load_forecasts(root: Path, models: Sequence[str], start: str | None = None,
                   end: str | None = None) -> pd.DataFrame:
    """Pair forecasts with columns target_month (Period M), i, j, one per model, realized.

    models: columns of forecast_models(root). start/end: inclusive target months ('YYYY-MM').
    `realized` is the target-month realized correlation (hindsight; benchmark only).
    """
    models = [models] if isinstance(models, str) else list(models)
    cols = ["target_month", "i", "j", *models, "target"]
    parts = []
    for f in forecast_files(root):
        df = pd.read_parquet(f, columns=cols)
        df["target_month"] = pd.to_datetime(df["target_month"]).dt.to_period("M")
        if start:
            df = df[df["target_month"] >= pd.Period(start, "M")]
        if end:
            df = df[df["target_month"] <= pd.Period(end, "M")]
        if len(df):
            parts.append(df.rename(columns={"target": "realized"}))
    if not parts:
        raise ValueError(f"no forecasts between {start} and {end}")
    out = pd.concat(parts, ignore_index=True)
    out["i"] = out["i"].astype(np.int64)
    out["j"] = out["j"].astype(np.int64)
    return out


def load_crsp_daily(crsp_dir: Path, start: str, end: str) -> pd.DataFrame:
    """Wide (date x permno) daily total returns, decimal, from crsp_dsf_v2_YYYY.parquet."""
    y0, y1 = pd.Timestamp(start).year, pd.Timestamp(end).year
    files = [Path(crsp_dir) / f"crsp_dsf_v2_{y}.parquet" for y in range(y0, y1 + 1)]
    have = [f for f in files if f.exists()]
    if not have or not files[-1].exists():
        raise FileNotFoundError(f"need {files[-1]} (and the years before it) in {crsp_dir}")
    parts = [pd.read_parquet(f, columns=["permno", "dlycaldt", "dlyret"]) for f in have]
    df = pd.concat(parts, ignore_index=True)
    df["dlycaldt"] = pd.to_datetime(df["dlycaldt"])
    df = df[(df["dlycaldt"] >= start) & (df["dlycaldt"] <= end)]
    wide = df.pivot_table(index="dlycaldt", columns="permno", values="dlyret", aggfunc="first")
    wide.index.name, wide.columns.name = "date", "permno"
    return wide.sort_index()


def load_ff_daily(path: Path) -> pd.DataFrame:
    """FF daily factors indexed by date: mktrf, smb, hml, umd, rf (decimal)."""
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()[[*FF_FACTORS, "rf"]].astype(float)


def fixed_universe(forecasts: pd.DataFrame, returns: pd.DataFrame, max_assets: int | None = None) -> list[int]:
    """PERMNOs in every target month's forecast universe with complete returns over `returns`.

    max_assets: keep a reproducible random subset of that many (seed 0), for speed; random so
    the subset is not tilted toward size or any other characteristic.
    """
    sets = [set(g["i"]) | set(g["j"]) for _, g in forecasts.groupby("target_month")]
    common = set.intersection(*sets)
    complete = set(returns.columns[returns.notna().all()].astype(np.int64))
    ids = sorted(common & complete)
    if max_assets is not None and len(ids) > max_assets:
        rng = np.random.default_rng(0)  # a reproducible subset, not biased toward any characteristic
        ids = sorted(rng.choice(ids, size=max_assets, replace=False).tolist())
    if len(ids) < 10:
        raise ValueError(f"only {len(ids)} PERMNOs are in every month with complete returns")
    return ids


def correlation_by_month(forecasts: pd.DataFrame, assets: Sequence[int], value: str) -> dict:
    """Target month -> (N, N) correlation matrix of `value` over the fixed universe."""
    a = set(assets)
    keep = forecasts[forecasts["i"].isin(a) & forecasts["j"].isin(a)]
    return {m: pairs_to_correlation(g, list(assets), value) for m, g in keep.groupby("target_month")}


def forecast_provider(forecasts: pd.DataFrame, assets: Sequence[int], value: str,
                      repair: bool = True) -> tuple[MonthlyForecastCorrelation, int]:
    """MonthlyForecastCorrelation over the fixed universe, and the number of months repaired.

    Forecasts are stored as float32 and restricted to a sub-universe, so a month may miss PSD by
    a rounding error; repair=True fixes those (reported) instead of failing.
    """
    mats = correlation_by_month(forecasts, assets, value)
    repaired = sum(np.linalg.eigvalsh(c)[0] < -1e-8 for c in mats.values())
    return MonthlyForecastCorrelation(mats, assets, repair=repair), int(repaired)


def align_inputs(returns: pd.DataFrame, ff: pd.DataFrame, assets: Sequence[int]):
    """(dates, excess returns (T, N), factors (T, K)) on the dates both sources share."""
    dates = returns.index.intersection(ff.index)
    r = returns.loc[dates, list(assets)].to_numpy(float)
    f = ff.loc[dates]
    excess = r - f["rf"].to_numpy()[:, None]
    return pd.DatetimeIndex(dates), excess, f[list(FF_FACTORS)].to_numpy(float)

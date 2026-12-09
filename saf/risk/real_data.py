"""Real inputs for the risk-managed book: corrlib forecasts, CRSP daily returns, FF factors.

* corrlib forecasts (`<root>/year=YYYY/part-YYYY-MM.parquet`, saf.corrlib.evaluation.export):
  one row per (origin month, i < j) with i, j = PERMNOs, the realized `target` correlation of
  the target month and one column per model. The forecast for target month m is made at the
  end of month m-1, so a day in month m may use it (SPEC §4, MonthlyForecastCorrelation).
* CRSP `crsp/crsp_dsf_v2_YYYY.parquet` (saf.wrds_pull): permno, dlycaldt, dlyret (total return).
* FF `ff/ff_factors_daily.parquet`: date, mktrf, smb, hml, umd, rf (decimal, daily).

Two universes (DECISIONS 20): the point-in-time one (`pit_universe`, `monthly_correlations`,
`membership_matrix`: every asset that is ever forecast, tradable in the months it is in the forecast
universe) and the older fixed survivor set (`fixed_universe`: the PERMNOs in every month with
complete returns).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .covariance import MonthlyForecastCorrelation, PITForecastCorrelation, pairs_to_correlation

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


def pit_universe(forecasts: pd.DataFrame, returns: pd.DataFrame) -> list[int]:
    """Every PERMNO in any month's forecast universe that has a return column (sorted)."""
    ever = np.union1d(forecasts["i"].unique(), forecasts["j"].unique())
    return sorted(int(p) for p in ever if p in returns.columns)


def _complete_members(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """Positions (0..k-1) of the assets to keep so that every kept pair is present.

    a, b: positions of the pairs present. When pairs are missing, the asset with the most missing
    pairs is dropped, repeatedly, until none are missing (no numbers are invented).
    """
    present = np.eye(k, dtype=bool)
    present[a, b] = present[b, a] = True
    keep = np.ones(k, dtype=bool)
    while True:
        missing = ~present[np.ix_(keep, keep)]
        if not missing.any():
            return np.flatnonzero(keep)
        worst = np.flatnonzero(keep)[missing.sum(axis=1).argmax()]
        keep[worst] = False


def monthly_correlations(forecasts: pd.DataFrame, assets: Sequence[int], value: str) -> dict:
    """Target month -> (members, C): the month's correlation forecast over the assets it covers.

    members: sorted positions in `assets` of the assets forecast that month (pairs with an asset
    outside `assets` are ignored; assets with a missing pair are dropped, see _complete_members);
    C: their (k, k) float32 correlation. `value` is a model column or "realized".
    """
    index = pd.Index(list(assets))
    out = {}
    for month, g in forecasts.groupby("target_month"):
        a = index.get_indexer(g["i"].to_numpy())
        b = index.get_indexer(g["j"].to_numpy())
        keep = (a >= 0) & (b >= 0)
        a, b, v = a[keep], b[keep], g[value].to_numpy()[keep]
        ids = np.unique(np.concatenate([a, b]))
        la, lb = np.searchsorted(ids, a), np.searchsorted(ids, b)
        if len(np.unique(np.minimum(la, lb) * len(ids) + np.maximum(la, lb))) != len(la):
            raise ValueError(f"duplicate pairs in target month {month}")
        kept = _complete_members(la, lb, len(ids))
        c = np.eye(len(ids), dtype=np.float32)
        c[la, lb] = v
        c[lb, la] = v
        out[month] = (ids[kept], c[np.ix_(kept, kept)])
    return out


def membership_matrix(monthly: dict, dates: pd.DatetimeIndex, n_assets: int) -> np.ndarray:
    """(T, N) bool: asset tradable-by-membership on each date = in its month's forecast universe.

    Dates in months without a forecast (the warm-up) are all False. Known at the end of the
    previous month, so it uses no future information.
    """
    months = pd.PeriodIndex(dates, freq="M")
    out = np.zeros((len(dates), n_assets), dtype=bool)
    for month, (members, _) in monthly.items():
        out[np.ix_(np.asarray(months == month), members)] = True
    return out


def pit_forecast_provider(monthly: dict, min_eig: float = 0.0) -> PITForecastCorrelation:
    """PITForecastCorrelation of monthly_correlations output (`n_repaired` counts PSD repairs).

    min_eig > 0 floors every month's eigenvalues (covariance.floor_eigenvalues).
    """
    return PITForecastCorrelation(monthly, min_eig=min_eig)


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


@dataclass
class RealInputs:
    """The aligned inputs of a real-data run: forecasts (pairs), assets (PERMNOs, the column
    order), dates (T,), excess returns (T, N) with NaN where there is none, factors (T, K), the
    index of the first trading day (`warmup` rows precede it) and the first/last target month."""

    forecasts: pd.DataFrame
    assets: list[int]
    dates: pd.DatetimeIndex
    excess: np.ndarray
    factors: np.ndarray
    warmup: int
    first: pd.Period
    last: pd.Period


def load_inputs(data: Path, root: Path, models: Sequence[str], start: str | None, end: str | None,
                warmup: int = 252, universe: str = "pit", max_assets: int | None = None) -> RealInputs:
    """Load forecasts, CRSP returns and FF factors and align them (shared by the risk scripts).

    data: folder with crsp/ and ff/; root: the forecast folder; models: forecast columns to load;
    start/end: target months; warmup: return days kept before the first target month;
    universe: "pit" (every PERMNO ever forecast) or "fixed" (survivors, DECISIONS 20);
    max_assets: reproducible random subset (seed 0) for quick runs.
    """
    data = Path(data)
    fc = load_forecasts(root, models, start, end)
    first, last = fc["target_month"].min(), fc["target_month"].max()
    trade_start = first.start_time
    load_start = trade_start - pd.offsets.BDay(int(warmup * 1.6))  # calendar room for holidays
    returns = load_crsp_daily(data / "crsp", str(load_start.date()), str(last.end_time.date()))
    ff = load_ff_daily(data / "ff" / "ff_factors_daily.parquet")
    pre = returns.index[returns.index < trade_start]
    if len(pre) < warmup:
        raise ValueError(f"only {len(pre)} return days before {first}; need {warmup}")
    returns = returns.loc[pre[-warmup]:]
    if universe == "pit":
        assets = pit_universe(fc, returns)
        if max_assets is not None and len(assets) > max_assets:
            assets = sorted(np.random.default_rng(0).choice(assets, max_assets, replace=False).tolist())
    elif universe == "fixed":
        assets = fixed_universe(fc, returns, max_assets)
    else:
        raise ValueError("universe must be pit or fixed")
    dates, excess, factors = align_inputs(returns, ff, assets)
    return RealInputs(fc, assets, dates, excess, factors, int((dates < trade_start).sum()), first, last)


def align_inputs(returns: pd.DataFrame, ff: pd.DataFrame, assets: Sequence[int]):
    """(dates, excess returns (T, N), factors (T, K)) on the dates both sources share."""
    dates = returns.index.intersection(ff.index)
    r = returns.loc[dates, list(assets)].to_numpy(float)
    f = ff.loc[dates]
    excess = r - f["rf"].to_numpy()[:, None]
    return pd.DatetimeIndex(dates), excess, f[list(FF_FACTORS)].to_numpy(float)

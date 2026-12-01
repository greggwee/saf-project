"""Synthetic data that satisfies every data contract.

Used by the test-suite and to smoke-test the full pipeline before the real
TAQ/CRSP/Compustat inputs are delivered.  The data-generating process is a
latent-factor model with persistent time-varying factor volatility (so that
correlations are forecastable), sector factors, overnight returns and
optionally noisy/asynchronous intraday observations:

    dX_t = B dF_t + dE_t                (efficient log-price)
    Y_ti = X_ti + u_ti,  u_it = c_i g_t + eta_it    (BMN 2019 factor noise)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticSpec:
    n_assets: int = 12
    start: str = "2001-01-01"
    end: str = "2004-12-31"
    n_sectors: int = 3
    steps_per_day: int = 78  # latent grid (78 = 5-minute grid over 6.5 hours)
    obs: str = "grid"  # "grid": every latent step observed; "poisson": random asynchronous ticks
    mean_obs_per_day: float = 200.0  # Poisson intensity (only for obs="poisson")
    noise_std: float = 0.0  # idiosyncratic noise std of the log-price (e.g. 5e-4)
    noise_factor_std: float = 0.0  # common-noise factor std (BMN-type noise)
    overnight_share: float = 0.15  # fraction of daily variance accrued overnight
    seed: int = 0
    session_open: str = "09:30"
    session_minutes: int = 390


def _business_days(start: str, end: str) -> pd.DatetimeIndex:
    return pd.bdate_range(start, end)


def simulate(spec: SyntheticSpec) -> dict[str, object]:
    """Return input frames plus the true daily (intraday + overnight) covariance ``true_cov[d]``."""
    rng = np.random.default_rng(spec.seed)
    days = _business_days(spec.start, spec.end)
    n, d_count = spec.n_assets, len(days)
    assets = np.arange(10001, 10001 + n)
    sectors = np.arange(n) % spec.n_sectors
    sector_codes = np.array([10, 15, 20, 25, 30, 35, 40, 45, 50, 55])[sectors % 10].astype(str)

    beta = 1.0 + 0.3 * rng.standard_normal(n)
    sec_load = 0.6 + 0.2 * rng.random(n)
    B = np.zeros((n, 1 + spec.n_sectors))
    B[:, 0] = beta
    B[np.arange(n), 1 + sectors] = sec_load
    idio_var = (0.15 + 0.15 * rng.random(n)) ** 2 / 252

    # persistent log factor-variance (drives time-varying correlations)
    h = np.zeros(d_count)
    for t in range(1, d_count):
        h[t] = 0.995 * h[t - 1] + 0.08 * rng.standard_normal()
    mkt_var = (0.16**2 / 252) * np.exp(h)
    sec_var = (0.10**2 / 252) * np.ones(spec.n_sectors)

    m = spec.steps_per_day
    step = pd.Timedelta(minutes=spec.session_minutes / m)
    open_td = pd.Timedelta(spec.session_open + ":00")
    c_noise = rng.uniform(0.5, 1.5, n)

    intraday_rows: list[pd.DataFrame] = []
    daily_rows = []
    true_cov = np.empty((d_count, n, n))
    logp = np.log(rng.uniform(20, 200, n))
    shares = rng.uniform(5e7, 5e8, n)

    for t, day in enumerate(days):
        fac_var = np.concatenate([[mkt_var[t]], sec_var])
        sig = B @ np.diag(fac_var) @ B.T + np.diag(idio_var)
        true_cov[t] = sig
        L = np.linalg.cholesky(sig)
        prev_close = logp.copy()
        overnight = np.sqrt(spec.overnight_share) * (L @ rng.standard_normal(n))
        logp = logp + overnight
        incr = np.sqrt((1 - spec.overnight_share) / m) * (rng.standard_normal((m, n)) @ L.T)
        path = logp + np.vstack([np.zeros(n), np.cumsum(incr, axis=0)])  # (m+1, n), includes open
        times = pd.DatetimeIndex([day + open_td + step * k for k in range(m + 1)])
        if spec.obs == "grid":
            idx_rows = [np.arange(m + 1)] * n
        elif spec.obs == "poisson":
            idx_rows = []
            for _ in range(n):
                k = max(2, rng.poisson(spec.mean_obs_per_day))
                idx_rows.append(np.unique(np.concatenate([[0, m], rng.integers(0, m + 1, k)])))
        else:
            raise ValueError(f"unknown obs scheme {spec.obs!r}")
        frames = []
        g = spec.noise_factor_std * rng.standard_normal(m + 1)
        for i in range(n):
            idx = idx_rows[i]
            noise = spec.noise_std * rng.standard_normal(len(idx)) + c_noise[i] * g[idx]
            frames.append(
                pd.DataFrame(
                    {
                        "asset_id": assets[i],
                        "timestamp": times[idx],
                        "price": np.exp(path[idx, i] + noise),
                    }
                )
            )
        intraday_rows.append(pd.concat(frames))
        logp = path[-1]
        daily_rows.append(
            pd.DataFrame(
                {
                    "date": day,
                    "asset_id": assets,
                    "ret": np.exp(logp - prev_close) - 1.0,
                    "ret_overnight": overnight,
                    "price": np.exp(logp),
                    "mktcap": np.exp(logp) * shares,
                    "shrcd": 10,
                    "exchcd": 1,
                    "n_trades": 1000,
                }
            )
        )

    intraday = pd.concat(intraday_rows, ignore_index=True)
    intraday["date"] = intraday["timestamp"].dt.normalize()
    daily = pd.concat(daily_rows, ignore_index=True)

    # ---- monthly panel -------------------------------------------------
    daily["month"] = daily["date"].dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    mret = (
        daily.groupby(["month", "asset_id"])["ret"]
        .apply(lambda r: float(np.prod(1 + r) - 1))
        .rename("ret")
    )
    mcap = daily.groupby(["month", "asset_id"])["mktcap"].last()
    monthly = pd.concat([mret, mcap], axis=1).reset_index()
    months = monthly["month"].unique()
    chars = [
        "size",
        "bm",
        "rev",
        "nsi",
        "cei",
        "acc",
        "noa",
        "agr",
        "inta",
        "oscore",
        "mom",
        "gpf",
        "roa",
        "dis",
    ]
    sector_map = dict(zip(assets, sector_codes, strict=True))
    beta_map = dict(zip(assets, beta, strict=True))
    state = rng.standard_normal((len(chars), n))
    char_frames = []
    for mo in months:
        state = 0.9 * state + np.sqrt(1 - 0.81) * rng.standard_normal(state.shape)
        f = pd.DataFrame(state.T, columns=chars)
        f["month"], f["asset_id"] = mo, assets
        f["beta"] = [beta_map[a] + 0.1 * rng.standard_normal() for a in assets]
        char_frames.append(f)
    monthly = monthly.merge(pd.concat(char_frames), on=["month", "asset_id"])
    monthly["sector"] = monthly["asset_id"].map(sector_map)
    daily = daily.drop(columns="month")

    # ---- market --------------------------------------------------------
    w = monthly.pivot(index="month", columns="asset_id", values="mktcap").shift(1)
    r = monthly.pivot(index="month", columns="asset_id", values="ret")
    vw = (w.div(w.sum(axis=1), axis=0) * r).sum(axis=1)
    market = pd.DataFrame({"month": vw.index, "rf": 0.002})
    market["mkt_excess"] = vw.to_numpy() - market["rf"]
    for c in ("dp", "ep", "bm", "ntis", "tbl", "tms", "dfy", "svar"):
        market[c] = np.cumsum(0.1 * rng.standard_normal(len(market)))

    return {
        "intraday": intraday,
        "daily": daily,
        "monthly": monthly,
        "market": market,
        "true_cov": true_cov,
        "days": days,
        "assets": assets,
    }


def write_synthetic(out_dir: str | Path, spec: SyntheticSpec = SyntheticSpec()) -> dict[str, Path]:
    """Simulate and write all inputs in the contract format. Returns the file paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = simulate(spec)
    paths = {}
    intraday: pd.DataFrame = data["intraday"]
    intraday["year"] = intraday["timestamp"].dt.year
    p = out / "intraday"
    intraday.to_parquet(p, partition_cols=["year"], index=False)
    paths["intraday"] = p
    for key in ("daily", "monthly", "market"):
        paths[key] = out / f"{key}.parquet"
        frame: pd.DataFrame = data[key]
        frame.to_parquet(paths[key], index=False)
    np.save(out / "true_cov.npy", data["true_cov"])
    return paths

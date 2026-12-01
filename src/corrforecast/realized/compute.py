"""The denoising step: daily realized covariance and semicovariance matrices.

For each trading day d (BLT eq. 1 and A.1, with the overnight return included
as in Hansen & Lunde 2005):

    RCov_d   = 252 * ( IntradayCov_d   + r_on r_on' )
    RCov^-_d = 252 * ( IntradaySemi_d  + r_on^- r_on^-' )

``IntradayCov_d`` comes from the configured estimator (15-min RCov in the
baseline, or a noise-robust estimator); ``IntradaySemi_d`` from the estimator
itself if it provides one, else from ``realized.semicov_estimator``.
"""

from __future__ import annotations

import logging
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from corrforecast.config import DenoiseConfig
from corrforecast.data.loaders import DenoiseInputs, IntradayReader, load_denoise_inputs
from corrforecast.realized.estimators import CovEstimator, build_estimator
from corrforecast.realized.estimators.base import nan_mask_cov
from corrforecast.realized.sampling import DayObservations
from corrforecast.realized.store import DailyMatrixStore

log = logging.getLogger(__name__)


# docs/denoising_spec.md §2.3, in the order of the diagnostics files
DIAGNOSTIC_FIELDS = (
    "n_returns",
    "granularity_s",
    "noise_var",
    "noise_share",
    "at_boundary",
    "psd",
    "n_factors",
    "k_n",
)
_INT_FIELDS = ("n_returns", "n_factors", "k_n")
_BOOL_FIELDS = ("at_boundary", "psd")


@dataclass
class _DayJob:
    obs: DayObservations
    overnight: np.ndarray


def diagnostics_frame(obs: DayObservations, diagnostics: dict[str, Any]) -> pd.DataFrame:
    """One row per asset with intraday data that day: ``date, asset_id`` + the §2.3 fields.

    Estimator diagnostics are scalars (per day, repeated) or arrays aligned with ``obs.assets``.
    """
    has = obs.n_obs() > 0
    out: dict[str, Any] = {
        "date": np.full(int(has.sum()), np.datetime64(obs.date.date(), "D")),
        "asset_id": obs.assets[has],
    }
    for k in DIAGNOSTIC_FIELDS:
        if k not in diagnostics:
            continue
        v = np.asarray(diagnostics[k], dtype=float)
        out[k] = v[has] if v.ndim == 1 and len(v) == obs.n_assets else np.full(int(has.sum()), v)
    df = pd.DataFrame(out)
    for k in _INT_FIELDS:
        if k in df:
            df[k] = df[k].round().astype("Int64")
    for k in _BOOL_FIELDS:
        if k in df:
            df[k] = df[k].astype("boolean")
    return df


def _estimate_day(
    main: CovEstimator,
    semi: CovEstimator | None,
    job: _DayJob,
    annualization: float,
    include_overnight: bool,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    est = main.estimate(job.obs)
    cov = est.cov
    semicov = est.semicov_neg
    if semicov is None:
        if semi is None:
            raise ValueError(
                f"{main!r} provides no semicovariance and no semicov_estimator is configured"
            )
        semicov = semi.estimate(job.obs).semicov_neg
        if semicov is None:
            raise ValueError(f"semicov_estimator {semi!r} does not produce semicovariances")
    if include_overnight:
        r = np.nan_to_num(job.overnight, nan=0.0)
        rn = np.minimum(r, 0.0)
        cov = cov + np.outer(r, r)
        semicov = semicov + np.outer(rn, rn)
    # spec §2.1: a stock without a positive daily variance has no usable data that day
    dead = ~(np.diagonal(cov) > 0)
    if dead.any():
        cov, semicov = nan_mask_cov(cov, ~dead), nan_mask_cov(semicov, ~dead)
    return annualization * cov, annualization * semicov, diagnostics_frame(job.obs, est.diagnostics)


def _git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


class _Worker:
    """Picklable callable for process pools."""

    def __init__(self, cfg: DenoiseConfig):
        self.cfg = cfg
        self.main = build_estimator(cfg.realized.estimator.name, cfg.realized.estimator.params)
        self.semi = (
            None
            if self.main.provides_semicov
            else build_estimator(
                cfg.realized.semicov_estimator.name, cfg.realized.semicov_estimator.params
            )
        )

    def __call__(self, job: _DayJob) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        return _estimate_day(
            self.main,
            self.semi,
            job,
            self.cfg.realized.annualization,
            self.cfg.realized.include_overnight,
        )


def compute_daily_matrices(
    cfg: DenoiseConfig, inputs: DenoiseInputs | None = None, overwrite: bool = False
) -> DailyMatrixStore:
    """Write ``<run_dir>/daily/`` for every trading day; years already written are skipped."""
    if inputs is None:
        inputs = load_denoise_inputs(cfg.data, cfg.realized.include_overnight)
    store = DailyMatrixStore(cfg.run_dir / "daily")
    store.init(
        inputs.assets,
        {
            "estimator": cfg.realized.estimator.model_dump(),
            "semicov_estimator": cfg.realized.semicov_estimator.model_dump(),
            "include_overnight": cfg.realized.include_overnight,
            "inputs_source": inputs.source,
            "annualization": cfg.realized.annualization,
            "git_rev": _git_rev(),
        },
    )
    reader = IntradayReader.from_config(cfg.data, inputs.assets)
    on = inputs.overnight if cfg.realized.include_overnight else None
    worker = _Worker(cfg)
    days = inputs.trading_days
    pool = ProcessPoolExecutor(cfg.realized.n_jobs) if cfg.realized.n_jobs > 1 else None
    try:
        for year, ydays in pd.Series(days, index=days).groupby(days.year):
            if store.has_year(int(year)) and not overwrite:
                log.info("daily matrices for %d exist; skipping", year)
                continue
            jobs = []
            for d, frame in reader.iter_days(pd.DatetimeIndex(ydays.values)):
                obs = DayObservations.from_frame(
                    d, frame, inputs.assets, cfg.data.session_open, cfg.data.session_close
                )
                r_on = (
                    on.loc[d].to_numpy()
                    if on is not None and d in on.index
                    else np.zeros(len(inputs.assets))
                )
                jobs.append(_DayJob(obs, r_on))
            results = (
                list(pool.map(worker, jobs, chunksize=4)) if pool else [worker(j) for j in jobs]
            )
            cov = np.stack([r[0] for r in results])
            semi = np.stack([r[1] for r in results])
            diag = pd.concat([r[2] for r in results], ignore_index=True)
            store.write_year(
                int(year), pd.DatetimeIndex(ydays.values), {"cov": cov, "semicov": semi}, diag
            )
            log.info("wrote daily matrices for %d (%d days)", year, len(ydays))
    finally:
        if pool:
            pool.shutdown()
    return store

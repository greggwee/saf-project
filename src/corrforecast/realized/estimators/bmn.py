"""Factor-based noise-robust realized covariance of Bollerslev, Meddahi & Nyawa (2019).

Setting: efficient prices follow a strict factor model ``dX* = b dF + dE`` and the
observed prices carry microstructure noise that may itself have a factor
structure ``u_it = c_i g_t + eta_it`` (which breaks estimators that assume
cross-sectionally independent noise).  Algorithm (their eq. 15; docs/denoising_spec.md
§4.2), on synchronised returns ``r`` (n x p):

1. Pilot covariance -> eigenvectors ``W`` (p x K) of the K largest eigenvalues. The pilot is
   the multivariate realized kernel ``MRker`` when n >= 100, else ``r'r``.
2. Rotated factors: ``f_t = (1/p) W' r_t``.
3. Factor variances ``V_k = Var(f_k)`` and loadings ``b_ik = Cov(r_i, f_k) / V_k``.
4. Residuals ``e_it = r_it - sum_k b_ik f_kt`` and idiosyncratic variances ``D_i = Var(e_i)``.
5. ``Sigma = b diag(V) b' + diag(D)``, positive definite by construction.

Var and Cov are pre-averaged (PRV and MRC) when n >= 100 and plain sums of products
("factor RCov") below that, where the pre-averaging window is too short to work.
K is fixed or chosen per day by the Bai & Ng (2002) IC_p1 criterion.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from corrforecast.realized.estimators.base import (
    CovEstimator,
    DailyEstimate,
    nan_mask_cov,
    register,
)
from corrforecast.realized.estimators.kernel import realized_kernel
from corrforecast.realized.estimators.preaveraging import mrc, mrc_cross, prv, window_length
from corrforecast.realized.sampling import (
    DayObservations,
    detect_granularity,
    grid_returns,
    sampling_interval,
    synchronized_returns,
)

PREAVERAGE_MIN_N = 100


def bai_ng_n_factors(r: np.ndarray, k_max: int = 10) -> int:
    """Bai & Ng (2002) IC_p1 on returns ``r`` (T x p) via PCA of ``r'r``."""
    T, p = r.shape
    k_max = int(min(k_max, p - 1, T - 1))
    if k_max < 1:
        return 1
    eig = np.sort(np.linalg.eigvalsh(r.T @ r))[::-1]
    total = eig.sum()
    pen = (p + T) / (p * T) * np.log(p * T / (p + T))
    ics = []
    for k in range(1, k_max + 1):
        v = max((total - eig[:k].sum()) / (p * T), 1e-300)
        ics.append(np.log(v) + k * pen)
    return int(np.argmin(ics) + 1)


def bmn_covariance(
    r: np.ndarray,
    n_factors: int,
    theta: float = 1.0 / 3.0,
    pilot: str = "rcov",
    preaverage: bool = False,
    bandwidth: float | None = None,
    floor: float = 1e-12,
) -> tuple[np.ndarray, dict[str, Any]]:
    """BMN estimator on synchronised returns ``r`` (n x p). Returns ``(Sigma, diagnostics)``.

    ``pilot`` is ``"mrker"``, ``"mrc"`` or ``"rcov"``; ``preaverage`` switches Var/Cov in
    steps 3-4 from plain sums to PRV/MRC. Variances are floored at ``floor`` times the
    average return variance so that Sigma stays positive definite.
    """
    n, p = r.shape
    K = int(max(1, min(n_factors, p)))
    if pilot == "mrker":
        pil = realized_kernel(r, bandwidth=bandwidth)
    elif pilot == "mrc":
        pil = mrc(r, theta, bias_correct=False)  # PSD without the bias correction
    elif pilot == "rcov":
        pil = r.T @ r
    else:
        raise ValueError(f"unknown pilot {pilot!r}")
    w, V = np.linalg.eigh(0.5 * (pil + pil.T))
    W = V[:, np.argsort(w)[::-1][:K]]
    f = r @ W / p  # (n, K) rotated factors f_t = W' r_t / p
    if preaverage:
        k_n = window_length(n, theta)
        pf, cross = prv(f, theta), mrc_cross(r, f, theta)
        scale = float(np.mean(prv(r, theta, bias_correct=False)))
    else:
        k_n = 1
        pf, cross = np.sum(f**2, axis=0), r.T @ f
        scale = float(np.mean(np.sum(r**2, axis=0)))
    scale = max(scale, floor)
    pf = np.maximum(pf, floor * scale)
    b = cross / pf[None, :]  # (p, K) loadings
    e = r - f @ b.T
    pe = prv(e, theta) if preaverage else np.sum(e**2, axis=0)
    pe = np.maximum(pe, floor * scale)
    sigma = (b * pf[None, :]) @ b.T + np.diag(pe)
    return sigma, {"n_factors": K, "n_returns": n, "k_n": k_n}


@register
class BollerslevMeddahiNyawa(CovEstimator):
    """Parameters (docs/denoising_spec.md §4.2)
    ----------
    sync:
        ``"native"`` (the input's own grid; the default for gridded data), ``"refresh"``
        (refresh time across all valid assets, as in BMN, for raw quotes) or a grid like
        ``"1min"`` (never finer than the input).
    n_factors:
        Integer, or ``"auto"`` for the per-day Bai–Ng choice on ``ic_sampling`` returns.
        Always capped at ``min(k_max, n - 1, p - 1)``.
    k_max:
        Largest K considered.
    ic_sampling:
        Grid of the Bai–Ng returns: ``"native"`` or an interval (never finer than the input).
    preaverage:
        ``"auto"`` (pre-average when n >= ``preaverage_min_n``), ``"on"`` or ``"off"``.
    theta:
        Pre-averaging window constant (``k_n = max(3, ceil(theta sqrt(n)))``).
    pilot:
        ``"auto"`` (``"mrker"`` when n >= ``preaverage_min_n``, else ``"rcov"``), ``"mrker"``,
        ``"mrc"`` or ``"rcov"``.
    min_obs:
        Assets with fewer observations are dropped for the day (BMN use 195 on raw quotes).
    """

    name = "bmn_factor"

    def __init__(
        self,
        sync: str = "native",
        n_factors: int | str = "auto",
        k_max: int = 10,
        ic_sampling: str = "native",
        preaverage: str = "auto",
        preaverage_min_n: int = PREAVERAGE_MIN_N,
        theta: float = 1.0 / 3.0,
        pilot: str = "auto",
        bandwidth: float | None = None,
        min_obs: int = 10,
    ):
        if preaverage not in ("auto", "on", "off"):
            raise ValueError("preaverage must be 'auto', 'on' or 'off'")
        if pilot not in ("auto", "mrker", "mrc", "rcov"):
            raise ValueError("pilot must be 'auto', 'mrker', 'mrc' or 'rcov'")
        self.sync, self.n_factors, self.k_max, self.ic_sampling = (
            sync,
            n_factors,
            int(k_max),
            ic_sampling,
        )
        self.preaverage, self.preaverage_min_n, self.theta = (
            preaverage,
            int(preaverage_min_n),
            float(theta),
        )
        self.pilot, self.bandwidth, self.min_obs = pilot, bandwidth, int(min_obs)

    def estimate(self, obs: DayObservations) -> DailyEstimate:
        N = obs.n_assets
        r, valid = synchronized_returns(obs, self.sync, self.min_obs)
        n = r.shape[0]
        idx = np.flatnonzero(valid)
        diag: dict[str, Any] = {"granularity_s": detect_granularity(obs), "n_returns": n}
        if len(idx) < 2 or n < 8:
            return DailyEstimate(cov=np.full((N, N), np.nan), diagnostics=diag)
        big = n >= self.preaverage_min_n
        use_pa = self.preaverage == "on" or (self.preaverage == "auto" and big)
        pilot = ("mrker" if big else "rcov") if self.pilot == "auto" else self.pilot
        if self.n_factors == "auto":
            r_ic = grid_returns(obs, sampling_interval(obs, self.ic_sampling))[:, idx]
            K = bai_ng_n_factors(np.nan_to_num(r_ic), self.k_max)
        else:
            K = int(self.n_factors)
        K = max(1, min(K, self.k_max, n - 1, len(idx) - 1))
        sig, d = bmn_covariance(r[:, idx], K, self.theta, pilot, use_pa, self.bandwidth)
        cov = np.full((N, N), np.nan)
        cov[np.ix_(idx, idx)] = sig
        diag.update(n_factors=d["n_factors"], k_n=d["k_n"])
        return DailyEstimate(cov=nan_mask_cov(cov, valid), diagnostics=diag)

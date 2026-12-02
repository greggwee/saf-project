"""Two-state HMM on the daily average pair correlation, fitted on the train window (SPEC "HMM usage").

ρ̄_d (`rc_ew`, raw values) | s_d = s ~ N(μ_s, σ_s²), μ_0 < μ_1 (0 = calm, 1 = stress),
with a 2×2 transition matrix P: six parameters. hmmlearn only estimates them
(one fit, `random_state=0`). Every probability the pipeline uses comes from
`forward_filter` (hand-written, causal); forward-backward and Viterbi are never
called. Month t's state is ŝ_t = argmax_s π_{d(t)}(s), read on d(t), the last
trading day of origin month t.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import multivariate_normal

from ..inputs.windows import Window, to_period
from ..names import SORT_COL

log = logging.getLogger(__name__)
logging.getLogger("hmmlearn").setLevel(logging.ERROR)

REGIMES = ("off", "hmm2")
INPUT = SORT_COL                     # rc_ew = ρ̄_d


# ------------------------------------------------------------------ filter
def forward_filter(obs, startprob, transmat, means, covars) -> np.ndarray:
    """Filtered probabilities π_d = P(s_d | ρ̄_1..ρ̄_d) for a Gaussian HMM.

    π_d ∝ N(ρ̄_d; μ_s, σ_s²) · Σ_r π_{d−1}(r) P_rs, with π_1 ∝ startprob ∘ b(ρ̄_1)
    (hmmlearn's convention). A day with a missing observation gets the prediction
    step only, π_d = π_{d−1} P. Causal: row d depends on obs[:d+1] only.
    obs: (D,) or (D, k); covars: (S, k, k). Returns (D, S).
    """
    obs = np.asarray(obs, dtype=float)
    obs = obs[:, None] if obs.ndim == 1 else obs
    D, S = obs.shape[0], len(startprob)
    ok = np.isfinite(obs).all(axis=1)
    logb = np.zeros((D, S))
    for s in range(S):
        if ok.any():
            logb[ok, s] = np.atleast_1d(multivariate_normal(np.atleast_1d(means[s]), np.atleast_2d(covars[s]),
                                                            allow_singular=True).logpdf(obs[ok]))
    out = np.empty((D, S))
    prev = None
    for d in range(D):
        prior = np.asarray(startprob, float) if prev is None else prev @ transmat
        if ok[d]:
            a = prior * np.exp(logb[d] - logb[d].max())
            tot = a.sum()
            a = a / tot if tot > 0 else prior
        else:
            a = prior
        out[d] = a
        prev = a
    return out


def fit_period(window: Window) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First day of the first train origin month .. last day of the last train target month."""
    return (window.train[0] - 1).start_time, window.train[1].end_time


def fold_period(fit_months: np.ndarray) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The same rule for an inner fold's fitting target months."""
    return to_period(int(np.min(fit_months)) - 1).start_time, to_period(int(np.max(fit_months))).end_time


def month_states(pi_daily: pd.DataFrame, origins: np.ndarray) -> pd.DataFrame:
    """p_stress = π_{d(t)}(1) and state ŝ_t = argmax π_{d(t)} per origin-month ordinal.

    d(t) is the last trading day of month t in `pi_daily`; no later day is read.
    Ties (p_stress = 0.5) go to calm.
    """
    origins = np.asarray(origins, np.int64)
    month_ends = pd.PeriodIndex([to_period(o) for o in origins], freq="M").to_timestamp(how="end")
    pos = pi_daily.index.searchsorted(month_ends, side="right") - 1
    if (pos < 0).any():
        raise ValueError("the filter does not cover every origin month")
    pi = pi_daily.to_numpy()[pos]
    p_stress = pi[:, 1] if pi.shape[1] > 1 else np.zeros(len(pos))
    return pd.DataFrame({"p_stress": p_stress, "state": np.argmax(pi, axis=1)},
                        index=pd.Index(origins, name="origin"))


# ------------------------------------------------------------------ model
class RegimeModel:
    """`regime="hmm2"`: two-state GaussianHMM (diagonal covariance) on raw daily ρ̄, fitted once
    with `random_state=0`, states relabelled so μ_0 < μ_1. `regime="off"`: no HMM, one state."""

    def __init__(self, regime: str = "hmm2", n_iter: int = 200, tol: float = 1e-4, random_state: int = 0):
        if regime not in REGIMES:
            raise ValueError(f"regime must be one of {REGIMES}")
        self.regime, self.n_iter, self.tol, self.random_state = regime, n_iter, tol, random_state

    @property
    def n_states(self) -> int:
        return 2 if self.regime == "hmm2" else 1

    def fit(self, M: pd.DataFrame, start=None, end=None) -> "RegimeModel":
        """Fit on ρ̄ of the days in [start, end] (inclusive). Later days are never read."""
        start = M.index[0] if start is None else pd.Timestamp(start)
        end = M.index[-1] if end is None else pd.Timestamp(end)
        self.fit_start_, self.fit_end_ = start, end
        if self.regime == "off":
            self.startprob_, self.transmat_ = np.ones(1), np.ones((1, 1))
            self.means_, self.sds_ = np.array([np.nan]), np.array([np.nan])
            return self
        rho = M.loc[(M.index >= start) & (M.index <= end), INPUT].to_numpy(np.float64)
        rho = rho[np.isfinite(rho)][:, None]
        hmm = GaussianHMM(n_components=2, covariance_type="diag", n_iter=self.n_iter, tol=self.tol,
                          random_state=self.random_state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hmm.fit(rho)
            self.loglik_ = float(hmm.score(rho))
        order = np.argsort(hmm.means_[:, 0], kind="stable")
        self.startprob_ = hmm.startprob_[order]
        self.transmat_ = hmm.transmat_[np.ix_(order, order)]
        self.means_ = hmm.means_[order, 0]
        self.sds_ = np.sqrt(hmm.covars_[order, 0, 0])
        self.n_obs_ = len(rho)
        self.bic_ = -2 * self.loglik_ + 7 * np.log(len(rho))      # 2 means, 2 variances, 2 stays, 1 start
        return self

    # -------------------------------------------------------------- outputs
    @property
    def params_(self) -> dict:
        """The six parameters: μ_0, μ_1, σ_0, σ_1, p_00, p_11."""
        return {"mu_0": self.means_[0], "mu_1": self.means_[-1], "sigma_0": self.sds_[0],
                "sigma_1": self.sds_[-1], "p_00": self.transmat_[0, 0], "p_11": self.transmat_[-1, -1]}

    @property
    def durations_(self) -> np.ndarray:
        """Expected state durations 1/(1 − P_ss) in trading days."""
        d = 1.0 - np.diag(self.transmat_)
        return np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), np.inf)

    @property
    def stationary_(self) -> np.ndarray:
        w, v = np.linalg.eig(self.transmat_.T)
        p = np.real(v[:, np.argmin(np.abs(w - 1))])
        return p / p.sum()

    def filter(self, M: pd.DataFrame, end=None) -> pd.DataFrame:
        """π_d from the first fitting day through `end`, in one uninterrupted pass."""
        end = M.index[-1] if end is None else pd.Timestamp(end)
        Mw = M.loc[(M.index >= self.fit_start_) & (M.index <= end)]
        if self.regime == "off":
            return pd.DataFrame(1.0, index=Mw.index, columns=["pi_0"])
        covars = (self.sds_ ** 2)[:, None, None]
        pi = forward_filter(Mw[INPUT].to_numpy(np.float64), self.startprob_, self.transmat_,
                            self.means_[:, None], covars)
        return pd.DataFrame(pi, index=Mw.index, columns=["pi_0", "pi_1"])

    def month_states(self, M: pd.DataFrame, origins: np.ndarray) -> pd.DataFrame:
        """p_stress and ŝ_t for origin-month ordinals, filtering only up to the last of them."""
        last = to_period(int(np.max(origins))).end_time
        return month_states(self.filter(M, end=last), origins)

    def month_table(self, M: pd.DataFrame, window: Window) -> pd.DataFrame:
        """One row per origin month of the window: p_stress, state, block."""
        blocks = {b: window.months(b) - 1 for b in ("train", "val", "test")}
        tab = self.month_states(M, np.concatenate(list(blocks.values())))
        tab["block"] = np.concatenate([[b] * len(v) for b, v in blocks.items()])
        return tab

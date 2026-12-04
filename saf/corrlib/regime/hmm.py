"""K-state HMM on daily market series, fitted on the train window (SPEC "HMM usage").

Default input set: ρ̄_d (`rc_ew`, raw values) | s_d = s ~ N(μ_s, σ_s²), μ_0 < … < μ_{K−1}
(0 = calmest, K − 1 = most stressed), with a K×K transition matrix P. K is a hyperparameter
(`regime="hmmK"`), chosen on validation like every other one; `regime="off"` is K = 1. Other input
sets (`inputs.py`, regime name "hmmK:<set>") use several columns with full-covariance emissions;
the first column orders the states, and the labelling, the filter and the month states are
unchanged. hmmlearn only estimates the parameters (one fit, `random_state=0`). Every probability the pipeline uses comes from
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
from .inputs import observations, parse_regime, with_states

log = logging.getLogger(__name__)
logging.getLogger("hmmlearn").setLevel(logging.ERROR)

REGIMES = ("off", "hmm2", "hmm3", "hmm4")   # base names; "hmmK:<set>" picks another input set
INPUT = SORT_COL                     # rc_ew = ρ̄_d


def n_states_of(regime: str) -> int:
    """K of a regime name: "off" -> 1, "hmmK" or "hmmK:<set>" -> K (K >= 2)."""
    return parse_regime(regime)[0]


def regime_name(k: int, like: str | None = None) -> str:
    """Inverse of `n_states_of`: the regime with k states and the input set of `like` (default set if None)."""
    return with_states(like or "hmm2", k)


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
    """p_stress = π_{d(t)}(K − 1) (the most stressed state) and ŝ_t = argmax π_{d(t)} per origin month.

    d(t) is the last trading day of month t in `pi_daily`; no later day is read.
    Ties (p_stress = 0.5) go to calm.
    """
    origins = np.asarray(origins, np.int64)
    month_ends = pd.PeriodIndex([to_period(o) for o in origins], freq="M").to_timestamp(how="end")
    pos = pi_daily.index.searchsorted(month_ends, side="right") - 1
    if (pos < 0).any():
        raise ValueError("the filter does not cover every origin month")
    pi = pi_daily.to_numpy()[pos]
    p_stress = pi[:, -1] if pi.shape[1] > 1 else np.zeros(len(pos))
    return pd.DataFrame({"p_stress": p_stress, "state": np.argmax(pi, axis=1)},
                        index=pd.Index(origins, name="origin"))


# ------------------------------------------------------------------ model
class RegimeModel:
    """`regime="hmmK"`: K-state GaussianHMM (diagonal covariance) on raw daily ρ̄, fitted once
    with `random_state=0`, states relabelled so μ_0 < … < μ_{K−1}. `regime="hmmK:<set>"`: the same
    on the columns of an input set (full covariance, standardised on the fitting days, see
    `inputs.py`), states ordered by the first column. `regime="off"`: no HMM, one state."""

    def __init__(self, regime: str = "hmm2", n_iter: int = 200, tol: float = 1e-4, random_state: int = 0):
        self.K, self.columns = parse_regime(regime)
        self.regime, self.n_iter, self.tol, self.random_state = regime, n_iter, tol, random_state

    @property
    def n_states(self) -> int:
        return self.K

    def _obs(self, M: pd.DataFrame) -> np.ndarray:
        """(D, k) observations of the days of `M`, transformed and standardised as at fit time."""
        return (observations(M, self.columns) - self.loc_) / self.scale_

    def fit(self, M: pd.DataFrame, start=None, end=None) -> "RegimeModel":
        """Fit on the input columns of the days in [start, end] (inclusive). Later days are never read."""
        start = M.index[0] if start is None else pd.Timestamp(start)
        end = M.index[-1] if end is None else pd.Timestamp(end)
        self.fit_start_, self.fit_end_ = start, end
        if self.K == 1:
            self.startprob_, self.transmat_ = np.ones(1), np.ones((1, 1))
            self.means_, self.sds_ = np.array([np.nan]), np.array([np.nan])
            self.means_full_, self.covars_ = np.full((1, 1), np.nan), np.full((1, 1, 1), np.nan)
            return self
        k = len(self.columns)
        self.loc_, self.scale_ = np.zeros(k), np.ones(k)
        X = observations(M.loc[(M.index >= start) & (M.index <= end)], self.columns)
        X = X[np.isfinite(X).all(axis=1)]
        if k > 1:                                   # standardise on the fitting days only
            sd = X.std(axis=0)
            self.loc_, self.scale_ = X.mean(axis=0), np.where(sd > 0, sd, 1.0)
            X = (X - self.loc_) / self.scale_
        hmm = GaussianHMM(n_components=self.K, covariance_type="diag" if k == 1 else "full",
                          n_iter=self.n_iter, tol=self.tol, random_state=self.random_state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hmm.fit(X)
            self.loglik_ = float(hmm.score(X))
        order = np.argsort(hmm.means_[:, 0], kind="stable")
        self.startprob_ = hmm.startprob_[order]
        self.transmat_ = hmm.transmat_[np.ix_(order, order)]
        self.means_full_ = hmm.means_[order]
        self.covars_ = hmm.covars_[order]
        self.means_ = self.means_full_[:, 0]                  # first column: orders the states
        self.sds_ = np.sqrt(self.covars_[:, 0, 0])
        self.n_obs_ = len(X)
        K = self.K
        n_cov = 1 if k == 1 else k * (k + 1) // 2
        self.n_params_ = K * (k + n_cov) + K * (K - 1) + (K - 1)    # means, covariances, P rows, start
        self.bic_ = -2 * self.loglik_ + self.n_params_ * np.log(len(X))   # score() is the total log-likelihood
        return self

    # -------------------------------------------------------------- outputs
    @property
    def params_(self) -> dict:
        """μ_s, σ_s and the stay probabilities p_ss of every state s (K = 2: the six parameters)."""
        out = {}
        for s in range(self.K):
            out.update({f"mu_{s}": self.means_[s], f"sigma_{s}": self.sds_[s], f"p_{s}{s}": self.transmat_[s, s]})
        return out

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
        if self.K == 1:
            return pd.DataFrame(1.0, index=Mw.index, columns=["pi_0"])
        pi = forward_filter(self._obs(Mw), self.startprob_, self.transmat_, self.means_full_, self.covars_)
        return pd.DataFrame(pi, index=Mw.index, columns=[f"pi_{s}" for s in range(self.K)])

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

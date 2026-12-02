"""HMM market-regime model with a hand-written forward filter.

hmmlearn is used only to estimate parameters. Probabilities used anywhere in
the pipeline come from `forward_filter`, which uses data up to t only.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import multivariate_normal

logging.getLogger("hmmlearn").setLevel(logging.ERROR)


def forward_filter(obs, startprob, transmat, means, covars) -> np.ndarray:
    """Filtered probabilities P(s_t | o_1..o_t) for a Gaussian HMM.

    obs: (T, d). Returns (T, S). Causal: row t depends on obs[:t+1] only.
    """
    obs = np.atleast_2d(np.asarray(obs, dtype=float))
    T, S = obs.shape[0], len(startprob)
    logb = np.empty((T, S))
    for s in range(S):
        mvn = multivariate_normal(means[s], covars[s], allow_singular=True)
        logb[:, s] = np.atleast_1d(mvn.logpdf(obs))
    out = np.empty((T, S))
    for t in range(T):
        prior = startprob if t == 0 else out[t - 1] @ transmat
        lik = np.exp(logb[t] - logb[t].max())
        a = prior * lik
        total = a.sum()
        out[t] = a / total if total > 0 else np.full(S, 1.0 / S)
    return out


class RegimeModel:
    """Gaussian HMM (full covariance) fitted on the columns of M.

    States are sorted by the mean of `sort_col` after every fit, so state 0 is
    the calmest and state S-1 the most stressed (sort_col must rise with stress).
    """

    def __init__(self, n_states: int = 2, sticky: float = 10.0, sort_col: str | None = None,
                 n_init: int = 3, n_iter: int = 200, random_state: int = 0):
        self.n_states = n_states
        self.sticky = sticky
        self.sort_col = sort_col
        self.n_init = n_init
        self.n_iter = n_iter
        self.random_state = random_state

    def _standardize(self, M: pd.DataFrame) -> np.ndarray:
        return ((M[self.cols_] - self.mu_) / self.sd_).to_numpy(dtype=float)

    def fit(self, M_train: pd.DataFrame) -> "RegimeModel":
        self.cols_ = list(M_train.columns)
        sort_col = self.sort_col if self.sort_col is not None else self.cols_[0]
        self.mu_ = M_train[self.cols_].mean()
        sd = M_train[self.cols_].std(ddof=0)
        self.sd_ = sd.where(sd > 0, 1.0)
        obs = self._standardize(M_train)
        S = self.n_states
        prior = 1.0 + self.sticky * np.eye(S)
        best, best_score = None, -np.inf
        for k in range(self.n_init):
            hmm = GaussianHMM(n_components=S, covariance_type="full", n_iter=self.n_iter,
                              random_state=self.random_state + k, transmat_prior=prior,
                              min_covar=1e-4)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                hmm.fit(obs)
                score = hmm.score(obs)
            if score > best_score:
                best, best_score = hmm, score
        order = np.argsort(best.means_[:, self.cols_.index(sort_col)])
        self.startprob_ = best.startprob_[order]
        self.transmat_ = best.transmat_[np.ix_(order, order)]
        self.means_ = best.means_[order]
        self.covars_ = best.covars_[order]
        self.score_ = best_score
        return self

    def filter(self, M: pd.DataFrame) -> pd.DataFrame:
        """Filtered probabilities pi_t for every row of M (run in time order)."""
        M = M.sort_index()
        pi = forward_filter(self._standardize(M), self.startprob_, self.transmat_,
                            self.means_, self.covars_)
        return pd.DataFrame(pi, index=M.index, columns=[f"pi_{s}" for s in range(self.n_states)])

    def ahead(self, pi: pd.DataFrame, h: int = 21) -> pd.DataFrame:
        """Regime mix h days ahead: pi_t @ P^h."""
        P = np.linalg.matrix_power(self.transmat_, h)
        out = pi.to_numpy() @ P
        return pd.DataFrame(out, index=pi.index, columns=[f"pit_{s}" for s in range(self.n_states)])

    def regime_mix(self, M: pd.DataFrame, h: int = 21) -> pd.DataFrame:
        """pi-tilde (21-day-ahead mix) for every day in M."""
        return self.ahead(self.filter(M), h)

    def expected_durations(self) -> np.ndarray:
        return 1.0 / (1.0 - np.diag(self.transmat_))

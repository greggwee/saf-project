"""Coefficient and leaf-equality tests for Leg 2, by sample splitting (SPEC significance/).

The structure (tree, lasso support) is fixed on the train window; θ is
refitted without penalty on the window's validation months, and the tests run
there (Wasserman and Roeder, 2009). Covariances are Driscoll–Kraay (scores
summed over all pairs of a month, Newey–West over months), sandwich form with
the NLS Jacobian on the tanh link. Critical values: t(T − 1) for coefficients;
a fixed-b F for the leaf-equality Wald test (see `leaf_equality_test`).
T = number of validation months.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..grouping import build_split_vars
from ..models.base import origin_ordinals
from ..models.nls import _f
from ..penalty import Penalty
from ..models.nls import fit_leaves
from .hac import driscoll_kraay, hac_meat, nw_bandwidth


def _state_rows(model, X, ctx, state):
    origin = origin_ordinals(X.index)
    st = ctx.clusters.state.reindex(origin).to_numpy()
    return st == state, origin


def _unpenalized(F, y, link):
    th, _ = fit_leaves(F, y, np.zeros(len(y), int), 1, Penalty(0.0, 0.0, 0.0), link)
    return th[0]


def _jac_resid(F, y, th, link):
    fu, df = _f(F @ th, link)
    return F * df[:, None], y - fu


def coefficient_tests(model, X: pd.DataFrame, y: pd.Series, Z: pd.DataFrame, ctx, feature_names,
                      window: int | None = None, alpha: float = 0.05, bootstrap: bool = False,
                      n_boot: int = 199, block: int = 3, seed: int = 0) -> pd.DataFrame:
    """Per state and leaf: unpenalized refit on the given (validation) rows on the train support,
    Driscoll–Kraay standard errors, t(T − 1) p-values. One row per (state, leaf, coefficient)."""
    names = np.array(["intercept", *feature_names])
    Xv = X.to_numpy(np.float64)
    F_all = model.std_.design(Xv)
    S_all = build_split_vars(Z, model.split_names_)
    yv = y.to_numpy(np.float64)
    rows = []
    for s, tree in enumerate(model.partition_.trees):
        on, origin = _state_rows(model, X, ctx, s)
        if not on.any():
            continue
        leaf = tree.apply(S_all[on])
        for l in range(tree.n_leaves):
            m = np.flatnonzero(on)[leaf == l]
            support = np.flatnonzero(model.theta_[s][l] != 0)
            support = np.union1d([0], support)
            months = origin[m]
            T = len(np.unique(months))
            if T < 3 or len(m) <= len(support):
                continue
            F = F_all[m][:, support]
            th = _unpenalized(F, yv[m], model.link)
            J, e = _jac_resid(F, yv[m], th, model.link)
            V, T = driscoll_kraay(J, e, months)
            se = np.sqrt(np.maximum(np.diag(V), 0.0))
            if bootstrap:
                se = _block_bootstrap_se(F, yv[m], months, model.link, n_boot, block, seed)
            tstat = np.where(se > 0, th / np.where(se > 0, se, 1.0), np.nan)
            p = 2 * stats.t.sf(np.abs(tstat), T - 1)
            for k, c in enumerate(support):
                rows.append({"window": window, "state": s, "leaf": l, "feature": names[c], "coef": th[k],
                             "se": se[k], "t": tstat[k], "p_value": p[k], "T": T, "n": len(m),
                             "significant": bool(p[k] < alpha), "bootstrap": bootstrap})
    return pd.DataFrame(rows)


def _block_bootstrap_se(F, y, months, link, n_boot, block, seed):
    """Moving-block bootstrap over months (block = 3): SE of the unpenalized refit."""
    rng = np.random.default_rng(seed)
    codes, inv = np.unique(months, return_inverse=True)
    T = len(codes)
    by_month = [np.flatnonzero(inv == k) for k in range(T)]
    starts = np.arange(T - block + 1)
    est = []
    for _ in range(n_boot):
        pick = []
        while len(pick) < T:
            a = rng.choice(starts)
            pick.extend(range(a, a + block))
        idx = np.concatenate([by_month[k] for k in pick[:T]])
        est.append(_unpenalized(F[idx], y[idx], link))
    return np.std(np.array(est), axis=0, ddof=1)


def leaf_equality_test(model, X: pd.DataFrame, y: pd.Series, Z: pd.DataFrame, ctx, state: int,
                       max_q: int | None = None, min_months: int = 6) -> dict | None:
    """Wald test that all leaves of `state` share one θ, on the given (validation) rows.

    Each leaf is refitted without penalty on a common set of coefficients: the
    intercept plus the train-support features with the largest |θ̄| (size-weighted
    centre, standardised scale), capped so that q = (L − 1)·k ≤ max(1, (T − 1) // 3)
    — the Driscoll–Kraay covariance has rank at most T. Driscoll–Kraay covariance of
    the stacked θ (scores of all leaves summed per month). Reference distribution:
    Sun's (2014) fixed-b F approximation for the Bartlett kernel,
    (ν − q + 1)/ν · W/q ~ F(q, ν − q + 1) with ν = 3T / (2(L + 1)); the spec's
    F(q, T − 1) is oversized at T = 12 (about 33% at the 5% level, DECISIONS.md) and is
    reported as `p_value_F_T1`.
    """
    tree = model.partition_.trees[state]
    L = tree.n_leaves
    if L < 2:
        return None
    on, origin = _state_rows(model, X, ctx, state)
    idx = np.flatnonzero(on)
    if len(idx) == 0:
        return None
    F_all = model.std_.design(X.to_numpy(np.float64)[idx])
    yv = y.to_numpy(np.float64)[idx]
    months = origin[idx]
    leaf = tree.apply(build_split_vars(Z, model.split_names_)[idx])
    T = len(np.unique(months))
    if T < min_months:                            # too few validation months in this state
        return None
    nu = fixed_b_dof(T)
    cap = max_q if max_q is not None else max(1, min((T - 1) // 3, int(np.floor(nu)) - 1))
    k = max(1, cap // (L - 1))
    th_tr = model.theta_[state]
    w = model.leaf_sizes_[state] / model.leaf_sizes_[state].sum()
    centre = np.abs(w @ th_tr)
    support = np.flatnonzero((th_tr[:, 1:] != 0).any(0)) + 1
    ranked = support[np.argsort(-centre[support], kind="stable")]
    cols = np.concatenate([[0], ranked[: k - 1]]).astype(int)
    p = len(cols)
    thetas, Js, es = [], [], []
    for l in range(L):
        m = leaf == l
        if m.sum() <= p:
            return None
        F = F_all[m][:, cols]
        th = _unpenalized(F, yv[m], model.link)
        J, e = _jac_resid(F, yv[m], th, model.link)
        thetas.append(th); Js.append((m, J)); es.append(e)
    # stacked scores: row r of leaf l contributes J_r e_r to block l
    n = len(yv)
    Jbig = np.zeros((n, L * p))
    ebig = np.zeros(n)
    B = np.zeros((L * p, L * p))
    for l, ((m, J), e) in enumerate(zip(Js, es)):
        Jbig[np.flatnonzero(m), l * p:(l + 1) * p] = J
        ebig[np.flatnonzero(m)] = e
        B[l * p:(l + 1) * p, l * p:(l + 1) * p] = J.T @ J
    V, T = driscoll_kraay(Jbig, ebig, months, bread=B)
    theta = np.concatenate(thetas)
    R = np.zeros(((L - 1) * p, L * p))
    for l in range(1, L):
        R[(l - 1) * p:l * p, l * p:(l + 1) * p] = np.eye(p)
        R[(l - 1) * p:l * p, 0:p] = -np.eye(p)
    r = R @ theta
    RVR = R @ V @ R.T
    W = float(r @ np.linalg.pinv(RVR) @ r)
    q = max(int(np.linalg.matrix_rank(RVR)), 1)
    df2 = nu - q + 1
    Fstat = df2 / nu * W / q                      # Sun (2014) fixed-b F approximation (Bartlett)
    return {"state": state, "n_leaves": L, "coefs": cols.tolist(), "q": q, "T": T, "wald": W,
            "F": Fstat, "df": (q, df2), "p_value": float(stats.f.sf(Fstat, q, df2)),
            "p_value_F_T1": float(stats.f.sf(W / q, q, T - 1)), "bandwidth": nw_bandwidth(T)}


def fixed_b_dof(T: int) -> float:
    """Equivalent degrees of freedom of the Bartlett HAC variance with the bandwidth rule,
    ν = 3T / (2(L + 1)) (Sun 2014): 6 for T = 12, 41.4 for T = 138."""
    return 3.0 * T / (2.0 * (nw_bandwidth(T) + 1))


def coefficient_stability(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Across windows, per (state, feature): share of windows in which the coefficient is
    significant, and share whose sign agrees with the majority sign (BLT Fig. 4 counterpart).
    Leaves are averaged within a window first (n-weighted)."""
    if not tables:
        return pd.DataFrame()
    df = pd.concat([t for t in tables if len(t)], ignore_index=True)
    if df.empty:
        return df
    g = df.groupby(["window", "state", "feature"])
    per = pd.DataFrame({"coef": g.apply(lambda d: np.average(d["coef"], weights=d["n"]), include_groups=False),
                        "significant": g["significant"].any()}).reset_index()
    out = []
    for (s, f), d in per.groupby(["state", "feature"]):
        sign = np.sign(d["coef"])
        major = 1.0 if (sign > 0).sum() >= (sign < 0).sum() else -1.0
        out.append({"state": s, "feature": f, "n_windows": len(d),
                    "share_significant": float(d["significant"].mean()),
                    "share_majority_sign": float((sign == major).mean())})
    return pd.DataFrame(out)

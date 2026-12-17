"""Pair-month panel: the 25 realized-correlation features of month t, target RC(t+1), weights.

For month t with feature date tau (last NYSE session of t) and universe U_t (S&P 500 members at
tau, see :func:`saf.links.members_at`), every pair i < j of U_t gets (Bollerslev, Li & Tang 2026,
Section 3 and appendix A):

- RC_d, RC_w, RC_m and RCneg_d/w/m: (semi)correlations of day tau, the last 5 sessions, month t;
- ExpRC_h, ExpRCneg_h, h in d/w/m/q: exponentially weighted (centre of mass 1/5/21/63 sessions)
  over the exact window of the last 500 sessions, missing days dropped and weights renormalised;
- ExpScRC_h, ExpScRCneg_h: mean of the Exp feature over the pairs of the same GICS sector, 0
  across sectors or when a sector is unknown;
- FRC_d, FRC_w, FRC_m: factor-driven correlations (:mod:`saf.factor`);
- target_RC_next: nullable RC_m of month t+1 for the same pair. Target availability never
  determines the origin pair rows or their weights.

Every correlation is clipped to [-1, 1]. Features are raw: no standardisation, no winsorisation.
"""
import numpy as np
import pandas as pd

from saf.factor import factor_correlation
from saf.realized import EXP_COM, EXP_WINDOW, MIN_DAYS, WEEK_DAYS, Window, exp_weights

HAR = ["RC_d", "RC_w", "RC_m", "RCneg_d", "RCneg_w", "RCneg_m"]
FRC = ["FRC_d", "FRC_w", "FRC_m"]
EXP = [f"ExpRC_{h}" for h in EXP_COM] + [f"ExpRCneg_{h}" for h in EXP_COM]
EXPSC = [f"ExpScRC_{h}" for h in EXP_COM] + [f"ExpScRCneg_{h}" for h in EXP_COM]
FEATURES = HAR + FRC + EXP + EXPSC
TARGET = "target_RC_next"
COLUMNS = (["month", "permno_i", "permno_j", "sector_i", "sector_j"] + FEATURES + [TARGET]
           + ["w_vw", "mcap_i", "mcap_j", "hist_days_min", "n_days_month"])


def horizon_windows(win, month_start):
    """Sub-windows of ``win`` (ending at tau) for horizons d, w, m."""
    n_month = int((win.dates >= np.datetime64(pd.Timestamp(month_start))).sum())
    return {"d": win.tail(1), "w": win.tail(WEEK_DAYS), "m": win.tail(n_month)}


def realized_features(win, month_start):
    """N x N HAR and Exp feature matrices from the 500-session window ``win`` ending at tau.

    Returns (features dict name -> N x N, covariances dict h -> N x N pair-average RCov^h for FRC,
    kept-day counts dict h -> (N,), n_days_month N x N common kept days in month t).
    """
    feats, covs, kept = {}, {}, {}
    hw = horizon_windows(win, month_start)
    for h, w in hw.items():
        ones = np.ones(len(w.dates))
        feats[f"RC_{h}"] = w.correlation(ones, negative=False, min_days=MIN_DAYS[h])
        feats[f"RCneg_{h}"] = w.correlation(ones, negative=True, min_days=MIN_DAYS[h])
        covs[h] = w.covariance(ones)
        kept[h] = w.kept_days()
    for h, com in EXP_COM.items():
        wts = exp_weights(com, len(win.dates))
        feats[f"ExpRC_{h}"] = win.correlation(wts, negative=False)
        feats[f"ExpRCneg_{h}"] = win.correlation(wts, negative=True)
    return feats, covs, kept, hw["m"].common_days()


def sector_features(feats, sectors):
    """ExpSc matrices: for each Exp feature and sector S, the mean over pairs i < j with both stocks
    in S (NaN ignored) on those pairs; 0 across sectors or when the sector is 0 (unknown)."""
    sectors = np.asarray(sectors)
    out = {}
    same = (sectors[:, None] == sectors[None, :]) & (sectors[:, None] != 0)
    iu = np.triu_indices(len(sectors), 1)
    for name in EXP:
        F = feats[name]
        M = np.zeros_like(F)
        for s in np.unique(sectors[sectors != 0]):
            m = sectors == s
            pair = m[iu[0]] & m[iu[1]]
            mean = np.nanmean(F[iu][pair]) if pair.any() and np.isfinite(F[iu][pair]).any() else np.nan
            M[np.ix_(m, m)] = mean
        out[name.replace("Exp", "ExpSc", 1)] = np.where(same, M, 0.0)
    return out


def frc_features(covs, kept, L):
    """FRC_d/w/m from pair-average covariances; a stock's row is valid when it is kept on at least
    MIN_DAYS[h] days of the horizon. Returns (dict, dict h -> number of NaN entries set to 0)."""
    out, filled = {}, {}
    for h, C in covs.items():
        valid = (kept[h] >= MIN_DAYS[h]) & (np.diag(C) > 0)
        out[f"FRC_{h}"], filled[h] = factor_correlation(C, L, valid)
    return out, filled


def target_matrix(next_window):
    """RC_m of month t+1 (N x N): all sessions of t+1, >= MIN_DAYS['m'] common kept days."""
    return next_window.correlation(np.ones(len(next_window.dates)), min_days=MIN_DAYS["m"])


def pair_table(month, permnos, mats, sectors, mcap, hist_days, n_days_month):
    """All origin-universe pairs (i < j) of month t for :data:`COLUMNS`.

    ``mats``: name -> N x N for FEATURES and TARGET; ``sectors`` (N,) int; ``mcap`` (N,) market cap
    at tau ($ thousands); ``hist_days`` (N,) kept sessions in the 500-session window;
    ``n_days_month``: N x N common kept days in month t. ``w_vw`` = product of the two caps, each
    capped at the 90th percentile of the month's universe, normalised over all origin pairs.
    Missing future targets remain NaN, including a completely unobserved next month. Missing
    origin features are retained here and receive a separate model-input eligibility mask later.
    """
    N = len(permnos)
    i, j = np.triu_indices(N, 1)
    mc = np.asarray(mcap, dtype=np.float64)
    cap = np.nanquantile(mc, 0.9) if np.isfinite(mc).any() else np.nan
    mw = np.minimum(mc, cap)
    df = pd.DataFrame({"month": pd.Period(month, freq="M").to_timestamp(),
                       "permno_i": permnos[i].astype(np.int64), "permno_j": permnos[j].astype(np.int64),
                       "sector_i": np.asarray(sectors)[i].astype(np.int8),
                       "sector_j": np.asarray(sectors)[j].astype(np.int8)})
    for name in FEATURES + [TARGET]:
        df[name] = mats[name][i, j].astype(np.float32)
    w = mw[i] * mw[j]
    total = np.nansum(w)
    df["w_vw"] = w / total if total > 0 else np.nan
    df["mcap_i"], df["mcap_j"] = mc[i], mc[j]
    df["hist_days_min"] = np.minimum(hist_days[i], hist_days[j]).astype(np.int16)
    df["n_days_month"] = n_days_month[i, j].astype(np.int16)
    df["month"] = df["month"].dt.date
    return df[COLUMNS]


def load_window(blocks, permnos, tau, n_days=EXP_WINDOW):
    """Window of the last ``n_days`` sessions up to ``tau`` from chronological DailyBlocks."""
    return Window.from_blocks(blocks, permnos, end=tau).tail(n_days)

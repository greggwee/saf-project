"""HMM input sets: which daily columns of `M` feed the regime model, and how they are transformed.

A regime name is "off", "hmm2" (the default input set, ρ̄ = `rc_ew` alone) or "hmm2:<set>", where
<set> is a key of :data:`INPUT_SETS` or a "+"-joined list of `M` columns ("hmm2:rc_ew+rv_ew").
The first column orders the states (state 1 = the larger mean of that column = stress), so a set
starts with a column that rises in stress.

One column is used as it is (raw values, diagonal covariance: the original model). With two or more
columns every column listed in :data:`FISHER` is arctanh-transformed, then every column is
standardised with the mean and standard deviation of the fitting days, and the Gaussian emissions
have a full covariance. The standardisation uses the fitting days only, so it is causal.

The extra columns come from `regime_daily.parquet` (``data/scripts/build_regime_features.py``).
"""
from __future__ import annotations

import numpy as np

DEFAULT_SET = "A"

#: Named sets. Letters follow the shortlist of the HMM input discussion; "d" adds the VIX change.
INPUT_SETS: dict[str, tuple[str, ...]] = {
    "A": ("rc_ew",),
    "B": ("rc_ew", "rv_ew"),
    "C": ("rc_ew", "rc_vw", "rc_disp"),
    "D": ("rc_ew", "rc_disp", "rv_ew"),
    "Dd": ("rc_ew", "rc_disp", "rv_ew", "dvix_5"),
    "E": ("rc_ew", "rc_vw", "rc_disp", "rv_ew"),
    "F": ("rc_ew", "pc2_5_share", "mkt_vol_21"),
    "Fd": ("rc_ew", "pc2_5_share", "mkt_vol_21", "dvix_5"),
    "G": ("rc_ew", "pc2_5_share", "mkt_vol_21", "rho_res_63"),
}

#: Correlation-type columns (in (-1, 1)) that get the Fisher transform in multi-column sets.
FISHER = frozenset({"rc_ew", "rc_vw", "rho_63", "rho_res_63"})
_CLIP = 1.0 - 1e-6


def parse_regime(name: str) -> tuple[bool, tuple[str, ...]]:
    """(uses an HMM, input columns) of a regime name; ValueError if the name is not valid."""
    if name == "off":
        return False, ()
    if name == "hmm2":
        return True, INPUT_SETS[DEFAULT_SET]
    if name.startswith("hmm2:"):
        spec = name[len("hmm2:"):]
        cols = INPUT_SETS[spec] if spec in INPUT_SETS else tuple(c for c in spec.split("+") if c)
        if cols and len(set(cols)) == len(cols) and (spec in INPUT_SETS or all(c.isidentifier() for c in cols)):
            return True, cols
    raise ValueError(f"regime must be 'off', 'hmm2' or 'hmm2:<set>' with <set> in {sorted(INPUT_SETS)} "
                     f"or columns joined by '+', not {name!r}")


def observations(M, columns) -> np.ndarray:
    """(D, k) float array of the input columns of `M` (daily, date-indexed), before standardising.

    Single column: raw values. Several: Fisher transform of the columns in :data:`FISHER`.
    """
    missing = [c for c in columns if c not in M.columns]
    if missing:
        raise KeyError(f"HMM input column(s) {missing} are not in the daily panel M "
                       f"(have {list(M.columns)}); build regime_daily.parquet for the extra inputs")
    X = M[list(columns)].to_numpy(np.float64).copy()
    if len(columns) > 1:
        for k, c in enumerate(columns):
            if c in FISHER:
                X[:, k] = np.arctanh(np.clip(X[:, k], -_CLIP, _CLIP))
    return X

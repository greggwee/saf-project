"""HMM input sets: which daily columns of `M` feed the regime model, and how they are transformed.

A regime name is "off", "hmmK" (K >= 2 states on the default input set, ρ̄ = `rc_ew` alone) or
"hmmK:<set>", where <set> is a key of :data:`INPUT_SETS` or a "+"-joined list of `M` columns
("hmm2:rc_ew+rv_ew"). The first column orders the states (state K − 1 = the largest mean of that
column = stress), so a set starts with a column that rises in stress.

One column is used as it is (raw values, diagonal covariance: the original model). With two or more
columns every column listed in :data:`FISHER` is arctanh-transformed, then every column is
standardised with the mean and standard deviation of the fitting days, and the Gaussian emissions
have a full covariance. The standardisation uses the fitting days only, so it is causal.

The extra columns come from `regime_daily.parquet` (``data/scripts/build_regime_features.py``).
"""
from __future__ import annotations

import re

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


def parse_regime(name: str) -> tuple[int, tuple[str, ...]]:
    """(number of states K, input columns) of a regime name; ValueError if the name is not valid.

    "off" -> (1, ()); "hmmK" -> (K, default set); "hmmK:<set>" -> (K, columns of <set>).
    """
    if name == "off":
        return 1, ()
    m = re.fullmatch(r"hmm(\d+)(?::(.+))?", str(name))
    if m and int(m.group(1)) >= 2:
        K, spec = int(m.group(1)), m.group(2)
        if spec is None:
            return K, INPUT_SETS[DEFAULT_SET]
        cols = INPUT_SETS[spec] if spec in INPUT_SETS else tuple(c for c in spec.split("+") if c)
        if cols and len(set(cols)) == len(cols) and (spec in INPUT_SETS or all(c.isidentifier() for c in cols)):
            return K, cols
    raise ValueError(f"regime must be 'off', 'hmmK' or 'hmmK:<set>' (K >= 2) with <set> in "
                     f"{sorted(INPUT_SETS)} or columns joined by '+', not {name!r}")


def input_spec(name: str) -> str | None:
    """The "<set>" part of a regime name ("hmm3:D" -> "D"; "hmm2", "off" -> None)."""
    parse_regime(name)
    return name.split(":", 1)[1] if ":" in name else None


def with_states(name: str, k: int) -> str:
    """The regime with the same input set and k states ("hmm3:D", 2 -> "hmm2:D"; k <= 1 -> "off")."""
    if k <= 1:
        return "off"
    spec = input_spec(name)
    return f"hmm{k}" if spec is None else f"hmm{k}:{spec}"


def expand_regimes(regimes, sets=(DEFAULT_SET,)) -> tuple[str, ...]:
    """Every HMM regime of `regimes` once per input set of `sets`, "off" first and kept once.

    expand_regimes(("off", "hmm2", "hmm3"), ("A", "D")) ->
    ("off", "hmm2", "hmm2:D", "hmm3", "hmm3:D"). Set "A" (the default) gives the plain "hmmK".
    """
    out = ["off"]
    for r in regimes:
        K = parse_regime(r)[0]
        if K == 1:
            continue
        for s in sets:
            out.append(f"hmm{K}" if s == DEFAULT_SET else f"hmm{K}:{s}")
    for name in out:
        parse_regime(name)
    return tuple(dict.fromkeys(out))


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

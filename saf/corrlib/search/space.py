"""Configurations and the hyperparameter space (SPEC "Hyperparameters and search").

Sets: 1 = HMM, 2.1 = Leg 1 (tree models), 2.2 = Leg 2 (model tree and local
regressions). Every grid contains the "off" value of every component.

Three search modes:
  `mode="grid"`   (the `default` space) every grid point of each stage, then every on/off
                  permutation of the components (full ablation);
  `mode="random"` (the `fast` space) a fixed number of draws per stage from the continuous
                  ranges (log-uniform for scale parameters), then a one-at-a-time ablation
                  of the best configurations.
  `mode="coordinate"` (the `leg2` space) a staged coordinate search over fixed grids: HMM on/off,
                  tree on/off, then sweeps of λ_var, λ and ρ one at a time (`n_passes` passes),
                  per-leaf tuning on/off, then a one-at-a-time ablation of `components`.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from ..regime.hmm import n_states_of

#: Leg 2 feature sets: the 25 raw features, or the same features from denoised daily covariances.
FEATURE_SETS = ("raw", "denoised")

#: Components that can be switched off, for ablation and the "simplest" rule.
COMPONENTS = ("hmm", "tree", "var", "enet", "link", "per_leaf", "psd", "denoised", "leg1", "leg2")

#: One line per component, for the tables (what "on" means).
COMPONENT_LABELS = {
    "hmm": "HMM regimes (K >= 2 states)",
    "tree": "Model tree on the feature space (more than one leaf)",
    "var": "Cross-leaf shrinkage (lambda_var > 0)",
    "enet": "Elastic net (lambda > 0)",
    "link": "tanh link (off: identity)",
    "per_leaf": "Per-leaf elastic-net tuning",
    "psd": "PSD constraint in training",
    "denoised": "Leg 2 on denoised features (BMN daily covariances)",
    "leg1": "Leg 1: tree ensemble (GBT or RF)",
    "leg2": "Leg 2: local linear model tree",
}


@dataclass(frozen=True)
class Config:
    """One full configuration of a window's model."""

    # set 1: HMM
    regime: str = "off"                     # off | hmmK | hmmK:<input set> (regime/inputs.py)
    # set 2.1: Leg 1
    leg1: str = "off"                       # gbt | rf | off
    leg1_params: tuple = ()                 # sorted (name, value) pairs
    # set 2.2: Leg 2
    leg2: bool = True
    max_leaves: int = 1
    min_leaf_pairs: int = 1000
    lam_var: float = 0.0
    lam: float = 0.0
    rho: float = 0.5
    link: str = "tanh"
    per_leaf: bool = False
    psd: bool = False                       # PSD constraint on the training matrices
    penalized_splits: bool = False          # tree splits on the penalized objective (grouping/tree.py)
    features: str = "raw"                   # Leg 2's feature set: raw | denoised (Panel.Xd)
    split_lam_var: float | None = None      # λ_var in the penalized split search (None: lam_var)

    def __post_init__(self):
        if self.leg1 == "off" and not self.leg2:
            raise ValueError("at least one leg must be on")
        n_states_of(self.regime)            # validates the name
        if self.features not in FEATURE_SETS:
            raise ValueError(f"features must be one of {FEATURE_SETS}")

    @property
    def n_states(self) -> int:
        return n_states_of(self.regime)

    # ---------------------------------------------------------------- keys
    @property
    def regime_key(self) -> str:
        return self.regime

    @property
    def leg1_key(self) -> tuple | None:
        return None if self.leg1 == "off" else (self.regime_key, self.leg1, self.leg1_params)

    @property
    def tree_key(self) -> tuple:
        src = () if self.features == "raw" else (self.features,)
        if self.max_leaves <= 1:
            return (self.regime_key, 1, 0) + src
        rule = ("penalized", float(self.growth_lam_var)) if self.penalized_splits else ()
        return (self.regime_key, self.max_leaves, self.min_leaf_pairs) + rule + src

    @property
    def leg2_key(self) -> tuple | None:
        if not self.leg2:
            return None
        var = self.lam_var if self.max_leaves > 1 else 0.0
        rho = self.rho if self.lam > 0 else 0.0
        return (self.tree_key, float(var), float(self.lam), float(rho), self.link, self.per_leaf, self.psd)

    @property
    def key(self) -> tuple:
        return (self.leg1_key, self.leg2_key)

    @property
    def growth_lam_var(self) -> float:
        """λ_var the tree is grown with (penalized splits): `split_lam_var`, else the leaf fit's."""
        return self.lam_var if self.split_lam_var is None else self.split_lam_var

    # ---------------------------------------------------------------- components
    def on(self) -> dict:
        """Which components are switched on (only those that are relevant)."""
        l2 = self.leg2
        return {"hmm": self.regime != "off",
                "tree": l2 and self.max_leaves > 1,
                "var": l2 and self.max_leaves > 1 and self.lam_var > 0,
                "enet": l2 and self.lam > 0,
                "link": l2 and self.link == "tanh",
                "per_leaf": l2 and self.per_leaf,
                "psd": l2 and self.psd,
                "denoised": l2 and self.features == "denoised",
                "leg1": self.leg1 != "off",
                "leg2": l2}

    @property
    def complexity(self) -> int:
        """Components switched on; each HMM state beyond two counts as one more."""
        return self.complexity_of(COMPONENTS)

    def complexity_of(self, components) -> int:
        """`complexity` counting only `components` (a search space's own on/off components)."""
        on = self.on()
        return sum(on[c] for c in components) + (max(self.n_states - 2, 0) if "hmm" in components else 0)

    def leg1_kwargs(self) -> dict:
        return {"kind": self.leg1, **dict(self.leg1_params)}

    def leg2_kwargs(self) -> dict:
        return dict(max_leaves=self.max_leaves, min_leaf_pairs=self.min_leaf_pairs, lam_var=self.lam_var,
                    lam=self.lam, rho=self.rho, link=self.link, per_leaf_penalty=self.per_leaf, psd=self.psd,
                    penalized_splits=self.penalized_splits, split_lam_var=self.split_lam_var)

    def label(self) -> str:
        parts = [f"regime={self.regime}"]
        if self.leg1 != "off":
            parts.append(self.leg1 + "(" + ",".join(f"{k}={v}" for k, v in self.leg1_params) + ")")
        if self.leg2:
            parts.append(f"L2[L={self.max_leaves}" + (f",mp={self.min_leaf_pairs}" if self.max_leaves > 1 else "")
                         + (f",pen-splits(var={self.growth_lam_var:g})" if self.penalized_splits and self.max_leaves > 1
                            else "")
                         + f",var={self.lam_var:g},lam={self.lam:g},rho={self.rho:g},{self.link}"
                         + (",per-leaf" if self.per_leaf else "") + (",psd" if self.psd else "")
                         + (",denoised" if self.features == "denoised" else "") + "]")
        return " ".join(parts)

    def describe(self) -> str:
        """Plain-language description for tables, e.g. 'HMM K=3; Leg 2: 4 leaves, tanh, lasso 1e-3, PSD'."""
        parts = ["no regimes" if self.regime == "off" else f"HMM K={self.n_states}"]
        if self.leg1 != "off":
            p = dict(self.leg1_params)
            if self.leg1 == "gbt":
                parts.append(f"GBT (lr {p.get('learning_rate', '')}, {p.get('num_leaves', '')} leaves, "
                             f"min child {p.get('min_child_samples', '')})")
            else:
                parts.append(f"RF (min leaf {p.get('min_samples_leaf', '')}, max feat. {p.get('max_features', '')})")
        if self.leg2:
            bits = [f"{self.max_leaves} " + ("leaves" if self.max_leaves > 1 else "leaf")]
            if self.max_leaves > 1 and self.lam_var > 0:
                bits.append(f"shrink {self.lam_var:g}")
            if self.lam > 0:
                kind = "lasso" if self.rho == 1 else "ridge" if self.rho == 0 else f"enet rho {self.rho:g}"
                bits.append(f"{kind} {self.lam:g}")
            else:
                bits.append("no net")
            bits.append(self.link)
            if self.per_leaf:
                bits.append("per-leaf")
            if self.psd:
                bits.append("PSD")
            if self.features == "denoised":
                bits.append("denoised features")
            parts.append("local linear (" + ", ".join(bits) + ")")
        return "; ".join(parts)

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=list)

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)


def params(d: dict) -> tuple:
    return tuple(sorted(d.items()))


def _sig(x: float, digits: int = 2) -> float:
    """Round to `digits` significant digits (readable labels, stable cache keys)."""
    if x == 0 or not np.isfinite(x):
        return float(x)
    return float(round(x, -int(math.floor(math.log10(abs(x)))) + digits - 1))


def _loguniform(rng, lo, hi) -> float:
    return _sig(float(np.exp(rng.uniform(np.log(lo), np.log(hi)))))


def default_leg1_grid() -> list:
    """GBT: learning rate x leaves x min child rows; RF: min leaf rows x feature fraction."""
    return ([("gbt", params(dict(learning_rate=lr, num_leaves=nl, min_child_samples=mc)))
             for lr in (0.03, 0.1) for nl in (15, 63) for mc in (500, 5000)]
            + [("rf", params(dict(min_samples_leaf=m, max_features=f))) for m in (50, 1000) for f in (0.3, 0.6)])


@dataclass
class SearchSpace:
    """Ranges per set; the "off" value of every component is always included.

    Grid values (mode="grid") and continuous ranges (mode="random") describe the same space;
    see DECISIONS.md "Hyperparameter ranges" for why each range is where it is.
    """

    mode: str = "grid"                      # grid | random | coordinate
    # set 1
    regime: tuple = ("off", "hmm2", "hmm3", "hmm4")
    # set 2.1
    leg1: list = field(default_factory=default_leg1_grid)
    leg1_kinds: tuple = ("gbt", "rf")       # random mode: kinds to draw from
    # set 2.2
    max_leaves: tuple = (1, 2, 4, 8, 16)
    min_leaf_pairs: tuple = (1000, 5000)
    lam_var: tuple = (0.0, 1e-2, 1e-1, 1.0, 10.0, 100.0)
    lam: tuple = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
    rho: tuple = (0.0, 0.2, 0.5, 0.8, 1.0)
    link: tuple = ("tanh", "identity")
    per_leaf: tuple = (True, False)
    psd: tuple = (True, False)
    # random mode: draws per stage and continuous ranges
    n_random: dict = field(default_factory=lambda: {"leg1": 6, "tree": 5, "penalty": 12})
    lam_range: tuple = (1e-5, 1e-1)         # log-uniform
    lam_var_range: tuple = (1e-2, 1e2)      # log-uniform
    rho_range: tuple = (0.0, 1.0)
    min_leaf_pairs_range: tuple = (500, 10_000)
    gbt_ranges: dict = field(default_factory=lambda: {"learning_rate": (0.02, 0.2), "num_leaves": (7, 127),
                                                      "min_child_samples": (200, 20_000)})
    rf_ranges: dict = field(default_factory=lambda: {"min_samples_leaf": (20, 5000), "max_features": (0.2, 0.8)})
    p_zero: float = 0.2                     # random mode: probability of drawing the null of a penalty
    # shared
    stage1_lam: float = 1e-3                # "mid-range" penalties for stage 1 and the tree-size step
    stage1_rho: float = 0.5
    max_configs_per_stage: int | None = None  # grid mode: random subsample of a stage above this
    ablation: str | None = None             # permutations | one_off (default: by mode)
    max_train_pairs: int | None = 20_000
    min_pairs_per_pool: int = 500
    per_leaf_budget_frac: float = 0.2       # of the Leg 2 search time so far in the window
    leg_lam_grid: tuple | None = None       # per-leaf tuning grids (default: lam, rho above)
    leg_rho_grid: tuple | None = None
    lasso_benchmark: bool = True            # BLT-style pooled lasso (rho = 1, identity) on the lam grid
    full_grid: bool = False
    seed: int = 0
    # what the ablation and the "simplest model" rule count (a restricted space drops fixed ones)
    components: tuple = COMPONENTS
    # coordinate mode
    penalized_splits: bool = False          # every tree on the penalized split objective
    cv_tol: float = 0.0                     # tree size: fewest leaves within (1 + cv_tol) of the best path loss
    split_lam_var: tuple = (0.0, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)  # λ_var grid of the tree growth (step 2), DECISIONS 47
    n_passes: int = 2                       # sweeps of (λ_var, λ, ρ)
    features: tuple = ("raw",)              # Leg 2 feature sets compared (coordinate mode, after the HMM)
    max_path_evals: int | None = None       # penalized trees: subtree sizes scored on the path (None: all)
    min_rel_gain: float = 1e-4              # tree growth: a split must gain this share of its node's loss
    refresh_growth: float = 1.0             # penalized trees, λ_var > 0: full re-scoring when L grows ×this
    split_lam: float | None = None          # penalized trees: elastic-net λ while growing (None: the leaf λ)

    def __post_init__(self):
        if self.mode not in ("grid", "random", "coordinate"):
            raise ValueError("mode must be 'grid', 'random' or 'coordinate'")
        unknown = set(self.components) - set(COMPONENTS)
        if unknown:
            raise ValueError(f"unknown components {sorted(unknown)}")
        for r in self.regime:
            n_states_of(r)
        if self.ablation is None:
            self.ablation = "permutations" if self.mode == "grid" else "one_off"

    # ---------------------------------------------------------------- random draws
    def draw_leg1(self, rng) -> tuple:
        kind = self.leg1_kinds[rng.integers(len(self.leg1_kinds))]
        if kind == "gbt":
            g = self.gbt_ranges
            return kind, params(dict(learning_rate=_loguniform(rng, *g["learning_rate"]),
                                     num_leaves=int(round(_loguniform(rng, *g["num_leaves"]))),
                                     min_child_samples=int(round(_loguniform(rng, *g["min_child_samples"])))))
        r = self.rf_ranges
        return kind, params(dict(min_samples_leaf=int(round(_loguniform(rng, *r["min_samples_leaf"]))),
                                 max_features=_sig(float(rng.uniform(*r["max_features"])))))

    def draw_tree(self, rng) -> tuple[int, int]:
        sizes = [L for L in self.max_leaves if L > 1]
        L = int(sizes[rng.integers(len(sizes))]) if sizes else 1
        return L, int(round(_loguniform(rng, *self.min_leaf_pairs_range)))

    def draw_penalty(self, rng, with_var: bool) -> dict:
        var = 0.0 if (not with_var or rng.random() < self.p_zero) else _loguniform(rng, *self.lam_var_range)
        lam = 0.0 if rng.random() < self.p_zero else _loguniform(rng, *self.lam_range)
        rho = _sig(float(rng.uniform(*self.rho_range))) if lam > 0 else self.stage1_rho
        return dict(lam_var=var, lam=lam, rho=rho, link=self.link[rng.integers(len(self.link))],
                    psd=bool(self.psd[rng.integers(len(self.psd))]))


def default_space() -> SearchSpace:
    """The spec's default grids (legacy v1 models are not part of it)."""
    return SearchSpace()


def log_grid(lo: float, hi: float, n: int = 24, zero: bool = True) -> tuple:
    """0 (if `zero`) plus `n` log-spaced points from lo to hi, rounded to 2 significant digits."""
    pts = [_sig(float(x)) for x in np.logspace(np.log10(lo), np.log10(hi), n)]
    return tuple(dict.fromkeys(([0.0] if zero else []) + pts))


#: Leg 2 grids of the restricted search (DECISIONS.md, "Leg 2 grid").
LAM_VAR_GRID = log_grid(1e-2, 1e2, 14)                     # 15 values (DECISIONS 51)
LAM_GRID = log_grid(1e-5, 1e-1, 14)                        # 15 values
RHO_GRID = tuple(_sig(i / 14) for i in range(15))          # 0, 0.071, ..., 1 (15 values)
LEG2_SPLIT_LAM_VAR = (0.0, 1e-2, 1e-1)                     # growth λ_var in leg2 (DECISIONS 50)
LEG2_COMPONENTS = ("hmm", "tree", "var", "enet", "per_leaf", "denoised")


def leg2_space(**kw) -> SearchSpace:
    """Leg 2 only: Leg 1 off, tanh link, PSD constraint, a 100-leaf ceiling with 500-pair leaves and
    penalized splits grown at λ_var in {0, 1e-2, 1e-1}, 60,000 training pairs; searched: HMM, tree
    and per-leaf tuning on/off and λ_var, λ, ρ on their grids, by a staged coordinate search (grid.py).
    The 500-leaf ceiling and the 6-value growth grid (DECISIONS 47) are cut for cost (DECISIONS 50);
    pass max_leaves=(1, 100, 500), split_lam_var=SearchSpace.split_lam_var to restore them."""
    base = dict(mode="coordinate", regime=("off", "hmm2"), leg1=[], leg1_kinds=(), max_leaves=(1, 100),
                min_leaf_pairs=(500,), lam_var=LAM_VAR_GRID, lam=LAM_GRID, rho=RHO_GRID, link=("tanh",),
                per_leaf=(False, True), psd=(True,), max_train_pairs=60_000, components=LEG2_COMPONENTS,
                penalized_splits=True, features=("raw", "denoised"), stage1_lam=1e-3, stage1_rho=0.5,
                ablation="one_off", max_path_evals=60, min_rel_gain=1e-7, refresh_growth=1.1, split_lam=0.0,
                split_lam_var=LEG2_SPLIT_LAM_VAR)
    base.update(kw)
    return SearchSpace(**base)


def fast_space(**kw) -> SearchSpace:
    """Random search over the same ranges, a few draws per stage (minutes per window)."""
    base = dict(mode="random", per_leaf=(False, True))
    base.update(kw)
    return SearchSpace(**base)

"""Configurations and the hyperparameter space (SPEC "Hyperparameters and search").

Sets: 1 = HMM, 2.1 = Leg 1 (tree models), 2.2 = Leg 2 (model tree and local
regressions). Every grid contains the "off" value of every component.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace

#: Components that can be switched off, for ablation and the "simplest" rule.
COMPONENTS = ("hmm", "tree", "var", "enet", "link", "per_leaf", "leg1", "leg2")


@dataclass(frozen=True)
class Config:
    """One full configuration of a window's model."""

    # set 1: HMM
    regime: str = "off"                     # off | hmm2 | hmm2:<input set> (regime/inputs.py)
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

    def __post_init__(self):
        if self.leg1 == "off" and not self.leg2:
            raise ValueError("at least one leg must be on")

    # ---------------------------------------------------------------- keys
    @property
    def regime_key(self) -> str:
        return self.regime

    @property
    def leg1_key(self) -> tuple | None:
        return None if self.leg1 == "off" else (self.regime_key, self.leg1, self.leg1_params)

    @property
    def tree_key(self) -> tuple:
        return (self.regime_key, self.max_leaves, self.min_leaf_pairs if self.max_leaves > 1 else 0)

    @property
    def leg2_key(self) -> tuple | None:
        if not self.leg2:
            return None
        var = self.lam_var if self.max_leaves > 1 else 0.0
        rho = self.rho if self.lam > 0 else 0.0
        return (self.tree_key, float(var), float(self.lam), float(rho), self.link, self.per_leaf)

    @property
    def key(self) -> tuple:
        return (self.leg1_key, self.leg2_key)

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
                "leg1": self.leg1 != "off",
                "leg2": l2}

    @property
    def complexity(self) -> int:
        return sum(self.on().values())

    def leg1_kwargs(self) -> dict:
        return {"kind": self.leg1, **dict(self.leg1_params)}

    def leg2_kwargs(self) -> dict:
        return dict(max_leaves=self.max_leaves, min_leaf_pairs=self.min_leaf_pairs, lam_var=self.lam_var,
                    lam=self.lam, rho=self.rho, link=self.link, per_leaf_penalty=self.per_leaf)

    def label(self) -> str:
        parts = [f"regime={self.regime}"]
        if self.leg1 != "off":
            parts.append(self.leg1 + "(" + ",".join(f"{k}={v}" for k, v in self.leg1_params) + ")")
        if self.leg2:
            parts.append(f"L2[L={self.max_leaves}" + (f",mp={self.min_leaf_pairs}" if self.max_leaves > 1 else "")
                         + f",var={self.lam_var:g},lam={self.lam:g},rho={self.rho:g},{self.link}"
                         + (",per-leaf" if self.per_leaf else "") + "]")
        return " ".join(parts)

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=list)

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)


def params(d: dict) -> tuple:
    return tuple(sorted(d.items()))


@dataclass
class SearchSpace:
    """Grids per set; bold "off" values of the spec are always included."""

    regime: tuple = ("off", "hmm2")
    leg1: list = field(default_factory=lambda: (
        [("gbt", params(dict(learning_rate=lr, num_leaves=nl, min_child_samples=mc)))
         for lr in (0.03, 0.1) for nl in (15, 31) for mc in (500, 2000)]
        + [("rf", params(dict(min_samples_leaf=m, max_features=f))) for m in (50, 500) for f in (0.3, 0.6)]))
    max_leaves: tuple = (1, 2, 4, 8, 16)
    min_leaf_pairs: tuple = (1000, 5000)
    lam_var: tuple = (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
    lam: tuple = (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
    rho: tuple = (0.0, 0.2, 0.5, 0.8, 1.0)
    link: tuple = ("tanh", "identity")
    per_leaf: tuple = (True, False)
    stage1_lam: float = 1e-2               # "mid-grid" penalties for stage 1 and the tree-size step
    stage1_rho: float = 0.5
    max_configs_per_stage: int | None = 60  # random search above this
    max_train_pairs: int | None = 20_000
    min_pairs_per_pool: int = 500
    per_leaf_budget_frac: float = 0.2       # of the Leg 2 search time so far in the window
    leg_lam_grid: tuple | None = None       # per-leaf tuning grids (default: lam, rho above)
    leg_rho_grid: tuple | None = None
    full_grid: bool = False
    seed: int = 0


def default_space() -> SearchSpace:
    """The spec's default grids (legacy v1 models are not part of it)."""
    return SearchSpace()

"""Grid search with ablation per window, and the rolling loop over windows."""
from .checkpoint import Checkpoint
from .grid import Evaluated, GridSearch, SearchResult, switch_off
from .rolling import RollingRunner, WindowResult, benchmarks
from .space import (COMPONENT_LABELS, COMPONENTS, Config, SearchSpace, default_space, fast_space, leg2_space,
                    params)


def ablation_table(runner: RollingRunner):
    """Per-window and pooled ablation table of a finished `RollingRunner`."""
    return runner.ablation_table()


__all__ = ["Checkpoint", "Evaluated", "GridSearch", "SearchResult", "switch_off", "RollingRunner", "WindowResult",
           "benchmarks", "COMPONENT_LABELS", "COMPONENTS", "Config", "SearchSpace", "default_space", "fast_space", "leg2_space",
           "params", "ablation_table"]

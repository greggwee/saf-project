"""corrlib v1 models kept importable but out of the default search (SPEC v3, models/).

`PooledLinear` (augmented / credibility pooling), `SplineVC` and `HybridModel`
(the deferred RF + regression extension) run on v1's daily `Inputs` API with
walk-forward folds. They are tested in tests/test_legacy.py; `GridSearch`
does not run them.
"""
from .inputs import Inputs
from .models import (GBTModel, HARModel, HybridModel, ModelTreeRegressor, PooledLinear, RFModel,
                     SplineVC, design)

__all__ = ["Inputs", "GBTModel", "HARModel", "HybridModel", "ModelTreeRegressor", "PooledLinear",
           "RFModel", "SplineVC", "design"]

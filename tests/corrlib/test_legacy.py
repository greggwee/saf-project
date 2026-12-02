"""v1 models retained outside the default search: PooledLinear, SplineVC, HybridModel."""
import numpy as np
import pytest

from saf.corrlib.legacy import HARModel, HybridModel, ModelTreeRegressor, PooledLinear, SplineVC, design
from saf.corrlib.legacy.assembly import project_predictions
from saf.corrlib.legacy.evaluation import relative_r2
from tests.corrlib.legacy_synth import make_synthetic


@pytest.fixture(scope="module")
def data():
    return make_synthetic(n_assets=8, n_days=600)


@pytest.fixture(scope="module")
def grouping(data):
    inp, _ = data
    tr, _ = inp.folds[-1]
    return ModelTreeRegressor(n_states=2, max_leaves=4, min_leaf_days=60).fit(inp, tr)


def test_augmentation_limits(data, grouping):
    inp, _ = data
    tr, va = inp.folds[-1]
    big = PooledLinear(grouping, "ridge", alpha=1.0, multipliers=(1e5, 1e5, 1e5)).fit(inp, tr)
    rows = inp.rows(tr)
    F = design(inp.X[rows])
    glob = np.linalg.solve(F.T @ F + 1.0 * np.eye(F.shape[1]), F.T @ inp.y.to_numpy()[rows])
    vrows = inp.rows(va, require_y=False)
    assert np.allclose(big.predict_target(inp, va), design(inp.X[vrows]) @ glob, atol=1e-3)


@pytest.mark.parametrize("cls,kw", [
    (PooledLinear, dict(variant="ridge", pooling="augmented", alpha=1e-2)),
    (PooledLinear, dict(pooling="credibility", alpha=1.0)),
    (SplineVC, dict(spline_cols=["pair_char"], cat_cols=["same_sector"], n_knots=5)),
    (HybridModel, dict(min_child_samples=50)),
])
def test_legacy_models_run_and_beat_har(data, grouping, cls, kw):
    inp, _ = data
    tr, va = inp.folds[-1]
    pred = project_predictions(cls(grouping=grouping, **kw).fit(inp, tr).predict(inp, va))
    har = project_predictions(HARModel().fit(inp, tr).predict(inp, va))
    assert relative_r2(pred, har, inp.y.loc[pred.index]) > 0



def test_legacy_not_in_default_search():
    from saf.corrlib.search import default_space
    space = default_space()
    assert {k for k, _ in space.leg1} == {"gbt", "rf"}
    assert not any(name in repr(space) for name in ("PooledLinear", "SplineVC", "Hybrid"))

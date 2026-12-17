import os
import sys
from pathlib import Path

import pytest

# saf.corrlib needs the model extras (pip install -e ".[model]"); without them skip these tests
# instead of failing collection, so `pytest` still runs the data-side tests.
try:
    import hmmlearn  # noqa: F401
    import lightgbm  # noqa: F401
    import statsmodels  # noqa: F401
except ImportError:
    collect_ignore_glob = ["test_*.py"]

ROOT = Path(__file__).resolve().parents[2]          # repo root


def _find_corrforecast() -> None:
    """Make corrforecast importable for parity tests, if a checkout is available.

    Order: already importable; $CORRFORECAST_SRC; <repo>/src; ../saf-project-feature/src
    (a checkout of the feature/correlation-forecasting-pipeline branch).
    """
    try:
        import corrforecast  # noqa: F401
        return
    except ImportError:
        pass
    cands = [os.environ.get("CORRFORECAST_SRC"), ROOT / "src", ROOT.parent / "saf-project-feature" / "src"]
    for c in cands:
        if c and (Path(c) / "corrforecast").is_dir():
            sys.path.insert(0, str(c))
            return


_find_corrforecast()


@pytest.fixture(scope="session")
def synth():
    """Planted panel: 40 stocks, target months 2010-01..2017-12, 6 windows."""
    from saf.corrlib.synthetic import make_synthetic
    return make_synthetic(n_assets=40, last_target="2017-12")


@pytest.fixture(scope="session")
def small():
    """Smaller planted panel (24 stocks) for model tests."""
    from saf.corrlib.synthetic import make_synthetic
    return make_synthetic(n_assets=24, last_target="2016-06", seed=1)


@pytest.fixture(scope="session")
def null_small():
    from saf.corrlib.synthetic import make_synthetic
    return make_synthetic(n_assets=24, last_target="2016-06", seed=2, null=True)

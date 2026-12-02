import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))


def _find_corrforecast() -> None:
    """Make corrforecast importable for parity tests, if a checkout is available.

    Order: already importable; $CORRFORECAST_SRC; <repo>/src; ../saf-project-feature/src.
    """
    try:
        import corrforecast  # noqa: F401
        return
    except ImportError:
        pass
    cands = [os.environ.get("CORRFORECAST_SRC"), ROOT.parent / "src",
             ROOT.parent.parent / "saf-project-feature" / "src"]
    for c in cands:
        if c and (Path(c) / "corrforecast").is_dir():
            sys.path.insert(0, str(c))
            return


_find_corrforecast()


@pytest.fixture(scope="session")
def synth():
    """Planted panel: 40 stocks, target months 2010-01..2017-12, 6 windows."""
    from synth import make_synthetic
    return make_synthetic(n_assets=40, last_target="2017-12")


@pytest.fixture(scope="session")
def small():
    """Smaller planted panel (24 stocks) for model tests."""
    from synth import make_synthetic
    return make_synthetic(n_assets=24, last_target="2016-06", seed=1)


@pytest.fixture(scope="session")
def null_small():
    from synth import make_synthetic
    return make_synthetic(n_assets=24, last_target="2016-06", seed=2, null=True)

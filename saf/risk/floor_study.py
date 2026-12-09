"""How near-singular are the monthly correlation forecasts, and what does an eigenvalue floor do?

Two tables for the paper (docs/risk/DECISIONS.md, 21):

* `eigenvalue_table`: per target month and model, the smallest eigenvalue of the forecast over the
  point-in-time universe and the number of eigenvalues below 1e-3;
* `floor_sweep`: out-of-sample realized vol of minimum-variance portfolios (saf.risk.validation's
  covariance horse race, tradable set of each day) for a grid of eigenvalue floors.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .real_data import RealInputs, membership_matrix, monthly_correlations, pit_forecast_provider
from .universe import eligibility_matrix
from .validation import covariance_horse_race, smoothed_monthly_builder


def eigenvalue_table(monthly: Mapping[str, dict]) -> pd.DataFrame:
    """Rows (model, target month): n_assets, min_eig, n_eig_below_1e-3 of each month's forecast.

    monthly: model -> output of real_data.monthly_correlations.
    """
    rows = []
    for model, months in monthly.items():
        for month, (members, c) in months.items():
            ev = np.linalg.eigvalsh(c.astype(float))
            rows.append(dict(model=model, month=str(month), n_assets=len(members), min_eig=float(ev[0]),
                             n_eig_below_1e3=int((ev < 1e-3).sum())))
    return pd.DataFrame(rows)


def floor_sweep(inp: RealInputs, models: Sequence[str], floors: Sequence[float],
                window: int = 252) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sweep, eigenvalues): horse race per (model, floor) and the eigenvalue table.

    sweep columns: model, floor, realized_vol_annual, mean_gross. Floor 0 is the forecast as
    delivered. Models are columns of inp.forecasts.
    """
    monthly = {m: monthly_correlations(inp.forecasts, inp.assets, m) for m in models}
    member = membership_matrix(monthly[models[0]], inp.dates, len(inp.assets))
    tradable = eligibility_matrix(inp.excess, member, window)
    rows = []
    for floor in floors:
        builders = {m: smoothed_monthly_builder(pit_forecast_provider(monthly[m], floor)) for m in models}
        race = covariance_horse_race(inp.dates, inp.excess, builders, start=inp.warmup, tradable=tradable)
        for model, r in race.iterrows():
            rows.append(dict(model=model, floor=float(floor), realized_vol_annual=float(r["realized_vol_annual"]),
                             mean_gross=float(r["mean_gross"])))
    return pd.DataFrame(rows), eigenvalue_table(monthly)

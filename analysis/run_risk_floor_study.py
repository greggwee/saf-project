"""Eigenvalue-floor study of corrlib's correlation forecasts (docs/risk/DECISIONS.md, 21).

Writes results/risk/floor_study/sweep.csv (minimum-variance realized vol per model and floor) and
eigenvalues.csv (smallest eigenvalue of every monthly forecast). Read by analysis/make_risk_paper.py.

    python analysis/run_risk_floor_study.py
    python analysis/run_risk_floor_study.py --floors 0 0.05 0.1 0.2 --models HAR leg2_no_regime
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from saf.risk.floor_study import floor_sweep
from saf.risk.real_data import forecast_models, load_inputs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--forecasts", type=Path, default=None, help="default <data>/forecasts_har_blt_leg2")
    p.add_argument("--models", nargs="*", default=None, help="default: every model column")
    p.add_argument("--floors", nargs="*", type=float, default=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3])
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--out", type=Path, default=Path("results/risk/floor_study"))
    a = p.parse_args(argv)
    root = a.forecasts or a.data / "forecasts_har_blt_leg2"
    models = a.models or forecast_models(root)
    t0 = time.time()
    inp = load_inputs(a.data, root, models, a.start, a.end, universe="pit")
    print(f"{len(inp.assets)} assets, {len(inp.dates) - inp.warmup - 1} days, models {models} "
          f"(loaded in {time.time() - t0:.0f}s)", flush=True)
    sweep, eig = floor_sweep(inp, models, a.floors)
    a.out.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(a.out / "sweep.csv", index=False)
    eig.to_csv(a.out / "eigenvalues.csv", index=False)
    print(sweep.pivot(index="floor", columns="model", values="realized_vol_annual").round(4).to_string())
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Run corrlib v3 end to end on synthetic data.

Prints the per-window selection table, the ablation table (per window and
pooled) and the out-of-sample report with significance tests.

    python examples/run_synthetic.py                  # 30 stocks, 6 windows, reduced grid
    python examples/run_synthetic.py --full-size      # n = 500 stocks, 1 window, minimal grid
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import pandas as pd  # noqa: E402

from corrlib import CorrelationForecaster  # noqa: E402
from corrlib.search import SearchSpace, params  # noqa: E402
from synth import make_synthetic  # noqa: E402


F4 = "{:.4f}".format
F2 = "{:.2f}".format


def example_space(full_size: bool) -> SearchSpace:
    """A reduced version of the default grid (every component keeps its off value)."""
    if full_size:
        return SearchSpace(regime=("off", "hmm2"),
                           leg1=[("gbt", params(dict(learning_rate=0.1, num_leaves=31, min_child_samples=2000)))],
                           max_leaves=(1, 4), min_leaf_pairs=(5000,), lam_var=(0.0, 1.0), lam=(0.0, 1e-3),
                           rho=(0.5,), link=("tanh", "identity"), per_leaf=(True, False),
                           leg_lam_grid=(0.0, 1e-3, 1e-2), leg_rho_grid=(0.0, 0.5), max_train_pairs=20_000)
    return SearchSpace(regime=("off", "hmm2"),
                       leg1=[("gbt", params(dict(learning_rate=0.1, num_leaves=15, min_child_samples=500))),
                             ("rf", params(dict(min_samples_leaf=200, max_features=0.3)))],
                       max_leaves=(1, 2, 4), min_leaf_pairs=(50,), lam_var=(0.0, 0.1, 1.0),
                       lam=(0.0, 1e-3, 1e-2), rho=(0.0, 0.5, 1.0), link=("tanh", "identity"),
                       per_leaf=(True, False), leg_lam_grid=(0.0, 1e-3, 1e-2, 1e-1), leg_rho_grid=(0.0, 0.5, 1.0),
                       max_configs_per_stage=20, max_train_pairs=None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", type=int, default=30)
    ap.add_argument("--last-target", default="2017-12", help="last target month (6 windows by default)")
    ap.add_argument("--full-size", action="store_true", help="n = 500 stocks, one window")
    ap.add_argument("--null", action="store_true", help="plant no regime and no split")
    ap.add_argument("--out", default=None, help="write corrforecast-format predictions here")
    args = ap.parse_args()
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_colwidth", 90)

    n = 500 if args.full_size else args.assets
    last = "2015-06" if args.full_size else args.last_target
    t0 = time.perf_counter()
    panel, _ = make_synthetic(n_assets=n, last_target=last, null=args.null)
    print(f"panel: {len(panel.X):,} rows, {n} stocks, {len(panel.usable_windows())} usable windows "
          f"({time.perf_counter() - t0:.1f}s)")
    t0 = time.perf_counter()
    fc = CorrelationForecaster(panel, example_space(args.full_size)).fit()
    print(f"search and forecasts: {time.perf_counter() - t0:.1f}s")
    rep = fc.evaluate()

    sel = rep["selection"]
    print("\n== Selection per window (validation R2_rel vs HAR; simplest within 1 SE of the best)")
    print(sel[["window", "test", "selected", "val_R2", "best_val_R2", "components_on", "n_configs"]]
          .to_string(index=False, float_format=F4))
    print("\n== Ablation (best R2_rel with each component on/off; Clark-West p: validation per window, "
          "concatenated test months when pooled)")
    print(rep["ablation"].drop(columns=["pair"], errors="ignore").to_string(index=False, float_format=F4))
    print("\n== Out of sample (concatenated test months): R2_rel vs HAR, monthly Frobenius DM (HLN), BLT DM")
    print(rep["oos"].to_string(index=False, float_format=F4))
    br = rep["breakdown"]
    print("\n== Breakdown by regime and window")
    print(br[br["grouping"].isin(["regime", "window"])].to_string(index=False, float_format=F4))
    if len(rep["leaf_equality"]):
        print("\n== Leaf-equality tests (validation months, fixed-b F)")
        print(rep["leaf_equality"][["window", "state", "n_leaves", "q", "T", "F", "p_value"]]
              .to_string(index=False, float_format=F4))
    if len(rep["coefficient_stability"]):
        stab = rep["coefficient_stability"]
        print("\n== Coefficient stability across windows (top 8 by share significant)")
        print(stab.sort_values("share_significant", ascending=False).head(8).to_string(index=False, float_format=F2))
    print("\n== Regimes per window")
    print(rep["regimes"].to_string(index=False))
    for note in rep["notes"]:
        print("note:", note)
    if args.out:
        files = fc.write_predictions(args.out)
        print(f"\nwrote {len(files)} prediction files under {args.out}")


if __name__ == "__main__":
    main()

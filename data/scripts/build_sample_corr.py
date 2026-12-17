"""Write rolling k-day sample correlations (SC_<k>) for the shrinkage benchmark.

Reads data/model_inputs/features/pairs/ (the pairs of every origin month, build_model_inputs.py)
and data/features/daily/YYYY-MM.npz (daily return blocks). Writes
data/model_inputs/features/sample_corr/year=<Y>/part.parquet: month, i, j, SC_<k> for
k in saf.sample_corr.SAMPLE_K. corrlib's loader joins it as benchmark inputs (never features).

    python data/scripts/build_sample_corr.py
    python data/scripts/build_sample_corr.py --features /vol/features --inputs /vol/model_inputs
"""
import argparse
import logging
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from saf.pairs import load_window
from saf.realized import DailyBlock, block_path
from saf.sample_corr import SAMPLE_K, sample_corr_rows, sample_correlations

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BLOCK_MONTHS = 14              # daily blocks kept in memory: >= 252 sessions before any tau

log = logging.getLogger("build_sample_corr")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--features", default=str(DATA / "features"))
    a.add_argument("--inputs", default=str(DATA / "model_inputs"))
    args = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    fdir = Path(args.inputs) / "features"
    pairs = ds.dataset(fdir / "pairs", format="parquet", partitioning="hive").to_table(
        columns=["month", "i", "j"]).to_pandas()
    pairs["month"] = pd.to_datetime(pairs["month"])
    months = sorted(pairs["month"].unique())
    out_dir = fdir / "sample_corr"
    t0 = time.time()
    first = pd.Period(months[0], freq="M") - BLOCK_MONTHS + 1
    blocks: deque = deque(maxlen=BLOCK_MONTHS)
    loaded = first - 1
    by_year: dict = {}
    for m in months:
        per = pd.Period(m, freq="M")
        while loaded < per:                              # slide the block window up to month t
            loaded += 1
            p = block_path(Path(args.features) / "daily", str(loaded))
            if p.exists():
                blocks.append(DailyBlock.load(p))
        rows = pairs[pairs["month"] == m]
        permnos = np.unique(np.r_[rows["i"].to_numpy(np.int64), rows["j"].to_numpy(np.int64)])
        win = load_window(list(blocks), permnos, per.end_time.normalize(), max(SAMPLE_K))
        mats = sample_correlations(win, SAMPLE_K)
        by_year.setdefault(per.year, []).append(sample_corr_rows(m, permnos, mats, rows["i"], rows["j"]))
        log.info("%s: %d pairs, %d sessions (%.0f s)", per, len(rows), len(win.dates), time.time() - t0)
        if per.month == 12 or m == months[-1]:
            part = out_dir / f"year={per.year}"
            part.mkdir(parents=True, exist_ok=True)
            pd.concat(by_year.pop(per.year), ignore_index=True).to_parquet(part / "part.parquet", index=False,
                                                                          compression="zstd")
    log.info("done in %.0f s -> %s", time.time() - t0, out_dir)


if __name__ == "__main__":
    main()

"""Build the denoised feature leg from the daily return blocks (no TAQ, no WRDS, no corrforecast).

Stages (each skips what is already written):

  1. denoise   features/daily/YYYY-MM.npz -> features/denoised_<est>/daily/YYYY-MM.npz
               BMN factor RCov per day (saf.denoise; estimator rcov for checks)
  2. features  + chars_/pairs_YYYY-MM.parquet -> features/denoised_<est>/pairs_YYYY-MM.parquet
               the 25 features rebuilt from the denoised matrices, on the raw panel's pairs
  3. inputs    -> model_inputs/features/denoised/year=<Y>/part.parquet (corrlib names; the loader
               reads it as Leg 2's alternative feature set, `features="denoised"`)

    python data/scripts/build_denoised.py                              # all stages, BMN
    python data/scripts/build_denoised.py --stage denoise --estimator rcov
    python data/scripts/build_denoised.py --features /vol/features --inputs /vol/model_inputs
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from saf.denoise import ESTIMATORS, DenoisedSource, denoise_block, denoised_features, denoised_path
from saf.model_inputs import FIRST_ORIGIN_MONTH, feature_frame
from saf.realized import DailyBlock

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
log = logging.getLogger("build_denoised")


def run_denoise(features, out_dir, estimator):
    """Stage 1: one denoised block per return block."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    for p in sorted((features / "daily").glob("*.npz")):
        dst = denoised_path(out_dir, p.stem)
        if dst.exists():
            continue
        dn = denoise_block(DailyBlock.load(p), estimator)
        dn.save(dst)
        n += 1
        k = dn.n_factors[dn.n_factors > 0]
        log.info("%s: %d days, %d stocks, K median %s (%.0f s)", p.stem, len(dn.dates), len(dn.permnos),
                 int(np.median(k)) if len(k) else "-", time.time() - t0)
    log.info("denoise: %d months written in %.0f s -> %s", n, time.time() - t0, out_dir)


def run_features(features, run_dir, start):
    """Stage 2: denoised pair features for every month with chars and pairs files."""
    src = DenoisedSource(run_dir / "daily", features / "daily")
    months = sorted(p.stem[len("pairs_"):] for p in features.glob("pairs_*.parquet") if p.stem[6:] >= start)
    t0, rows = time.time(), []
    for m in months:
        dst = run_dir / f"pairs_{m}.parquet"
        if dst.exists():
            continue
        cp = features / f"chars_{m}.parquet"
        if not cp.exists():
            log.warning("%s: no chars file, skipped", m)
            continue
        t = time.time()
        pairs = pd.read_parquet(features / f"pairs_{m}.parquet", columns=["month", "permno_i", "permno_j"])
        df = denoised_features(src, m, pd.read_parquet(cp), pairs)
        df.to_parquet(dst, index=False, compression="zstd")
        n_nan = int(df.drop(columns=["month", "permno_i", "permno_j"]).isna().any(axis=1).sum())
        rows.append({"month": m, "pairs": len(df), "rows_with_nan": n_nan, "seconds": time.time() - t})
        log.info("%s: %s pairs, %d with a NaN feature, %.1f s", m, f"{len(df):,}", n_nan, time.time() - t)
    if rows:
        log_path = run_dir / "build_log.csv"
        old = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(rows)]).drop_duplicates("month", keep="last").to_csv(log_path, index=False)
    log.info("features: %d months in %.0f s -> %s", len(rows), time.time() - t0, run_dir)


def run_inputs(run_dir, inputs, start, estimator):
    """Stage 3: the denoised features under corrlib's names, one parquet per year."""
    fdir = Path(inputs) / "features" / "denoised"
    by_year = {}
    for p in sorted(run_dir.glob("pairs_*.parquet")):
        m = p.stem[len("pairs_"):]
        if m >= start:
            by_year.setdefault(m[:4], []).append(feature_frame(pd.read_parquet(p)))
    for y, parts in by_year.items():
        (fdir / f"year={y}").mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_parquet(fdir / f"year={y}" / "part.parquet", index=False,
                                                       compression="zstd")
    (fdir / "source.json").write_text(json.dumps({"estimator": estimator, "features_dir": str(run_dir)}, indent=2))
    log.info("inputs: %d years -> %s", len(by_year), fdir)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--features", default=str(DATA / "features"))
    a.add_argument("--inputs", default=str(DATA / "model_inputs"))
    a.add_argument("--estimator", default="bmn", choices=ESTIMATORS)
    a.add_argument("--stage", default="all", choices=["all", "denoise", "features", "inputs"])
    a.add_argument("--start", default=FIRST_ORIGIN_MONTH, help="first origin month of stages 2-3")
    args = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    features = Path(args.features)
    run_dir = features / f"denoised_{args.estimator}"
    if args.stage in ("all", "denoise"):
        run_denoise(features, run_dir / "daily", args.estimator)
    if args.stage in ("all", "features"):
        run_features(features, run_dir, args.start)
    if args.stage in ("all", "inputs"):
        run_inputs(run_dir, args.inputs, args.start, args.estimator)


if __name__ == "__main__":
    main()

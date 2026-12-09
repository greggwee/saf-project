"""Write corrlib's model inputs from the feature panel (no TAQ, no WRDS needed).

Inputs (data/features/, from the origin-safe build_features.py): pairs_YYYY-MM.parquet,
chars_YYYY-MM.parquet, independent origin_universe_YYYY-MM.parquet (including start - 1),
daily/YYYY-MM.npz. Legacy target-filtered features fail closed and must be rebuilt.
Output (data/model_inputs/, gitignored), read by corrlib.from_corrforecast:

    features/pairs/year=<Y>/part.parquet   pair rows with corrlib's column names and split variables
    features/columns.json
    features/market_daily.parquet          daily rc_ew (HMM input), rc_vw, rc_disp, rv_ew
    features/labels.parquet                planned calendar interval, including unknown targets
    features/dropped_rows.csv              origin eligibility and label counts separately
    features/origin_universe.parquet       full independent membership and feature coverage
    features/pair_eligibility/year=*/part.parquet origin-input eligibility/reasons for every pair
    features/origin_coverage.json          fail-closed build contract and source hashes

    python data/scripts/build_model_inputs.py                       # origin months 2009-12 -> last
    python data/scripts/build_model_inputs.py --features /path/to/features --out /tmp/model_inputs
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from saf.model_inputs import (
    FIRST_ORIGIN_MONTH,
    ORIGIN_COVERAGE_CONTRACT,
    calendar_label_table,
    file_sha256,
    market_daily,
    origin_feature_code_identity,
    pair_eligibility,
    pair_frame,
    universe_eligibility,
    validate_daily_block,
    validate_origin_chars,
    validate_origin_feature_completion,
    validate_origin_universe,
    write_manifest,
)
from saf.realized import DailyBlock, block_path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

log = logging.getLogger("build_model_inputs")


def read_month(features, kind, month):
    """``features/<kind>_<month>.parquet`` or None."""
    p = Path(features) / f"{kind}_{month}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--features", default=str(DATA / "features"))
    a.add_argument("--out", default=str(DATA / "model_inputs"))
    a.add_argument("--daily-dir", default=None, help="explicit daily-block directory (default: features/daily)")
    a.add_argument("--start", default=FIRST_ORIGIN_MONTH, help="first origin month (target = month + 1)")
    a.add_argument("--end", default=None, help="last origin month (default: last pairs file)")
    args = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    src, fdir = Path(args.features), Path(args.out) / "features"
    daily_dir = Path(args.daily_dir) if args.daily_dir else src / "daily"
    if fdir.exists() and any(fdir.iterdir()):
        raise SystemExit(f"{fdir} is not empty; choose a new output directory to avoid mixing legacy inputs.")
    have = sorted(p.stem[len("pairs_"):] for p in src.glob("pairs_*.parquet"))
    if not have:
        raise SystemExit(f"no pairs_*.parquet in {src}")
    end = args.end or have[-1]
    months = [str(m) for m in pd.period_range(args.start, end, freq="M")]
    if not months:
        raise SystemExit("No origin months requested.")
    # Refuse missing/legacy sources before producing any model files. The preceding independent
    # snapshot is necessary for causal origin-month HMM aggregates.
    snapshots = [str(m) for m in pd.period_range(pd.Period(months[0]) - 1, end, freq="M")]
    required = [src / f"origin_universe_{m}.parquet" for m in snapshots]
    required += [src / f"{kind}_{m}.parquet" for m in months for kind in ("pairs", "chars")]
    required += [block_path(daily_dir, m) for m in months]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise SystemExit("Origin-safe rebuild inputs missing (no pair-derived fallback): " + ", ".join(missing))
    validate_origin_feature_completion(src, months)
    fdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    by_year, universe, caps, n_rows, dropped = {}, {}, {}, 0, []
    stock_coverage, pair_coverage = [], {}
    source_hashes = {str(p.resolve()): file_sha256(p) for p in required}
    for m in snapshots:
        universe[m] = validate_origin_universe(read_month(src, "origin_universe", m), m)
        caps[m] = universe[m].set_index("permno")["mcap"]
    for m in months:
        pairs = read_month(src, "pairs", m)
        validate_origin_universe(universe[m], m, pairs)
        chars = validate_origin_chars(read_month(src, "chars", m), universe[m], m)
        all_rows = pair_frame(pairs, chars)
        eligible = pair_eligibility(all_rows)
        df = all_rows.loc[eligible.feature_eligible].reset_index(drop=True)
        n_labeled = int(np.isfinite(df.target).sum())
        reasons = eligible.feature_eligibility_reason
        dropped.append({"month": m, "rows": len(all_rows), "model_rows": len(df),
                        "dropped_nan_features": int(reasons.str.contains("missing_origin_features").sum()),
                        "dropped_origin_inputs": int((~eligible.feature_eligible).sum()),
                        "labeled_model_rows": n_labeled, "unlabeled_model_rows": len(df) - n_labeled,
                        "target_used_for_row_selection": False})
        stock_coverage.append(universe_eligibility(universe[m], eligible))
        pair_coverage.setdefault(m[:4], []).append(eligible)
        by_year.setdefault(m[:4], []).append(df)
        n_rows += len(df)
        if m[5:] == "12" or m == months[-1]:
            part = fdir / "pairs" / f"year={m[:4]}"
            part.mkdir(parents=True, exist_ok=True)
            pd.concat(by_year.pop(m[:4]), ignore_index=True).to_parquet(part / "part.parquet", index=False,
                                                                       compression="zstd")
            coverage_part = fdir / "pair_eligibility" / f"year={m[:4]}"
            coverage_part.mkdir(parents=True, exist_ok=True)
            pd.concat(pair_coverage.pop(m[:4]), ignore_index=True).to_parquet(
                coverage_part / "part.parquet", index=False, compression="zstd")
            log.info("pairs %s written (%.0f s)", m[:4], time.time() - t0)
    drops = pd.DataFrame(dropped)
    drops.to_csv(fdir / "dropped_rows.csv", index=False)
    log.info("dropped %s rows with a missing feature (%.3f%%), per month in dropped_rows.csv",
             f"{drops['dropped_nan_features'].sum():,}", 100 * drops['dropped_nan_features'].sum() / max(drops['rows'].sum(), 1))

    # daily HMM input over every session of the origin and target months
    daily, market_coverage = [], []
    for m in [str(x) for x in pd.period_range(months[0], pd.Period(end, freq="M") + 1, freq="M")]:
        p = block_path(daily_dir, m)
        if not p.exists():
            log.warning("%s: no daily block, no market_daily rows", m)
            continue
        prev = str(pd.Period(m, freq="M") - 1)
        # Only previous month-end membership and capitalization are known throughout m.
        # Never substitute current/later membership or infer stocks from scored pairs.
        snapshot = universe[prev]
        try:
            block = validate_daily_block(DailyBlock.load(p), m)
        except ValueError:
            if pd.Period(m) <= pd.Period(end):
                raise
            market_coverage.append({"month": m, "universe_asof_month": prev,
                                    "market_rows_status": "invalid_future_container_not_used"})
            continue
        frame = market_daily(block, snapshot.permno.to_numpy(), caps[prev])
        frame["universe_asof_month"] = pd.Period(prev).to_timestamp(how="end").normalize()
        frame["universe_asof_date"] = snapshot.asof_date.iloc[0]
        frame["n_origin_members"] = len(snapshot)
        daily.append(frame)
        source_hashes[str(p.resolve())] = file_sha256(p)
        market_coverage.append({"month": m, "universe_asof_month": prev,
                                "n_origin_members": len(snapshot), "n_sessions": len(frame)})
    M = pd.concat(daily, ignore_index=True)
    M["date"] = M["date"].astype("datetime64[s]")
    M.to_parquet(fdir / "market_daily.parquet", index=False)
    # Planned exchange intervals do not depend on the existence of future target observations.
    # Include origin months too for rolling purge/embargo boundaries.
    planned = pd.period_range(months[0], pd.Period(end) + 1, freq="M")
    calendar_label_table(planned).to_parquet(fdir / "labels.parquet", index=False)
    pd.concat(stock_coverage, ignore_index=True).to_parquet(fdir / "origin_universe.parquet", index=False)
    audit = {"coverage_contract": ORIGIN_COVERAGE_CONTRACT, "build_status": "complete",
             "target_used_for_row_selection": False,
             "row_policy": "all_independent_origin_pairs_then_finite_origin_inputs",
             "market_universe_policy": "previous_month_independent_membership",
             "label_interval_source": "nyse_exchange_calendar",
             "source_file_sha256": source_hashes, "origin_month_counts": dropped,
             "code_file_sha256": origin_feature_code_identity(),
             "market_month_counts": market_coverage,
             "limitations": ["This rebuild does not certify publication timing of underlying source characteristics.",
                             "Legacy prediction archives are unchanged; forecasts must be refitted/re-exported."]}
    (fdir / "origin_coverage.json").write_text(json.dumps(audit, indent=2))
    # The completion manifest is written last; failed or partial builds lack a valid contract.
    write_manifest(fdir)
    log.info("done: %s pair rows, %d sessions, %.0f s -> %s", f"{n_rows:,}", len(M), time.time() - t0, fdir)


if __name__ == "__main__":
    main()

"""Step 0 of the feature build: overnight returns over the whole merged 2008-2026 TAQ panel.

Reads the raw monthly files ``data/taq/wrds_15min/YYYY-MM.parquet`` (both halves: 2008-2017
converted, 2018+ from data_getter.py), recomputes the overnight return in one pass over the whole
span (so 2018-01-02 uses the 2017-12-29 close), without masking split days, then adds the
CRSP-adjusted return ``ret_overnight_adj`` (split factor + distributions, saf.returns).
Writes ``data/taq/wrds_15min/adjusted/YYYY-MM.parquet`` (raw schema + ret_overnight_raw +
ret_overnight_adj) and ``adjusted/OVERNIGHT_REPORT.md``. No WRDS access needed (~3 min).

    python data/scripts/adjust_overnight.py
"""
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from saf.grid import RAW_COLUMNS, nyse_sessions
from saf.returns import (ADJ_COL, OVERNIGHT_COL, adjust_overnight, attach_overnight, daily_open_close,
                         load_overnight_adjustment, overnight_returns)

ROOT = Path(__file__).resolve().parents[2]
BIG = 0.25          # |overnight log return| reported as suspicious

log = logging.getLogger("adjust_overnight")


def check_inputs(files):
    """Same columns and dtypes in every file, months unique, no duplicate (permno, grid_time).

    Returns the list of problems (empty if none)."""
    import pyarrow.parquet as pq
    problems, ref = [], None
    for f in files:
        sch = pq.read_schema(f).remove_metadata()
        ref = sch if ref is None else ref
        if sch.names != RAW_COLUMNS:
            problems.append(f"{f.name}: columns {sch.names}")
        elif not sch.equals(ref):
            problems.append(f"{f.name}: dtypes differ from {files[0].name}")
        k = pd.read_parquet(f, columns=["permno", "grid_time"])
        n_dup = int(k.duplicated().sum())
        if n_dup:
            problems.append(f"{f.name}: {n_dup} duplicate (permno, grid_time)")
        bad_month = (k["grid_time"].dt.strftime("%Y-%m") != f.stem).sum()
        if bad_month:
            problems.append(f"{f.name}: {bad_month} rows outside the month")
    return problems


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data-dir", default=str(ROOT / "data/taq/wrds_15min"))
    a.add_argument("--crsp-dir", default=str(ROOT / "data/crsp"))
    a.add_argument("--out", default=None, help="default <data-dir>/adjusted")
    args = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    data_dir = Path(args.data_dir)
    out = Path(args.out) if args.out else data_dir / "adjusted"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    files = sorted(data_dir.glob("????-??.parquet"))
    log.info("%d monthly files %s -> %s", len(files), files[0].stem, files[-1].stem)
    problems = check_inputs(files)
    for p in problems:
        log.warning(p)

    daily = pd.concat([daily_open_close(pd.read_parquet(f, columns=["permno", "date", "grid_time", "mid"]))
                       for f in files], ignore_index=True)
    sessions = pd.concat([nyse_sessions(str(m)) for m in
                          pd.period_range(files[0].stem, files[-1].stem, freq="M")]).index
    missing = sessions.difference(pd.DatetimeIndex(daily["date"].unique()))
    on = overnight_returns(daily, None, sessions)                       # split days NOT masked
    on = adjust_overnight(on, load_overnight_adjustment(args.crsp_dir))
    log.info("overnight: %s raw, %s adjusted", f"{on[OVERNIGHT_COL].notna().sum():,}",
             f"{on[ADJ_COL].notna().sum():,}")

    for f in files:
        m = attach_overnight(pd.read_parquet(f), on)
        tmp = out / f"{f.stem}.tmp.parquet"
        m.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(out / f.name)

    big_raw = on[on[OVERNIGHT_COL].abs() > BIG]
    big_adj = on[on[ADJ_COL].abs() > BIG].sort_values(ADJ_COL)
    seam = on[on["date"] == pd.Timestamp("2018-01-02")][OVERNIGHT_COL]
    lines = [
        "# Overnight returns (Step 0)", "",
        f"Produced by `data/scripts/adjust_overnight.py` in {time.time() - t0:.0f} s.", "",
        f"- Input: {len(files)} monthly files {files[0].stem} -> {files[-1].stem}; "
        f"input problems: {len(problems)}" + "".join(f"\n  - {p}" for p in problems),
        f"- Overnight returns: {on[OVERNIGHT_COL].notna().sum():,} raw, {on[ADJ_COL].notna().sum():,} adjusted",
        f"- Seam 2018-01-02: {seam.notna().sum()} non-missing raw overnight returns "
        f"(median {seam.median():.4f})",
        f"- |ret| > {BIG}: {len(big_raw):,} raw -> {len(big_adj):,} after the CRSP adjustment",
        f"- NYSE sessions with no TAQ data ({len(missing)}): "
        + (", ".join(d.strftime("%Y-%m-%d") for d in missing) or "none")
        + ". The overnight return of the next session is NaN (no two-session return).", "",
        f"## Remaining |{ADJ_COL}| > {BIG}", "",
        "| permno | date | raw | adjusted |", "|---|---|---|---|",
    ] + [f"| {r.permno} | {r.date:%Y-%m-%d} | {getattr(r, OVERNIGHT_COL):.3f} | {getattr(r, ADJ_COL):.3f} |"
         for r in big_adj.itertuples()]
    (out / "OVERNIGHT_REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()

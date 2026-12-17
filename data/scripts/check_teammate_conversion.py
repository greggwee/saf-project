#!/usr/bin/env python3
"""Checks on the converted 2008-2017 grid against the 2018+ files -> CONVERT_REPORT_CHECKS.md.

Reads data/taq/wrds_15min/ (YYYY-MM.parquet, CONVERT_REPORT.md inputs). Checks: coverage per day,
unmapped tickers, sessions missing vs NYSE, points per (PERMNO, day), schema vs a 2018 file,
duplicates, the 2017-12 / 2018-01 seam, and the monthly mean |ret_15m| over the whole panel.
Logic in saf.taq_checks; no WRDS access.

Usage
  python data/scripts/check_teammate_conversion.py
"""
import argparse
from pathlib import Path

import pandas as pd

from saf.grid import POINTS_FULL_DAY, POINTS_HALF_DAY
from saf.taq_checks import (daily_abs_ret, day_coverage, missing_permnos, n_duplicates,
                            points_per_day, schema_diff, seam_moves)

DATA_DIR = Path(__file__).resolve().parents[1]


def md(df):
    return df.to_markdown(index=False) if len(df) else "_none_"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--dir", default=DATA_DIR / "taq" / "wrds_15min", type=Path)
    a.add_argument("--start", default="2008-01")
    a.add_argument("--end", default="2017-12")
    a.add_argument("--ref", default="2018-01", help="month of the 2018+ pipeline used as reference")
    a.add_argument("--cov-min", type=float, default=0.98)
    a.add_argument("--open-min", type=float, default=0.97)
    a.add_argument("--seam-threshold", type=float, default=0.10)
    args = a.parse_args()
    d = args.dir
    months = [str(p) for p in pd.period_range(args.start, args.end, freq="M")]
    ref = pd.read_parquet(d / f"{args.ref}.parquet")

    low, pts, schema, dups, missing_files = [], [], [], {}, []
    for m in months:
        f = d / f"{m}.parquet"
        if not f.exists():
            missing_files.append(m)
            continue
        x = pd.read_parquet(f)
        issues = schema_diff(x, ref)
        if issues:
            schema.append({"month": m, "issues": "; ".join(issues)})
        dups[m] = n_duplicates(x)
        p = points_per_day(x)
        p["session"] = p.groupby("date")["n_points"].transform("max").map(
            {POINTS_FULL_DAY: "full", POINTS_HALF_DAY: "half"}).fillna("other")
        pts.append(p)
        for r in day_coverage(x).itertuples():
            if r.cov < args.cov_min or r.open < args.open_min:
                low.append({"date": r.date.date(), "expected": r.permno_expected, "cov": round(r.cov, 4),
                            "open": round(r.open, 4),
                            "permno_no_mid": " ".join(map(str, missing_permnos(x, r.date))) if r.cov < args.cov_min else "",
                            "permno_no_open": " ".join(map(str, missing_permnos(x, r.date, open_only=True)))
                            if r.open < args.open_min else ""})
    pts = pd.concat(pts, ignore_index=True)

    conv = pd.read_csv(d / "convert_report.csv", dtype={"tickers_unmapped": str, "sessions_missing": str})
    conv[["tickers_unmapped", "sessions_missing"]] = conv[["tickers_unmapped", "sessions_missing"]].fillna("")

    # seam 2017-12 / 2018-01 and the monthly mean |ret_15m| over the whole panel
    last, nxt = months[-1], str(pd.Period(months[-1], freq="M") + 1)
    before, after = pd.read_parquet(d / f"{last}.parquet"), pd.read_parquet(d / f"{nxt}.parquet")
    big, n_seam = seam_moves(before, after, args.seam_threshold)
    monthly = []
    for f in sorted(d.glob("????-??.parquet")):
        x = daily_abs_ret(pd.read_parquet(f, columns=["date", "ret_15m", "spread", "mid"]))
        monthly.append({"month": f.stem, "mean_abs_ret_15m_bp": round(1e4 * x["abs_ret"].mean(), 2),
                        "mean_rel_spread_bp": round(1e4 * x["rel_spread"].mean(), 2)})
    monthly = pd.DataFrame(monthly)
    seam_days = pd.concat([daily_abs_ret(before), daily_abs_ret(after)]).tail(30)
    seam_days[["abs_ret", "rel_spread"]] = (1e4 * seam_days[["abs_ret", "rel_spread"]]).round(2)
    seam_days["date"] = seam_days["date"].dt.date

    num = lambda c: pd.to_numeric(conv.get(c), errors="coerce")   # noqa: E731
    by_type = (pts.groupby("session").agg(permno_days=("permno", "size"),
                                          n_points_min=("n_points", "min"), n_points_max=("n_points", "max"))
               .reset_index())
    n_mid = pts.groupby(["session", "n_mid"]).size().rename("permno_days").reset_index()
    n_mid = n_mid[(n_mid["n_mid"] >= POINTS_HALF_DAY - 1) | (n_mid["n_mid"] == 0)]
    no_open_only = int(((pts["session"] == "full") & (pts["n_mid"] == POINTS_FULL_DAY - 1) & ~pts["has_open"]).sum())

    out = [f"# Checks of the 2008-2017 conversion ({args.start} -> {args.end})\n",
           "Produced by `data/scripts/check_teammate_conversion.py` (logic in `saf/taq_checks.py`) from "
           "the files written by `data/scripts/convert_teammate.py`.\n",
           "## 1. Conversion report\n",
           f"- months ok: {int((conv['status'] == 'ok').sum())} / {len(months)}; files missing: {missing_files or 'none'}",
           f"- rows_unmapped total: {int(num('rows_unmapped').sum())}; rows mapped by ticker rule (not TAQ symbol): "
           f"{int(num('rows_by_ticker').sum())}; permno conflicts: {int(num('permno_conflicts').sum())}",
           f"- invalid_quotes total: {int(num('invalid_quotes').sum())}; rows after close: {int(num('rows_after_close').sum())}; "
           f"duplicates in input: {int(num('duplicates').sum())}; empty rows: {int(num('empty_rows').sum())}",
           f"- PERMNO-days with an opening quote but no teammate rows (09:45-close left NaN, mostly share "
           f"classes the teammate missed): {int(num('permno_days_no_teammate_rows').sum())}",
           f"- cov_min over months: {num('cov_min').min():.4f}; open_min over months: {num('open_min').min():.4f}\n",
           md(conv[[c for c in ["month", "status", "rows_unmapped", "tickers_unmapped", "invalid_quotes",
                                "sessions_missing", "cov_min", "open_min"] if c in conv]]),
           f"\n## 2. Days below cov {args.cov_min} or open {args.open_min}\n",
           f"{len(low)} day(s).\n", md(pd.DataFrame(low)),
           "\n## 3. Unmapped tickers\n",
           "The teammate kept a ticker for the whole month; the 2018+ rule keeps a PERMNO only on days "
           "its segment is valid. Unmapped rows on days where the ticker's PERMNO *is* expected "
           f"(true misses): {int(num('rows_unmapped_expected').sum())}; all other unmapped rows fall "
           "outside the PERMNO's segment (before index entry, after exit, or after a ticker change).\n",
           md(conv.loc[conv["tickers_unmapped"] != "", ["month", "tickers_unmapped"]]),
           "\n## 4. Sessions missing vs NYSE calendar\n",
           md(conv.loc[conv["sessions_missing"] != "", ["month", "sessions_missing"]]),
           "\n## 5. Points per (PERMNO, day)\n", md(by_type),
           f"\nPERMNO-days by number of grid points with a mid (>= {POINTS_HALF_DAY - 1} or 0):\n", md(n_mid),
           f"\nFull-day PERMNO-days with {POINTS_FULL_DAY - 1} mids and no opening quote: {no_open_only}\n",
           f"\n## 6. Schema vs `{args.ref}.parquet`\n",
           "identical columns, order and dtypes in every month" if not schema else md(pd.DataFrame(schema)),
           f"\n\nduplicate (permno, grid_time): {sum(dups.values())} over {len(dups)} files\n",
           f"\n## 7. Seam {last} / {nxt}\n",
           f"PERMNOs compared (last close of {last} vs first 09:30 of {nxt}): {n_seam}; "
           f"|log move| > {args.seam_threshold}: {len(big)}\n",
           md(big.round(4)),
           "\nDaily cross-sectional means around the seam (bp):\n", md(seam_days),
           "\nMonthly mean |ret_15m| and relative spread over the whole panel (bp):\n", md(monthly),
           "\n## 8. Spot check against WRDS\n",
           "Not run here (needs a WRDS session): rebuild a day with `data_getter.get_nbbo_day` and compare mids.\n"]
    (d / "CONVERT_REPORT_CHECKS.md").write_text("\n".join(out))
    print(f"-> {d / 'CONVERT_REPORT_CHECKS.md'}")


if __name__ == "__main__":
    main()

"""Checks of the feature build -> data/features/BUILD_REPORT.md.

Reads data/features/ (build_features.py), data/taq/wrds_15min/adjusted/OVERNIGHT_REPORT.md
(adjust_overnight.py) and runs the unit tests on synthetic data (pytest). No WRDS access.

    python data/scripts/check_features.py
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from saf.characteristics import SET1, SET2
from saf.pairs import FEATURES, TARGET
from saf.realized import ANNUALIZATION, DailyBlock

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

# Paper Table 1 means (full sample) and Online Appendix Tables A.1 / A.2 medians (feature build spec).
PAPER_MEANS = {"RC_w": 0.25, "RC_m": 0.24, "RCneg_d": 0.46, "RCneg_w": 0.44, "RCneg_m": 0.41, "FRC_d": 0.24,
               "FRC_w": 0.22, "FRC_m": 0.21, **{f"ExpRC_{h}": 0.245 for h in "dwmq"},
               **{f"ExpRCneg_{h}": 0.42 for h in "dwmq"}, **{f"ExpScRC_{h}": 0.04 for h in "dwmq"},
               **{f"ExpScRCneg_{h}": 0.06 for h in "dwmq"}}
PAPER_MEDIANS = {"beta": 0.97, "size": 16.21, "bm": 0.37, "rev": 0.01, "mom": 0.11, "acc": 0.00, "agr": 0.05,
                 "gpf": 0.26, "inta": 0.03, "noa": 0.54, "nsi": 0.00, "cei": -0.06, "oscore": -3.95,
                 "dis": -6.86, "roa": 0.01, "abr": 0.00, "aeavol": 0.65, "chmom": -0.01, "indmom": 0.11,
                 "lrv": 0.24, "rvr": 0.03, "liq": 0.00, "chcsho": 0.00, "currat": 1.53, "ep": 0.05,
                 "hire": 0.02, "sgr": 0.06, "chpmia": 0.00, "invest": 0.98, "eg": 0.00}


def table(df, floatfmt=".3f"):
    """Markdown table of a DataFrame (no tabulate dependency)."""
    cols = [str(c) for c in df.columns]
    fmt = lambda v: (f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) and np.isfinite(v)
                     else ("" if isinstance(v, float) else str(v)))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def monthly_stats(feat_dir):
    """Per feature month: rows, feature means, NaN shares, hist_days_min < 500 share, FRC at +-1."""
    rows = []
    for f in sorted(feat_dir.glob("pairs_*.parquet")):
        df = pd.read_parquet(f, columns=FEATURES + [TARGET, "hist_days_min", "w_vw", "sector_i", "sector_j"])
        r = {"month": f.stem[6:], "rows": len(df), "w_vw_sum": df["w_vw"].sum(),
             "short_hist": (df["hist_days_min"] < 500).mean(), "hist_lt_250": (df["hist_days_min"] < 250).mean(),
             "sector0": ((df["sector_i"] == 0) | (df["sector_j"] == 0)).mean()}
        for c in FEATURES + [TARGET]:
            r[c] = df[c].mean()
            r[f"nan_{c}"] = df[c].isna().mean()
        for c in ["FRC_d", "FRC_w", "FRC_m"]:
            r[f"clip_{c}"] = (df[c].abs() >= 0.9999).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def psd_check(daily_dir, months):
    """Min eigenvalue / max eigenvalue of daily RCov on full-data days (stocks kept), one day per month."""
    out = []
    for m in months:
        b = DailyBlock.load(daily_dir / f"{m}.npz")
        d = len(b.dates) // 2
        k = b.kept[d]
        r = b.R[b.ptr[d]:b.ptr[d + 1]][:, k].astype(np.float64)
        C = ANNUALIZATION * r.T @ r
        ev = np.linalg.eigvalsh(C)
        sd = np.sqrt(np.diag(C))
        R = C / np.outer(sd, sd)
        out.append({"month": m, "day": str(pd.Timestamp(b.dates[d]).date()), "stocks": int(k.sum()),
                    "symmetric": bool(np.allclose(C, C.T)), "min_eig/max_eig": ev[0] / ev[-1],
                    "max |diag RC - 1|": np.nanmax(np.abs(np.diag(R) - 1))})
    return pd.DataFrame(out)


def char_medians(feat_dir, lo="2008-01", hi="2020-12"):
    """Median and IQR of every raw characteristic over months lo..hi vs the paper median."""
    files = [f for f in sorted(feat_dir.glob("chars_*.parquet")) if lo <= f.stem[6:] <= hi]
    c = pd.concat([pd.read_parquet(f, columns=SET1 + SET2) for f in files])
    q = c.quantile([0.25, 0.5, 0.75]).T
    out = pd.DataFrame({"char": q.index, "set": ["1" if x in SET1 else "2" for x in q.index],
                        "coverage": c.notna().mean().to_numpy(), "q25": q[0.25].to_numpy(),
                        "median": q[0.5].to_numpy(), "q75": q[0.75].to_numpy(),
                        "paper_median": [PAPER_MEDIANS[x] for x in q.index]})
    iqr = out["q75"] - out["q25"]
    out["off_by_IQR"] = (out["median"] - out["paper_median"]).abs() / iqr.where(iqr > 0)
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--features", default=str(DATA / "features"))
    a.add_argument("--overnight-report", default=str(DATA / "taq/wrds_15min/adjusted/OVERNIGHT_REPORT.md"))
    args = a.parse_args()
    fd = Path(args.features)

    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], capture_output=True,
                           text=True, cwd=ROOT)
    test_line = tests.stdout.strip().splitlines()[-1] if tests.stdout.strip() else tests.stderr[-300:]

    log = pd.read_csv(fd / "build_log.csv")
    ms = monthly_stats(fd)
    ms.to_csv(fd / "monthly_stats.csv", index=False)
    years = sorted({m[:4] for m in ms["month"]})
    psd = psd_check(fd / "daily", [f"{y}-06" for y in years if (fd / "daily" / f"{y}-06.npz").exists()])
    ch = char_medians(fd)
    w = ms["rows"]
    means = pd.DataFrame({"feature": FEATURES + [TARGET],
                          "mean_all": [np.average(ms[c], weights=w) for c in FEATURES + [TARGET]]})
    sub = ms["month"] <= "2020-12"
    means["mean_2008_2020"] = [np.average(ms.loc[sub, c], weights=w[sub]) for c in FEATURES + [TARGET]]
    means["paper"] = means["feature"].map(PAPER_MEANS)
    means["flag (>0.1)"] = np.where((means["mean_all"] - means["paper"]).abs() > 0.1, "FLAG", "")
    means["nan_share"] = [np.average(ms[f"nan_{c}"], weights=w) for c in FEATURES + [TARGET]]

    rc = ms[["month", "RC_m"]].sort_values("RC_m", ascending=False)
    seam = ms[ms["month"].between("2017-09", "2018-04")][["month", "rows", "RC_m", "ExpRC_m", "target_RC_next"]]
    on = Path(args.overnight_report)
    on_lines = on.read_text().splitlines()[2:10] if on.exists() else ["(OVERNIGHT_REPORT.md missing)"]
    on_big = [l for l in (on.read_text().splitlines() if on.exists() else []) if l.startswith("| ") and
              l[2].isdigit()]

    tcols = [c for c in log.columns if c.startswith("t_")]
    per_month = log[tcols].sum(axis=1) + log["t_setup_share"]
    timing = pd.DataFrame({"step": tcols + ["setup (inputs + characteristics panels) / month", "total"],
                           "mean s / month-end": list(log[tcols].mean()) + [log["t_setup_share"].mean(),
                                                                            per_month.mean()]})
    pilot = log[log["month"].str.startswith("2019")]

    L = ["# Feature build report", "",
         "Produced by `data/scripts/check_features.py` from `data/features/` (`data/scripts/build_features.py`)",
         "and `data/taq/wrds_15min/adjusted/` (`data/scripts/adjust_overnight.py`).", "",
         f"Feature months {ms['month'].min()} -> {ms['month'].max()} ({len(ms)} files), "
         f"{int(ms['rows'].sum()):,} pair-month rows, {ms['rows'].mean():,.0f} pairs per month.", "",
         "## Step 0: overnight returns", ""] + on_lines + [
         f"- Remaining |ret_overnight_adj| > 0.25: {len(on_big)}, listed with permno and date in "
         "OVERNIGHT_REPORT.md; by year: " + ", ".join(
             f"{y} {n}" for y, n in pd.Series([l.split("|")[2].strip()[:4] for l in on_big]).value_counts()
             .sort_index().items()) + ".", "",
         "## Run time and memory", "",
         f"Pilot (2019, 12 month-ends): {pilot[tcols].sum(axis=1).mean():.2f} s per month-end "
         f"+ {pilot['t_setup_share'].mean() * len(pilot):.0f} s setup; peak RSS {log['rss_gb'].max():.1f} GB.",
         f"Full run: {len(log)} month-ends, mean {per_month.mean():.2f} s each including setup -> "
         f"{per_month.mean() * 222 / 60:.1f} min for 222 month-ends (plus ~6 min one-off for the daily blocks).",
         "Step 3 (exact 500-day exponential window) is inside `t_realized`: every horizon is one matrix product "
         "of stacked sqrt-weighted returns, no loop over pairs.", "",
         table(timing, ".2f"), "",
         "## Checks", "",
         f"1. **Fixture / unit tests** (synthetic data, `tests/`): {test_line}. Covered: split day NVDA-style "
         "(10:1 factor) gives no overnight jump (`test_returns.py`), half day 2024-07-03 has 15 grid points, "
         "holiday 2024-07-04 absent, keep rule 25/27, brute-force equality of every horizon and of the "
         "renormalised exponential weights (`test_realized.py`).",
         "2. **Daily RCov** symmetric and positive semi-definite, RC diagonal = 1 (one mid-June day per year):", "",
         table(psd, ".2e"), "",
         "3. **Feature means vs paper Table 1** (different universe and period; flag when > 0.1 away):", "",
         table(means), "",
         "4. **Cross-sectional mean of RC_m by month**: highest months (paper Figure 1 shows late 2008 and "
         "March 2020):", "",
         table(rc.head(12)), "",
         "5. **No look-ahead**: `tests/test_pairs.py::test_no_lookahead` replaces every block after tau "
         "(returns x 3, new draws) and checks that all HAR, Exp and FRC features of month t are identical. "
         "Characteristics use funda from datadate + 6 months, fundq from rdq, CRSP up to tau "
         "(`tests/test_characteristics.py`).",
         "6. **2017-12 / 2018-01 seam** (2008-2017 converted, 2018+ from data_getter.py):", "",
         table(seam), "",
         "## Coverage", "",
         f"- Pairs with hist_days_min < 500: {np.average(ms['short_hist'], weights=w):.1%} of rows "
         f"(< 250: {np.average(ms['hist_lt_250'], weights=w):.1%}); the first two years have short windows "
         "by construction (TAQ starts 2008-01).",
         f"- Rows with an unknown sector (ExpSc = 0): {np.average(ms['sector0'], weights=w):.2%}.",
         f"- FRC at the +-1 clip: d {np.average(ms['clip_FRC_d'], weights=w):.3%}, "
         f"w {np.average(ms['clip_FRC_w'], weights=w):.3%}, m {np.average(ms['clip_FRC_m'], weights=w):.3%}.",
         f"- FRC pair entries with no common day set to 0 before the projection (mean per month): "
         + ", ".join(f"{h} {log[f'frc_filled_{h}'].mean():.0f}" for h in "dwm") + ".",
         f"- Members without gvkey (mean per month): {log['n_gvkey_missing'].mean():.1f}; without GICS sector: "
         f"{log['n_sector0'].mean():.1f}.", "",
         "## Characteristics: medians 2008-2020 vs paper (Online Appendix Tables A.1, A.2)", "",
         "`off_by_IQR` = |median - paper median| / our interquartile range; > 1 is listed below the table.", "",
         table(ch), "",
         "More than one IQR off: " + (", ".join(ch.loc[ch["off_by_IQR"] > 1, "char"]) or "none") + ".", ""]
    (fd / "BUILD_REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()

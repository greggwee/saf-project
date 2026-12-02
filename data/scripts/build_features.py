"""Build the pair-month feature panel from the adjusted TAQ panel and the WRDS pull.

Inputs (defaults under data/): taq/wrds_15min/adjusted/ (adjust_overnight.py), crsp/, compustat/,
ff/, fred/ (pull_wrds.py), universe/sp500_pit_identifiers_segments.csv.
Outputs under data/features/ (gitignored, WRDS licence):

    daily/YYYY-MM.npz           daily returns + kept mask per month (internal, saf.realized)
    chars_YYYY-MM.parquet       stock-month characteristics at tau (saf.characteristics)
    pairs_YYYY-MM.parquet       pair-month features + target + weights (saf.pairs)
    folds.csv                   rolling train / validation / test years (saf.folds)
    build_log.csv               per-month timings and counts (read by check_features.py)

    python data/scripts/build_features.py --start 2019-01 --end 2019-12     # pilot year
    python data/scripts/build_features.py                                   # 2008-01 -> 2026-05
"""
import argparse
import logging
import resource
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from saf.characteristics import RANKED, SET1, SET2, CharacteristicsBuilder, load_inputs, loadings
from saf.folds import make_folds
from saf.grid import nyse_sessions
from saf.links import ccm_gvkey_at, gics_sector_at, members_at
from saf.pairs import EXP, TARGET, frc_features, load_window, pair_table, realized_features, \
    sector_features, target_matrix
from saf.realized import DailyBlock, Window, block_path, build_blocks
from saf.universe import load_segments

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
HISTORY_MONTHS = 25           # daily blocks needed before tau for the 500-session window

log = logging.getLogger("build_features")


class BlockCache:
    """Lazily loaded DailyBlocks by month, evicting months older than the window."""

    def __init__(self, daily_dir):
        self.dir, self.blocks = Path(daily_dir), {}

    def get(self, months):
        for m in list(self.blocks):
            if m < min(months):
                del self.blocks[m]
        out = []
        for m in months:
            if m not in self.blocks:
                p = block_path(self.dir, m)
                self.blocks[m] = DailyBlock.load(p) if p.exists() else None
            if self.blocks[m] is not None:
                out.append(self.blocks[m])
        return out


def month_end(month):
    """Last NYSE session of ``month`` and its first day."""
    s = nyse_sessions(str(month)).index
    return s[-1], s[0]


def chars_table(raw, sectors):
    """Monthly stock file: permno, gvkey, sector, mcap, mcap_w90, 30 raw, 14 rank-mapped columns."""
    L = loadings(raw)
    out = raw[["gvkey", "mcap"]].copy()
    out.insert(1, "sector", sectors.astype("int8"))
    out["mcap_w90"] = out["mcap"].clip(upper=out["mcap"].quantile(0.9))
    out = pd.concat([out, raw[SET1 + SET2], L[[f"{c}_rank" for c in RANKED]]], axis=1)
    return out.rename_axis("permno").reset_index()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--start", default="2008-01", help="first feature month")
    a.add_argument("--end", default="2026-05", help="last feature month (its target is month + 1)")
    a.add_argument("--taq-dir", default=str(DATA / "taq/wrds_15min/adjusted"))
    a.add_argument("--out", default=str(DATA / "features"))
    a.add_argument("--first-test-year", type=int, default=2015)
    args = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN slices in sector means / medians
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(args.start, args.end, freq="M")
    t0 = time.time()

    all_months = [str(m) for m in pd.period_range(months[0] - HISTORY_MONTHS, months[-1] + 1, freq="M")]
    done = build_blocks(args.taq_dir, out / "daily", all_months)
    log.info("daily blocks: %d built (%.0f s)", len(done), time.time() - t0)

    seg = load_segments(DATA / "universe/sp500_pit_identifiers_segments.csv")
    fallback = seg.dropna(subset=["gvkey"]).drop_duplicates("permno", keep="last") \
        .set_index("permno")["gvkey"]
    fallback.index = fallback.index.astype("int64")
    t1 = time.time()
    inputs = load_inputs(DATA, seg["permno"].astype("int64").unique())
    taus = pd.DatetimeIndex([month_end(m)[0] for m in months])
    builder = CharacteristicsBuilder(inputs, taus)
    hgic = pd.read_parquet(DATA / "compustat/comp_co_hgic.parquet")
    t_setup = time.time() - t1
    log.info("characteristics inputs ready (%.0f s)", t_setup)

    cache, stats = BlockCache(out / "daily"), []
    for m in months:
        tm = {"month": str(m)}
        t = time.time()
        tau, first = month_end(m)
        permnos = members_at(seg, tau)
        gv = ccm_gvkey_at(inputs["ccm"], permnos, tau, fallback)
        sectors = gics_sector_at(hgic, gv, tau)
        raw = builder.at(tau, gv)
        chars = chars_table(raw, sectors)
        chars.to_parquet(out / f"chars_{m}.parquet", index=False, compression="zstd")
        tm["t_chars"] = time.time() - t

        t = time.time()
        hist = [str(x) for x in pd.period_range(m - HISTORY_MONTHS, m, freq="M")]
        win = load_window(cache.get(hist), permnos, tau)
        feats, covs, kept, n_month = realized_features(win, first)
        tm["t_realized"] = time.time() - t

        t = time.time()
        frc, filled = frc_features(covs, kept, loadings(raw).to_numpy())
        feats.update(frc)
        feats.update(sector_features({k: feats[k] for k in EXP}, sectors.to_numpy()))
        tm["t_frc_sector"] = time.time() - t

        t = time.time()
        nxt = cache.get(hist[1:] + [str(m + 1)])[-1:]
        nxt = [b for b in nxt if str(pd.Timestamp(b.dates[0]).to_period("M")) == str(m + 1)]
        feats[TARGET] = target_matrix(Window.from_blocks(nxt, permnos)) if nxt else \
            np.full((len(permnos),) * 2, np.nan)
        df = pair_table(m, permnos, feats, sectors.to_numpy(), raw["mcap"].to_numpy(),
                        win.kept_days(), n_month)
        df.to_parquet(out / f"pairs_{m}.parquet", index=False, compression="zstd")
        tm["t_target_write"] = time.time() - t
        tm.update(n_members=len(permnos), n_pairs=len(df), n_sector0=int((sectors == 0).sum()),
                  n_gvkey_missing=int(gv.isna().sum()), window_days=len(win.dates),
                  **{f"frc_filled_{h}": v for h, v in filled.items()},
                  rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
        stats.append(tm)
        log.info("%s: %d members, %s pairs, %.1f s", m, len(permnos), f"{len(df):,}",
                 sum(v for k, v in tm.items() if k.startswith("t_")))

    st = pd.DataFrame(stats)
    st["t_setup_share"] = t_setup / len(st)
    old = out / "build_log.csv"
    if old.exists():
        prev = pd.read_csv(old)
        st = pd.concat([prev[~prev["month"].isin(st["month"])], st]).sort_values("month")
    st.to_csv(old, index=False)
    last = max(str(months[-1]), *[p.stem[6:] for p in out.glob("pairs_*.parquet")])
    make_folds(last, args.first_test_year).to_csv(out / "folds.csv", index=False)
    log.info("done in %.0f s, peak RSS %.1f GB", time.time() - t0,
             resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)


if __name__ == "__main__":
    main()

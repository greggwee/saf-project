"""Build the pair-month feature panel from the adjusted TAQ panel and the WRDS pull.

Inputs (defaults under data/): taq/wrds_15min/adjusted/ (adjust_overnight.py), crsp/, compustat/,
ff/, fred/ (pull_wrds.py), universe/sp500_pit_identifiers_segments.csv.

With ``--daily-store artifacts/<run>/daily`` (the denoised daily covariance matrices written by
``corrforecast denoise``), the realized features and the target come from those matrices instead of
the 15-min returns (saf.daily_store); characteristics, universe, sectors and weights are unchanged,
and the panel has the same schema. The output then defaults to data/features_denoised/<run>/ and
gets a source.json naming the store and its estimator.

Outputs under data/features/ (gitignored, WRDS licence):

    daily/YYYY-MM.npz           daily returns + kept mask per month (internal, saf.realized)
    chars_YYYY-MM.parquet       stock-month characteristics at tau (saf.characteristics)
    pairs_YYYY-MM.parquet       pair-month features + target + weights (saf.pairs)
    origin_universe_YYYY-MM.parquet independent month-end membership/caps, including start - 1
    folds.csv                   rolling train / validation / test years (saf.folds)
    build_log.csv               per-month timings and counts (read by check_features.py)

    python data/scripts/build_features.py --start 2019-01 --end 2019-12     # pilot year
    python data/scripts/build_features.py                                   # 2008-01 -> 2026-05
    python data/scripts/build_features.py --daily-store artifacts/wrds_15min_bmn/daily   # denoised
"""
import argparse
import json
import logging
import resource
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from saf.characteristics import RANKED, SET1, SET2, CharacteristicsBuilder, load_inputs, loadings
from saf.daily_store import DailyStore
from saf.folds import make_folds
from saf.grid import nyse_sessions
from saf.links import ccm_gvkey_at, gics_sector_at, members_at
from saf.model_inputs import (
    ORIGIN_COVERAGE_CONTRACT,
    origin_universe,
    validate_daily_block,
    write_origin_feature_completion,
)
from saf.pairs import EXP, FEATURES, TARGET, frc_features, load_window, pair_table, realized_features, \
    sector_features, target_matrix
from saf.realized import EXP_WINDOW, DailyBlock, Window, block_path, build_blocks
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
                self.blocks[m] = validate_daily_block(DailyBlock.load(p), m) if p.exists() else None
            if self.blocks[m] is not None:
                out.append(self.blocks[m])
        return out


class ReturnSource:
    """Realized windows from the 15-min returns (daily blocks built from the adjusted TAQ panel)."""

    def __init__(self, taq_dir, daily_dir, months, overwrite=False):
        t0 = time.time()
        all_months = [str(m) for m in pd.period_range(months[0] - HISTORY_MONTHS, months[-1] + 1, freq="M")]
        done = build_blocks(taq_dir, daily_dir, all_months, overwrite=overwrite)
        log.info("daily blocks: %d built (%.0f s)", len(done), time.time() - t0)
        self.daily_dir = Path(daily_dir)
        self.cache = BlockCache(daily_dir)

    def history(self, m, permnos, tau):
        """Window of the last EXP_WINDOW sessions up to tau (month m)."""
        hist = [str(x) for x in pd.period_range(m - HISTORY_MONTHS, m, freq="M")]
        return load_window(self.cache.get(hist), permnos, tau)

    def next_month(self, m, permnos):
        """(window of every session of month m + 1, or None, and the target block's status). A future
        block that fails validation gives no labels; it never changes which pairs are kept."""
        path = block_path(self.daily_dir, str(m + 1))
        if not path.exists():
            return None, "missing_future_block"
        try:
            block = validate_daily_block(DailyBlock.load(path), str(m + 1))
        except ValueError:
            return None, "invalid_future_container_labels_unavailable"
        return Window.from_blocks([block], permnos), "full_calendar_container"


class StoreSource:
    """Realized windows from denoised daily covariance matrices (saf.daily_store)."""

    def __init__(self, store_dir):
        self.store = DailyStore(store_dir)
        log.info("denoised store %s: %d assets, years %s, estimator %s", store_dir, len(self.store.assets),
                 self.store.years(), self.store.meta.get("estimator", "?"))

    def history(self, m, permnos, tau):
        return self.store.window(permnos, end=tau, n_days=EXP_WINDOW)

    def next_month(self, m, permnos):
        """As ReturnSource.next_month, from the store's days of month m + 1."""
        nxt = m + 1
        w = self.store.window(permnos, nxt.start_time, nxt.end_time)
        return (w, "daily_store") if len(w.dates) else (None, "missing_future_store_days")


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


def default_out(daily_store):
    """data/features for the 15-min returns; data/features_denoised/<run> for artifacts/<run>/daily."""
    if not daily_store:
        return DATA / "features"
    p = Path(daily_store).resolve()
    return DATA / "features_denoised" / (p.parent.name if p.name == "daily" else p.name)


def write_source(out, daily_store, meta):
    """Record which denoised store (and estimator) the panel in ``out`` was built from."""
    (Path(out) / "source.json").write_text(json.dumps(
        {"realized_input": "daily_store", "daily_store": str(Path(daily_store).resolve()), "store_meta": meta},
        indent=2, default=str))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--start", default="2008-01", help="first feature month")
    a.add_argument("--end", default="2026-05", help="last feature month (its target is month + 1)")
    a.add_argument("--taq-dir", default=str(DATA / "taq/wrds_15min/adjusted"))
    a.add_argument("--daily-store", default=None,
                   help="denoised daily store (artifacts/<run>/daily); default: the 15-min returns")
    a.add_argument("--out", default=None,
                   help="default data/features, or data/features_denoised/<run> with --daily-store")
    a.add_argument("--overwrite-daily", action="store_true", help="rebuild cached daily blocks from adjusted TAQ")
    a.add_argument("--first-test-year", type=int, default=2015)
    args = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN slices in sector means / medians
    out = Path(args.out or default_out(args.daily_store))
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new feature directory rather than mixing old/partial builds.")
    out.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(args.start, args.end, freq="M")
    t0 = time.time()
    if args.daily_store:
        source = StoreSource(args.daily_store)
        write_source(out, args.daily_store, source.store.meta)
    else:
        source = ReturnSource(args.taq_dir, out / "daily", months, overwrite=args.overwrite_daily)

    seg = load_segments(DATA / "universe/sp500_pit_identifiers_segments.csv")
    fallback = seg.dropna(subset=["gvkey"]).drop_duplicates("permno", keep="last") \
        .set_index("permno")["gvkey"]
    fallback.index = fallback.index.astype("int64")
    t1 = time.time()
    inputs = load_inputs(DATA, seg["permno"].astype("int64").unique())
    # HMM session month t uses membership/caps known at the end of t-1. Build the independent
    # first preceding snapshot too; never recover it from pair rows or from t's later membership.
    universe_months = pd.period_range(months[0] - 1, months[-1], freq="M")
    taus = pd.DatetimeIndex([month_end(m)[0] for m in universe_months])
    builder = CharacteristicsBuilder(inputs, taus)
    hgic = pd.read_parquet(DATA / "compustat/comp_co_hgic.parquet")
    t_setup = time.time() - t1
    log.info("characteristics inputs ready (%.0f s)", t_setup)

    prev = universe_months[0]
    tau = month_end(prev)[0]
    permnos = members_at(seg, tau)
    gv = ccm_gvkey_at(inputs["ccm"], permnos, tau, fallback)
    raw = builder.at(tau, gv)
    origin_universe(prev, permnos, raw["mcap"].to_numpy()).to_parquet(
        out / f"origin_universe_{prev}.parquet", index=False, compression="zstd")

    stats = []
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
        origin_universe(m, permnos, raw["mcap"].to_numpy()).to_parquet(
            out / f"origin_universe_{m}.parquet", index=False, compression="zstd")
        tm["t_chars"] = time.time() - t

        t = time.time()
        win = source.history(m, permnos, tau)
        feats, covs, kept, n_month = realized_features(win, first)
        tm["t_realized"] = time.time() - t

        t = time.time()
        frc, filled = frc_features(covs, kept, loadings(raw).to_numpy())
        feats.update(frc)
        feats.update(sector_features({k: feats[k] for k in EXP}, sectors.to_numpy()))
        tm["t_frc_sector"] = time.time() - t

        t = time.time()
        nxt, target_status = source.next_month(m, permnos)
        feats[TARGET] = target_matrix(nxt) if nxt is not None else np.full((len(permnos),) * 2, np.nan)
        df = pair_table(m, permnos, feats, sectors.to_numpy(), raw["mcap"].to_numpy(),
                        win.kept_days(), n_month)
        df.to_parquet(out / f"pairs_{m}.parquet", index=False, compression="zstd")
        tm["t_target_write"] = time.time() - t
        n_labeled = int(np.isfinite(df[TARGET]).sum())
        tm.update(n_members=len(permnos), n_pairs=len(df), n_pairs_labeled=n_labeled,
                  n_pairs_unlabeled=len(df) - n_labeled,
                  target_block_status=target_status,
                  n_pairs_finite_origin_features=int(np.isfinite(df[FEATURES]).all(axis=1).sum()),
                  coverage_contract=ORIGIN_COVERAGE_CONTRACT,
                  target_used_for_row_selection=False, n_sector0=int((sectors == 0).sum()),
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
    write_origin_feature_completion(out, months, builder="denoised_daily_store_and_wrds_characteristics"
                                    if args.daily_store else "adjusted_taq_and_wrds_characteristics")
    log.info("done in %.0f s, peak RSS %.1f GB", time.time() - t0,
             resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)


if __name__ == "__main__":
    main()

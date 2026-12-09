"""Thin loader for corrforecast's stage-2 artifacts (docs/features_spec.md).

Reads, never computes:
  features/pairs/year=<Y>/part.parquet   pair panel: month, i, j, 25 features, target, Z, caps
  features/columns.json                  column manifest (optional; defaults below)
  features/market_daily.parquet          daily HMM input M
  features/labels.parquet                label intervals per target month
  features/sample_corr/year=<Y>/         optional SC_<k> sample correlations (benchmark inputs only)
  features/denoised/year=<Y>/            optional 25 features from denoised daily covariances (Leg 2's
                                         alternative feature set, data/scripts/build_denoised.py)
  forecasts/splits.json                  rolling windows (optional; built here if absent)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from ..names import ALL_FEATURES, MARKET_DAILY_COLS, SPLIT_CHARACTERISTICS, TARGET
from .panel import Panel, validate_inputs
from .windows import (
    InputError,
    LabelIntervals,
    RollingConfig,
    Window,
    assess_windows,
    make_windows,
    period,
)

DEFAULT_SPLIT_VARS = (["same_sector", "sector_i", "sector_j", "cap_i", "cap_j", "cap_rank_i", "cap_rank_j"]
                      + [f"{c}_{s}" for c in SPLIT_CHARACTERISTICS for s in ("i", "j")])
CONFIG_KEYS = ("train_months", "val_months", "test_months", "step_months", "min_train_months",
               "embargo_months", "refit_on_train_plus_val")


def read_columns(features_dir: Path) -> dict:
    f = features_dir / "columns.json"
    if f.exists():
        return json.loads(f.read_text())
    return {"features": list(ALL_FEATURES), "target": TARGET, "split_vars": DEFAULT_SPLIT_VARS,
            "weights": ["cap_i", "cap_j"], "market_daily": list(MARKET_DAILY_COLS)}


def read_pairs(features_dir: Path, columns: list[str]) -> pd.DataFrame:
    dset = ds.dataset(features_dir / "pairs", format="parquet", partitioning="hive")
    have = set(dset.schema.names)
    cols = [c for c in dict.fromkeys(["month", "i", "j", *columns]) if c in have]
    df = dset.to_table(columns=cols).to_pandas()
    df["month"] = pd.to_datetime(df["month"]).astype("datetime64[ns]")
    return df


def read_bench(features_dir: Path, idx: pd.MultiIndex) -> pd.DataFrame | None:
    """SC_<k> columns of `features/sample_corr/` (data/scripts/build_sample_corr.py) aligned to the
    panel rows, or None if the folder is absent. Benchmark inputs, never model features."""
    d = features_dir / "sample_corr"
    if not d.exists():
        return None
    df = ds.dataset(d, format="parquet", partitioning="hive", exclude_invalid_files=True).to_table().to_pandas()
    df = df.drop(columns=[c for c in ("year",) if c in df.columns])
    df["month"] = pd.to_datetime(df["month"]).astype("datetime64[ns]")
    df = df.set_index(pd.MultiIndex.from_arrays([df.pop("month"), df.pop("i").astype(np.int64),
                                                 df.pop("j").astype(np.int64)], names=["t", "i", "j"]))
    return df.astype(np.float64).reindex(idx)


def read_denoised(features_dir: Path, X: pd.DataFrame) -> tuple[pd.DataFrame | None, int]:
    """The denoised feature set of `features/denoised/` aligned to the rows and columns of X, or
    (None, 0) if absent. A value the denoised build could not compute (a stock the estimator dropped
    on too many days) takes the raw feature's value; their number is returned."""
    d = features_dir / "denoised"
    if not d.exists():
        return None, 0
    df = ds.dataset(d, format="parquet", partitioning="hive", exclude_invalid_files=True).to_table().to_pandas()
    df["month"] = pd.to_datetime(df["month"]).astype("datetime64[ns]")
    idx = pd.MultiIndex.from_arrays([df["month"], df["i"].astype(np.int64), df["j"].astype(np.int64)],
                                    names=["t", "i", "j"])
    Xd = pd.DataFrame(df[list(X.columns)].to_numpy(np.float64), index=idx, columns=X.columns).reindex(X.index)
    miss = Xd.isna().to_numpy()
    Xd = Xd.where(~miss, X)
    return Xd, int(miss.sum())


def windows_from_splits(splits: dict) -> tuple[list[Window], RollingConfig]:
    cfg = RollingConfig(**{k: splits["config"][k] for k in CONFIG_KEYS if k in splits["config"]})
    out = []
    for w in splits["windows"]:
        rng = {b: (period(w[b]["start"]), period(w[b]["end"])) for b in ("train", "val", "test")}
        n = {b: w[b].get("n_months") for b in ("train", "val", "test")}
        out.append(Window(int(w["window"]), rng["train"], rng["val"], rng["test"], n_months=n,
                          n_feature_months=w.get("n_feature_months", {}),
                          n_labeled_months=w.get("n_labeled_months", {}),
                          usable=bool(w.get("usable", True)), reason=w.get("reason"),
                          n_purged_rows=int(w.get("n_purged_rows", 0)),
                          embargo_months=cfg.embargo_months))
    return out, cfg


def from_corrforecast(run_dir, windows: list[int] | None = None, validate: bool = True,
                      config: RollingConfig | None = None) -> Panel:
    """Load a corrforecast run into a `Panel`.

    run_dir: the corrforecast run folder (holding `features/` and `forecasts/`).
    windows: optional subset of window numbers to keep (others are marked unusable).
    All eligible origin-feature rows are retained, including nullable targets.
    Finite labels are required only for fitting/validation/scoring. Both loaded
    and generated split availability are reassessed from the actual panel.
    Automatic windows cover complete test-origin feature blocks only; a latest
    partial block is not a supported live-forecast mode.
    """
    run_dir = Path(run_dir)
    fdir = run_dir / "features"
    cols = read_columns(fdir)
    feats = list(cols["features"])
    if tuple(feats) != ALL_FEATURES:
        raise InputError("columns.json features differ from names.ALL_FEATURES")
    zcols = list(cols.get("split_vars", DEFAULT_SPLIT_VARS))
    wcols = list(cols.get("weights", ["cap_i", "cap_j"]))
    target_col = cols.get("target", TARGET)
    df = read_pairs(fdir, feats + [target_col] + zcols + wcols)
    if df.empty:
        raise InputError("pair panel has no origin-feature rows")
    if target_col not in df:
        df[target_col] = np.nan
    df = df.sort_values(["month", "i", "j"]).reset_index(drop=True)
    zcols = [c for c in zcols if c in df.columns]
    idx = pd.MultiIndex.from_arrays([df["month"], df["i"].astype(np.int64), df["j"].astype(np.int64)],
                                    names=["t", "i", "j"])
    X = pd.DataFrame(df[feats].to_numpy(np.float64), index=idx, columns=feats)
    target_values = df[target_col].to_numpy(np.float64)
    y = pd.Series(target_values, index=idx, name=TARGET)
    Z = df[zcols].copy()
    if "same_sector" in Z:
        Z["same_sector"] = Z["same_sector"].astype(float)      # bool -> 0/1
    Z = Z.astype(np.float64).set_axis(idx)
    caps = df[[c for c in wcols if c in df.columns]].set_axis(idx) if wcols else None

    M = pd.read_parquet(fdir / "market_daily.parquet")
    M["date"] = pd.to_datetime(M["date"]).astype("datetime64[ns]")   # pandas 2.x keeps parquet's unit
    M = M.set_index("date").sort_index()
    extra = fdir / "regime_daily.parquet"                  # optional candidate HMM inputs (saf.regime_features)
    if extra.exists():
        E = pd.read_parquet(extra)
        E["date"] = pd.to_datetime(E["date"]).astype("datetime64[ns]")
        M = M.join(E.set_index("date").drop(columns=[c for c in E.columns if c in M.columns]), how="left")
    labels = pd.read_parquet(fdir / "labels.parquet")
    labels["target_month"] = pd.PeriodIndex(pd.to_datetime(labels["target_month"]), freq="M")
    for c in ("label_start", "label_end"):
        labels[c] = pd.to_datetime(labels[c]).astype("datetime64[ns]")
    labels = labels.set_index("target_month")

    sfile = run_dir / "forecasts" / "splits.json"
    if sfile.exists():
        wins, cfg = windows_from_splits(json.loads(sfile.read_text()))
    else:
        cfg = config or RollingConfig()
        tm = pd.PeriodIndex(df["month"], freq="M") + 1
        first_test = tm.min() + cfg.train_months + cfg.val_months
        n = (tm.max().ordinal - first_test.ordinal + 1) // cfg.step_months * cfg.step_months
        if n <= 0:
            raise InputError("no complete test-origin feature block after train/validation; "
                             "latest partial test blocks are unsupported")
        wins = make_windows(first_test, first_test + n - 1, cfg)
    tm = pd.PeriodIndex(df["month"], freq="M") + 1
    wins = assess_windows(wins, tm.asi8, np.isfinite(y.to_numpy()), LabelIntervals(labels), cfg)
    if windows is not None:
        from dataclasses import replace
        wins = [w if w.window in windows else replace(w, usable=False, reason="not selected")
                for w in wins]
    keep = list(cols.get("market_daily", MARKET_DAILY_COLS))
    if extra.exists():
        keep += [c for c in E.columns if c != "date" and c not in keep]
    panel = Panel(X=X, y=y, Z=Z, M=M[[c for c in keep if c in M.columns]],
                  windows=wins, labels=labels, caps=caps, config=cfg, bench=read_bench(fdir, idx))
    Xd, n_filled = read_denoised(fdir, X)
    panel.Xd = Xd
    panel.meta["n_denoised_values_filled_raw"] = n_filled
    test_months = np.concatenate([w.months("test") for w in wins if w.usable]) if any(w.usable for w in wins)         else np.array([], np.int64)
    in_test = np.isin(panel.target, test_months)
    panel.meta.update({
        "n_test_feature_rows": int(in_test.sum()),
        "n_test_rows_nan_target": int((in_test & ~panel.has_y).sum()),
        "n_test_rows_unlabeled": int((in_test & ~panel.has_y).sum()),
        "target_policy": "nullable_not_used_for_origin_row_selection",
        "window_availability_reassessed": True,
        "latest_partial_test_block_supported": False,
    })
    for key in ("schema_version", "coverage_contract", "origin_universe", "pair_eligibility",
                "label_interval_source", "market_universe_policy"):
        if key in cols:
            panel.meta[key] = cols[key]
    if validate:
        validate_inputs(panel)
    return panel

"""Synthetic monthly pair panel with planted structure (SPEC "Tests and acceptance criteria").

- daily M with a two-state Markov regime in rc_ew = ρ̄_d (0.30 calm, 0.55 stress, sd 0.06);
  `null=True`: one state
- 25 features named as names.ALL_FEATURES, all in (-1, 1), noisy views of a latent pair level
- Z per features_spec §3.2 (sector, caps, ranks, beta, characteristics)
- labels y = tanh(theta . [1, x]) + noise, with theta depending on the target month's
  regime (majority of its days) and, in the calm state, on |size_i - size_j| < 0.5 (`null=True`: one theta)
- windows 48/12/6 months, step 6, label intervals = calendar months of the daily dates
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from saf.corrlib.inputs import Panel, RollingConfig, assess_windows, calendar_labels, make_windows
from saf.corrlib.inputs.windows import LabelIntervals
from saf.corrlib.names import ALL_FEATURES, SPLIT_CHARACTERISTICS

SPLIT_VAR = "size_absdiff"
THRESHOLD = 0.5
ACTIVE = ("RC_d", "RC_w", "RC_m", "ExpRC_m")
THETAS = {  # intercept + coefficients on ACTIVE
    "calm_lo": (0.05, (0.10, 0.15, 0.60, 0.10)),
    "calm_hi": (0.35, (0.05, 0.05, 0.20, 0.00)),
    "stress": (0.45, (0.30, 0.25, 0.30, 0.10)),
}


def month_end(p: pd.Period) -> pd.Timestamp:
    return p.to_timestamp(how="end").normalize()


def theta_vector(name: str) -> np.ndarray:
    c, b = THETAS[name]
    th = np.zeros(len(ALL_FEATURES) + 1)
    th[0] = c
    for f, v in zip(ACTIVE, b):
        th[1 + ALL_FEATURES.index(f)] = v
    return th


def make_synthetic(n_assets: int = 40, first_target: str = "2010-01", last_target: str = "2022-12",
                   first_test: str | None = None, last_test: str | None = None, null: bool = False,
                   seed: int = 0, noise: float = 0.05, p_switch: float = 1 / 100,
                   config: RollingConfig = RollingConfig()):
    rng = np.random.default_rng(seed)
    ft, lt = pd.Period(first_target, "M"), pd.Period(last_target, "M")
    dates = pd.bdate_range("2008-01-01", month_end(lt + 1))      # burn-in + one month after
    D = len(dates)

    # ---- daily regime and M
    state = np.zeros(D, int)
    if not null:
        state[0] = 0
        for d in range(1, D):
            state[d] = state[d - 1] if rng.random() > p_switch else 1 - state[d - 1]
    e = rng.normal(size=(D, 4))
    rc = 0.30 + 0.25 * state + 0.06 * e[:, 0]            # ρ̄_d: Gaussian around a state level
    M = pd.DataFrame({
        "rc_ew": rc,
        "rc_vw": rc + 0.02 * e[:, 1],
        "rc_disp": np.exp(np.log(0.22) - 0.25 * state + 0.08 * e[:, 2]),
        "rv_ew": -3.2 + 0.9 * state + 0.2 * e[:, 3],
    }, index=pd.DatetimeIndex(dates, name="date"))
    day_month = dates.to_period("M")
    month_state = pd.Series(state, index=day_month).groupby(level=0).mean().round().astype(int)

    # ---- stocks and pairs
    pairs = list(itertools.combinations(range(n_assets), 2))
    I = np.array([a for a, _ in pairs]); J = np.array([b for _, b in pairs])
    P = len(pairs)
    sector = rng.integers(10, 15, size=n_assets).astype(np.int16)
    size = rng.uniform(-1, 1, size=n_assets)
    beta = rng.normal(1.0, 0.3, size=n_assets)
    cap_u = rng.uniform(-1, 1, size=n_assets)                   # market cap rank, unrelated to `size`
    same = (sector[I] == sector[J])
    base = 0.15 + 0.25 * same + 0.10 * (size[I] + size[J]) / 2
    hi = np.abs(size[I] - size[J]) >= THRESHOLD

    origins = pd.period_range(ft - 1, lt, freq="M")     # targets ft..lt; origin lt has no target yet
    T = len(origins)
    a = np.zeros(P)
    blocks_X, blocks_Z, ys, idx = [], [], [], []
    th = {k: theta_vector(k) for k in THETAS}
    for k, o in enumerate(origins):
        a = 0.7 * a + 0.15 * rng.normal(size=P)
        z = base + a
        nz = lambda s: s * rng.normal(size=P)
        f = {}
        f["RC_m"], f["RC_w"], f["RC_d"] = np.tanh(z + nz(0.05)), np.tanh(z + nz(0.12)), np.tanh(z + nz(0.2))
        for h, s in zip("dwm", (0.2, 0.15, 0.1)):
            f[f"RC_{h}_neg"] = np.tanh(z + 0.1 + nz(s))
            f[f"FRC_{h}"] = np.tanh(base + nz(0.1))
        for h in "dwmq":
            f[f"ExpRC_{h}"] = np.tanh(z + nz(0.08))
            f[f"ExpRC_{h}_neg"] = np.tanh(z + 0.1 + nz(0.1))
            f[f"ExpScRC_{h}"] = np.tanh(0.8 * z + nz(0.1))
            f[f"ExpScRC_{h}_neg"] = np.tanh(0.8 * z + 0.1 + nz(0.1))
        Xk = np.column_stack([f[c] for c in ALL_FEATURES])
        tgt = o + 1
        if k == T - 1:
            yk = np.full(P, np.nan)
        else:
            s_t = 0 if null else int(month_state.get(tgt, 0))
            if null:
                theta = np.broadcast_to(th["calm_lo"], (P, len(ALL_FEATURES) + 1))
            elif s_t == 1:
                theta = np.broadcast_to(th["stress"], (P, len(ALL_FEATURES) + 1))
            else:
                theta = np.where(hi[:, None], th["calm_hi"], th["calm_lo"])
            u = theta[:, 0] + (Xk * theta[:, 1:]).sum(1)
            yk = np.clip(np.tanh(u) + noise * rng.normal(size=P), -0.999, 0.999)
        chars = {"size": size, "beta": beta, "bm": rng.uniform(-1, 1, n_assets),
                 "rev": rng.uniform(-1, 1, n_assets), "mom": rng.uniform(-1, 1, n_assets)}
        cap = np.exp(10 + 2 * cap_u)
        zc = {"same_sector": same.astype(float), "sector_i": sector[I].astype(float),
              "sector_j": sector[J].astype(float), "cap_i": cap[I], "cap_j": cap[J],
              "cap_rank_i": cap_u[I], "cap_rank_j": cap_u[J]}
        for c in SPLIT_CHARACTERISTICS:
            zc[f"{c}_i"], zc[f"{c}_j"] = chars[c][I], chars[c][J]
        blocks_X.append(Xk); blocks_Z.append(pd.DataFrame(zc)); ys.append(yk)
        idx.append(np.full(P, month_end(o).value))
    t_idx = pd.DatetimeIndex(np.concatenate(idx))
    index = pd.MultiIndex.from_arrays([t_idx, np.tile(I, T).astype(np.int64), np.tile(J, T).astype(np.int64)],
                                      names=["t", "i", "j"])
    X = pd.DataFrame(np.vstack(blocks_X), index=index, columns=list(ALL_FEATURES))
    Z = pd.concat(blocks_Z, ignore_index=True).set_axis(index)
    y = pd.Series(np.concatenate(ys), index=index, name="target")
    keep = y.notna().to_numpy()                       # loader drops NaN-target rows too
    X, Z, y = X[keep], Z[keep], y[keep]
    caps = Z[["cap_i", "cap_j"]].copy()

    labels = calendar_labels(dates)
    first_test = first_test or str(ft + config.train_months + config.val_months)
    last_test = last_test or str(lt)
    wins = make_windows(first_test, last_test, config)
    tm = pd.PeriodIndex(X.index.get_level_values("t"), freq="M").asi8 + 1
    wins = assess_windows(wins, tm, np.ones(len(tm), bool), LabelIntervals(labels), config)
    panel = Panel(X=X, y=y, Z=Z, M=M, windows=wins, labels=labels, caps=caps, config=config)
    truth = {"daily_state": pd.Series(state, index=dates), "month_state": month_state,
             "split_var": SPLIT_VAR, "threshold": THRESHOLD, "thetas": th, "null": null}
    return panel, truth


def write_corrforecast_run(panel: Panel, run_dir, run: str = "synthetic") -> Path:
    """Write `panel` as corrforecast stage-2 artifacts (features_spec §3-§5.5)."""
    run_dir = Path(run_dir)
    fdir = run_dir / "features"
    idx = panel.X.index
    df = pd.DataFrame({"month": idx.get_level_values("t"),
                       "i": idx.get_level_values("i").astype(np.int32),
                       "j": idx.get_level_values("j").astype(np.int32)})
    for c in panel.X.columns:
        df[c] = panel.X[c].to_numpy(np.float32)
    df["target"] = panel.y.to_numpy(np.float32)
    df["cap_i"] = panel.caps["cap_i"].to_numpy(); df["cap_j"] = panel.caps["cap_j"].to_numpy()
    df["same_sector"] = panel.Z["same_sector"].to_numpy() > 0.5
    for c in panel.Z.columns:
        if c in ("same_sector", "cap_i", "cap_j"):
            continue
        df[c] = panel.Z[c].to_numpy(np.int16 if c.startswith("sector_") else np.float32)
    for year, part in df.groupby(df["month"].dt.year):
        d = fdir / "pairs" / f"year={year}"
        d.mkdir(parents=True, exist_ok=True)
        part.drop(columns=[]).to_parquet(d / "part.parquet", index=False)
    zcols = ["same_sector"] + [c for c in panel.Z.columns if c != "same_sector"]
    (fdir / "columns.json").write_text(json.dumps({
        "schema_version": 1, "features": list(ALL_FEATURES), "target": "target",
        "split_vars": zcols, "weights": ["cap_i", "cap_j"],
        "market_daily": ["rc_ew", "rc_vw", "rc_disp", "rv_ew"], "labels": "labels.parquet"}))
    M = panel.M.reset_index()
    M["date"] = M["date"].dt.date.astype("datetime64[s]")
    M.to_parquet(fdir / "market_daily.parquet", index=False)
    lab = panel.labels.reset_index()
    lab["target_month"] = lab["target_month"].dt.to_timestamp(how="end").dt.normalize()
    lab["n_days"] = lab["n_days"].astype(np.int16)
    lab.to_parquet(fdir / "labels.parquet", index=False)
    tm = pd.PeriodIndex(idx.get_level_values("t"), freq="M") + 1
    cfg = panel.config
    splits = {
        "schema_version": 1, "run": run, "month_convention": "target month, YYYY-MM, inclusive ranges",
        "config": {"train_months": cfg.train_months, "val_months": cfg.val_months,
                   "test_months": cfg.test_months, "step_months": cfg.step_months,
                   "first_test_month": str(panel.windows[0].test[0]),
                   "last_test_month": str(panel.windows[-1].test[1]),
                   "min_train_months": cfg.min_train_months, "embargo_months": cfg.embargo_months,
                   "refit_on_train_plus_val": cfg.refit_on_train_plus_val},
        "panel": {"first_target_month": str(tm.min()), "last_target_month": str(tm.max())},
        "windows": [w.to_json() for w in panel.windows],
    }
    (run_dir / "forecasts").mkdir(parents=True, exist_ok=True)
    (run_dir / "forecasts" / "splits.json").write_text(json.dumps(splits, indent=1))
    return run_dir

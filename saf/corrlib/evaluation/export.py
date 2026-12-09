"""Write test predictions in corrforecast's §5.4 format, to corrlib's own folder."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..inputs.windows import Window

DEFAULT_ROOT = Path("artifacts") / "corrlib"


def default_out_dir(run: str) -> Path:
    """artifacts/corrlib/<run>: the `params.path` of corrforecast's `external` model."""
    return DEFAULT_ROOT / run


def write_corrforecast_predictions(out_dir, preds: pd.DataFrame, y: pd.Series, windows: list[Window],
                                   caps: pd.DataFrame | None = None,
                                   forbidden: list | None = None) -> list[Path]:
    """Write one parquet file per test block:
    `<out_dir>/forecasts/predictions/year=<Y>/part-<YYYY-MM>.parquet`.

    preds: index (t, i, j), one column per model (projected test predictions).
    y: nullable realized targets; forecasts remain present when labels are unknown.
    windows: the windows whose test blocks
    cover the rows (each row goes to the window whose test block holds its target month).
    forbidden: folders (e.g. the corrforecast run) that must not contain `out_dir`.
    Columns: month, target_month, i, j, target, has_target, cap_i, cap_j, window, <models>.
    """
    out_dir = Path(out_dir).resolve()
    for f in forbidden or []:
        f = Path(f).resolve()
        if out_dir == f or f in out_dir.parents:
            raise ValueError(f"refusing to write inside the corrforecast run folder {f}")
    idx = preds.index
    month = pd.DatetimeIndex(idx.get_level_values("t"))
    target_p = pd.PeriodIndex(month, freq="M") + 1
    target = y.reindex(idx).to_numpy(np.float64)
    has_target = np.isfinite(target)
    df = pd.DataFrame({
        "month": month.to_numpy(),
        "target_month": target_p.to_timestamp(how="end").normalize().to_numpy(),
        "i": idx.get_level_values("i").to_numpy(np.int32),
        "j": idx.get_level_values("j").to_numpy(np.int32),
        "target": np.where(has_target, target, np.nan).astype(np.float32),
        "has_target": has_target,
    })
    if caps is not None:
        df["cap_i"] = caps["cap_i"].reindex(idx).to_numpy(np.float64)
        df["cap_j"] = caps["cap_j"].reindex(idx).to_numpy(np.float64)
    win = np.full(len(df), -1, np.int16)
    tp = target_p.asi8
    for w in windows:
        m = (tp >= w.test[0].ordinal) & (tp <= w.test[1].ordinal)
        win[m] = w.window
    if (win < 0).any():
        raise ValueError(f"{int((win < 0).sum())} prediction rows are outside every test block")
    df["window"] = win
    for c in preds.columns:
        df[c] = preds[c].to_numpy(np.float32)
    written = []
    for w in windows:
        blk = df[df["window"] == w.window]
        if blk.empty:
            continue
        name = f"part-{w.test[0].strftime('%Y-%m')}.parquet"
        for year, part in blk.groupby(pd.DatetimeIndex(blk["target_month"]).year):
            d = out_dir / "forecasts" / "predictions" / f"year={year}"
            d.mkdir(parents=True, exist_ok=True)
            part.sort_values(["month", "i", "j"]).to_parquet(d / name, index=False)
            written.append(d / name)
    return written

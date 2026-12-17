"""Read corrlib pair archives without loading model pickles or retraining models.

All dates are exchange-local, timezone-naive session dates. Stock IDs are stable
identifiers (native corrlib i/j are PERMNOs), never offsets into an assets array.
Supporting returns are decimal simple total returns, not HMM correlation inputs.
"""

from __future__ import annotations

import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from saf.evaluation.accuracy import validate_realized
from saf.evaluation.data import EvaluationInputs, read_spy_prices
from saf.evaluation.premium import validate_pair_forecasts


def file_digest(path: Path) -> str:
    """Hash large inputs in chunks rather than copying the entire file into RAM."""
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prediction_files(run_dir: Path) -> list[Path]:
    """Locate the native export, accepting a run or its prediction-root folder."""
    root = Path(run_dir).resolve()
    if any((folder / ".incomplete_export").exists() for folder in [root, *list(root.parents)[:3]]):
        raise ValueError(
            "This handoff export is incomplete; finish or regenerate it before evaluation."
        )
    candidates = [
        root / "predictions" / "forecasts" / "predictions",
        root / "forecasts" / "predictions",
        root / "predictions",
        root,
    ]
    for folder in candidates:
        files = sorted(folder.glob("year=*/*.parquet"))
        if files:
            return files
    if (root / "monthly_loss.csv").is_file() or (root / "oos.csv").is_file():
        raise FileNotFoundError(
            "This is a summary-only corrlib folder. Aggregate losses and R2 scores "
            "cannot reconstruct pair-level correlation forecasts. Obtain the run's "
            "predictions/forecasts/predictions/ archive, or export a small subset "
            "from the team's saved window results without retraining."
        )
    raise FileNotFoundError(
        "No corrlib prediction archive: expected "
        "<run>/predictions/forecasts/predictions/year=YYYY/*.parquet. "
        "Run analysis/run_corrlib.py evaluate first. Model pickles are not read."
    )


def _read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    return pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)


def read_stock_returns(path: Path, assets: set[str] | None = None) -> pd.DataFrame:
    """Read a wide date/ID CSV or normalized/native CRSP long return panel.

    Long forms: date,asset_id,ret; date,permno,ret; dlycaldt,permno,dlyret.
    No forward filling, price-return conversion, or delisting imputation occurs.
    """
    frame = _read_table(path)
    frame = frame.rename(columns={"dlycaldt": "date", "dlyret": "ret", "permno": "asset_id"})
    if "date" not in frame:
        raise ValueError("Stock return input needs a date column.")
    frame["date"] = pd.to_datetime(frame.date)
    if frame.date.isna().any():
        raise ValueError("Stock return dates cannot be missing.")
    if {"asset_id", "ret"} <= set(frame):
        if frame.asset_id.isna().any():
            raise ValueError("Stock return IDs cannot be missing.")
        frame["asset_id"] = frame.asset_id.astype(str)
        if assets is not None:
            frame = frame.loc[frame.asset_id.isin(assets)]
        if frame.duplicated(["date", "asset_id"]).any():
            raise ValueError("Duplicate stock ID/date in total returns.")
        result = frame.pivot(index="date", columns="asset_id", values="ret")
    else:
        if frame.date.duplicated().any():
            raise ValueError("Duplicate stock-return dates.")
        result = frame.set_index("date")
        result.columns = result.columns.astype(str)
        if assets is not None:
            result = result.loc[:, result.columns.isin(assets)]
    if result.columns.has_duplicates or result.empty:
        raise ValueError("Stock returns need uniquely identified, nonempty assets.")
    if assets is not None and assets - set(result.columns):
        raise ValueError(f"Missing stock returns for IDs {sorted(assets - set(result.columns))}.")
    result = result.apply(pd.to_numeric, errors="raise").astype(float).sort_index()
    if np.isinf(result.to_numpy()).any() or (result < -1).any().any():
        raise ValueError("Stock returns must be decimal simple returns >= -1; infinity is invalid.")
    return result


def read_market_returns(path: Path, units: str = "decimal") -> pd.DataFrame:
    """Read total-market/RF or Fama-French monthly excess-market/RF columns.

    units is explicit: decimal (default) or percent for BOTH return columns.
    market_daily.parquet with rc_ew/rv_ew is NOT a market-return series.
    """
    frame = _read_table(path).rename(columns={"month": "target_month", "date": "target_month"})
    if "target_month" not in frame:
        raise ValueError("Market returns need target_month (or month/date), not HMM rc_ew inputs.")
    if {"market_return", "risk_free_return"} <= set(frame):
        cols = ["market_return", "risk_free_return"]
    else:
        frame = frame.rename(
            columns={
                "mktrf": "mkt_excess",
                "Mkt-RF": "mkt_excess",
                "rf": "risk_free_return",
                "RF": "risk_free_return",
            }
        )
        if not {"mkt_excess", "risk_free_return"} <= set(frame):
            raise ValueError(
                "Supply actual monthly market returns and RF; corrlib market_daily contains correlations, not returns."
            )
        cols = ["mkt_excess", "risk_free_return"]
    if units not in {"decimal", "percent"}:
        raise ValueError("Market return units must be decimal or percent.")
    frame[cols] = frame[cols].apply(pd.to_numeric, errors="raise") / (
        100 if units == "percent" else 1
    )
    if "market_return" not in cols:
        frame["market_return"] = frame.mkt_excess + frame.risk_free_return
    frame["target_month"] = pd.PeriodIndex(pd.to_datetime(frame.target_month), freq="M")
    result = frame[["target_month", "market_return", "risk_free_return"]].copy()
    if result.empty or result.isna().any().any() or result.duplicated("target_month").any():
        raise ValueError("Market return months must be nonempty, unique and observed.")
    values = result[["market_return", "risk_free_return"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= -1).any():
        raise ValueError("Invalid monthly market/RF simple returns or units.")
    return result.sort_values("target_month").reset_index(drop=True)


def _cap_table(frame: pd.DataFrame) -> pd.DataFrame | None:
    if ("cap_i" in frame) != ("cap_j" in frame):
        raise ValueError("Supply both cap_i and cap_j or omit both for EW-only evaluation.")
    if not {"cap_i", "cap_j"} <= set(frame):
        return None
    pieces = [
        frame[["month", side, f"cap_{side}"]].rename(
            columns={"month": "asof_month", side: "stock", f"cap_{side}": "market_cap"}
        )
        for side in ["i", "j"]
    ]
    caps = pd.concat(pieces, ignore_index=True)
    caps["asof_month"] = pd.PeriodIndex(caps.asof_month, freq="M")
    caps["stock"] = caps.stock.astype(str)
    caps["market_cap"] = pd.to_numeric(caps.market_cap, errors="raise")
    if not np.isfinite(caps.market_cap).all() or (caps.market_cap <= 0).any():
        raise ValueError("Archived cap_i/cap_j must be positive observed as-of capitalizations.")
    if caps.groupby(["asof_month", "stock"]).market_cap.nunique().gt(1).any():
        raise ValueError(
            "Conflicting archived capitalizations for the same stock and origin month."
        )
    return caps.drop_duplicates(["asof_month", "stock"]).reset_index(drop=True)


def _filter_eligibility(forecasts: pd.DataFrame, path: Path) -> pd.DataFrame:
    eligible = _read_table(path)
    if (
        not {"asof_month", "stock"} <= set(eligible)
        or eligible[["asof_month", "stock"]].isna().any().any()
    ):
        raise ValueError("Eligibility needs origin-known asof_month,stock rows.")
    eligible["asof_month"] = pd.PeriodIndex(eligible.asof_month, freq="M")
    eligible["stock"] = eligible.stock.astype(str)
    if eligible.duplicated(["asof_month", "stock"]).any():
        raise ValueError("Duplicate origin eligibility rows.")
    groups = dict(tuple(eligible.groupby("asof_month")))
    kept = []
    for month, frame in forecasts.groupby("asof_month", sort=True):
        if month not in groups:
            raise ValueError(f"Missing origin eligibility for {month}.")
        names = set(groups[month].stock)
        if len(names) < 2:
            raise ValueError(f"At least two origin-eligible stocks required at {month}.")
        part = frame.loc[frame.stock_i.isin(names) & frame.stock_j.isin(names)]
        for model in frame.model.unique():
            n = len(part.loc[part.model == model])
            if n != len(names) * (len(names) - 1) // 2:
                raise ValueError(
                    f"Incomplete origin-eligible matrix at {month} for {model}; missing forecasts must be supplied upstream, not filled from future data."
                )
        kept.append(part)
    return pd.concat(kept, ignore_index=True)


def load_corrlib_run(
    run_dir: Path,
    stock_returns: Path,
    market_returns: Path,
    spy_prices: Path,
    models: list[str],
    *,
    assets: list[str] | None = None,
    start_month: str | None = None,
    end_month: str | None = None,
    eligibility: Path | None = None,
    market_units: str = "decimal",
) -> EvaluationInputs:
    """Read native wide forecasts, their realized targets and independent returns.

    Month bounds apply to target months, INCLUDING ERP training history. Explicit
    assets are a prespecified subset, never a future-return availability filter.
    Unknown future targets are retained as NaN and never select the forecast
    universe. Missing forecasts remain errors; no outcome or pair is imputed.
    """
    if len(models) < 2 or len(set(models)) != len(models):
        raise ValueError("Choose at least two distinct archived model columns, e.g. corrlib HAR.")
    reserved = {"month", "target_month", "i", "j", "target", "has_target", "cap_i", "cap_j", "window"}
    if reserved.intersection(models):
        raise ValueError("Forecast metadata/targets cannot be selected as model columns.")
    aliases = {name: re.sub(r"[^A-Za-z0-9_]", "_", name) for name in models}
    if len(set(aliases.values())) != len(aliases):
        raise ValueError("Model names collide after normalization.")
    paths = prediction_files(run_dir)
    dataset = ds.dataset([str(p) for p in paths], format="parquet")
    required = ["month", "target_month", "i", "j", "target", *models]
    missing = set(required) - set(dataset.schema.names)
    if missing:
        raise ValueError(
            f"Missing corrlib columns {sorted(missing)}. Older exports save only corrlib; rerun evaluate with the updated exporter to save HAR and other benchmarks."
        )
    columns = required + [c for c in ["cap_i", "cap_j"] if c in dataset.schema.names]
    # Read only requested columns. Small comparisons can filter assets/months
    # before the expensive wide-to-long expansion; no model fitting is required.
    filters = []
    if assets is not None:
        for side in ["i", "j"]:
            kind = dataset.schema.field(side).type
            values = (
                [int(v) for v in assets] if pa.types.is_integer(kind) else list(map(str, assets))
            )
            filters.append(ds.field(side).isin(values))
    if start_month:
        filters.append(
            ds.field("target_month") >= pd.Period(start_month, "M").start_time.to_pydatetime()
        )
    if end_month:
        filters.append(
            ds.field("target_month") < (pd.Period(end_month, "M") + 1).start_time.to_pydatetime()
        )
    predicate = None
    for condition in filters:
        predicate = condition if predicate is None else predicate & condition
    frame = dataset.to_table(columns=columns, filter=predicate).to_pandas()
    if frame[[c for c in required if c != "target"]].isna().any().any():
        raise ValueError(
            "Forecasts, identifiers and dates must be observed; only future target labels may be missing."
        )
    frame["month"] = pd.to_datetime(frame.month)
    frame["target_month"] = pd.to_datetime(frame.target_month)
    for name in ["i", "j"]:
        frame[name] = frame[name].astype(str)
    selected_assets = set(map(str, assets)) if assets is not None else None
    if selected_assets is not None:
        frame = frame.loc[frame.i.isin(selected_assets) & frame.j.isin(selected_assets)]
    target = frame.target_month.dt.to_period("M")
    if start_month:
        frame = frame.loc[target >= pd.Period(start_month, "M")]
    if end_month:
        frame = frame.loc[frame.target_month.dt.to_period("M") <= pd.Period(end_month, "M")]
    if frame.empty or frame.duplicated(["month", "target_month", "i", "j"]).any():
        raise ValueError("Corrlib prediction rows must be nonempty and unique across partitions.")
    forecasts = frame.rename(columns={"month": "asof_month", "i": "stock_i", "j": "stock_j"}).melt(
        id_vars=["asof_month", "target_month", "stock_i", "stock_j"],
        value_vars=models,
        var_name="model",
        value_name="correlation",
    )
    forecasts["model"] = forecasts.model.map(aliases)
    forecasts = validate_pair_forecasts(forecasts)
    if eligibility is not None:
        forecasts = _filter_eligibility(forecasts, eligibility)
    realized = validate_realized(
        frame.rename(columns={"i": "stock_i", "j": "stock_j", "target": "realized_correlation"})[
            ["target_month", "stock_i", "stock_j", "realized_correlation"]
        ],
        allow_missing_labels=True,
    )
    names = set(forecasts.stock_i) | set(forecasts.stock_j)
    if selected_assets is not None and names != selected_assets:
        raise ValueError("Some explicitly selected stock IDs have no archived forecast coverage.")
    caps = _cap_table(frame)
    daily = read_stock_returns(stock_returns, names)
    market = read_market_returns(market_returns, market_units)
    metadata_path = Path(run_dir) / "evaluation_metadata.json"
    description = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    label_keys = ["target_month", "stock_i", "stock_j"]
    retained_labels = forecasts[label_keys].drop_duplicates().merge(
        realized[label_keys + ["realized_correlation"]],
        on=label_keys, how="left", validate="one_to_one",
    )
    metadata = {
        "data_kind": "provided",
        "forecast_kind": description.get("forecast_kind", "supplied_corrlib"),
        "forecast_description": description.get(
            "forecast_description",
            "Archived corrlib forecasts; training has not been independently audited",
        ),
        "provider_metadata": description,
        "source_run": str(Path(run_dir).resolve()),
        "adapter": "corrlib wide archive; i/j are stable security IDs",
        "model_aliases": aliases,
        "market_proxy": "SPY adjusted total-return price series",
        "realized_target": description.get(
            "realized_target",
            "Archived corrlib target; normally next-month intraday realized correlation",
        ),
        "market_cap_weighting": "Archived as-of caps"
        if caps is not None
        else "Unavailable; EW premium predictors only",
        "universe": description.get(
            "universe",
            "Explicit origin eligibility"
            if eligibility
            else "Forecast-archive coverage; origin eligibility still needs audit",
        ),
        "eligibility_supplied": eligibility is not None,
        "market_return_input_units": market_units,
        "label_coverage": {
            "n_forecast_pairs": len(retained_labels),
            "n_labelled_pairs": int(retained_labels.realized_correlation.notna().sum()),
            "n_missing_labels": int(retained_labels.realized_correlation.isna().sum()),
            "by_target_month": [
                {"target_month": str(month), "n_forecast_pairs": len(group),
                 "n_labelled_pairs": int(group.realized_correlation.notna().sum()),
                 "n_missing_labels": int(group.realized_correlation.isna().sum())}
                for month, group in retained_labels.groupby("target_month", sort=True)
            ],
        },
        "oracle_variances": "Subsequent daily close-return sample variances; not intraday realized variances",
        "input_warning": "Realized-target/feature filtering upstream may omit origin-eligible pairs. Full PIT eligibility and delisting settlement require validation.",
        "source_sha256": {
            str(p.resolve()): file_digest(p)
            for p in [
                *paths,
                Path(stock_returns),
                Path(market_returns),
                Path(spy_prices),
                *([Path(eligibility)] if eligibility else []),
                *([metadata_path] if metadata_path.is_file() else []),
            ]
        },
    }
    return EvaluationInputs(
        daily, read_spy_prices(spy_prices), market, forecasts, realized, caps, metadata=metadata
    )

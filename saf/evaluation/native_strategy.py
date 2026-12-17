"""Supplementary source check and reserved six-month native-return extension.

The original primary study is unchanged. Stock P&L uses CRSP dlyret directly;
the separately labelled index_hold benchmark tracks CRSP vwretd, not SPY. All
returns are decimal simple total returns on exchange-local daily session dates.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from saf.evaluation.corrlib import file_digest, prediction_files, read_market_returns
from saf.evaluation.gmv import simulate_gmv, summarize_portfolios
from saf.evaluation.premium import validate_pair_forecasts
from saf.evaluation.risk_strategies import build_risk_targets, score_basket_risk
from saf.evaluation.shared_run import add_persistence_benchmark
from saf.evaluation.strategy_study import EIGHT_TICKERS


@dataclass(frozen=True)
class NativeExtensionConfig:
    """Unchanged strategy assumptions; no parameters are selected on 2026."""

    lookbacks: tuple[int, ...] = (63, 252)
    costs_bps: tuple[float, ...] = (5, 0, 10)
    target_volatility: float = 0.10
    max_stock_weight: float = 0.25
    tracking_budget: float = 0.05
    families: tuple[str, ...] = ("max_diversification", "vol_target_ew", "momentum_tracking", "gmv")


NATIVE_SPLITS = {
    "source_check": ("2023-01", "2025-12"),
    "forward_2026": ("2026-01", "2026-06"),
}


def read_native_inputs(
    crsp_dir: Path,
    ff_monthly: Path,
    assets: list[str],
    *,
    start_month: str = "2021-01",
    end_month: str = "2026-06",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, list[Path]]:
    """Read selected CRSP IDs before materializing rows and require complete dates.

    Returns stock daily returns, native index daily returns, normalized monthly
    market/RF returns and source paths. The CRSP index defines the shared session
    calendar. Missing selected stock observations raise; no zero/forward filling,
    price conversion or return-source substitution is performed. Native FF
    mktrf/rf already use decimal units and are not divided by 100.
    """
    assets = list(map(str, assets))
    if len(assets) < 2 or len(set(assets)) != len(assets):
        raise ValueError("Native returns need at least two distinct selected security IDs.")
    first, last = pd.Period(start_month, "M"), pd.Period(end_month, "M")
    if first > last:
        raise ValueError("Native input start must precede its end month.")
    root = Path(crsp_dir)
    source_paths = []
    for year in range(first.year, last.year + 1):
        path = root / f"crsp_dsf_v2_{year}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing native daily return partition: {path.name}")
        source_paths.append(path)
    dataset = ds.dataset([str(path) for path in source_paths], format="parquet")
    required = ["dlycaldt", "permno", "dlyret"]
    if not set(required) <= set(dataset.schema.names):
        raise ValueError("Native CRSP stock inputs need dlycaldt,permno,dlyret.")
    predicate = (
        ds.field("permno").isin(list(map(int, assets)))
        & (ds.field("dlycaldt") >= first.start_time.to_pydatetime())
        & (ds.field("dlycaldt") < (last + 1).start_time.to_pydatetime())
    )
    rows = dataset.to_table(columns=required, filter=predicate).to_pandas()
    rows["dlycaldt"] = pd.to_datetime(rows.dlycaldt)
    if rows.empty or rows[required].isna().any().any():
        raise ValueError("Selected CRSP rows must contain observed dates, IDs and total returns.")
    rows["permno"] = rows.permno.astype("int64").astype(str)
    if rows.duplicated(["dlycaldt", "permno"]).any():
        raise ValueError("Duplicate selected security/session in native CRSP returns.")
    daily = rows.pivot(index="dlycaldt", columns="permno", values="dlyret").sort_index()
    if set(daily) != set(assets):
        raise ValueError("A selected security ID is absent from the native CRSP return input.")

    index_path = root / "crsp_dsp500_v2.parquet"
    index = pd.read_parquet(index_path, columns=["caldt", "vwretd"])
    index["caldt"] = pd.to_datetime(index.caldt)
    periods = index.caldt.dt.to_period("M")
    index = index.loc[periods.between(first, last)].set_index("caldt").vwretd.sort_index()
    if index.empty or index.index.has_duplicates or index.index.hasnans:
        raise ValueError("Native index needs nonempty, unique observed session dates.")
    expected_months = list(pd.period_range(first, last, freq="M"))
    if list(index.index.to_period("M").unique()) != expected_months:
        raise ValueError("Native index is missing a required calendar month.")
    if set(daily.index) - set(index.index):
        raise ValueError("Selected stock sessions absent from the native index calendar.")
    daily = daily.reindex(index=index.index, columns=assets).astype(float)
    index = index.astype(float).rename("index_return")
    if (
        not np.isfinite(daily.to_numpy()).all()
        or (daily < -1).any().any()
        or not np.isfinite(index.to_numpy()).all()
        or (index < -1).any()
    ):
        raise ValueError("Missing/invalid native stock or index returns; no filling is allowed.")
    market = read_market_returns(ff_monthly, units="decimal")
    market = market.loc[market.target_month.between(first, last)].reset_index(drop=True)
    if list(market.target_month) != expected_months:
        raise ValueError("Native monthly market/RF data omit required months.")
    return daily, index, market, [*source_paths, index_path, Path(ff_monthly)]


def _stock_mapping(stock_map: dict[str, str] | Path) -> tuple[dict[str, str], Path | None]:
    source = None
    if isinstance(stock_map, (str, Path)):
        source = Path(stock_map)
        table = pd.read_csv(source, dtype={"ticker": str, "permno": str})
        if not {"ticker", "permno"} <= set(table) or table[["ticker", "permno"]].isna().any().any():
            raise ValueError("Stock map CSV needs observed ticker,permno columns.")
        if table.ticker.duplicated().any():
            raise ValueError("Duplicate ticker in explicit native stock map.")
        stock_map = dict(zip(table.ticker, table.permno, strict=True))
    mapping = {ticker: str(int(asset)) for ticker, asset in stock_map.items()}
    if (
        len(mapping) != 20
        or len(set(mapping.values())) != 20
        or not set(EIGHT_TICKERS) <= set(mapping)
    ):
        raise ValueError("Native supplement requires the original20 IDs and declared8 subset.")
    return mapping, source


def _native_forecasts(predictions: Path, assets: list[str]) -> tuple[pd.DataFrame, list[Path]]:
    paths = prediction_files(predictions)
    dataset = ds.dataset([str(path) for path in paths], format="parquet")
    required = ["month", "target_month", "i", "j", "target", "corrlib"]
    if not set(required) <= set(dataset.schema.names):
        raise ValueError("Native forecasts need dates, real security IDs, target and corrlib.")
    predicate = (
        ds.field("i").isin(list(map(int, assets)))
        & ds.field("j").isin(list(map(int, assets)))
        & (ds.field("target_month") >= pd.Timestamp("2015-01-01"))
        & (ds.field("target_month") < pd.Timestamp("2026-07-01"))
    )
    cols = required + [c for c in ["cap_i", "cap_j", "window"] if c in dataset.schema.names]
    frame = dataset.to_table(columns=cols, filter=predicate).to_pandas()
    if frame.empty:
        raise ValueError("No archived forecasts for the explicit native subset.")
    counts = frame.groupby(pd.PeriodIndex(frame.target_month, freq="M")).size()
    if (
        list(counts.index) != list(pd.period_range("2015-01", "2026-06", freq="M"))
        or not counts.eq(len(assets) * (len(assets) - 1) // 2).all()
    ):
        raise ValueError(
            "Native forecast archive needs complete fixed-subset pairs in every month."
        )
    return add_persistence_benchmark(frame), paths


def run_native_extension(
    predictions: Path,
    crsp_dir: Path,
    ff_monthly: Path,
    stock_map: dict[str, str] | Path,
    output_dir: Path,
    *,
    protocol: Path | None = None,
    config: NativeExtensionConfig = NativeExtensionConfig(),
) -> dict[str, pd.DataFrame]:
    """Run every fixed native-source/2026 case, independently starting each in cash.

    Source-check 2023-2025 results are provenance robustness, not another
    independently selected holdout. Six-month 2026 statistics are descriptive;
    no bootstrap confidence intervals or selection from 2026 outcomes is done.
    """
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use an empty native-extension folder to preserve prior studies.")
    repo = Path(__file__).resolve().parents[2]
    protocol = Path(protocol) if protocol else repo / "docs/native_strategy_extension_protocol.md"
    if not protocol.is_file():
        raise FileNotFoundError("The frozen supplementary protocol is required.")
    mapping, mapping_path = _stock_mapping(stock_map)
    assets = sorted(mapping.values())
    wide, forecast_paths = _native_forecasts(predictions, assets)
    daily, index, market, return_paths = read_native_inputs(crsp_dir, ff_monthly, assets)
    forecasts = wide.rename(columns={"month": "asof_month", "i": "stock_i", "j": "stock_j"}).melt(
        id_vars=["asof_month", "target_month", "stock_i", "stock_j"],
        value_vars=["corrlib", "persistence"],
        var_name="model",
        value_name="correlation",
    )
    forecasts[["stock_i", "stock_j"]] = forecasts[["stock_i", "stock_j"]].astype(str)
    forecasts = validate_pair_forecasts(forecasts)
    forecasts = forecasts.loc[forecasts.target_month >= pd.Period("2023-01", "M")]
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir / ".incomplete_native_extension"
    marker.touch()
    source = output_dir / "inputs"
    source.mkdir()
    daily.to_csv(source / "native_stock_returns.csv", index_label="date")
    index.to_csv(source / "native_index_returns.csv", index_label="date")
    market.to_csv(source / "native_monthly_market.csv", index=False)
    wide.to_parquet(source / "selected_native_forecasts.parquet", index=False)
    pd.DataFrame({"ticker": list(mapping), "permno": list(mapping.values())}).to_csv(
        source / "id_map.csv", index=False
    )
    shutil.copy2(protocol, output_dir / "frozen_protocol.md")
    summaries, risks = [], []
    for count, names in [
        (20, assets),
        (8, sorted(mapping[ticker] for ticker in EIGHT_TICKERS)),
    ]:
        selected = forecasts.loc[forecasts.stock_i.isin(names) & forecasts.stock_j.isin(names)]
        stock_daily = daily.loc[:, names]
        returns = stock_daily.assign(__INDEX__=index)
        for lookback in config.lookbacks:
            case = f"{count}stocks_{lookback}days"
            print(f"Building native {case}", flush=True)
            folder = output_dir / "cases" / case
            folder.mkdir(parents=True)
            targets, diagnostics = build_risk_targets(
                selected,
                stock_daily,
                lookback=lookback,
                target_vol=config.target_volatility,
                max_weight=config.max_stock_weight,
                families=config.families,
                tracking_budget=config.tracking_budget,
            )
            risk = score_basket_risk(diagnostics, stock_daily, names)
            plan_dates = targets[
                ["asof_month", "target_month", "signal_date", "execution_date"]
            ].drop_duplicates()
            index_plan = plan_dates.assign(
                strategy="index_hold", stock="__INDEX__", weight=1.0, is_oracle=False
            )
            targets = pd.concat([targets, index_plan], ignore_index=True)
            targets.to_csv(folder / "targets.csv", index=False)
            diagnostics.to_csv(folder / "diagnostics.csv", index=False)
            risk.to_csv(folder / "basket_risk.csv", index=False)
            for split, (start, stop) in NATIVE_SPLITS.items():
                lo, hi = pd.Period(start, "M"), pd.Period(stop, "M")
                plan = targets.loc[targets.target_month.between(lo, hi)]
                if plan.target_month.nunique() != len(pd.period_range(lo, hi, freq="M")):
                    raise ValueError(f"Incomplete native {split} period for {case}.")
                observed = risk.loc[risk.target_month.between(lo, hi)]
                for model, group in observed.groupby("model"):
                    risks.append(
                        {
                            "case": case,
                            "split": split,
                            "model": model,
                            "n_months": len(group),
                            "qlike": group.qlike.mean(),
                            "volatility_rmse": np.sqrt(group.squared_volatility_error.mean()),
                            "volatility_mae": group.absolute_volatility_error.mean(),
                        }
                    )
                for cost in config.costs_bps:
                    ledger = simulate_gmv(plan, returns, market, cost)
                    summary = summarize_portfolios(ledger)
                    summary["case"], summary["split"], summary["cost_bps"] = case, split, cost
                    summary["descriptive_short_period"] = split == "forward_2026"
                    exposure = (
                        diagnostics.loc[diagnostics.target_month.between(lo, hi)]
                        .groupby("strategy")
                        .risky_exposure.mean()
                    )
                    summary["mean_target_exposure"] = summary.strategy.map(exposure).fillna(1.0)
                    summaries.append(summary)
                    if cost == 5:
                        ledger.to_csv(folder / f"daily_{split}.csv", index=False)
                        if case == "20stocks_63days":
                            ledger.to_csv(output_dir / f"primary_daily_{split}.csv", index=False)
                print(f"Completed native {case} / {split}", flush=True)
    tables = {
        "summary": pd.concat(summaries, ignore_index=True),
        "risk_summary": pd.DataFrame(risks),
    }
    for name, frame in tables.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    dirty = bool(
        subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
    )
    source_paths = [*forecast_paths, *return_paths, protocol]
    if mapping_path:
        source_paths.append(mapping_path)
    manifest = {
        "study": "Supplementary native CRSP source check and reserved Jan-Jun2026 extension",
        "config": asdict(config),
        "splits": NATIVE_SPLITS,
        "protocol_revision": "68c3fe8",
        "protocol_sha256": file_digest(protocol),
        "git_revision": revision,
        "uncommitted_changes": dirty,
        "primary_study_unchanged": True,
        "source_check": "2023-2025 native returns replace cached Yahoo returns only as provenance robustness; original results remain primary",
        "forward_visibility": "Protocol committed before 2026 allocation outcomes were computed; producer forecast summary through June2026 was already seen",
        "universe": "Original20 fixed survivor companies plus previously named8 subset; real PERMNOs; not full PIT S&P500",
        "stock_returns": "Native CRSP dlyret decimal total returns; selected IDs/columns filtered with Arrow before materialization; no filling or price-only conversion",
        "market_benchmark": "index_hold hypothetically tracks CRSP dsp500 vwretd total-return INDEX; not SPY ETF; simplified proportional trading costs",
        "risk_free": "Native monthly FF rf already decimal; retrospectively spread across observed monthly sessions for realized cash accounting",
        "forecast_baseline": "Persistence of previous-calendar-month archived intraday realized target, not HAR; prior-month finalization by origin assumed",
        "execution": "Each source-check/forward period starts independently in cash; first next-month close execution, returns then trades, drift and costs; no final liquidation",
        "short_period": "Six forward months: annualized return/volatility/Sharpe are descriptive; no bootstrap intervals or claim of statistical superiority",
        "source_sha256": {str(path.resolve()): file_digest(path) for path in source_paths},
        "normalized_input_sha256": {p.name: file_digest(p) for p in sorted(source.iterdir())},
        "evaluation_source_sha256": {
            p.name: file_digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        "limitations": [
            "Fixed survivor universe, current vendor vintages and upstream forecast timing require further validation.",
            "Intraday pair targets and daily-close portfolio risk/P&L differ.",
            "HAR and other producer forecast columns remain absent.",
            "Full-universe forecasts/pre-origin return coverage are incomplete; no unreported filtering or filling is allowed.",
            "An index proxy is not evidence of implementable SPY ETF performance.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    marker.unlink()
    return tables

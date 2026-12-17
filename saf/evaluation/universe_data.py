"""Read native CRSP/FF inputs while separating signals from realized accounting.

The raw table preserves every missing return. Only the realized ledger may carry
an isolated missing valuation when the following CRSP return demonstrably spans
the gap. Terminal CIZ returns are already included: they are never compounded a
second time. Dates are naive exchange session dates; returns are decimal simple
returns, and security identifiers are string PERMNOs throughout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CRSP_CIZ_GUIDE = (
    "https://assets.contentstack.io/v3/assets/bltabf2a7413d5a8f05/"
    "bltb7f7b7bd614e55a3/6a71c517e35d02a71403136d/"
    "CRSP_US_Stock_Databases_Guide_for_Flat_File_Format_2_0.pdf"
)


@dataclass
class NativeUniverseData:
    """Native input bundle; use only raw_daily_returns for causal estimators.

    terminal_dates maps a PERMNO to its final included settlement-return date.
    After applying that return, a ledger transfers that holding's marked value
    to cash. It must reject later purchases. ledger_daily_returns contains no
    invented postterminal return path; unverified gaps remain missing.
    """

    raw_daily_returns: pd.DataFrame
    ledger_daily_returns: pd.DataFrame
    daily_market: pd.DataFrame
    monthly_factors: pd.DataFrame
    terminal_dates: pd.Series
    accounting_events: pd.DataFrame
    metadata: dict

    @property
    def daily_returns(self) -> pd.DataFrame:
        """Raw returns, including NaNs; convenient alias for causal estimators."""
        return self.raw_daily_returns

    @property
    def market_returns(self) -> pd.DataFrame:
        """Observed CRSP S&P-universe total return with decimal monthly FF RF."""
        monthly = (1 + self.daily_market.vwretd).groupby(
            self.daily_market.index.to_period("M")
        ).prod() - 1
        rf = self.monthly_factors.set_index("target_month").rf
        if not set(monthly.index).issubset(rf.index):
            raise ValueError(
                "Monthly Fama-French RF does not cover the market calendar."
            )
        return pd.DataFrame(
            {
                "target_month": monthly.index,
                "market_return": monthly.to_numpy(),
                "risk_free_return": rf.reindex(monthly.index).to_numpy(),
            }
        )

    @property
    def market_prices(self) -> pd.Series:
        """Hypothetical total-return index level, not an observed SPY ETF price."""
        return (100 * (1 + self.daily_market.vwretd).cumprod()).rename("adjusted_close")


def _validate_daily_rows(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"permno", "dlycaldt", "dlyret"}
    if not required.issubset(frame):
        raise ValueError("Native daily data require permno,dlycaldt,dlyret.")
    result = frame.copy()
    if result[["permno", "dlycaldt"]].isna().any().any():
        raise ValueError(
            "Native daily security IDs and session dates cannot be missing."
        )
    result["permno"] = result.permno.astype("int64").astype(str)
    result["dlycaldt"] = pd.to_datetime(result.dlycaldt)
    if result.duplicated(["permno", "dlycaldt"]).any():
        raise ValueError("Duplicate native security/session observations.")
    if result.dlycaldt.dt.tz is not None:
        raise ValueError("Use timezone-naive native session dates.")
    observed = result.dlyret.dropna().to_numpy(dtype=float)
    if not np.isfinite(observed).all() or (observed < -1).any():
        raise ValueError("Native observed returns must be finite and at least -1.")
    return result.sort_values(["permno", "dlycaldt"])


def prepare_realized_accounting(
    daily_rows: pd.DataFrame,
    monthly_rows: pd.DataFrame,
    delistings: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    price_tolerance: float = 2e-6,
    monthly_tolerance: float = 1e-5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, dict]:
    """Return raw/ledger returns, verified terminal dates, events and metadata.

    A missing internal valuation is carried only when it is an isolated session,
    both surrounding prices use the same cumulative adjustment factor, the next
    observed price/total return equals the full price bridge, and compounding the
    month's observed returns matches CRSP MthRet. This is retrospective valuation,
    not a signal imputation. It preserves the source's cumulative return timing;
    daily risk/drawdown on the missing date remains a valuation approximation.

    A terminal event is accepted only when the final CIZ return row occurs on
    DelDlyDt and equals DelRet. That return is left untouched and a ledger may
    cash-settle immediately afterwards. No generic missing return becomes zero.
    """
    rows = _validate_daily_rows(daily_rows)
    dates = pd.DatetimeIndex(calendar)
    if (
        dates.empty
        or dates.has_duplicates
        or dates.hasnans
        or not dates.is_monotonic_increasing
    ):
        raise ValueError(
            "Use a unique, observed and increasing independent session calendar."
        )
    if dates.tz is not None:
        raise ValueError("Use timezone-naive session dates.")
    raw = (
        rows.pivot(index="dlycaldt", columns="permno", values="dlyret")
        .reindex(dates)
        .astype(float)
    )
    raw.index.name = "date"
    raw.columns.name = "stock"
    ledger = raw.copy()
    monthly = monthly_rows.copy()
    monthly_map = {}
    if not monthly.empty:
        if not {"permno", "mthcaldt", "mthret"}.issubset(monthly):
            raise ValueError("Monthly validation needs permno,mthcaldt,mthret.")
        monthly["stock"] = monthly.permno.astype("int64").astype(str)
        monthly["period"] = pd.to_datetime(monthly.mthcaldt).dt.to_period("M")
        if monthly.duplicated(["stock", "period"]).any():
            raise ValueError("Duplicate monthly stock-return validation observations.")
        monthly_map = monthly.set_index(["stock", "period"]).mthret.to_dict()
    events: list[dict] = []
    groups = {
        str(stock): group.set_index("dlycaldt")
        for stock, group in rows.groupby("permno")
    }
    candidate_count = 0
    for stock in raw.columns:
        s = raw[stock]
        finite = np.flatnonzero(s.notna().to_numpy())
        if len(finite) < 2:
            continue
        candidates = np.flatnonzero(s.isna().to_numpy())
        candidates = candidates[(candidates > finite[0]) & (candidates < finite[-1])]
        group = groups[stock]
        for pos in candidates:
            candidate_count += 1
            date = dates[pos]
            detail = {
                "event": "unverified_internal_gap",
                "stock": stock,
                "date": date,
                "policy": "Keep NaN; held-return validation must fail.",
            }
            if (
                pos == 0
                or pos + 1 >= len(dates)
                or not np.isfinite(s.iloc[[pos - 1, pos + 1]]).all()
            ):
                events.append(detail)
                continue
            previous_date, next_date = dates[pos - 1], dates[pos + 1]
            columns = {"dlyprc", "dlyretx", "dlycumfacpr"}
            if (
                not columns.issubset(group)
                or previous_date not in group.index
                or next_date not in group.index
            ):
                events.append(detail)
                continue
            before, after = group.loc[previous_date], group.loc[next_date]
            values = pd.to_numeric(
                pd.Series(
                    [
                        before.dlyprc,
                        after.dlyprc,
                        before.dlycumfacpr,
                        after.dlycumfacpr,
                        after.dlyretx,
                        after.dlyret,
                    ]
                ),
                errors="coerce",
            ).to_numpy(dtype=float, na_value=np.nan)
            month = date.to_period("M")
            month_returns = s.loc[s.index.to_period("M") == month]
            monthly_product = float((1 + month_returns.dropna()).prod() - 1)
            mthret = monthly_map.get((stock, month), np.nan)
            valid = np.isfinite(values).all() and values[0] > 0 and values[1] > 0
            price_bridge = values[1] / values[0] - 1 if valid else np.nan
            monthly_error = monthly_product - mthret if pd.notna(mthret) else np.nan
            valid = (
                valid
                and values[2] == values[3]
                and abs(values[4] - price_bridge) <= price_tolerance
                and abs(values[5] - price_bridge) <= price_tolerance
                and np.isfinite(monthly_error)
                and abs(monthly_error) <= monthly_tolerance
            )
            detail.update(
                previous_date=previous_date,
                next_date=next_date,
                price_bridge_return=price_bridge,
                next_total_return=values[5],
                monthly_observed_product=monthly_product,
                crsp_monthly_return=mthret,
                monthly_compounding_error=monthly_error,
            )
            if valid:
                ledger.loc[date, stock] = 0.0
                detail.update(
                    event="verified_cumulative_return_bridge",
                    policy="Carry previous valuation for one missing session; recognize full source cumulative move at next observation. Accounting only; raw signal return remains NaN.",
                )
            events.append(detail)

    terminal = {}
    if not delistings.empty:
        required = {"permno", "deldlydt", "delret", "delistingdt"}
        if not required.issubset(delistings):
            raise ValueError(
                "Terminal validation requires permno,deldlydt,delret,delistingdt."
            )
        for event in delistings.to_dict("records"):
            stock = str(int(event["permno"]))
            date = pd.Timestamp(event["deldlydt"])
            if stock not in raw or pd.isna(date) or date < dates[0] or date > dates[-1]:
                continue
            value = raw.at[date, stock] if date in raw.index else np.nan
            source_return = event["delret"]
            last_observed = raw[stock].last_valid_index()
            confirmed = (
                pd.notna(source_return)
                and pd.notna(value)
                and abs(float(source_return) - float(value)) <= 1e-10
                and last_observed == date
            )
            month = date.to_period("M")
            month_values = raw.loc[raw.index.to_period("M") == month, stock]
            product = float((1 + month_values.dropna()).prod() - 1)
            mthret = monthly_map.get((stock, month), np.nan)
            detail = {
                "event": "verified_terminal_ciz_return"
                if confirmed
                else "unverified_delisting_record",
                "stock": stock,
                "date": date,
                "delisting_date": event["delistingdt"],
                "source_delret": source_return,
                "included_daily_return": value,
                "last_observed_return_date": last_observed,
                "monthly_observed_product": product,
                "crsp_monthly_return": mthret,
                "monthly_compounding_error": product - mthret
                if pd.notna(mthret)
                else np.nan,
                "delactiontype": event.get("delactiontype"),
                "delpaymenttype": event.get("delpaymenttype"),
                "delretmisstype": event.get("delretmisstype"),
                "successor_permno": event.get("delpermno"),
                "policy": "Apply supplied daily return once, then transfer final marked value to cash; no further stock purchases. Stock/mixed merger consideration is assumed liquidated at CRSP marked settlement value without an extra settlement fee."
                if confirmed
                else "No terminal cash handling authorized; keep unresolved source gap.",
            }
            if confirmed:
                if stock in terminal:
                    raise ValueError(
                        f"Multiple confirmed terminal events for PERMNO {stock}."
                    )
                terminal[stock] = date
            events.append(detail)
    terminal_dates = pd.Series(terminal, dtype="datetime64[ns]", name="terminal_date")
    terminal_dates.index.name = "stock"
    event_frame = (
        pd.DataFrame(events)
        if events
        else pd.DataFrame(columns=["event", "stock", "date", "policy"])
    )
    if not event_frame.empty:
        event_frame = event_frame.sort_values(["date", "stock", "event"]).reset_index(
            drop=True
        )
    verified_bridges = sum(
        event["event"] == "verified_cumulative_return_bridge" for event in events
    )
    metadata = {
        "raw_returns": "Unmodified CIZ dlyret, including NaNs. Only this table may inform causal risk/signal estimation.",
        "ledger_returns": "Realized accounting only: isolated missing valuations carried only after price-bridge and monthly-return validation. No postterminal return imputation.",
        "internal_missing_session_cells": candidate_count,
        "verified_cumulative_return_bridge_cells": verified_bridges,
        "unverified_internal_missing_cells": candidate_count - verified_bridges,
        "confirmed_terminal_events": len(terminal_dates),
        "terminal_return_rule": "CIZ final daily return equals DelRet on DelDlyDt; do not add DelRet again. Transfer final proceeds to cash after processing that day's return.",
        "terminal_cash_assumption": "Merger stock/mixed consideration is valued and liquidated at the CRSP final marked amount; cash earns the common RF subsequently. No extra corporate settlement fee.",
        "missing_valuation_limitation": "Carried daily valuations are an approximation; cumulative next observed/monthly wealth is source-validated, while missing-session volatility/drawdown cannot be reconstructed.",
        "source_fields_not_pulled": [
            "DlyDelFlg",
            "DlyRetDurFlg",
            "DlyRetMissFlg",
            "DlyPrevDt",
            "DlyPrcFlg",
        ],
        "source_documentation": CRSP_CIZ_GUIDE,
        "source_documentation_pages": [17, 18, 90],
    }
    return raw, ledger, terminal_dates, event_frame, metadata


def read_native_universe(
    crsp_dir: Path,
    ff_path: Path,
    start: str = "2004-01-01",
    end: str = "2026-06-30",
) -> NativeUniverseData:
    """Read native annual daily files, monthly checks, delists, index and FF.

    The CRSP daily index file supplies the independent exchange-session calendar.
    The stock universe is not filtered by future returns or current membership;
    forecast-month PERMNOs select the actual evaluation universe downstream.
    FF monthly values are already decimals and are never divided by 100.
    """
    import pyarrow.dataset as ds

    crsp_dir, ff_path = Path(crsp_dir), Path(ff_path)
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if pd.isna(first) or pd.isna(last) or first > last:
        raise ValueError("Use an increasing observed start/end date range.")
    market = pd.read_parquet(
        crsp_dir / "crsp_dsp500_v2.parquet", columns=["caldt", "vwretd", "sprtrn"]
    )
    market = market.set_index("caldt").sort_index()
    if market.index.has_duplicates or market.index.hasnans:
        raise ValueError("Native index calendar must be observed and unique.")
    market = market.loc[first:last].astype(float)
    if (
        market.empty
        or not np.isfinite(market.to_numpy()).all()
        or (market.to_numpy() < -1).any()
    ):
        raise ValueError("Native market returns must cover a finite observed calendar.")
    market.index.name = "date"
    predicate = (ds.field("dlycaldt") >= first.to_pydatetime()) & (
        ds.field("dlycaldt") <= last.to_pydatetime()
    )
    daily_paths = [
        p
        for p in sorted(crsp_dir.glob("crsp_dsf_v2_*.parquet"))
        if p.stem[-4:].isdigit() and first.year <= int(p.stem[-4:]) <= last.year
    ]
    if not daily_paths:
        raise FileNotFoundError(
            "No annual native CRSP daily files cover the requested dates."
        )
    daily = (
        ds.dataset([str(p) for p in daily_paths], format="parquet")
        .to_table(
            columns=[
                "permno",
                "dlycaldt",
                "dlyret",
                "dlyretx",
                "dlyprc",
                "dlycumfacpr",
            ],
            filter=predicate,
        )
        .to_pandas()
    )
    monthly_paths = [
        p
        for p in sorted(crsp_dir.glob("crsp_msf_v2_*.parquet"))
        if p.stem[-4:].isdigit() and first.year <= int(p.stem[-4:]) <= last.year
    ]
    monthly = pd.DataFrame(columns=["permno", "mthcaldt", "mthret"])
    if monthly_paths:
        monthly = (
            ds.dataset([str(p) for p in monthly_paths], format="parquet")
            .to_table(
                columns=["permno", "mthcaldt", "mthret"],
                filter=ds.field("permno").isin(daily.permno.unique().tolist()),
            )
            .to_pandas()
        )
    delisting_path = crsp_dir / "crsp_stkdelists.parquet"
    delistings = (
        pd.read_parquet(delisting_path) if delisting_path.is_file() else pd.DataFrame()
    )
    raw, ledger, terminal_dates, events, accounting_meta = prepare_realized_accounting(
        daily,
        monthly,
        delistings,
        market.index,
    )
    factors = pd.read_parquet(ff_path).copy()
    required = {"date", "mktrf", "rf"}
    if not required.issubset(factors):
        raise ValueError("Native monthly FF data require date,mktrf,rf in decimals.")
    factors["target_month"] = pd.to_datetime(factors.date).dt.to_period("M")
    factors = factors.loc[
        factors.target_month.between(first.to_period("M"), last.to_period("M"))
    ]
    factors = factors.sort_values("target_month").reset_index(drop=True)
    if factors.duplicated("target_month").any() or factors.empty:
        raise ValueError("Monthly FF data must contain unique observed months.")
    factor_values = factors[
        [c for c in ["mktrf", "smb", "hml", "umd", "rf"] if c in factors]
    ].to_numpy(dtype=float)
    if (
        not np.isfinite(factor_values).all()
        or (factors.rf <= -1).any()
        or factors.rf.abs().max() > 0.1
    ):
        raise ValueError(
            "Monthly FF factors must be finite decimal returns, with plausible decimal RF."
        )
    metadata = {
        "data_kind": "Real native CRSP CIZ and Fama-French inputs",
        "crsp_directory": str(crsp_dir.resolve()),
        "ff_path": str(ff_path.resolve()),
        "start": first.date().isoformat(),
        "end": last.date().isoformat(),
        "daily_stock_rows": len(daily),
        "stock_ids": len(raw.columns),
        "market_proxy": "CRSP dsp500_v2 vwretd: value-weighted S&P 500-universe total-return tracker, not actual SPY ETF",
        "price_index_comparator": "CRSP sprtrn: S&P 500 price-index return; excludes ordinary dividend reinvestment",
        "risk_free": "Observed Fama-French monthly rf, decimal; allocated across sessions only for realized cash accounting",
        "stock_universe": "Read source IDs without survivor filtering; the monthly forecast archive defines the evaluation universe downstream",
        "accounting": accounting_meta,
    }
    return NativeUniverseData(
        raw, ledger, market, factors, terminal_dates, events, metadata
    )

"""Write synthetic data in the exact layout produced by the team's data scripts (``data/``).

Mirrors ``data/scripts/data_getter.py`` (TAQ 15-min grid with overnight) and
``saf.wrds_pull`` (raw CRSP / Compustat / FF tables), so the bridge in
``corrforecast.data.adapters.saf_pull`` can be tested without WRDS access.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from corrforecast.data.synthetic import SyntheticSpec, simulate


def write_saf_layout(
    root: Path, spec: SyntheticSpec, leavers: int = 3, joiners: int = 3
) -> dict[str, Path]:
    """Simulate and write ``root/data/...``; the first ``joiners`` stocks enter the index one third
    into the sample and the last ``leavers`` stocks leave at two thirds (point-in-time universe)."""
    sim = simulate(spec)
    data = root / "data"
    days: pd.DatetimeIndex = sim["days"]  # type: ignore[assignment]
    assets = np.asarray(sim["assets"])
    n = len(assets)
    t_join, t_leave = days[len(days) // 3], days[2 * len(days) // 3]
    member_from = {a: (t_join if k < joiners else days[0]) for k, a in enumerate(assets)}
    member_to = {a: (t_leave if k >= n - leavers else pd.NaT) for k, a in enumerate(assets)}

    # --- segments (data/universe)
    seg = pd.DataFrame(
        {
            "permno": assets,
            "gvkey": [f"{100000 + a}" for a in assets],
            "crsp_ticker": [f"T{a}" for a in assets],
            "crsp_tradingsymbol": [f"T{a}" for a in assets],
            "shareclass": "",
            "valid_from": days[0],
            "valid_to": days[-1],
            "member_from": [member_from[a] for a in assets],
            "member_to": [member_to[a] if pd.notna(member_to[a]) else days[-1] for a in assets],
        }
    )
    (data / "universe").mkdir(parents=True)
    seg.to_csv(data / "universe" / "sp500_pit_identifiers_segments.csv", index=False)

    # --- TAQ 15-min grid, one parquet per month, like data_getter.py's with_overnight/
    intr: pd.DataFrame = sim["intraday"]  # type: ignore[assignment]
    daily: pd.DataFrame = sim["daily"]  # type: ignore[assignment]
    g = intr.rename(columns={"asset_id": "permno", "price": "mid"})
    g["date"] = g["timestamp"].dt.normalize()
    # data_getter downloads the whole month for anyone who is a member at some point in the month
    mf = g["permno"].map(member_from).dt.to_period("M")
    mt = g["permno"].map(lambda a: member_to[a]).dt.to_period("M")
    per = g["date"].dt.to_period("M")
    g = g[(per >= mf) & (mt.isna() | (per <= mt))].copy()
    g["grid_time"] = g["timestamp"].dt.tz_localize("America/New_York")
    g = g.sort_values(["permno", "grid_time"])
    g["ret_15m"] = np.log(g["mid"]).groupby([g["permno"], g["date"]]).diff()
    on = daily.set_index(["date", "asset_id"])["ret_overnight"]
    first = g.groupby(["permno", "date"]).cumcount() == 0
    g["ret_overnight_raw"] = np.where(
        first, on.reindex(pd.MultiIndex.from_arrays([g["date"], g["permno"]])).to_numpy(), np.nan
    )
    g["sym_root"], g["sym_suffix"], g["map_source"] = "X", "", "link"
    g["quote_time"], g["bid"], g["ask"] = g["grid_time"], g["mid"] * 0.9995, g["mid"] * 1.0005
    g["stale_sec"], g["spread"] = 0.0, g["ask"] - g["bid"]
    cols = [
        "permno",
        "sym_root",
        "sym_suffix",
        "map_source",
        "grid_time",
        "quote_time",
        "bid",
        "ask",
        "date",
        "stale_sec",
        "mid",
        "spread",
        "ret_15m",
        "ret_overnight_raw",
    ]
    taq = data / "taq" / "wrds_15min" / "with_overnight"
    taq.mkdir(parents=True)
    for m, part in g.groupby(g["date"].dt.to_period("M")):
        part[cols].to_parquet(taq / f"{m}.parquet", index=False)

    # --- CRSP daily / monthly (all dates, like the pull: not restricted to membership)
    (data / "crsp").mkdir()
    d = daily.rename(
        columns={
            "asset_id": "permno",
            "date": "dlycaldt",
            "ret": "dlyret",
            "price": "dlyprc",
            "mktcap": "dlycap",
        }
    )
    d["dlyretx"], d["dlyfacprc"] = d["dlyret"], 1.0
    for y, part in d.groupby(d["dlycaldt"].dt.year):
        part[
            ["permno", "dlycaldt", "dlyret", "dlyretx", "dlyprc", "dlycap", "dlyfacprc"]
        ].to_parquet(data / "crsp" / f"crsp_dsf_v2_{y}.parquet", index=False)
    mo: pd.DataFrame = sim["monthly"]  # type: ignore[assignment]
    msf = mo.rename(
        columns={"asset_id": "permno", "month": "mthcaldt", "ret": "mthret", "mktcap": "mthcap"}
    )
    for y, part in msf.groupby(msf["mthcaldt"].dt.year):
        part[["permno", "mthcaldt", "mthret", "mthcap"]].to_parquet(
            data / "crsp" / f"crsp_msf_v2_{y}.parquet", index=False
        )
    pd.DataFrame(
        {
            "gvkey": seg["gvkey"],
            "lpermno": assets.astype(float),
            "linkprim": "P",
            "linkdt": pd.Timestamp("1990-01-01"),
            "linkenddt": pd.NaT,
        }
    ).to_parquet(data / "crsp" / "crsp_ccmxpf_lnkhist.parquet", index=False)

    # --- Compustat: GICS history and book equity
    (data / "compustat").mkdir()
    sectors = mo.drop_duplicates("asset_id").set_index("asset_id")["sector"]
    pd.DataFrame(
        {
            "gvkey": seg["gvkey"],
            "indfrom": pd.Timestamp("1990-01-01"),
            "indthru": pd.NaT,
            "gsector": sectors.reindex(assets).astype(float).to_numpy(),
            "ggroup": np.nan,
            "gind": np.nan,
            "gsubind": np.nan,
        }
    ).to_parquet(data / "compustat" / "comp_co_hgic.parquet", index=False)
    rng = np.random.default_rng(1)
    years = range(days[0].year - 2, days[-1].year + 1)
    pd.DataFrame(
        [
            {"gvkey": gk, "datadate": pd.Timestamp(y, 12, 31), "ceq": float(rng.uniform(100, 5000))}
            for gk in seg["gvkey"]
            for y in years
        ]
    ).to_parquet(data / "compustat" / "comp_funda.parquet", index=False)

    # --- Fama-French monthly
    (data / "ff").mkdir()
    mkt: pd.DataFrame = sim["market"]  # type: ignore[assignment]
    pd.DataFrame(
        {
            "date": mkt["month"] - pd.offsets.MonthBegin(1),
            "mktrf": mkt["mkt_excess"],
            "rf": mkt["rf"],
            "smb": 0.0,
            "hml": 0.0,
            "umd": 0.0,
        }
    ).to_parquet(data / "ff" / "ff_factors_monthly.parquet", index=False)
    return {
        "data": data,
        "taq": taq,
        "segments": data / "universe" / "sp500_pit_identifiers_segments.csv",
        "member_from": member_from,
        "member_to": member_to,
    }  # type: ignore[dict-item]

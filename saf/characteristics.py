"""Monthly stock characteristics at the feature date tau (last trading day of month t).

Two sets of 15 (Online Appendix Tables A.1 / A.2 of Bollerslev, Li & Tang 2026; formulas are our
reading of Green et al. 2013 and Chen & Zimmermann 2022, see the feature build spec):

- Set 1 (:data:`SET1`): the loading matrix L of the factor-driven correlations (FRC) and 15
  risk-targeting strategies;
- Set 2 (:data:`SET2`): evaluation-only characteristics.

No look-ahead: Compustat annual (funda) is usable 6 months after ``datadate``, quarterly (fundq)
from ``rdq`` (``datadate`` + 4 months when missing), CRSP at tau. Units: returns are simple
returns (decimal), market equity ME in $ thousands (``|prc| * shrout``, shrout in thousands),
Compustat items in $ millions. Dates are tz-naive NYSE session dates (America/New_York).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from saf.links import CCM_LINKTYPES, LINKPRIM_ORDER

SET1 = ["beta", "size", "bm", "rev", "mom", "acc", "agr", "gpf", "inta", "noa", "nsi", "cei",
        "oscore", "dis", "roa"]
SET2 = ["abr", "aeavol", "chmom", "indmom", "lrv", "rvr", "liq", "chcsho", "currat", "ep", "hire",
        "sgr", "chpmia", "invest", "eg"]
RANKED = [c for c in SET1 if c != "beta"]          # 14 rank-mapped loadings; beta stays raw

FUNDA_LAG_MONTHS = 6
FUNDQ_LAG_MONTHS = 4          # when rdq is missing
MAX_FUNDA_AGE_MONTHS = 18     # an annual record older than this at tau is stale -> NaN
MAX_FUNDQ_AGE_MONTHS = 9
MAX_EVENT_AGE_DAYS = 120      # abr / aeavol: last earnings announcement within 120 days of tau
WEEK = "W-WED"                # weekly returns for rvr (Green et al. weeks end on Wednesday)

# Ohlson (1980), Table 4, model 1 (probability of bankruptcy within one year).
OHLSON = {"const": -1.32, "size": -0.407, "tlta": 6.03, "wcta": -1.43, "clca": 0.0757,
          "oeneg": -1.72, "nita": -2.37, "futl": -1.83, "intwo": 0.285, "chin": -0.521}
# Campbell, Hilscher & Szilagyi (2008), Table IV, 12-month horizon column (logit of failure).
CHS = {"const": -9.164, "nimtaavg": -20.264, "tlmta": 1.416, "exretavg": -7.129, "sigma": 1.411,
       "rsize": -0.045, "cashmta": -2.132, "mb": 0.075, "price": -0.058}
CHS_PHI = 2 ** (-1 / 3)
ANNUALIZATION = 252


# ============================================================================== loading
def load_inputs(data_dir, permnos=None):
    """Read every input table from ``data_dir`` (the repo's ``data/`` folder).

    ``permnos``: restrict the daily CRSP file to these PERMNOs (the universe ever, ~1,100) to save
    memory; the monthly file stays complete (industry momentum, expected growth).
    Returns a dict of DataFrames.
    """
    d = Path(data_dir)
    msf = pd.concat([pd.read_parquet(f, columns=["permno", "mthcaldt", "mthret", "mthprc", "shrout", "siccd"])
                     for f in sorted((d / "crsp").glob("crsp_msf_v2_*.parquet"))], ignore_index=True)
    dsf_cols = ["permno", "dlycaldt", "dlyret", "dlyprc", "dlyvol", "shrout"]
    dsf = []
    for f in sorted((d / "crsp").glob("crsp_dsf_v2_*.parquet")):
        x = pd.read_parquet(f, columns=dsf_cols)
        if permnos is not None:
            x = x[x["permno"].isin(permnos)]
        dsf.append(x)
    return {
        "msf": msf, "dsf": pd.concat(dsf, ignore_index=True),
        "dsp": pd.read_parquet(d / "crsp/crsp_dsp500_v2.parquet"),
        "ccm": pd.read_parquet(d / "crsp/crsp_ccmxpf_lnkhist.parquet"),
        "funda": pd.read_parquet(d / "compustat/comp_funda.parquet"),
        "fundq": pd.read_parquet(d / "compustat/comp_fundq.parquet"),
        "ff": pd.read_parquet(d / "ff/ff_factors_monthly.parquet"),
        "gnp": pd.read_csv(d / "fred/gnp_deflator.csv", parse_dates=["observation_date"]),
    }


def _f(s):
    """Float64 numpy-backed copy of a (possibly nullable) Series."""
    return pd.to_numeric(s, errors="coerce").astype("float64")


# ============================================================================== CRSP monthly
def monthly_panel(msf, ff, dsp):
    """Wide (month period x permno) CRSP-monthly characteristics.

    Returns a dict of DataFrames: ret, me, beta, size, rev, mom, cei, chmom, lrv, indmom, exretavg.
    beta: 60-month OLS of ret - rf on mktrf (>= 24 months); mom: months t-11..t-1 (>= 8);
    cei: log(ME_t / ME_t-60) - sum of log(1 + ret) over t-59..t (>= 48); chmom: cumulative return
    t-5..t minus t-11..t-6; lrv: t-59..t-12 (>= 36); indmom: value-weighted (ME at t-12) 12-month
    return of the stock's 2-digit SIC industry over all CRSP stocks; exretavg: CHS (2008)
    geometrically weighted (phi = 2^(-1/3)) average of log excess returns over the S&P 500, t-11..t.
    """
    m = msf.assign(month=pd.to_datetime(msf["mthcaldt"]).dt.to_period("M"),
                   permno=msf["permno"].astype("int64"), ret=_f(msf["mthret"]),
                   me=_f(msf["mthprc"]).abs() * _f(msf["shrout"]), sic=_f(msf["siccd"]))
    m = m.drop_duplicates(["permno", "month"], keep="last")
    wide = lambda c: m.pivot(index="month", columns="permno", values=c).sort_index()
    ret, me, sic = wide("ret"), wide("me"), wide("sic")
    full = pd.period_range(ret.index.min(), ret.index.max(), freq="M", name="month")
    ret, me, sic = ret.reindex(full), me.reindex(full), sic.reindex(full)
    L = np.log1p(ret)

    f = ff.assign(month=pd.to_datetime(ff["date"]).dt.to_period("M")).set_index("month")
    mkt, rf = _f(f["mktrf"]).reindex(full), _f(f["rf"]).reindex(full)
    y = ret.sub(rf, axis=0)
    x = pd.DataFrame(np.repeat(mkt.to_numpy()[:, None], y.shape[1], 1), index=y.index, columns=y.columns)
    ok = y.notna() & x.notna()
    y, x = y.where(ok), x.where(ok)
    roll = lambda z: z.rolling(60, min_periods=1).sum()
    n = roll(ok.astype(float))
    sx, sy, sxy, sxx = roll(x), roll(y), roll(x * y), roll(x * x)
    beta = ((sxy - sx * sy / n) / (sxx - sx ** 2 / n)).where(n >= 24)

    cum = lambda z, w, mp: np.expm1(z.rolling(w, min_periods=mp).sum())
    mom = cum(L.shift(1), 11, 8)
    cei = np.log(me / me.shift(60)) - L.rolling(60, min_periods=48).sum()
    chmom = cum(L, 6, 5) - cum(L.shift(6), 6, 5)
    lrv = cum(L.shift(12), 48, 36)

    r12 = cum(L, 12, 9)
    sic2 = sic // 100
    long = pd.concat({"r12": r12.stack(), "w": me.shift(12).stack(), "sic2": sic2.stack()}, axis=1).dropna()
    long["rw"] = long["r12"] * long["w"]
    long = long.reset_index()
    ind = long.groupby(["month", "sic2"])[["rw", "w"]].sum()
    ind = (ind["rw"] / ind["w"]).rename("indmom").reset_index()
    key = sic2.stack().rename("sic2").reset_index().merge(ind, on=["month", "sic2"], how="left")
    indmom = key.pivot(index="month", columns="permno", values="indmom")

    sp = dsp.assign(month=pd.to_datetime(dsp["caldt"]).dt.to_period("M"))
    sp_m = np.log1p(_f(sp["sprtrn"])).groupby(sp["month"]).sum().reindex(full)
    ex = L.sub(sp_m, axis=0)
    num = sum((CHS_PHI ** k) * ex.shift(k).fillna(0) for k in range(12))
    den = sum((CHS_PHI ** k) * ex.shift(k).notna() for k in range(12))
    exretavg = (num / den).where(ex.notna().rolling(12, min_periods=1).sum() >= 6)
    return {"ret": ret, "me": me, "beta": beta, "size": np.log(me), "rev": ret, "mom": mom,
            "cei": cei, "chmom": chmom, "lrv": lrv, "indmom": indmom.reindex_like(ret),
            "exretavg": exretavg, "sic2": sic2}


# ============================================================================== CRSP daily
def daily_panel(dsf, dsp, taus):
    """Characteristics from daily CRSP at each tau in ``taus`` (DatetimeIndex of month-ends).

    Returns a long DataFrame indexed by (tau, permno) with: mcap (|prc| * shrout at tau, last value
    within 10 sessions, $ thousands), prc (|prc|), liq (Amihud: mean |ret| / ($ volume in $ million)
    over the last 252 sessions, >= 200), sigma (CHS: sqrt(252 * mean ret^2) over 63 sessions, >= 20),
    rvr (std of weekly market-model residuals on the CRSP value-weighted return over 156 weeks,
    >= 52, weeks ending Wednesday).
    """
    d = dsf.assign(date=pd.to_datetime(dsf["dlycaldt"]), permno=dsf["permno"].astype("int64"),
                   ret=_f(dsf["dlyret"]), prc=_f(dsf["dlyprc"]).abs(), vol=_f(dsf["dlyvol"]),
                   shrout=_f(dsf["shrout"])).drop_duplicates(["permno", "date"])
    wide = lambda c: d.pivot(index="date", columns="permno", values=c).sort_index()
    ret, prc, vol = wide("ret"), wide("prc"), wide("vol")
    mcap = (prc * wide("shrout")).ffill(limit=10)
    dollar = prc * vol / 1e6
    illiq = (ret.abs() / dollar.where(dollar > 0))
    liq = illiq.rolling(252, min_periods=200).mean()
    sigma = np.sqrt(ANNUALIZATION * (ret ** 2).rolling(63, min_periods=20).mean())

    mk = dsp.assign(date=pd.to_datetime(dsp["caldt"])).set_index("date")["vwretd"].pipe(_f)
    wk_ret = np.expm1(np.log1p(ret).resample(WEEK).sum(min_count=3))
    wk_mkt = np.expm1(np.log1p(mk).resample(WEEK).sum(min_count=3)).reindex(wk_ret.index)
    xw = pd.DataFrame(np.repeat(wk_mkt.to_numpy()[:, None], wk_ret.shape[1], 1), index=wk_ret.index,
                      columns=wk_ret.columns)
    ok = wk_ret.notna() & xw.notna()
    yw, xw = wk_ret.where(ok), xw.where(ok)
    roll = lambda z: z.rolling(156, min_periods=1).sum()
    n = roll(ok.astype(float))
    sx, sy, sxy, sxx, syy = roll(xw), roll(yw), roll(xw * yw), roll(xw * xw), roll(yw * yw)
    vxx, vyy, vxy = sxx - sx ** 2 / n, syy - sy ** 2 / n, sxy - sx * sy / n
    rvr = np.sqrt(((vyy - vxy ** 2 / vxx) / (n - 2)).clip(lower=0)).where(n >= 52)
    # weekly value known on its Wednesday: take the last week ending on or before tau
    rvr_tau = rvr.reindex(taus, method="ffill")

    out = pd.concat({"mcap": mcap.reindex(taus).stack(), "prc": prc.ffill(limit=10).reindex(taus).stack(),
                     "liq": liq.reindex(taus).stack(), "sigma": sigma.reindex(taus).stack(),
                     "rvr": rvr_tau.stack()}, axis=1)
    out.index.names = ["tau", "permno"]
    return out



def earnings_events(dsf, dsp, fundq, ccm):
    """abr and aeavol per earnings announcement (rdq) of fundq, linked to a PERMNO at rdq.

    e0 = first session >= rdq. abr = sum of (ret - vwretd) over sessions e0-2..e0+1;
    aeavol = mean volume e0-1..e0+1 / mean volume e0-63..e0-11 - 1. The event is known at the
    close of e0+1 (``known``). Returns [permno, rdq, known, abr, aeavol].
    """
    cal = pd.DatetimeIndex(pd.to_datetime(dsp["caldt"])).sort_values().unique()
    q = fundq.dropna(subset=["rdq"])[["gvkey", "rdq"]].drop_duplicates()
    q = link_permno(q, ccm, "rdq")
    e0 = cal.searchsorted(pd.to_datetime(q["rdq"]))
    q = q.assign(e0=e0)[(e0 >= 63) & (e0 + 1 < len(cal))]
    d = dsf.assign(date=pd.to_datetime(dsf["dlycaldt"]), permno=dsf["permno"].astype("int64"))
    d = d.drop_duplicates(["permno", "date"])
    mk = pd.Series(_f(dsp["vwretd"]).to_numpy(), index=pd.to_datetime(dsp["caldt"])).reindex(cal)
    ab = d.pivot(index="date", columns="permno", values="dlyret").astype("float64").reindex(cal).sub(mk, axis=0)
    vol = d.pivot(index="date", columns="permno", values="dlyvol").astype("float64").reindex(cal)
    q = q[q["permno"].isin(ab.columns)]
    col = ab.columns.get_indexer(q["permno"])
    A, V = ab.to_numpy(), vol.to_numpy()
    e = q["e0"].to_numpy()
    win = lambda M, lo, hi: np.stack([M[e + k, col] for k in range(lo, hi + 1)], axis=1)
    abr = np.sum(win(A, -2, 1), axis=1)                                   # NaN if any day missing
    with np.errstate(invalid="ignore", divide="ignore"):
        aeavol = np.nanmean(win(V, -1, 1), axis=1) / np.nanmean(win(V, -63, -11), axis=1) - 1
    return pd.DataFrame({"permno": q["permno"].to_numpy(), "rdq": pd.to_datetime(q["rdq"]).to_numpy(),
                         "known": cal[e + 1], "abr": abr, "aeavol": aeavol})


def link_permno(df, ccm, date_col):
    """Add ``permno`` to rows of (gvkey, date_col) through the CCM link valid at that date
    (LU/LC, linkprim P > C > J > N). Rows without a valid link are dropped."""
    c = ccm[ccm["linktype"].isin(CCM_LINKTYPES) & ccm["lpermno"].notna()]
    c = c.assign(_p=c["linkprim"].map(LINKPRIM_ORDER).fillna(9), permno=c["lpermno"].astype("int64"))
    x = df.reset_index(drop=True).assign(_row=lambda z: np.arange(len(z)))
    x = x.merge(c[["gvkey", "permno", "linkdt", "linkenddt", "_p"]], on="gvkey")
    dt = pd.to_datetime(x[date_col])
    x = x[(x["linkdt"] <= dt) & (x["linkenddt"].isna() | (x["linkenddt"] >= dt))]
    x = x.sort_values(["_row", "_p"]).drop_duplicates("_row")
    return x.drop(columns=["_row", "linkdt", "linkenddt", "_p"]).reset_index(drop=True)


# ============================================================================== Compustat
def annual_vars(funda, gnp):
    """Annual (funda) characteristics per (gvkey, datadate), usable from ``avail`` = datadate + 6 months.

    Lags are the same gvkey's previous fiscal year (NaN when fyear is not consecutive). Columns:
    ceq, ib (for bm / ep at tau), acc, agr, gpf, inta, noa, nsi, oscore, chcsho, currat, hire,
    sgr, dpm (change in ib/sale, industry-adjusted at tau into chpmia), invest, sic2, and the
    expected-growth regressors (logq needs ME, added later): cop, droe, and the outcome
    d1ia = ia_next - ia (one-year-ahead change in investment-to-assets, Hou et al. 2021).
    """
    a = funda.sort_values(["gvkey", "fyear", "datadate"]).drop_duplicates(["gvkey", "fyear"], keep="last")
    a = a[a["fyear"].notna()].reset_index(drop=True)
    num = ["at", "act", "che", "lct", "dlc", "dltt", "txp", "dp", "lt", "ceq", "pstk", "mib", "revt",
           "sale", "cogs", "ib", "ni", "pi", "ppegt", "invt", "capx", "csho", "ajex", "emp"]
    v = pd.DataFrame({c: _f(a[c]) for c in num})
    g = a["gvkey"]
    lag = lambda s, k=1: s.groupby(g).shift(k).where(_consec_k(a, k))
    z = lambda s: s.fillna(0)
    out = pd.DataFrame({"gvkey": g, "datadate": a["datadate"], "fyear": a["fyear"].astype("int64"),
                        "ceq": v["ceq"], "ib": v["ib"], "at": v["at"]})
    lat = lag(v["at"])
    d = lambda s: s - lag(s)
    out["acc"] = ((d(v["act"]) - d(v["che"])) - (d(v["lct"]) - z(d(v["dlc"])) - z(d(v["txp"]))) - v["dp"]) \
        / ((v["at"] + lat) / 2)
    out["agr"] = v["at"] / lat - 1
    out["gpf"] = (v["revt"] - v["cogs"]) / v["at"]
    out["inta"] = (d(v["ppegt"]) + z(d(v["invt"]))) / lat
    out["noa"] = ((v["at"] - v["che"]) - (v["at"] - z(v["dlc"]) - z(v["dltt"]) - z(v["mib"]) - z(v["pstk"])
                                         - v["ceq"])) / lat
    sh = v["csho"] * v["ajex"]
    out["nsi"] = np.log(sh / lag(sh))
    out["chcsho"] = v["csho"] / lag(v["csho"]) - 1
    out["currat"] = v["act"] / v["lct"]
    out["hire"] = v["emp"] / lag(v["emp"]) - 1
    out["sgr"] = v["sale"] / lag(v["sale"]) - 1
    pm = v["ib"] / v["sale"].where(v["sale"] > 0)
    out["dpm"] = pm - lag(pm)
    ce = v["capx"] / v["sale"].where(v["sale"] > 0)
    out["invest"] = ce / ((lag(ce, 1) + lag(ce, 2) + lag(ce, 3)) / 3)
    out["sic2"] = _f(a["sich"]) // 100

    # Ohlson (1980) O-score, total assets deflated by the GNP implicit price deflator (index / 100)
    gn = gnp.assign(observation_date=pd.to_datetime(gnp["observation_date"])).sort_values("observation_date")
    defl = pd.merge_asof(a[["datadate"]].reset_index().sort_values("datadate"), gn,
                         left_on="datadate", right_on="observation_date").set_index("index")["GNPDEF"]
    defl = defl.reindex(a.index) / 100
    lni = lag(v["ni"])
    o = OHLSON
    out["oscore"] = (o["const"] + o["size"] * np.log(v["at"].where(v["at"] > 0) / defl)
                     + o["tlta"] * v["lt"] / v["at"] + o["wcta"] * (v["act"] - v["lct"]) / v["at"]
                     + o["clca"] * v["lct"] / v["act"] + o["oeneg"] * (v["lt"] > v["at"]).astype(float)
                     + o["nita"] * v["ni"] / v["at"] + o["futl"] * (v["pi"] + v["dp"]) / v["lt"]
                     + o["intwo"] * ((v["ni"] < 0) & (lni < 0)).astype(float)
                     + o["chin"] * (v["ni"] - lni) / (v["ni"].abs() + lni.abs()))

    # expected growth regressors (Hou, Mo, Xue & Zhang 2021, simplified: see module docstring)
    out["ia"] = out["agr"]
    out["ia_next"] = out.groupby("gvkey")["ia"].shift(-1).where(_consec_k(a, -1))
    out["d1ia"] = out["ia_next"] - out["ia"]
    out["avail_next"] = out.groupby("gvkey")["datadate"].shift(-1) + pd.DateOffset(months=FUNDA_LAG_MONTHS)
    out["cop"] = (v["ib"] + z(v["dp"])) / v["at"]
    roe = v["ib"] / lag(v["ceq"]).where(lag(v["ceq"]) > 0)
    out["droe"] = roe - lag(roe)
    out["avail"] = out["datadate"] + pd.DateOffset(months=FUNDA_LAG_MONTHS)
    return out.replace([np.inf, -np.inf], np.nan)


def _consec_k(a, k):
    """Mask: the row k fiscal years back (k < 0: ahead) of the same gvkey is fyear - k."""
    fy = a["fyear"].astype("float64")
    return (fy - a.groupby("gvkey")["fyear"].shift(k).astype("float64")) == k


def quarterly_vars(fundq):
    """Quarterly (fundq) inputs per (gvkey, datadate), usable from ``avail`` = rdq (datadate + 4
    months when rdq is missing): roa = ibq / previous quarter's atq; niq, niq_l1..l3 (previous
    quarters, for CHS NIMTAAVG); ltq, cheq, ceqq."""
    q = fundq.sort_values(["gvkey", "datadate"]).drop_duplicates(["gvkey", "datadate"], keep="last")
    q = q.reset_index(drop=True)
    g = q["gvkey"]
    out = pd.DataFrame({"gvkey": g, "datadate": q["datadate"]})
    for c in ["ibq", "niq", "atq", "ltq", "cheq", "ceqq"]:
        out[c] = _f(q[c])
    out["roa"] = out["ibq"] / out.groupby("gvkey")["atq"].shift(1)
    for k in (1, 2, 3):
        out[f"niq_l{k}"] = out.groupby("gvkey")["niq"].shift(k)
    out["avail"] = pd.to_datetime(q["rdq"]).fillna(q["datadate"] + pd.DateOffset(months=FUNDQ_LAG_MONTHS))
    return out.replace([np.inf, -np.inf], np.nan)


def asof_by_gvkey(table, gvkeys, tau, max_age_months):
    """Latest row of ``table`` per gvkey with avail <= tau and datadate >= tau - max_age_months.

    ``gvkeys``: Series indexed by permno. Returns ``table`` rows reindexed by permno."""
    tau = pd.Timestamp(tau)
    t = table[(table["avail"] <= tau) & (table["datadate"] >= tau - pd.DateOffset(months=max_age_months))]
    t = t.sort_values(["gvkey", "datadate"]).drop_duplicates("gvkey", keep="last").set_index("gvkey")
    return t.reindex(gvkeys.astype("object").where(gvkeys.notna(), None)).set_axis(gvkeys.index)


# ============================================================================== expected growth
def eg_coefficients(ann, tau, years=10):
    """Fama-MacBeth average of yearly cross-sectional OLS of d1ia (change in investment-to-assets
    over the next fiscal year) on [1, logq, cop, droe],
    over the last ``years`` fiscal years whose outcome is usable at tau. Regressors and outcome
    are winsorized at 1/99% per year. Returns the coefficient vector (4,) or None."""
    tau = pd.Timestamp(tau)
    cols = ["logq", "cop", "droe"]
    t = ann[(ann["avail_next"] <= tau) & (ann["datadate"] >= tau - pd.DateOffset(years=years + 1))]
    t = t.dropna(subset=cols + ["d1ia"])
    coefs = []
    for _, y in t.groupby("fyear"):
        if len(y) < 100:
            continue
        Z = y[cols + ["d1ia"]].apply(lambda s: s.clip(s.quantile(0.01), s.quantile(0.99)))
        X = np.c_[np.ones(len(Z)), Z[cols].to_numpy()]
        coefs.append(np.linalg.lstsq(X, Z["d1ia"].to_numpy(), rcond=None)[0])
    return np.mean(coefs, axis=0) if coefs else None


def add_logq(ann, msf, ccm):
    """Add logq = log((ME + at - ceq) / at) to annual rows, ME ($ million) from CRSP monthly at the
    datadate month of the PERMNO linked at datadate."""
    m = msf.assign(month=pd.to_datetime(msf["mthcaldt"]).dt.to_period("M"), permno=msf["permno"].astype("int64"),
                   me=_f(msf["mthprc"]).abs() * _f(msf["shrout"]) / 1e3)[["permno", "month", "me"]]
    m = m.drop_duplicates(["permno", "month"], keep="last")
    x = link_permno(ann[["gvkey", "datadate"]].reset_index(), ccm, "datadate")
    x = x.assign(month=pd.to_datetime(x["datadate"]).dt.to_period("M")).merge(m, on=["permno", "month"], how="left")
    me = x.groupby("index")["me"].sum(min_count=1).reindex(ann.index)          # all share classes
    q = (me + ann["at"] - ann["ceq"]) / ann["at"].where(ann["at"] > 0)
    return ann.assign(logq=np.log(q.where(q > 0)))


# ============================================================================== one month
class CharacteristicsBuilder:
    """Precompute the panels once, then :meth:`at` gives the characteristics of one month-end."""

    def __init__(self, inputs, taus):
        self.taus = pd.DatetimeIndex(taus)
        self.monthly = monthly_panel(inputs["msf"], inputs["ff"], inputs["dsp"])
        self.daily = daily_panel(inputs["dsf"], inputs["dsp"], self.taus)
        self.events = earnings_events(inputs["dsf"], inputs["dsp"], inputs["fundq"], inputs["ccm"])
        ann = annual_vars(inputs["funda"], inputs["gnp"])
        self.annual = add_logq(ann, inputs["msf"], inputs["ccm"])
        self.quarterly = quarterly_vars(inputs["fundq"])
        self.totval = (pd.Series(_f(inputs["dsp"]["totval"]).to_numpy(), index=pd.to_datetime(inputs["dsp"]["caldt"]))
                       .sort_index())

    def at(self, tau, gvkeys):
        """Raw characteristics (SET1 + SET2) plus mcap and gvkey of the PERMNOs of ``gvkeys``
        (Series permno -> gvkey at tau). Returns a DataFrame indexed by permno."""
        tau = pd.Timestamp(tau)
        p = gvkeys.index
        mon = tau.to_period("M")
        out = pd.DataFrame(index=p)
        out["gvkey"] = gvkeys
        for c in ["beta", "size", "rev", "mom", "cei", "chmom", "lrv", "indmom"]:
            w = self.monthly[c]
            out[c] = w.loc[mon].reindex(p).to_numpy() if mon in w.index else np.nan
        dl = self.daily.xs(tau, level="tau").reindex(p) if tau in self.daily.index.get_level_values(0) \
            else pd.DataFrame(index=p, columns=self.daily.columns, dtype=float)
        out["mcap"] = dl["mcap"]
        out["liq"], out["rvr"] = dl["liq"], dl["rvr"]
        me_mil = out["mcap"] / 1e3

        a = asof_by_gvkey(self.annual, gvkeys, tau, MAX_FUNDA_AGE_MONTHS)
        for c in ["acc", "agr", "gpf", "inta", "noa", "nsi", "oscore", "chcsho", "currat", "hire", "sgr",
                  "invest"]:
            out[c] = a[c]
        out["bm"] = a["ceq"] / me_mil
        out["ep"] = a["ib"] / me_mil
        sic2 = a["sic2"].fillna(self._crsp_sic2(mon, p))
        out["chpmia"] = a["dpm"] - a["dpm"].groupby(sic2).transform("mean")
        b = eg_coefficients(self.annual, tau)
        out["eg"] = (b[0] + a[["logq", "cop", "droe"]].to_numpy() @ b[1:]) if b is not None else np.nan

        q = asof_by_gvkey(self.quarterly, gvkeys, tau, MAX_FUNDQ_AGE_MONTHS)
        out["roa"] = q["roa"]
        out["dis"] = self._chs(q, me_mil, dl, mon, tau)

        ev = self.events[(self.events["known"] <= tau)
                         & (self.events["rdq"] >= tau - pd.Timedelta(days=MAX_EVENT_AGE_DAYS))]
        ev = ev.sort_values("rdq").drop_duplicates("permno", keep="last").set_index("permno")
        out["abr"], out["aeavol"] = ev["abr"].reindex(p), ev["aeavol"].reindex(p)
        return out.replace([np.inf, -np.inf], np.nan)[["gvkey", "mcap"] + SET1 + SET2]

    def _crsp_sic2(self, mon, p):
        """2-digit CRSP SIC code of month ``mon`` (fallback when Compustat sich is missing)."""
        w = self.monthly["sic2"]
        return w.loc[mon].reindex(p) if mon in w.index else pd.Series(np.nan, index=p)

    def _chs(self, q, me_mil, dl, mon, tau):
        """Campbell-Hilscher-Szilagyi (2008) 12-month failure logit (log-odds)."""
        mta = me_mil + q["ltq"]
        w = np.array([CHS_PHI ** (3 * k) for k in range(4)])
        nis = np.c_[q["niq"], q["niq_l1"], q["niq_l2"], q["niq_l3"]]
        nimtaavg = (nis @ w) / w.sum() / mta                       # NaN if a quarter is missing
        be = q["ceqq"] + 0.1 * (me_mil - q["ceqq"])
        tv = self.totval[:tau].iloc[-1] if len(self.totval[:tau]) else np.nan
        exr = self.monthly["exretavg"]
        exretavg = exr.loc[mon].reindex(me_mil.index) if mon in exr.index else np.nan
        c = CHS
        return (c["const"] + c["nimtaavg"] * nimtaavg + c["tlmta"] * q["ltq"] / mta
                + c["exretavg"] * exretavg + c["sigma"] * dl["sigma"]
                + c["rsize"] * np.log(dl["mcap"] / tv) + c["cashmta"] * q["cheq"] / mta
                + c["mb"] * me_mil / be.where(be > 0) + c["price"] * np.log(np.minimum(dl["prc"], 15)))


# ============================================================================== rank mapping
def rank_map(x):
    """Cross-sectional rank mapping to [-1, 1]: 2 (rank - 1) / (N - 1) - 1 over the N non-missing
    values (average rank for ties); missing -> 0 (the cross-sectional median)."""
    r = x.rank(method="average")
    n = x.notna().sum()
    out = 2 * (r - 1) / (n - 1) - 1 if n > 1 else r * 0
    return out.fillna(0.0)


def loadings(chars):
    """15 loading columns of month t: the 14 :data:`RANKED` characteristics rank-mapped
    (columns ``<name>_rank``) and raw beta with missing values set to the cross-sectional median."""
    L = pd.DataFrame({f"{c}_rank": rank_map(chars[c]) for c in RANKED}, index=chars.index)
    L.insert(0, "beta_l", chars["beta"].fillna(chars["beta"].median()))
    return L


def winsorize_upper(x, q=0.9):
    """Cap ``x`` at its cross-sectional ``q`` quantile (NaN kept)."""
    return x.clip(upper=x.quantile(q))

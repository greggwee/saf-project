"""Tables, number macros and figures of the risk-management section of the paper.

Every number in paper/sections/risk_management.tex comes from these functions, called by
analysis/make_risk_paper.py, from the files a run writes (analysis/run_risk_book.py:
daily.csv, summary.json, bias_ratio.csv, horse_race.csv; analysis/run_risk_floor_study.py:
sweep.csv, eigenvalues.csv). Numbers are read in the text as \\res{risk:<key>}.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from saf.report import latex_escape, latex_table

from .alpha import ICProcess
from .constants import DAYS_PER_MONTH, DAYS_PER_YEAR

SOURCE = "analysis/make_risk_paper.py"
ANN_MONTH = math.sqrt(12)

#: Row labels of the horse race (run_risk_book.py's builder names).
RACE_LABELS = {
    "corrlib_HAR": "HAR forecast",
    "corrlib_blt_lasso": "BLT lasso forecast",
    "corrlib_leg2_no_regime": "Leg 2 forecast",
    "corrlib_blt_lasso_as_delivered": "BLT lasso, as delivered",
    "corrlib_leg2_no_regime_as_delivered": "Leg 2, as delivered",
    "corrlib_HAR_as_delivered": "HAR, as delivered",
    "trailing_pca": "Trailing 4-factor PCA",
    "trailing_shrunk": "Trailing Ledoit--Wolf",
    "trailing_sample": "Trailing sample",
    "raw_daily": "Raw daily sample $\\times 21$",
    "realized_hindsight": "Realized (hindsight)",
}
MODEL_LABELS = {"HAR": "HAR", "blt_lasso": "BLT lasso", "leg2_no_regime": "Leg 2"}


@dataclass
class Run:
    """One results folder of run_risk_book.py."""

    daily: pd.DataFrame
    summary: dict
    bias: pd.DataFrame
    race: pd.DataFrame | None
    path: Path


def load_run(path: str | Path) -> Run:
    """Read daily.csv, summary.json, bias_ratio.csv and (if present) horse_race.csv of a run."""
    p = Path(path)
    race = pd.read_csv(p / "horse_race.csv", index_col=0) if (p / "horse_race.csv").exists() else None
    return Run(daily=pd.read_csv(p / "daily.csv", index_col=0, parse_dates=True),
               summary=json.loads((p / "summary.json").read_text()),
               bias=pd.read_csv(p / "bias_ratio.csv", index_col=[0, 1]), race=race, path=p)


def _pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def _raw(v):
    """Cell format that keeps LaTeX we wrote ourselves (the table helper escapes text otherwise)."""
    return str(v)


def _sci(x: float) -> str:
    """A float as LaTeX math in scientific notation (mantissa with one digit)."""
    mant, exp = f"{x:.0e}".split("e")
    return "$" + mant + "\\times10^{" + str(int(exp)) + "}$"


def serial_dependence(daily: pd.DataFrame, horizon: int = DAYS_PER_MONTH) -> dict:
    """Split the monthly bias ratio into a daily part and a serial-dependence part.

    daily_bias: sd of daily gross P&L over the ex-ante daily vol (monthly / sqrt(21)); 1 if the
    daily covariance is right. variance_ratio: Var(sum of `horizon` daily P&Ls) /
    (horizon Var(daily)) on non-overlapping blocks; 1 if daily P&L is serially uncorrelated. The
    monthly bias is close to daily_bias * sqrt(variance_ratio). acf1 / acf5: autocorrelation of
    daily gross P&L; expected_share: share of its variance from the expected part alpha_hat'w.
    """
    g = daily["gross"].to_numpy()
    ex = daily["ex_ante_vol_month"].to_numpy() / math.sqrt(DAYS_PER_MONTH)
    ok = ex > 1e-6
    x = g - g.mean()
    n = len(x) // horizon * horizon
    vr = np.var(x[:n].reshape(-1, horizon).sum(axis=1), ddof=1) / (horizon * np.var(x, ddof=1))
    s = pd.Series(g)
    return dict(daily_bias=float(np.std(g[ok] / ex[ok], ddof=1)), variance_ratio=float(vr),
                acf1=float(s.autocorr(1)), acf5=float(s.autocorr(5)),
                expected_share=float(np.var(daily["expected"]) / np.var(g)))


def _vol_stats(run: Run) -> dict:
    d = run.daily
    return dict(realized=d["net"].std(ddof=1) * math.sqrt(DAYS_PER_YEAR),
                exante=float((d["ex_ante_vol_month"] * ANN_MONTH).mean()))


# --------------------------------------------------------------------------------- tables


def ic_fit_table(ic_min: float = -0.04, ic_max: float = 0.08, half_lives=(5, 10, 15)) -> str:
    """Writeup Table 1: the OU parameters implied by an IC interval, computed by saf.risk.alpha."""
    rows = []
    for h in half_lives:
        p = ICProcess.from_interval(ic_min, ic_max, h)
        rows.append(dict(h=h, theta=p.theta, decay=p.decay, sigma=p.sigma, shock=p.shock_sd))
    df = pd.DataFrame(rows)
    return latex_table(df, [("h", "Half-life (days)", "{:.0f}"), ("theta", r"$\theta$", "{:.4f}"),
                            ("decay", r"$e^{-\theta}$", "{:.4f}"), ("sigma", r"$\sigma_{\mathrm{IC}}$", "{:.4f}"),
                            ("shock", "Daily shock sd", "{:.4f}")], SOURCE, escape_headers=False)


def book_table(main: Run, raw: Run | None, floor: float) -> str:
    """Headline risk and performance table; columns: forecasts as delivered (if `raw`) and floored."""
    def column(r: Run) -> dict:
        s, d, b = r.summary, r.daily, r.bias
        v = _vol_stats(r)
        band = b.loc[("total", "all")]
        return {
            "Realized volatility (annual)": _pct(v["realized"]),
            "Mean ex-ante volatility (annual)": _pct(v["exante"]),
            "Bias ratio, all months": f"{band['bias']:.2f}",
            "Bias ratio, calm months": f"{b.loc[('total', 'calm'), 'bias']:.2f}",
            "Bias ratio, stressed months": f"{b.loc[('total', 'stressed'), 'bias']:.2f}",
            "Bias ratio of the surprise": f"{b.loc[('surprise', 'all'), 'bias']:.2f}",
            "Daily bias ratio": f"{serial_dependence(d)['daily_bias']:.2f}",
            "Variance ratio, 21 days": f"{serial_dependence(d)['variance_ratio']:.2f}",
            "Net Sharpe ratio": f"{s['sharpe_net']:.2f}",
            "Gross Sharpe ratio": f"{s['sharpe_gross']:.2f}",
            "Gross leverage (mean)": f"{s['mean_gross_leverage']:.2f}",
            "Turnover per day": f"{s['mean_daily_turnover']:.2f}",
            "Trading cost (annual)": _pct(s["annual_cost"], 2),
            "Tradable stocks per day": f"{d['n_tradable'].mean():.0f}",
            "Max $|$net exposure$|$": _sci(s["max_abs_net_exposure"]),
            "Solver converged (days)": _pct(s["solver_converged_rate"]),
        }
    cols = {f"Floored ($\\lambda_{{\\min}}\\geq{floor:g}$)": column(main)}
    if raw is not None:
        cols = {"As delivered": column(raw)} | cols
    df = pd.DataFrame(cols).rename_axis("Metric").reset_index()
    columns = [("Metric", "", _raw)] + [(c, c, _raw) for c in cols]
    band = main.bias.loc[("total", "all")]
    notes = [rf"\textbf{{Bias ratio.}} The standard deviation of non-overlapping 21-day book returns (before costs) divided by the "
             rf"ex-ante monthly volatility at the start of each block: 1 means the risk model is right, above 1 that it "
             rf"is too low; the approximate 95\% band for {int(band['n_blocks'])} blocks is "
             rf"[{band['band_low']:.2f}, {band['band_high']:.2f}]. \emph{{Surprise}}: P\&L minus $\hat\alpha^\top w$. "
             r"\textbf{Columns.} Leg 2 correlation forecasts as delivered by corrlib, and after flooring each month's "
             r"eigenvalues (Section~\ref{sec:risk-floor})."]
    return latex_table(df, columns, SOURCE, escape_headers=False, align="l" + "r" * len(cols), notes=notes)


def by_year_table(run: Run) -> str:
    """Per calendar year: tradable stocks, realized and ex-ante volatility, net Sharpe, gross leverage."""
    d = run.daily
    g = d.groupby(d.index.year)
    df = pd.DataFrame({
        "year": [str(y) for y in g.size().index],
        "days": g.size().to_numpy(),
        "n": g["n_tradable"].mean().to_numpy(),
        "real": g["net"].std(ddof=1).to_numpy() * math.sqrt(DAYS_PER_YEAR),
        "ex": g["ex_ante_vol_month"].mean().to_numpy() * ANN_MONTH,
        "sharpe": (g["net"].mean() / g["net"].std(ddof=1)).to_numpy() * math.sqrt(DAYS_PER_YEAR),
        "lev": g["gross_leverage"].mean().to_numpy()})
    return latex_table(df, [("year", "Year", None), ("days", "Days", "{:.0f}"), ("n", "Tradable", "{:.0f}"),
                            ("real", "Realized vol", lambda v: _pct(v)), ("ex", "Ex-ante vol", lambda v: _pct(v)),
                            ("sharpe", "Net Sharpe", "{:.2f}"), ("lev", "Gross lev.", "{:.2f}")],
                       SOURCE, escape_headers=False,
                       notes=[r"2026 covers January to June. Volatilities are annualised; ex-ante is the optimizer's "
                              r"forecast of the book it chose."])


def horse_race_table(run: Run) -> str:
    """Minimum-variance portfolios from each covariance estimate: realized vol and gross leverage."""
    race = run.race.copy()
    race["label"] = [RACE_LABELS.get(i, latex_escape(i)) for i in race.index]
    race = race.sort_values("realized_vol_annual")
    return latex_table(race, [("label", "Covariance estimate", _raw),
                              ("realized_vol_annual", "Realized vol", lambda v: _pct(v)),
                              ("mean_gross", "Mean gross", "{:.1f}")],
                       SOURCE, escape_headers=False, align="lrr",
                       notes=[r"Fully invested minimum-variance portfolios over the tradable stocks, rebuilt every 21 "
                              r"days from each estimate $D C D$ (same lag-adjusted EWMA vols $D$; $C$ varies; the raw "
                              r"daily row is the 252-day sample covariance instead) and held "
                              r"out of sample, 2015--2026. The lowest realized volatility wins. \emph{As delivered}: "
                              r"corrlib's matrices unchanged. \emph{Realized (hindsight)}: the target month's realized "
                              r"correlation, repaired to be positive semidefinite."])


def floor_table(sweep: pd.DataFrame) -> str:
    """Realized minimum-variance volatility per eigenvalue floor (rows) and forecast model (columns)."""
    piv = sweep.pivot(index="floor", columns="model", values="realized_vol_annual")
    piv = piv.reset_index()
    cols = [("floor", r"Floor $\lambda_{\min}$", "{:g}")] + [
        (m, MODEL_LABELS.get(m, m), lambda v: _pct(v)) for m in piv.columns if m != "floor"]
    return latex_table(piv, cols, SOURCE, escape_headers=False,
                       notes=[r"Realized volatility of the out-of-sample minimum-variance portfolios of "
                              r"Table~\ref{tab:risk-race} as the eigenvalues of each monthly forecast are floored "
                              r"(floor 0: as delivered). A floor is a no-op for a month whose smallest eigenvalue "
                              r"already exceeds it."])


# ------------------------------------------------------------------------------ numbers


def number_macros(main: Run, raw: Run | None, floor: float, sweep: pd.DataFrame | None = None,
                  eig: pd.DataFrame | None = None) -> str:
    """LaTeX definitions of the numbers quoted in the text: \\res{risk:<key>}."""
    out: dict[str, str] = {}
    s, d, b = main.summary, main.daily, main.bias
    v = _vol_stats(main)
    fl = s["fundamental_law"]
    out.update({
        "vol": f"{100 * v['realized']:.1f}", "exante": f"{100 * v['exante']:.1f}",
        "target": f"{100 * s['annual_vol_target']:.0f}",
        "bias": f"{b.loc[('total', 'all'), 'bias']:.2f}",
        "bias:calm": f"{b.loc[('total', 'calm'), 'bias']:.2f}",
        "bias:stress": f"{b.loc[('total', 'stressed'), 'bias']:.2f}",
        "bias:low": f"{b.loc[('total', 'all'), 'band_low']:.2f}", "bias:high": f"{b.loc[('total', 'all'), 'band_high']:.2f}",
        "bias:stress:low": f"{b.loc[('total', 'stressed'), 'band_low']:.2f}",
        "bias:stress:high": f"{b.loc[('total', 'stressed'), 'band_high']:.2f}",
        "bias:blocks": f"{int(b.loc[('total', 'all'), 'n_blocks'])}",
        "bias:stress:blocks": f"{int(b.loc[('total', 'stressed'), 'n_blocks'])}",
        "bias:surprise": f"{b.loc[('surprise', 'all'), 'bias']:.2f}",
        "sharpe:net": f"{s['sharpe_net']:.2f}", "sharpe:gross": f"{s['sharpe_gross']:.2f}",
        "lev": f"{s['mean_gross_leverage']:.2f}", "turn": f"{s['mean_daily_turnover']:.2f}",
        "cost": f"{100 * s['annual_cost']:.1f}",
        "volbind": f"{100 * s['vol_binding_rate']:.0f}", "levbind": f"{100 * s['leverage_binding_rate']:.0f}",
        "converged": f"{100 * s['solver_converged_rate']:.1f}",
        "unconverged": f"{int((~d['converged']).sum())}",
        "ntrade:mean": f"{d['n_tradable'].mean():.0f}", "ntrade:min": f"{int(d['n_tradable'].min())}",
        "ntrade:max": f"{int(d['n_tradable'].max())}", "nassets": f"{s.get('n_assets', '')}",
        "days": f"{len(d)}", "start": s["start"], "end": s["end"],
        "months": f"{d.index.to_period('M').nunique()}",
        "forced": f"{100 * d['forced_turnover'].mean():.2f}",
        "noret": f"{int((d['n_no_return_next'] > 0).sum())}",
        "ic": f"{fl['mean_ic_target']:.3f}", "tc": f"{fl['mean_transfer_coef']:.2f}",
        "ir:expected": f"{fl['expected_ir']:.2f}", "ir:gross": f"{fl['realized_ir_gross']:.2f}",
        "ir:ratio": f"{fl['realized_over_expected']:.2f}", "floor": f"{floor:g}",
        "maxexp": _sci(max(s["max_abs_net_exposure"], s["max_factor_exposure"])),
    })
    sd = serial_dependence(d)
    out.update({"bias:daily": f"{sd['daily_bias']:.2f}", "vr": f"{sd['variance_ratio']:.2f}",
                "sqrtvr": f"{math.sqrt(sd['variance_ratio']):.2f}",
                "acf1": f"{sd['acf1']:.2f}", "acf5": f"{sd['acf5']:.2f}",
                "expshare": f"{100 * sd['expected_share']:.0f}",
                "dailyover": f"{100 * (sd['daily_bias'] - 1):.0f}"})
    if raw is not None:
        rv, rs = _vol_stats(raw), raw.summary
        out.update({"raw:vol": f"{100 * rv['realized']:.1f}", "raw:bias": f"{raw.bias.loc[('total', 'all'), 'bias']:.2f}",
                    "raw:sharpe": f"{rs['sharpe_net']:.2f}"})
    if main.race is not None:
        race = main.race["realized_vol_annual"]
        for key, name in [("leg2", "corrlib_leg2_no_regime"), ("blt", "corrlib_blt_lasso"), ("har", "corrlib_HAR"),
                          ("leg2raw", "corrlib_leg2_no_regime_as_delivered"),
                          ("bltraw", "corrlib_blt_lasso_as_delivered"), ("pca", "trailing_pca"),
                          ("sample", "trailing_sample"), ("rawdaily", "raw_daily"), ("hind", "realized_hindsight")]:
            if name in race.index:
                out[f"hr:{key}"] = f"{100 * race[name]:.1f}"
        gross = main.race["mean_gross"]
        for key, name in [("leg2raw", "corrlib_leg2_no_regime_as_delivered"), ("leg2", "corrlib_leg2_no_regime")]:
            if name in gross.index:
                out[f"hrgross:{key}"] = f"{gross[name]:.0f}"
    if sweep is not None:
        for _, r in sweep.iterrows():
            out[f"sweep:{r['model']}:{r['floor']:g}"] = f"{100 * r['realized_vol_annual']:.1f}"
    if eig is not None:
        for model, g in eig.groupby("model"):
            out[f"eig:{model}:share"] = f"{100 * (g['min_eig'] < 1e-3).mean():.0f}"
            out[f"eig:{model}:median"] = f"{g['min_eig'].median():.3f}"
            out[f"eig:{model}:min"] = f"{g['min_eig'].min():.3f}"
            out[f"eig:{model}:max"] = f"{g['min_eig'].max():.2f}"
            out[f"eig:{model}:most"] = f"{int(g['n_eig_below_1e3'].max())}"
        out["eig:months"] = f"{eig['month'].nunique()}"
    lines = [r"% Generated by analysis/make_risk_paper.py; do not edit by hand. Read with \res{risk:key}."]
    lines += [rf"\expandafter\def\csname saf:risk:{k}\endcsname{{{val}}}" for k, val in sorted(out.items())]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------- figures


def performance_figure(run: Run, window: int = 63):
    """(a) cumulative net log return; (b) rolling realized volatility against the book's ex-ante
    volatility and the target."""
    from saf.figures import GRID, INK2, SERIES, _style
    import matplotlib.pyplot as plt

    _style()
    d = run.daily
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    ax = axes[0]
    ax.plot(d.index, np.log1p(d["net"]).cumsum(), color=SERIES["corrlib"], label="Net of costs")
    ax.plot(d.index, np.log1p(d["gross"]).cumsum(), color=SERIES["blt_lasso"], label="Gross", linewidth=1.4)
    ax.set_ylabel("Cumulative log return")
    ax.set_title("Simulated-alpha book on the point-in-time S&P 500")
    ax.legend(loc="upper left")
    ax = axes[1]
    real = d["net"].rolling(window).std() * math.sqrt(DAYS_PER_YEAR)
    ex = (d["ex_ante_vol_month"] * ANN_MONTH).rolling(window).mean()
    ax.plot(d.index, 100 * real, color=SERIES["corrlib"], label=f"Realized ({window}-day)")
    ax.plot(d.index, 100 * ex, color=SERIES["leg2_no_regime"], label="Ex-ante (optimizer)", linewidth=1.4)
    ax.axhline(100 * run.summary["annual_vol_target"], color=INK2, linestyle="--", linewidth=1.2, label="Target")
    ax.set_ylabel("Annualised volatility (%)")
    ax.legend(loc="upper left", ncol=3)
    ax.grid(color=GRID)
    fig.tight_layout()
    return fig


def floor_figure(sweep: pd.DataFrame, eig: pd.DataFrame, floor: float):
    """(a) smallest eigenvalue of each monthly forecast; (b) minimum-variance realized vol per floor."""
    from saf.figures import BENCHMARK_STYLE, INK2, SERIES, _style
    import matplotlib.pyplot as plt

    _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    for model in ["HAR", "blt_lasso", "leg2_no_regime"]:
        g = eig[eig["model"] == model].sort_values("month")
        if len(g):
            ax.plot(pd.PeriodIndex(g["month"], freq="M").to_timestamp(), g["min_eig"].clip(lower=1e-7),
                    color=SERIES.get(model, INK2), label=MODEL_LABELS[model], linewidth=1.2)
    ax.axhline(floor, **BENCHMARK_STYLE["LW"])
    ax.text(eig["month"].pipe(lambda m: pd.Period(m.min(), "M").to_timestamp()), floor * 0.45,
            f"floor {floor:g}", color=INK2, fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("Smallest eigenvalue")
    ax.set_title("Monthly forecast")
    ax = axes[1]
    for model in ["HAR", "blt_lasso", "leg2_no_regime"]:
        g = sweep[sweep["model"] == model].sort_values("floor")
        if len(g):
            ax.plot(range(len(g)), 100 * g["realized_vol_annual"], marker="o", markersize=4,
                    color=SERIES.get(model, INK2), label=MODEL_LABELS[model])
            ax.set_xticks(range(len(g)), [f"{f:g}" for f in g["floor"]])
    ax.set_yscale("log")
    ticks = [10, 15, 20, 30, 50, 70]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Eigenvalue floor")
    ax.set_ylabel("Realized vol, min-variance (%)")
    ax.set_title("Out of sample")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig

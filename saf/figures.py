"""Figures for the paper and slides from the model's result CSVs (run_corrlib.py evaluate).

Every figure in ``paper/`` and ``slides/`` comes from these functions, called by
``analysis/make_figures.py``. Inputs are the CSVs of one results folder; outputs are
matplotlib Figures (the script saves them as PDF). Static figures for print: one y-axis per
panel, a legend whenever there are two or more series, recessive grid, categorical colours
in a fixed order (validated palette), text in ink colours, never the series colour.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from saf.report import MODELS, model_label  # noqa: E402

#: Fixed categorical order (validated reference palette, light surface); a series keeps its
#: colour in every figure.
SERIES = {"corrlib": "#2a78d6", "blt_lasso": "#eb6834", "hmm_leg2": "#1baf7a", "leg2_no_regime": "#6250d6",
          "hmm_leg1": "#eda100", "leg1_no_regime": "#e87ba4", "persistence": "#008300", "sector_block": "#e34948"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

COMPONENT_ROWS = [("hmm", "HMM regimes"), ("tree", "Model tree"), ("var", "Cross-leaf shrink"),
                  ("enet", "Elastic net"), ("link", "tanh link"), ("per_leaf", "Per-leaf tuning"),
                  ("psd", "PSD constraint"), ("leg1", "Leg 1 (GBT/RF)"), ("leg2", "Leg 2 (local linear)")]


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 9,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
        "font.family": "sans-serif", "pdf.fonttype": 42, "axes.axisbelow": True})


def _window_dates(sel: pd.DataFrame) -> pd.Series:
    """Midpoint of each window's test block ("YYYY-MM..YYYY-MM")."""
    a = pd.PeriodIndex(sel["test"].str[:7], freq="M").to_timestamp()
    b = pd.PeriodIndex(sel["test"].str[-7:], freq="M").to_timestamp(how="end")
    return pd.Series(a + (b - a) / 2, index=sel.index)


def selection_figure(sel: pd.DataFrame, families: pd.DataFrame | None = None,
                     regime_path: pd.DataFrame | None = None):
    """Per window: validation R²_rel of the selected configuration (and of the BLT lasso),
    which components it keeps, and the HMM's daily stress probability over the test months."""
    _style()
    n = 3 if regime_path is not None and len(regime_path) else 2
    fig, axes = plt.subplots(n, 1, figsize=(7.2, 2.2 + 1.9 * n), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 2.0] + ([1.4] if n == 3 else [])})
    x = _window_dates(sel)
    ax = axes[0]
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.plot(x, 100 * sel["val_R2"], "-o", color=SERIES["corrlib"], markersize=4, label=model_label("corrlib"))
    if families is not None and len(families):
        blt = families[families["family"] == "blt_lasso"].set_index("window")["val_R2"]
        ax.plot(x, 100 * sel["window"].map(blt), "-o", color=SERIES["blt_lasso"], markersize=4,
                label=model_label("blt_lasso"))
    ax.set_ylabel("Validation $R^2_{rel}$ vs HAR (%)")
    ax.set_title("Validation accuracy of the selected model, per rolling window")
    ax.legend(loc="upper left", ncol=2)
    ax = axes[1]
    rows = [lab for _, lab in COMPONENT_ROWS]
    if "K" in sel:                                   # first row: the number of regimes used
        rows = ["Regimes used (K)"] + rows
        for xi, k in zip(x, sel["K"]):
            ax.text(xi, 0, f"{int(k)}", ha="center", va="center", fontsize=8, color=INK)
    off = 1 if "K" in sel else 0
    for k, (comp, label) in enumerate(COMPONENT_ROWS, start=off):
        if comp not in sel:
            continue
        on = sel[comp].astype(bool).to_numpy()
        ax.scatter(x[on], np.full(on.sum(), k), s=30, color=INK, zorder=3)
        ax.scatter(x[~on], np.full((~on).sum(), k), s=30, facecolors="none", edgecolors=GRID, zorder=3)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_title("Components kept by the selected model (filled = on)")
    if n == 3:
        ax = axes[2]
        rp = regime_path.copy()
        rp["date"] = pd.to_datetime(rp["date"])
        for _, d in rp.groupby("window"):
            ax.fill_between(d["date"], 0, d["p_top"], color=SERIES["hmm_leg2"], alpha=0.35, linewidth=0)
            ax.plot(d["date"], d["p_top"], color=SERIES["hmm_leg2"], linewidth=0.8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Probability")
        ax.set_title("HMM: filtered probability of the most stressed state (test months)")
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    return fig


def oos_figure(oos: pd.DataFrame):
    """Full-sample out-of-sample R²_rel (EW) per model, with the one-sided DM p-value."""
    _style()
    full = oos[oos["period"] == "full"].copy()
    rank = {k: i for i, k in enumerate(MODELS)}
    full = full.assign(o=full["model"].map(lambda m: rank.get(m, 99))).sort_values("o", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(full) + 1.2))
    y = np.arange(len(full))
    vals = 100 * full["R2_EW"].to_numpy()
    ax.barh(y, vals, height=0.6, color=SERIES["corrlib"])
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks(y, [model_label(m) for m in full["model"]])
    ax.grid(axis="y", visible=False)
    span = np.nanmax(np.abs(vals)) if len(vals) else 1
    for yi, v, p in zip(y, vals, full["DM_p"]):
        txt = f"{v:.1f}%" + (f"  (p={p:.2f})" if np.isfinite(p) else "")
        ax.text(max(v, 0) + 0.02 * span, yi, txt, va="center", ha="left", fontsize=8, color=INK)
    ax.set_xlim(-1.05 * span if (vals < 0).any() else 0, 1.45 * span)
    ax.set_xlabel("Out-of-sample $R^2_{rel}$ vs HAR, equal-weighted (%); p = one-sided Diebold-Mariano")
    ax.set_title("Out-of-sample accuracy against HAR, all test months")
    fig.tight_layout()
    return fig


def cumulative_loss_figure(monthly: pd.DataFrame, models=("corrlib", "blt_lasso", "hmm_leg2", "leg2_no_regime")):
    """Cumulative monthly Frobenius-loss gain over HAR: Σ_s≤t (loss_HAR,s − loss_model,s).
    Rising = the model beats HAR that month."""
    _style()
    m = monthly.copy()
    t = pd.PeriodIndex(pd.to_datetime(m["t"]), freq="M") + 1               # target month
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.axhline(0, color=INK2, linewidth=0.8)
    ends = []
    for k in models:
        if k not in m:
            continue
        c = (m["HAR"] - m[k]).cumsum().to_numpy()
        ax.plot(t.to_timestamp(), c, color=SERIES.get(k, INK), label=model_label(k))
        ends.append([c[-1], model_label(k)])
    lo, hi = ax.get_ylim()
    gap = 0.06 * (hi - lo)                                   # keep end labels apart
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y_end, label in ends:
        ax.annotate(label, (t.to_timestamp()[-1], y_end), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK, annotation_clip=False)
    ax.set_ylabel("Cumulative loss gain over HAR")
    ax.set_title("Cumulative squared-error gain over HAR, test months")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    return fig


HP_PANELS = [("K", "HMM states K"), ("max_leaves", "Leg 2 leaves"), ("lam", "Elastic-net λ"),
             ("lam_var", "Cross-leaf λ_var"), ("link", "Link"), ("psd", "PSD constraint")]


def hyperparameter_figure(hp: pd.DataFrame):
    """Small multiples: for each hyperparameter value, the gap (pp) between the best validation
    R²_rel with that value and the window's best, averaged over windows (0 = no cost)."""
    _style()
    panels = [(h, t) for h, t in HP_PANELS if h in set(hp["hyperparameter"])]
    cols = 3
    rows = int(np.ceil(len(panels) / cols)) or 1
    fig, axes = plt.subplots(rows, cols, figsize=(7.2, 2.3 * rows), squeeze=False)
    for ax, (h, title) in zip(axes.ravel(), panels):
        d = hp[hp["hyperparameter"] == h].copy()
        d["v"] = d["value"].astype(str)
        num = pd.to_numeric(d["v"].str.replace("+", "", regex=False), errors="coerce")
        d = d.assign(o=num.fillna(np.inf)).sort_values(["o", "v"])
        y = np.arange(len(d))
        ax.barh(y, 100 * d["mean_gap_to_best"], height=0.6, color=SERIES["corrlib"])
        ax.set_yticks(y, d["v"])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=9)
        for yi, s in zip(y, d["share_selected"]):
            ax.text(1.0, yi, f"sel. {s:.0%}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=7, color=INK2)
        gmax = float(100 * d["mean_gap_to_best"].max()) if len(d) else 0.0
        ax.set_xlim(0, max(gmax, 1e-3) * 1.6)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    fig.supxlabel("Gap to the window's best validation $R^2_{rel}$ (percentage points); sel. = share of windows "
                  "selecting the value", fontsize=8, color=INK2)
    fig.suptitle("Hyperparameter relevance", x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig

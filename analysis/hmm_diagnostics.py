"""Compare HMM input sets per rolling window, before any search (saf.corrlib.regime.diagnostics).

Fits every regime of ``--sets`` x ``--states`` on each window's fitting days and writes one row
per (window, regime) plus a per-regime summary: state separation, share of uncertain days, state
durations, train months per state (the 12-month rule), BIC, and agreement with an optional stress
indicator (``--indicator-col``: that column above its q-quantile on the fitting days).

    python analysis/hmm_diagnostics.py --sets A,B,D,Dd,F,Fd
    python analysis/hmm_diagnostics.py --sets A,D --states 2,3 --indicator-col mkt_vol_21
    -> results/hmm_inputs/diagnostics.csv, results/hmm_inputs/summary.csv

Needs data/model_inputs/ (market_daily plus features/regime_daily.parquet for sets beyond A-E).
"""
import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from saf.corrlib import from_corrforecast  # noqa: E402
from saf.corrlib.regime import fit_period  # noqa: E402
from saf.corrlib.regime.diagnostics import (quantile_indicator, summarise_diagnostics,  # noqa: E402
                                            window_diagnostics)
from saf.corrlib.regime.inputs import expand_regimes  # noqa: E402

INPUTS = ROOT / "data" / "model_inputs"
OUT = ROOT / "results" / "hmm_inputs"
log = logging.getLogger("hmm_diagnostics")


def run(inputs, out, sets, states, indicator_col=None, q=0.9, confidence=0.8):
    """Write diagnostics.csv and summary.csv to ``out``; returns (diagnostics, summary)."""
    panel = from_corrforecast(inputs, validate=False)
    regimes = [r for r in expand_regimes(tuple(f"hmm{k}" for k in states), sets) if r != "off"]
    rows = []
    for w in panel.usable_windows():
        ind = None
        if indicator_col:
            ind = quantile_indicator(panel.M, indicator_col, q, *fit_period(w))
        for r in regimes:
            try:
                rows.append(window_diagnostics(panel.M, w, r, ind, confidence))
            except KeyError as e:
                log.warning("window %d, %s: %s", w.window, r, e)
                rows.append({"window": w.window, "regime": r, "error": str(e)})
        log.info("window %d done", w.window)
    diag = pd.DataFrame(rows)
    summ = summarise_diagnostics(diag)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    diag.to_csv(out / "diagnostics.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    return diag, summ


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--inputs", default=str(INPUTS))
    a.add_argument("--out", default=str(OUT))
    a.add_argument("--sets", default="A,B,D", help="HMM input sets, comma-separated (regime/inputs.py)")
    a.add_argument("--states", default="2", help="numbers of states K, comma-separated")
    a.add_argument("--indicator-col", default=None, help="column of M for a stress indicator (optional)")
    a.add_argument("--indicator-q", type=float, default=0.9)
    a.add_argument("--confidence", type=float, default=0.8)
    args = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sets = tuple(x for x in args.sets.split(",") if x)
    states = tuple(int(x) for x in args.states.split(",") if x)
    _, summ = run(args.inputs, args.out, sets, states, args.indicator_col, args.indicator_q, args.confidence)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()

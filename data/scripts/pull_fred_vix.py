"""Download the public FRED VIX series to data/fred/ (no WRDS, no key needed).

    VIXCLS  CBOE Volatility Index, daily close      -> data/fred/vixcls.csv

Only the changes of the VIX are used downstream (saf.regime_features.vix_features).

    python data/scripts/pull_fred_vix.py
"""
import argparse
from pathlib import Path

from saf.regime_features import FRED_VIX
from saf.wrds_pull import fetch_fred

DATA = Path(__file__).resolve().parents[2] / "data"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", default=str(DATA / "fred"))
    args = a.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for sid in FRED_VIX.values():
        fetch_fred(sid, out / f"{sid.lower()}.csv")
        print(f"{sid} -> {out / (sid.lower() + '.csv')}")


if __name__ == "__main__":
    main()

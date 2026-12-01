"""Rolling train / validation / test folds and the training-block standardisation.

Paper scheme (Bollerslev, Li & Tang 2026): refit once a year; for test year T, train on the four
years T-5..T-2, choose hyper-parameters on T-1, forecast T. Rows are indexed by their feature month
t, whose target lives in t+1, so the December of each block is dropped when its target would fall in
the next block (December T-2 -> target in validation year, December T-1 -> target in test year).
"""
import pandas as pd

from saf.pairs import FEATURES

FIRST_TEST_YEAR = 2015
TRAIN_YEARS = 4


def make_folds(last_feature_month, first_test=FIRST_TEST_YEAR, train_years=TRAIN_YEARS):
    """One row per test year T = first_test .. year of ``last_feature_month`` ("YYYY-MM").

    Columns: test_year, train_first, train_last, valid_first, valid_last, test_first, test_last
    (feature months "YYYY-MM", inclusive) and note.
    """
    last = pd.Period(last_feature_month, freq="M")
    rows = []
    for T in range(first_test, last.year + 1):
        test_last = min(pd.Period(f"{T}-12", freq="M"), last)
        rows.append({
            "test_year": T,
            "train_first": f"{T - train_years - 1}-01", "train_last": f"{T - 2}-11",
            "valid_first": f"{T - 1}-01", "valid_last": f"{T - 1}-11",
            "test_first": f"{T}-01", "test_last": str(test_last),
            "note": (f"dropped {T - 2}-12 (target in validation year) and {T - 1}-12 (target in test year)"
                     + ("" if test_last.month == 12 else f"; test ends {test_last} (last feature month)")),
        })
    return pd.DataFrame(rows)


def fold_masks(df, fold):
    """Boolean masks (train, valid, test) of the rows of ``df`` (column ``month``) for one fold row."""
    m = pd.to_datetime(df["month"]).dt.to_period("M")
    between = lambda a, b: (m >= pd.Period(a, freq="M")) & (m <= pd.Period(b, freq="M"))
    return (between(fold["train_first"], fold["train_last"]), between(fold["valid_first"], fold["valid_last"]),
            between(fold["test_first"], fold["test_last"]))


def standardize(df, fold, features=FEATURES):
    """Z-score ``features`` with the mean and standard deviation of the fold's training rows.

    Returns (train, valid, test) copies of the rows of ``df`` in each block, standardised with the
    same training statistics. Nothing is written: the stored panel stays raw.
    """
    tr, va, te = fold_masks(df, fold)
    mu = df.loc[tr, features].mean()
    sd = df.loc[tr, features].std().replace(0, 1.0)
    z = lambda x: x.assign(**{c: ((x[c] - mu[c]) / sd[c]).astype("float32") for c in features})
    return z(df.loc[tr]), z(df.loc[va]), z(df.loc[te])

"""HMM input-set diagnostics (saf.corrlib.regime.diagnostics) on the planted panel."""
import numpy as np
import pandas as pd

from saf.corrlib.regime import RegimeModel, fit_period
from saf.corrlib.regime.diagnostics import (quantile_indicator, regime_diagnostics, separation,
                                            summarise_diagnostics, window_diagnostics)


def test_separation():
    assert np.isclose(separation([0.0, 2.0], [1.0, 1.0]), 2.0)
    assert np.isclose(separation([0.0, 1.0, 4.0], [1.0, 1.0, 1.0]), 1.0)     # the closest pair
    assert separation([0.3], [0.1]) == np.inf


def test_window_row_matches_the_fitted_model(synth):
    p, _ = synth
    w = p.windows[0]
    row = window_diagnostics(p.M, w, "hmm2")
    m = RegimeModel("hmm2").fit(p.M, *fit_period(w))
    assert row["K"] == 2 and row["inputs"] == "rc_ew" and np.isclose(row["bic"], m.bic_)
    assert row["separation"] == separation(m.means_, m.sds_) and row["separation"] > 1
    assert 0 <= row["uncertain_share"] <= 1 and row["min_duration"] > 1
    n = [int(x) for x in row["train_months"].split("/")]
    assert row["min_train_months"] == min(n) and row["falls_back"] == (min(n) < 12)
    assert np.isnan(row["agreement"])


def test_indicator_agreement_and_causal_threshold(synth):
    p, _ = synth
    w = p.windows[0]
    a, b = fit_period(w)
    ind = quantile_indicator(p.M, "rc_ew", 0.8, a, b)
    M2 = p.M.copy()
    M2.loc[M2.index > b, "rc_ew"] = 0.99                       # the future never moves the threshold
    ind2 = quantile_indicator(M2, "rc_ew", 0.8, a, b)
    pd.testing.assert_series_equal(ind[ind.index <= b], ind2[ind2.index <= b])
    row = window_diagnostics(p.M, w, "hmm2", ind)
    assert 0.5 < row["agreement"] <= 1 and row["corr_indicator"] > 0.3   # stress state = high rc_ew days


def test_table_summary_and_missing_columns(synth):
    p, _ = synth
    diag = regime_diagnostics(p.M, p.windows[:2], ("off", "hmm2", "hmm3", "hmm2:B", "hmm2:F"))
    ok = diag[diag["error"].isna()]
    assert set(ok["regime"]) == {"hmm2", "hmm3", "hmm2:B"} and len(ok) == 6
    assert diag.loc[diag["regime"] == "hmm2:F", "error"].str.contains("pc2_5_share").all()
    summ = summarise_diagnostics(diag)
    assert list(summ["regime"]) == ["hmm2", "hmm3", "hmm2:B"] and (summ["windows"] == 2).all()

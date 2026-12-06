"""Unavailable hindsight labels must not hide causal results or invent an oracle."""

import pandas as pd
import pytest

pytest.importorskip("reportlab")

from saf.evaluation.universe_report import _gmv_scorecard, _hindsight_description


@pytest.mark.parametrize("optional", [[], ["oracle_full_cov"],
                                    ["oracle_correlation", "oracle_full_cov"]])
def test_optional_hindsight_ledgers_do_not_break_causal_scorecard(optional):
    required = ["corrlib", "shrinkage", "pca5", "equal_weight"]
    scores = pd.DataFrame({"strategy": list(reversed(required + optional))})
    selected, missing = _gmv_scorecard(scores)
    assert selected.strategy.tolist() == required + optional
    assert missing == [x for x in ["oracle_correlation", "oracle_full_cov"] if x not in optional]


def test_causal_results_cannot_be_silently_omitted():
    with pytest.raises(ValueError, match="missing required causal strategies"):
        _gmv_scorecard(pd.DataFrame({"strategy": ["corrlib", "equal_weight"]}))


def test_report_explains_unknown_target_oracle_unavailability():
    availability = pd.DataFrame({"n_missing_labels": [0, 498, 0, 992]})
    text = _hindsight_description(["oracle_correlation"], availability)
    assert "Correlation oracle unavailable" in text
    assert "2 test months have unknown future labels" in text
    assert "no partial oracle holdings are carried" in text
    assert "Full covariance oracle:" in text
    assert "Correlation oracle:" not in text


def test_legacy_report_can_render_without_optional_availability_csv():
    text = _hindsight_description(["oracle_correlation", "oracle_full_cov"], pd.DataFrame())
    assert "complete realized-target ledger was not exported" in text
    assert "Full covariance oracle unavailable" in text

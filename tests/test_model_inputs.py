import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from saf.model_inputs import (
    FEATURE_NAMES,
    MODEL_FEATURES,
    SPLIT_VARS,
    complete_rows,
    label_table,
    market_daily,
    market_day,
    origin_universe,
    pair_frame,
    write_origin_feature_completion,
)
from saf.pairs import COLUMNS, FEATURES, TARGET, pair_table
from saf.realized import daily_block
from tests.test_realized import synthetic_month

ROOT = Path(__file__).resolve().parents[1]

# corrlib.names.ALL_FEATURES (corrforecast.features.names), spelled out so the contract is pinned here
CORRLIB_FEATURES = ("RC_d", "RC_w", "RC_m", "RC_d_neg", "RC_w_neg", "RC_m_neg", "FRC_d", "FRC_w", "FRC_m",
                    "ExpRC_d", "ExpRC_w", "ExpRC_m", "ExpRC_q", "ExpRC_d_neg", "ExpRC_w_neg", "ExpRC_m_neg",
                    "ExpRC_q_neg", "ExpScRC_d", "ExpScRC_w", "ExpScRC_m", "ExpScRC_q", "ExpScRC_d_neg",
                    "ExpScRC_w_neg", "ExpScRC_m_neg", "ExpScRC_q_neg")


def toy_pairs(month="2019-03", permnos=(10, 20, 30, 40), sectors=(10, 10, 20, 0)):
    N = len(permnos)
    rng = np.random.default_rng(1)
    mats = {k: np.clip(rng.normal(0.3, 0.1, (N, N)), -1, 1) for k in FEATURES}
    mats[TARGET] = np.full((N, N), 0.5)
    return pair_table(month, np.array(permnos), mats, np.array(sectors), np.arange(1.0, N + 1),
                      np.full(N, 500), np.full((N, N), 20)), mats


def toy_chars(permnos=(10, 20, 30, 40)):
    n = len(permnos)
    return pd.DataFrame({"permno": permnos, "mcap": np.arange(1.0, n + 1), "beta": np.linspace(0.5, 1.5, n),
                         "size_rank": np.linspace(-1, 1, n), "bm_rank": 0.0, "rev_rank": 0.1,
                         "mom_rank": np.linspace(1, -1, n)})


def test_feature_names_match_corrlib():
    assert MODEL_FEATURES == CORRLIB_FEATURES
    assert sorted(FEATURE_NAMES.values()) == sorted(CORRLIB_FEATURES)
    assert FEATURE_NAMES["RCneg_w"] == "RC_w_neg" and FEATURE_NAMES["ExpScRCneg_q"] == "ExpScRC_q_neg"
    assert FEATURE_NAMES["FRC_m"] == "FRC_m"


def test_pair_frame_contract():
    pairs, mats = toy_pairs()
    out = pair_frame(pairs, toy_chars())
    assert list(out.columns[:3]) == ["month", "i", "j"]
    assert set(MODEL_FEATURES) | {"target"} | set(SPLIT_VARS) <= set(out.columns)
    assert (out["month"] == pd.Timestamp("2019-03-31")).all()      # origin month-end
    assert (out["i"] < out["j"]).all() and len(out) == 6
    r = out.set_index(["i", "j"]).loc[(10, 30)]
    assert r["RC_d_neg"] == pytest.approx(mats["RCneg_d"][0, 2], abs=1e-6)
    assert r["ExpScRC_q"] == pytest.approx(mats["ExpScRC_q"][0, 2], abs=1e-6)
    assert r["target"] == pytest.approx(0.5)
    # same_sector: equal and known sector only
    ss = out.set_index(["i", "j"])["same_sector"]
    assert ss[(10, 20)] and not ss[(10, 30)] and not ss[(30, 40)]
    assert r["cap_i"] == 1.0 and r["cap_j"] == 3.0
    assert r["cap_rank_i"] == pytest.approx(-1.0) and r["cap_rank_j"] == pytest.approx(1 / 3)
    assert r["beta_i"] == pytest.approx(0.5) and r["mom_j"] == pytest.approx(-1 / 3)


def test_pair_frame_swaps_unordered_pairs_and_works_without_chars():
    pairs, _ = toy_pairs()
    flipped = pairs.copy()
    for a, b in (("permno_i", "permno_j"), ("sector_i", "sector_j"), ("mcap_i", "mcap_j")):
        flipped[[a, b]] = pairs[[b, a]].to_numpy()
    out, ref = pair_frame(flipped), pair_frame(pairs)
    cols = ["i", "j", "sector_i", "sector_j", "cap_i", "cap_j", "cap_rank_i", "cap_rank_j", "RC_m"]
    pd.testing.assert_frame_equal(out[cols], ref[cols])
    assert out["beta_i"].isna().all()


def test_market_day_known_correlation():
    rng = np.random.default_rng(0)
    common = rng.normal(size=(27, 1))
    R = common + 0.5 * rng.normal(size=(27, 3))
    R[:, 2] = 0.0                                        # zero variance -> excluded
    kept = np.array([True, True, True])
    res = market_day(R, kept, caps=np.array([1.0, 2.0, 3.0]))
    c = (R[:, 0] @ R[:, 1]) / np.sqrt((R[:, 0] @ R[:, 0]) * (R[:, 1] @ R[:, 1]))
    assert res["n_stocks"] == 2 and res["rc_ew"] == pytest.approx(c) and res["rc_vw"] == pytest.approx(c)
    assert res["rc_disp"] == pytest.approx(0.0)
    assert res["rv_ew"] == pytest.approx(np.log(252 * (R[:, :2] ** 2).sum(axis=0)).mean())
    assert np.isnan(market_day(R, np.array([True, False, False]))["rc_ew"])


def test_market_daily_over_a_block():
    b = daily_block(synthetic_month("2024-07"), "2024-07")
    M = market_daily(b, b.permnos, pd.Series(1.0, index=b.permnos))
    assert len(M) == len(b.dates) and M["date"].is_monotonic_increasing
    ok = M["n_stocks"] >= 2
    assert ok.any() and M.loc[ok, "rc_ew"].between(-1, 1).all()
    assert np.allclose(M.loc[ok, "rc_ew"], M.loc[ok, "rc_vw"])        # equal caps -> same average
    # stocks outside the block are simply not kept
    M2 = market_daily(b, np.r_[b.permnos, 99999999], None)
    assert np.allclose(M2["rc_ew"], M["rc_ew"], equal_nan=True) and M2["rc_vw"].isna().all()


def test_label_table():
    d = pd.to_datetime(["2020-01-02", "2020-01-31", "2020-02-03", "2020-02-28", "2020-01-15"])
    lab = label_table(d)
    assert list(lab["target_month"]) == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-29")]
    assert list(lab["label_start"]) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-02-03")]
    assert list(lab["label_end"]) == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")]
    assert list(lab["n_days"]) == [3, 2]


def test_build_model_inputs_script(tmp_path):
    feats = tmp_path / "features"
    (feats / "daily").mkdir(parents=True)
    for m in ("2019-12", "2020-01", "2020-02"):
        daily_block(synthetic_month(m), m).save(feats / "daily" / f"{m}.npz")
    for m in ("2019-12", "2020-01"):
        b = daily_block(synthetic_month(m), m)
        p, _ = toy_pairs(m, permnos=tuple(int(x) for x in b.permnos[:4]))
        p.to_parquet(feats / f"pairs_{m}.parquet")
        toy_chars(tuple(int(x) for x in b.permnos[:4])).to_parquet(feats / f"chars_{m}.parquet")
    for m in ("2019-11", "2019-12", "2020-01"):
        origin_universe(m, b.permnos[:4], np.arange(1., 5.)).to_parquet(feats / f"origin_universe_{m}.parquet")
    write_origin_feature_completion(feats, ["2019-12", "2020-01"], builder="synthetic_test_fixture")
    out = tmp_path / "model_inputs"
    subprocess.run([sys.executable, str(ROOT / "data/scripts/build_model_inputs.py"), "--features", str(feats),
                    "--out", str(out), "--start", "2019-12"], check=True, cwd=ROOT,
                   env={**os.environ, "PYTHONPATH": str(ROOT)})
    f = out / "features"
    cols = json.loads((f / "columns.json").read_text())
    assert tuple(cols["features"]) == CORRLIB_FEATURES
    df = pd.concat([pd.read_parquet(p) for p in sorted((f / "pairs").glob("year=*/part.parquet"))])
    assert set(pd.to_datetime(df["month"]).dt.strftime("%Y-%m")) == {"2019-12", "2020-01"} and len(df) == 12
    M = pd.read_parquet(f / "market_daily.parquet")
    lab = pd.read_parquet(f / "labels.parquet")
    assert pd.to_datetime(M["date"]).dt.strftime("%Y-%m").nunique() == 3      # origin + target months
    assert len(lab) == 3 and set(COLUMNS) >= {"permno_i", "permno_j"}


def test_complete_rows_drops_rows_with_a_missing_feature():
    pairs, _ = toy_pairs()
    pairs.loc[0, "RC_m"] = np.nan
    pairs.loc[2, "ExpRCneg_q"] = np.nan
    pairs.loc[3, "w_vw"] = np.nan                                       # not a feature: kept
    kept, n = complete_rows(pair_frame(pairs, toy_chars()))
    assert n == 2 and len(kept) == len(pairs) - 2
    assert np.isfinite(kept[list(MODEL_FEATURES)].to_numpy()).all()


def test_missing_beta_takes_the_cross_sectional_median():
    pairs, _ = toy_pairs()
    chars = toy_chars()
    chars.loc[0, "beta"] = np.nan                         # permno 10; others 0.833, 1.167, 1.5
    out = pair_frame(pairs, chars).set_index(["i", "j"])
    assert out.loc[(10, 20), "beta_i"] == pytest.approx(np.median([5 / 6, 7 / 6, 1.5]))
    assert out[[c for c in SPLIT_VARS if c != "same_sector"]].notna().all().all()

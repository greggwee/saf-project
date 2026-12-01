import numpy as np
import pandas as pd
import pytest

from saf.grid import POINTS_FULL_DAY, POINTS_HALF_DAY, RAW_COLUMNS, RAW_DTYPES, TZ, session_grid
from saf.taq_checks import (compare_mids, day_coverage, missing_nbbo_tables, points_per_day,
                            schema_diff, seam_moves)
from saf.teammate_grid import convert_month, map_permno, normalize_teammate

D1, D2 = pd.Timestamp("2012-06-14"), pd.Timestamp("2012-06-15")


def _sessions(*days, close="16:00:00"):
    return pd.DataFrame({"close": [d + pd.Timedelta(close) for d in days]},
                        index=pd.DatetimeIndex(days, name="date"))


def _segments():
    df = pd.DataFrame({"permno": [1, 2], "crsp_ticker": ["AAA", "BRK"],
                       "crsp_tradingsymbol": ["AAA", "BRKB"], "shareclass": [np.nan, "B"],
                       "valid_from": ["2010-01-01"] * 2, "valid_to": ["2015-12-31"] * 2,
                       "member_from": ["2010-01-01"] * 2, "member_to": ["2015-12-31"] * 2})
    for c in ["valid_from", "valid_to", "member_from", "member_to"]:
        df[c] = pd.to_datetime(df[c])
    return df


def _teammate(rows):
    """rows: (day, 'HH:MM' bucket end, ticker, sym_root, sym_suffix, bid, ask)."""
    t = pd.DataFrame(rows, columns=["day", "hm", "ticker", "sym_root", "sym_suffix", "bid", "ask"])
    ts = (t["day"] + pd.to_timedelta(t["hm"] + ":00")).dt.tz_localize(TZ)
    return pd.DataFrame({"timestamp": ts, "sym_root": t["sym_root"], "sym_suffix": t["sym_suffix"],
                         "quote_time": (ts - pd.Timedelta("1s")).dt.strftime("%H:%M:%S.%f"),
                         "bid": t["bid"], "ask": t["ask"], "ticker": t["ticker"],
                         "midprice": (t["bid"] + t["ask"]) / 2})


def _opens(days, mids):
    rows = []
    for d in days:
        for p, root, suf, mid in mids:
            g = (d + pd.Timedelta("09:30:00")).tz_localize(TZ)
            rows.append({"permno": p, "sym_root": root, "sym_suffix": suf, "map_source": "link",
                         "quote_time": g + pd.Timedelta("1s") if mid else pd.NaT,
                         "bid": mid - 0.01 if mid else np.nan, "ask": mid + 0.01 if mid else np.nan,
                         "date": d, "grid_time": g})
    o = pd.DataFrame(rows)
    o["permno"] = o["permno"].astype("Int64")
    return o


def test_session_grid_points():
    assert len(session_grid(D1, "16:00:00")) == POINTS_FULL_DAY
    assert len(session_grid(D1, "13:00:00")) == POINTS_HALF_DAY
    assert str(session_grid(D1, "16:00:00").tz) == TZ


def test_normalize_drops_empty_rows_and_parses_times():
    t = _teammate([(D1, "09:45", "AAA", "AAA", None, 10.0, 10.1)])
    t = pd.concat([t, pd.DataFrame([{c: None for c in t.columns}])], ignore_index=True)
    out, st = normalize_teammate(t)
    assert len(out) == 1 and st["empty_rows"] == 1
    assert out["sym_suffix"].iloc[0] == ""
    assert out["quote_time"].iloc[0] == pd.Timestamp("2012-06-14 09:44:59", tz=TZ)


def test_map_permno_symbol_then_ticker():
    t, _ = normalize_teammate(_teammate([
        (D1, "09:45", "AAA", "AAA", None, 10.0, 10.1),      # by TAQ symbol
        (D1, "09:45", "BRK.B", "XXX", None, 1.0, 1.1),      # symbol unknown -> teammate ticker rule
        (D1, "09:45", "ZZZ", "ZZZ", None, 1.0, 1.1),        # unmapped
    ]))
    symmap = pd.DataFrame({"date": [D1, D1], "permno": [1, 2], "sym_root": ["AAA", "BRK"],
                           "sym_suffix": ["", "B"], "map_source": ["link", "link"]})
    seg_map = pd.DataFrame({"date": [D1, D1], "permno": [1, 2], "nb_ticker": ["AAA", "BRK.B"]})
    m, st = map_permno(t, symmap, seg_map)
    assert dict(zip(m["ticker"], m["permno"])) == {"AAA": 1, "BRK.B": 2}
    assert (st["rows_by_symbol"], st["rows_by_ticker"], st["rows_unmapped"]) == (1, 1, 1)
    assert st["rows_unmapped_expected"] == 0
    assert st["tickers_unmapped"] == ["ZZZ"]


@pytest.fixture
def converted():
    rows = [(D1, "09:45", "AAA", "AAA", None, 10.0, 10.2),
            (D1, "10:00", "AAA", "AAA", None, 10.2, 10.1),       # invalid (ask < bid) -> carry 09:45
            (D1, "10:15", "AAA", "AAA", None, 10.4, 10.6),
            (D1, "09:45", "BRK.B", "BRK", "B", 100.0, 100.2)]
    opens = _opens([D1, D2], [(1, "AAA", "", 9.9), (2, "BRK", "B", None)])   # BRK: no open
    full, cov, st = convert_month("2012-06", _teammate(rows), opens, _segments(), _sessions(D1, D2))
    return full, cov, st


def test_convert_schema_and_grid(converted):
    full, cov, st = converted
    assert list(full.columns) == RAW_COLUMNS
    assert {c: str(t) for c, t in full.dtypes.items()} == {c: str(pd.Series(dtype=t).dtype)
                                                          for c, t in RAW_DTYPES.items()}
    assert st["sessions_missing"] == ["2012-06-15"]          # D2 absent from the teammate data -> dropped
    assert set(full["date"]) == {D1}
    assert len(full) == 2 * POINTS_FULL_DAY
    assert (full["map_source"] == "teammate").all()
    assert full.duplicated(["permno", "grid_time"]).sum() == 0


def test_convert_values(converted):
    full, cov, st = converted
    a = full[full["permno"] == 1].set_index(full.loc[full["permno"] == 1, "grid_time"].dt.strftime("%H:%M"))
    assert a.loc["09:30", "mid"] == pytest.approx(9.9)
    assert np.isnan(a.loc["09:30", "ret_15m"])
    assert a.loc["09:45", "mid"] == pytest.approx(10.1)
    assert a.loc["10:00", "mid"] == pytest.approx(10.1)       # invalid quote dropped, 09:45 carried
    assert a.loc["16:00", "mid"] == pytest.approx(10.5)       # carried to the close
    assert a.loc["09:45", "ret_15m"] == pytest.approx(np.log(10.1 / 9.9))
    assert st["invalid_quotes"] == 1
    b = full[full["permno"] == 2]
    assert b["mid"].iloc[0] != b["mid"].iloc[0]               # no open -> NaN at 09:30
    assert b["sym_root"].iloc[0] == "BRK" and b["sym_suffix"].iloc[0] == "B"
    assert cov[["permno_expected", "permno_with_mid"]].iloc[0].tolist() == [2, 2]


def test_checks_on_converted(converted):
    full, _, _ = converted
    p = points_per_day(full)
    assert (p["n_points"] == POINTS_FULL_DAY).all()
    assert p.set_index("permno").loc[2, "n_mid"] == POINTS_FULL_DAY - 1      # 26: no opening quote
    c = day_coverage(full)
    assert c["open"].iloc[0] == pytest.approx(0.5)
    assert schema_diff(full, full) == []
    after = full.assign(date=D2, grid_time=full["grid_time"] + pd.Timedelta(days=1))
    big, n = seam_moves(full, after, threshold=0.01)
    assert n == 1 and big["permno"].tolist() == [1]           # 10.5 close -> 9.9 open


def test_missing_nbbo_tables():
    tables = ["taqm_2012.complete_nbbo_20120614"]
    assert missing_nbbo_tables([D1, D2], tables) == ["2012-06-15"]


def test_compare_mids(converted):
    full, _, _ = converted
    other = full.copy()
    other.loc[3, "mid"] = other.loc[3, "mid"] + 0.5
    s, diff = compare_mids(full, other)
    assert s["rows_both"] == len(full) and s["different_mid"] == 1 and len(diff) == 1
    assert s["identical"] == len(full) - 1


def test_open_not_carried_without_teammate_rows():
    rows = [(D1, "09:45", "AAA", "AAA", None, 10.0, 10.2)]                 # nothing for BRK.B
    opens = _opens([D1], [(1, "AAA", "", 9.9), (2, "BRK", "B", 100.0)])
    full, cov, st = convert_month("2012-06", _teammate(rows), opens, _segments(), _sessions(D1))
    b = full[full["permno"] == 2]
    assert b["mid"].iloc[0] == pytest.approx(100.0)                       # real 09:30 open kept
    assert b["mid"].iloc[1:].isna().all()                                  # no fake flat day
    assert st["permno_days_no_teammate_rows"] == 1

import pandas as pd

from saf.links import ccm_gvkey_at, gics_sector_at, members_at


def test_links():
    seg = pd.DataFrame({"permno": [1, 2, 3], "member_from": pd.to_datetime(["2010-01-01"] * 3),
                        "member_to": pd.to_datetime(["2030-01-01", "2015-01-01", "2030-01-01"]),
                        "valid_from": pd.to_datetime(["2010-01-01"] * 3), "valid_to": pd.to_datetime(["2030-01-01"] * 3),
                        "crsp_tradingsymbol": ["A", "B", "GOOGL"]})
    assert members_at(seg, "2020-06-30").tolist() == [1]                 # 2 left, 3 excluded class
    ccm = pd.DataFrame({"gvkey": ["g1", "g1b", "g2"], "lpermno": [1.0, 1.0, 2.0], "linktype": ["LC", "LU", "LS"],
                        "linkprim": ["C", "P", "P"], "linkdt": pd.to_datetime(["2000-01-01"] * 3),
                        "linkenddt": [pd.NaT, pd.NaT, pd.NaT]})
    g = ccm_gvkey_at(ccm, [1, 2], "2020-06-30", fallback=pd.Series({2: "gfb"}))
    assert g.tolist() == ["g1b", "gfb"]                                  # P preferred; LS ignored
    h = pd.DataFrame({"gvkey": ["g1b", "g1b"], "indfrom": pd.to_datetime(["2000-01-01", "2018-09-28"]),
                      "indthru": [pd.Timestamp("2018-09-27"), pd.NaT], "gsector": ["45", "50"]})
    assert gics_sector_at(h, g, "2020-06-30").tolist() == [50, 0]
    assert gics_sector_at(h, g, "2015-06-30").tolist() == [45, 0]

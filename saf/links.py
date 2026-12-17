"""Point-in-time identifier links: S&P 500 members, CCM (PERMNO <-> GVKEY) and GICS sectors.

All dates are tz-naive session dates (America/New_York). Inputs are the pulls of
``data/scripts/pull_wrds.py`` (``crsp_ccmxpf_lnkhist``, ``comp_co_hgic``) and the identifier
segments of ``data/universe/`` (:func:`saf.universe.load_segments`).
"""
import numpy as np
import pandas as pd

from saf.universe import is_excluded

CCM_LINKTYPES = ("LU", "LC")
LINKPRIM_ORDER = {"P": 0, "C": 1, "J": 2, "N": 3}


def members_at(seg, date):
    """Sorted int64 array of PERMNOs that are S&P 500 members on ``date``.

    A PERMNO is a member when one of its segments has member_from <= date <= member_to and
    valid_from <= date <= valid_to and is not an excluded share class
    (:data:`saf.universe.EXCLUDED_TRADING_SYMBOLS`).
    """
    d = pd.Timestamp(date)
    m = ((seg["member_from"] <= d) & (seg["member_to"] >= d) & (seg["valid_from"] <= d)
         & (seg["valid_to"] >= d) & ~is_excluded(seg))
    return np.sort(seg.loc[m, "permno"].astype("int64").unique())


def ccm_gvkey_at(ccm, permnos, date, fallback=None):
    """GVKEY of each PERMNO on ``date`` from the CCM link history.

    Links with linktype LU/LC and linkdt <= date <= linkenddt (missing end = open) are kept;
    among several, linkprim P > C > J > N, then the latest linkdt. ``fallback``: optional Series
    permno -> gvkey used where CCM has no valid link (e.g. the segments' gvkey).
    Returns a Series indexed by permno (string gvkey, NA if none).
    """
    d = pd.Timestamp(date)
    c = ccm[ccm["linktype"].isin(CCM_LINKTYPES) & (ccm["linkdt"] <= d)
            & (ccm["linkenddt"].isna() | (ccm["linkenddt"] >= d)) & ccm["lpermno"].notna()]
    c = c.assign(permno=c["lpermno"].astype("int64"), _p=c["linkprim"].map(LINKPRIM_ORDER).fillna(9))
    c = c.sort_values(["permno", "_p", "linkdt"], ascending=[True, True, False]).drop_duplicates("permno")
    out = c.set_index("permno")["gvkey"].reindex(pd.Index(permnos, name="permno")).astype("string")
    if fallback is not None:
        out = out.fillna(fallback.reindex(out.index).astype("string"))
    return out


def gics_sector_at(hgic, gvkeys, date):
    """GICS sector (``gsector``, first two digits: 10 Energy ... 60 Real Estate) valid on ``date``.

    ``gvkeys``: Series indexed by permno (output of :func:`ccm_gvkey_at`). A record is valid when
    indfrom <= date <= indthru (missing indthru = current). Returns an int8 Series indexed like
    ``gvkeys`` with 0 when unknown (0 is never a GICS sector).
    """
    d = pd.Timestamp(date)
    h = hgic[(hgic["indfrom"] <= d) & (hgic["indthru"].isna() | (hgic["indthru"] >= d))]
    h = h.sort_values("indfrom").drop_duplicates("gvkey", keep="last").set_index("gvkey")["gsector"]
    sec = pd.to_numeric(gvkeys.map(h), errors="coerce").fillna(0)
    return sec.astype("int8")

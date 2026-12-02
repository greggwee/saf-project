"""Canonical names shared with corrforecast (features/names.py) and constants.

corrlib does not import corrforecast. These tuples are copied from
`corrforecast.features.names` and a test checks they still agree.
"""
from __future__ import annotations

HAR_HORIZONS = ("d", "w", "m")
EXP_HORIZONS = ("d", "w", "m", "q")

RC = tuple(f"RC_{h}" for h in HAR_HORIZONS)
RC_NEG = tuple(f"RC_{h}_neg" for h in HAR_HORIZONS)
FRC = tuple(f"FRC_{h}" for h in HAR_HORIZONS)
EXP_RC = tuple(f"ExpRC_{h}" for h in EXP_HORIZONS)
EXP_RC_NEG = tuple(f"ExpRC_{h}_neg" for h in EXP_HORIZONS)
EXP_SC_RC = tuple(f"ExpScRC_{h}" for h in EXP_HORIZONS)
EXP_SC_RC_NEG = tuple(f"ExpScRC_{h}_neg" for h in EXP_HORIZONS)

#: BLT's 25 features, in corrforecast's order.
ALL_FEATURES: tuple[str, ...] = RC + RC_NEG + FRC + EXP_RC + EXP_RC_NEG + EXP_SC_RC + EXP_SC_RC_NEG
#: HAR benchmark columns (`names.FEATURE_SETS["har"]`).
HAR_COLS: tuple[str, ...] = RC
TARGET = "target"

#: Daily HMM input columns of `market_daily.parquet`.
MARKET_DAILY_COLS = ("rc_ew", "rc_vw", "rc_disp", "rv_ew")
#: The HMM input: rc_ew = the daily average pair correlation ρ̄_d (rises with market stress).
SORT_COL = "rc_ew"

#: Raw Z columns written by corrforecast (features_spec §3.2), besides `same_sector`, `cap_i/j`.
SPLIT_CHARACTERISTICS = ("beta", "size", "bm", "rev", "mom")

#: Clip applied to every pair prediction before assembly.
CLIP = 0.999

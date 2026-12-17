"""Method constants of saf.risk (docs/risk/SPEC.md): defined once here and imported elsewhere."""
from __future__ import annotations

import math

DAYS_PER_MONTH = 21
DAYS_PER_YEAR = 252
MONTHS_PER_YEAR = 12

VOL_TARGET_ANNUAL = 0.10
VOL_TARGET_MONTHLY = VOL_TARGET_ANNUAL / math.sqrt(MONTHS_PER_YEAR)  # ~2.89%
VOL_TARGET_DAILY = VOL_TARGET_MONTHLY / math.sqrt(DAYS_PER_MONTH)  # ~0.63%

DEFAULT_LEVERAGE = 4.0  # DECISIONS 1 (open: 4x or 6x)
DEFAULT_TC = 2e-4  # 2 bp per unit of notional traded, DECISIONS 9
DEFAULT_RISK_AVERSION = 1.0

ERROR_PHI = 0.9  # AR(1) persistence of the idiosyncratic signal error, DECISIONS 2
IC_CLIP = 0.99  # DECISIONS 5

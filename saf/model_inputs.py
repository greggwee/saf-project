"""Model inputs for :mod:`saf.corrlib` (``docs/corrlib/SPEC.md`` v3, "Inputs and notation").

Turns the feature panel written by ``data/scripts/build_features.py`` into the files corrlib's
loader (``saf.corrlib.from_corrforecast``) reads, so the model stage runs on the team's features without
rebuilding them:

    features/pairs/year=<Y>/part.parquet  one row per (origin month t, pair i < j): month (month-end
                                          of t), i, j (PERMNOs), the 25 features under corrlib's
                                          names, target = RC_m of t + 1, split variables Z, caps
    features/columns.json                 column manifest
    features/market_daily.parquet         daily HMM input: date, rc_ew, rc_vw, rc_disp, rv_ew
    features/labels.parquet               label interval per target month (first / last session)

corrlib builds the rolling 48/12/6-month windows itself from these files (``forecasts/splits.json``
is optional), so window logic lives in one place.

Units: correlations in [-1, 1]; caps are market equity in $ thousands (``mcap``); rv_ew is the mean
log of the annualised daily realized variance. Dates are NYSE session dates (America/New_York,
tz-naive).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from saf.characteristics import rank_map
from saf.grid import nyse_sessions, session_grid
from saf.pairs import FEATURES, TARGET
from saf.realized import ANNUALIZATION

# saf.pairs name -> corrlib name (corrlib.names / corrforecast.features.names): the negative
# semicorrelation suffix moves to the end ("RCneg_d" -> "RC_d_neg").
FEATURE_NAMES = {f: (f.replace("neg_", "_") + "_neg" if "neg_" in f else f) for f in FEATURES}

# corrlib's order (BLT Table 2): RC, RC_neg, FRC, ExpRC, ExpRC_neg, ExpScRC, ExpScRC_neg.
_H3, _H4 = ("d", "w", "m"), ("d", "w", "m", "q")
MODEL_FEATURES = tuple(
    [f"RC_{h}" for h in _H3] + [f"RC_{h}_neg" for h in _H3] + [f"FRC_{h}" for h in _H3]
    + [f"ExpRC_{h}" for h in _H4] + [f"ExpRC_{h}_neg" for h in _H4]
    + [f"ExpScRC_{h}" for h in _H4] + [f"ExpScRC_{h}_neg" for h in _H4])
MODEL_TARGET = "target"

# Split-variable characteristics: corrlib name -> chars_YYYY-MM.parquet column (beta raw, the others
# rank-mapped to [-1, 1] as in the FRC loading matrix).
Z_CHARACTERISTICS = {"beta": "beta", "size": "size_rank", "bm": "bm_rank", "rev": "rev_rank",
                     "mom": "mom_rank"}
SPLIT_VARS = (["same_sector", "sector_i", "sector_j", "cap_i", "cap_j", "cap_rank_i", "cap_rank_j"]
              + [f"{c}_{s}" for c in Z_CHARACTERISTICS for s in ("i", "j")])
WEIGHTS = ["cap_i", "cap_j"]
MARKET_DAILY = ["rc_ew", "rc_vw", "rc_disp", "rv_ew"]
FIRST_ORIGIN_MONTH = "2009-12"    # first target month 2010-01: 500-session burn-in from 2008-01
ORIGIN_COVERAGE_CONTRACT = "origin-universe-v1"


def columns_manifest():
    """The ``columns.json`` dict corrlib reads (features, target, split variables, weights)."""
    return {"schema_version": 2, "features": list(MODEL_FEATURES), "target": MODEL_TARGET,
            "split_vars": SPLIT_VARS, "weights": WEIGHTS, "market_daily": MARKET_DAILY,
            "labels": "labels.parquet", "source": "saf.model_inputs from data/features/",
            "coverage_contract": ORIGIN_COVERAGE_CONTRACT,
            "target_policy": "nullable_not_used_for_origin_row_selection",
            "origin_universe": "origin_universe.parquet",
            "pair_eligibility": "pair_eligibility/",
            "label_interval_source": "nyse_exchange_calendar",
            "market_universe_policy": "previous_month_independent_membership"}


def origin_universe(month, permnos, mcap):
    """Independent origin membership/caps, never inferred from pair features or future labels.

    ``permnos`` are the point-in-time members at the last planned NYSE session of ``month``;
    ``mcap`` is the same-order origin market equity in $ thousands, nullable. Preserve members
    without price history/capitalization. The contract records row-selection provenance, not a
    certification of accounting publication lags or the underlying source data.
    """
    month = pd.Period(month, freq="M")
    ids = np.asarray(permnos, dtype=np.int64)
    cap = np.asarray(mcap, dtype=np.float64)
    if ids.ndim != 1 or cap.shape != ids.shape or len(np.unique(ids)) != len(ids):
        raise ValueError("Origin membership needs unique PERMNOs and same-order market caps.")
    return pd.DataFrame({"month": month.to_timestamp(how="end").normalize(),
                         "asof_date": nyse_sessions(str(month)).index[-1],
                         "permno": ids, "mcap": cap, "origin_member": True,
                         "coverage_contract": ORIGIN_COVERAGE_CONTRACT}).sort_values("permno").reset_index(drop=True)


def validate_origin_universe(universe, month, pairs=None):
    """Fail closed on legacy/pair-derived universes or incomplete origin pair coverage.

    Validate one origin snapshot and, when given ``pairs``, require exactly its full unordered
    pair set. This detects target-filtered legacy feature files; future labels are not inspected.
    Returns a sorted copy. The source snapshot must be rebuilt from independent membership.
    """
    required = {"month", "asof_date", "permno", "mcap", "origin_member", "coverage_contract"}
    if universe is None or not required.issubset(universe.columns):
        raise ValueError(f"{month}: missing independent origin universe; rebuild features with the origin-safe builder.")
    u = universe.copy().sort_values("permno").reset_index(drop=True)
    expected = origin_universe(month, u.permno, u.mcap)
    if (u.empty or u.permno.duplicated().any()
            or not u.coverage_contract.eq(ORIGIN_COVERAGE_CONTRACT).all()
            or not u.origin_member.eq(True).all()
            or not pd.to_datetime(u.month).eq(expected.month).all()
            or not pd.to_datetime(u.asof_date).eq(expected.asof_date).all()):
        raise ValueError(f"{month}: invalid independent origin universe provenance.")
    if pairs is not None:
        ids = u.permno.to_numpy(np.int64)
        i, j = np.triu_indices(len(ids), 1)
        expected_pairs = pd.MultiIndex.from_arrays([ids[i], ids[j]])
        actual = pd.MultiIndex.from_frame(pairs[["permno_i", "permno_j"]])
        if (len(actual) != len(expected_pairs) or actual.has_duplicates
                or len(actual.difference(expected_pairs)) or len(expected_pairs.difference(actual))):
            raise ValueError(f"{month}: pair rows are not all origin-member pairs; rebuild target-filtered features.")
        if not pd.to_datetime(pairs.month).dt.to_period("M").eq(pd.Period(month, freq="M")).all():
            raise ValueError(f"{month}: pair rows contain another origin month.")
        cap = u.set_index("permno").mcap
        for side in ("i", "j"):
            if not np.allclose(pairs[f"mcap_{side}"], pairs[f"permno_{side}"].map(cap),
                               rtol=0, atol=0, equal_nan=True):
                raise ValueError(f"{month}: pair capitalization differs from the independent origin snapshot.")
    return u


def validate_origin_chars(chars, universe, month):
    """Require characteristics/caps for the full independently declared origin membership.

    Nullable origin values are allowed and eligibility handles them later. Pair-derived or
    target-filtered characteristic subsets cannot silently define stock ranks or HMM weights.
    """
    if chars is None or not {"permno", "mcap"}.issubset(chars.columns):
        raise ValueError(f"{month}: full origin characteristics are required; rebuild features.")
    c = chars.sort_values("permno").reset_index(drop=True)
    if (c.permno.duplicated().any() or not np.array_equal(c.permno.to_numpy(), universe.permno.to_numpy())
            or not np.allclose(c.mcap, universe.mcap, rtol=0, atol=0, equal_nan=True)):
        raise ValueError(f"{month}: characteristics/caps disagree with independent origin membership.")
    return c


def file_sha256(path):
    """Streaming source-file identity for local rebuild/coverage manifests."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def origin_feature_code_identity():
    """Fingerprint local row/feature/calendar producer code and its thin entry points."""
    package = Path(__file__).resolve().parent
    root = package.parent
    files = [package / f"{name}.py" for name in
             ("grid", "pairs", "realized", "model_inputs", "characteristics", "factor", "links", "universe", "origin_rebuild")]
    files += [root / "data/scripts" / f"{name}.py" for name in
              ("build_features", "rebuild_origin_features", "build_model_inputs")]
    return {str(path.relative_to(root)): file_sha256(path) for path in files}


def write_origin_feature_completion(features_dir, months, *, builder):
    """Complete an origin-feature build last, fingerprinting every pair/char/universe output.

    A partial directory has no completion marker and cannot be turned into model inputs. This
    marker attests to the row contract and output identity, not source-publication causality.
    """
    root = Path(features_dir)
    months = pd.PeriodIndex(months, freq="M").unique().sort_values()
    snapshots = sorted(set(months.astype(str)) | {str(months[0] - 1)})
    files = [root / f"origin_universe_{month}.parquet" for month in snapshots]
    files += [root / f"{kind}_{month}.parquet" for month in months for kind in ("pairs", "chars")]
    value = {"coverage_contract": ORIGIN_COVERAGE_CONTRACT, "build_status": "complete",
             "builder": builder, "origin_months": list(months.astype(str)),
             "target_used_for_row_selection": False,
             "output_file_sha256": {p.name: file_sha256(p) for p in files},
             "code_file_sha256": origin_feature_code_identity(),
             "scope": "origin row selection only; source publication lags and old forecasts are not certified"}
    (root / "origin_features_complete.json").write_text(json.dumps(value, indent=2))
    return value


def validate_origin_feature_completion(features_dir, months):
    """Reject legacy, incomplete or changed feature builds before loading model inputs."""
    root = Path(features_dir)
    marker = root / "origin_features_complete.json"
    if not marker.exists():
        raise ValueError("Missing completed origin-feature manifest; rebuild legacy/partial features first.")
    metadata = json.loads(marker.read_text())
    months = pd.PeriodIndex(months, freq="M").unique().sort_values()
    if (metadata.get("coverage_contract") != ORIGIN_COVERAGE_CONTRACT
            or metadata.get("build_status") != "complete"
            or metadata.get("target_used_for_row_selection") is not False
            or not set(months.astype(str)).issubset(metadata.get("origin_months", []))):
        raise ValueError("Feature completion manifest does not cover the requested origin-safe months.")
    expected = metadata.get("output_file_sha256", {})
    snapshots = sorted(set(months.astype(str)) | {str(months[0] - 1)})
    files = [root / f"origin_universe_{month}.parquet" for month in snapshots]
    files += [root / f"{kind}_{month}.parquet" for month in months for kind in ("pairs", "chars")]
    for path in files:
        if not path.exists() or expected.get(path.name) != file_sha256(path):
            raise ValueError(f"Completed origin-feature hash missing/mismatched: {path.name}; rebuild into a new directory.")
    if metadata.get("code_file_sha256") != origin_feature_code_identity():
        raise ValueError("Origin-feature producer code changed after completion; rebuild into a new directory.")
    return metadata


def stock_split_vars(chars):
    """Per-stock split variables of one month, indexed by permno.

    ``chars``: rows of ``chars_YYYY-MM.parquet`` (permno, mcap, beta, size_rank, ...), the month's
    S&P 500 members. Returns columns cap_rank (rank-mapped mcap, [-1, 1]) and one column per
    :data:`Z_CHARACTERISTICS` key. Missing values take the cross-sectional median, as in the FRC
    loading matrix (:func:`saf.characteristics.loadings`): raw beta is missing for stocks without
    enough return history, and the rank-mapped columns already map missing values to 0.
    """
    c = chars.set_index("permno")
    out = pd.DataFrame({"cap_rank": rank_map(c["mcap"])}, index=c.index)
    for name, col in Z_CHARACTERISTICS.items():
        out[name] = c[col].fillna(c[col].median()) if col in c else np.nan
    out.index = out.index.astype(np.int64)
    return out


def pair_frame(pairs, chars=None):
    """corrlib rows of one origin month from a ``pairs_YYYY-MM.parquet`` table.

    ``pairs``: :data:`saf.pairs.COLUMNS` rows (month = first day of t, permno_i < permno_j).
    ``chars``: the month's ``chars_YYYY-MM.parquet`` (optional; without it the characteristic split
    variables are NaN and cap_rank is ranked over the stocks present in ``pairs``).
    Returns a DataFrame with month (month-end Timestamp of t), i, j, :data:`MODEL_FEATURES`,
    target, sector_i/j, same_sector, cap_i/j, cap_rank_i/j and the characteristic pairs.
    """
    p = pairs.copy()
    swap = p["permno_i"].to_numpy() > p["permno_j"].to_numpy()
    if swap.any():                       # keep i < j with every _i/_j column swapped alongside
        for a, b in (("permno_i", "permno_j"), ("sector_i", "sector_j"), ("mcap_i", "mcap_j")):
            p.loc[swap, [a, b]] = p.loc[swap, [b, a]].to_numpy()
    month = pd.to_datetime(p["month"]).dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    out = pd.DataFrame({"month": month.to_numpy(), "i": p["permno_i"].to_numpy(np.int64),
                        "j": p["permno_j"].to_numpy(np.int64)})
    for f in MODEL_FEATURES:
        out[f] = p[{v: k for k, v in FEATURE_NAMES.items()}[f]].to_numpy(np.float32)
    out[MODEL_TARGET] = p[TARGET].to_numpy(np.float32)
    si, sj = p["sector_i"].to_numpy(np.int16), p["sector_j"].to_numpy(np.int16)
    out["sector_i"], out["sector_j"] = si, sj
    out["same_sector"] = (si == sj) & (si != 0)
    out["cap_i"], out["cap_j"] = p["mcap_i"].to_numpy(np.float64), p["mcap_j"].to_numpy(np.float64)
    if chars is None:
        caps = pd.concat([p.set_index("permno_i")["mcap_i"], p.set_index("permno_j")["mcap_j"]])
        chars = pd.DataFrame({"permno": caps.index, "mcap": caps.to_numpy()}).drop_duplicates("permno")
    z = stock_split_vars(chars)
    for s, col in (("i", out["i"]), ("j", out["j"])):
        zs = z.reindex(col.to_numpy())
        for c in ["cap_rank", *Z_CHARACTERISTICS]:
            out[f"{c}_{s}"] = zs[c].to_numpy(np.float32)
    return out


def feature_frame(pairs):
    """corrlib rows of one month's features only: month (month-end Timestamp of t), i, j and
    :data:`MODEL_FEATURES` from a table with saf.pairs names (e.g. the denoised features of
    ``saf.denoise.denoised_features``). Pairs are ordered i < j. Missing values stay NaN."""
    pi, pj = pairs["permno_i"].to_numpy(np.int64), pairs["permno_j"].to_numpy(np.int64)
    month = pd.to_datetime(pairs["month"]).dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    out = pd.DataFrame({"month": month.to_numpy(), "i": np.minimum(pi, pj), "j": np.maximum(pi, pj)})
    for f in MODEL_FEATURES:
        out[f] = pairs[{v: k for k, v in FEATURE_NAMES.items()}[f]].to_numpy(np.float32)
    return out


def complete_rows(df):
    """Keep the rows of a :func:`pair_frame` table whose 25 features are all finite.

    corrlib requires a complete X. Features are NaN when a pair has too few common kept days at a
    horizon (``saf.realized.MIN_DAYS``) or no history at all (new listings): about 0.2% of the
    historical rows. This eligibility screen uses origin features only: a missing future target
    never removes a row. Returns (kept rows, number of rows dropped). The model-input builder
    additionally screens required split variables/caps using :func:`pair_eligibility`.
    """
    ok = np.isfinite(df[list(MODEL_FEATURES)].to_numpy(np.float64)).all(axis=1)
    return df[ok].reset_index(drop=True), int((~ok).sum())


def pair_eligibility(df):
    """Origin-only model eligibility and reasons for every pair, including excluded pairs.

    Require finite model features/split variables and positive origin capitalization. Never
    inspect ``target``; label availability is reported separately by the builder. This does not
    invent model forecasts for new listings with insufficient past observations.
    """
    out = df[["month", "i", "j"]].copy()
    feature_ok = np.isfinite(df[list(MODEL_FEATURES)].to_numpy(np.float64)).all(axis=1)
    split_ok = np.isfinite(df[SPLIT_VARS].to_numpy(np.float64)).all(axis=1)
    caps_ok = np.isfinite(df[WEIGHTS].to_numpy(np.float64)).all(axis=1) & (df[WEIGHTS] > 0).all(axis=1).to_numpy()
    out["feature_eligible"] = feature_ok & split_ok & caps_ok
    reason = np.full(len(df), "", dtype=object)
    for ok, message in ((feature_ok, "missing_origin_features"), (split_ok, "missing_origin_split_variables"),
                        (caps_ok, "missing_or_nonpositive_origin_caps")):
        reason = np.where(ok, reason, np.where(reason == "", message, reason + ";" + message))
    out["feature_eligibility_reason"] = np.where(out.feature_eligible, "eligible", reason)
    return out


def universe_eligibility(universe, eligibility):
    """Preserve full independent membership and add origin-only pair coverage per stock.

    ``feature_eligible`` means at least one model-eligible pair, not a complete forecast matrix.
    Counts/reasons remain explicit for stocks without adequate origin history or caps.
    """
    out = universe.copy()
    n = len(out)
    good = eligibility.loc[eligibility.feature_eligible]
    counts = pd.concat([good.i, good.j]).value_counts()
    out["n_origin_pairs"] = n - 1
    out["n_feature_eligible_pairs"] = out.permno.map(counts).fillna(0).astype(np.int64)
    out["feature_eligible"] = out.n_feature_eligible_pairs > 0
    out["feature_eligibility_reason"] = np.where(out.feature_eligible, "eligible_pairs_available",
                                               "no_complete_origin_pairs" if n > 1 else "no_origin_pairs")
    return out


def market_day(R, kept, caps=None):
    """Daily HMM inputs of one session from its returns.

    ``R`` (n, N) log returns of the day (overnight + 15-min, 0 where missing), ``kept`` (N,) bool,
    ``caps`` (N,) previous month-end market caps (optional). The daily correlation matrix is that
    of RCov_d = 252 R'R over the kept stocks with positive variance. Returns a dict with rc_ew (mean
    off-diagonal correlation), rc_vw (weights cap_i cap_j), rc_disp (cross-sectional standard
    deviation of the off-diagonal correlations), rv_ew (mean log RV_d) and n_stocks.
    """
    R = np.asarray(R, dtype=np.float64)
    rv = ANNUALIZATION * (R ** 2).sum(axis=0)
    ok = np.asarray(kept, bool) & (rv > 0)
    res = {"rc_ew": np.nan, "rc_vw": np.nan, "rc_disp": np.nan, "rv_ew": np.nan, "n_stocks": int(ok.sum())}
    if ok.sum() < 2:
        return res
    Rk = R[:, ok]
    S = ANNUALIZATION * (Rk.T @ Rk)
    d = np.sqrt(np.diag(S))
    C = np.clip(S / np.outer(d, d), -1.0, 1.0)
    iu = np.triu_indices(len(d), 1)
    rc = C[iu]
    res.update(rc_ew=float(rc.mean()), rc_disp=float(rc.std(ddof=0)), rv_ew=float(np.log(rv[ok]).mean()))
    if caps is not None:
        c = np.asarray(caps, dtype=np.float64)[ok]
        w = (c[:, None] * c[None, :])[iu]
        good = np.isfinite(w) & (w > 0)
        if good.any():
            res["rc_vw"] = float(np.average(rc[good], weights=w[good]))
    return res


def market_daily(block, permnos, caps=None):
    """Rows of ``market_daily.parquet`` for the sessions of one :class:`saf.realized.DailyBlock`.

    ``permnos``: the universe used every day of the month (the S&P 500 members); stocks missing
    from the block are not kept. ``caps``: pd.Series of market caps indexed by permno (previous
    month end), optional. Returns a DataFrame with date, :data:`MARKET_DAILY` and n_stocks.
    """
    permnos = np.asarray(permnos, dtype=np.int64)
    src = np.searchsorted(block.permnos, permnos).clip(max=max(len(block.permnos) - 1, 0))
    has = block.permnos[src] == permnos if len(block.permnos) else np.zeros(len(permnos), bool)
    cv = None if caps is None else caps.reindex(permnos[has]).to_numpy(np.float64)
    rows = []
    for d, date in enumerate(block.dates):
        R = block.R[block.ptr[d]:block.ptr[d + 1]][:, src[has]]
        rows.append({"date": pd.Timestamp(date).normalize(),
                     **market_day(R, block.kept[d, src[has]], cv)})
    return pd.DataFrame(rows, columns=["date", *MARKET_DAILY, "n_stocks"])


def label_table(dates):
    """``labels.parquet``: one row per calendar month of ``dates`` (sessions) with target_month
    (month-end Timestamp), label_start / label_end (first / last session) and n_days."""
    d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize().sort_values().unique()
    g = pd.Series(d, index=d.to_period("M")).groupby(level=0).agg(["min", "max", "size"])
    g.columns = ["label_start", "label_end", "n_days"]
    out = g.reset_index(names="target_month")
    out["target_month"] = out["target_month"].dt.to_timestamp(how="end").dt.normalize()
    out["n_days"] = out["n_days"].astype(np.int16)
    return out


def calendar_label_table(target_months):
    """Planned NYSE label intervals even when a target month has no observed future data.

    Months are calendar labels, not an assertion that future returns exist. Purging can use these
    intervals before outcomes are known; finite-label masks remain a separate training/score rule.
    """
    months = pd.PeriodIndex(target_months, freq="M").unique().sort_values()
    rows = []
    for month in months:
        dates = nyse_sessions(str(month)).index
        if dates.empty:
            raise ValueError(f"No planned NYSE sessions for target month {month}.")
        rows.append({"target_month": month.to_timestamp(how="end").normalize(),
                     "label_start": dates[0], "label_end": dates[-1], "n_days": len(dates)})
    return pd.DataFrame(rows, columns=["target_month", "label_start", "label_end", "n_days"])


def validate_daily_block(block, month):
    """Reject a truncated/misdated cache while allowing arbitrary stock-level kept-day gaps.

    A full calendar/return-grid container is distinct from observing every stock every day. The
    latter is not required and never defines origin membership or forecast eligibility from the
    future. This validates container structure, not completeness of market data or target labels.
    """
    sessions = nyse_sessions(str(month))
    dates = pd.DatetimeIndex(block.dates)
    expected_counts = np.array([len(session_grid(d, c)) for d, c in sessions.close.items()])
    n_stocks = len(block.permnos)
    if (not dates.equals(sessions.index) or block.ptr.shape != (len(sessions) + 1,)
            or block.ptr[0] != 0 or not np.array_equal(np.diff(block.ptr), expected_counts)
            or block.R.shape != (int(expected_counts.sum()), n_stocks)
            or block.kept.shape != (len(sessions), n_stocks)
            or not np.issubdtype(block.kept.dtype, np.bool_)
            or not np.issubdtype(block.permnos.dtype, np.integer)
            or not np.issubdtype(block.ptr.dtype, np.integer)
            or len(np.unique(block.permnos)) != n_stocks
            or np.any(np.diff(block.permnos) <= 0) or not np.isfinite(block.R).all()):
        raise ValueError(f"{month}: daily block does not match its full planned NYSE calendar/return-grid container.")
    return block


def write_manifest(features_dir):
    """Write ``columns.json`` into ``features_dir``."""
    (features_dir / "columns.json").write_text(json.dumps(columns_manifest(), indent=1))

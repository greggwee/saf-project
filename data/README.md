# data/

One folder per data source. Pulled data is **gitignored** (WRDS and Databento licences: do not share
outside the team); only `scripts/` and `universe/` are committed. Every script defaults to these
folders, so run them from the repo root without path arguments (after `pip install -r requirements-dev.txt`).

| Folder | Contents | Produced by | Committed |
|---|---|---|---|
| `scripts/` | thin CLIs that build every folder below | - | yes |
| `universe/` | `sp500_pit_identifiers_segments.csv`: PERMNO x period of S&P 500 membership with stable ticker/CUSIP | `scripts/build_sp500_pit_ids.py` | yes |
| `crsp/` | `crsp_*.parquet`: S&P 500 list, security info, CCM links, daily (`dsf_v2`, by year) and monthly (`msf_v2`, by year) stock files, delistings, S&P 500 index | `scripts/pull_wrds.py` | no |
| `compustat/` | `comp_*.parquet`: `funda`, `fundq`, GICS history (`co_hgic`) | `scripts/pull_wrds.py` | no |
| `ff/` | `ff_factors_daily.parquet`, `ff_factors_monthly.parquet` | `scripts/pull_wrds.py` | no |
| `fred/` | `gnp_deflator.csv` (GNPDEF, quarterly) for `oscore` | `scripts/pull_wrds.py` | no |
| `taq/` | `wrds_15min/`: TAQ NBBO midquotes on the 15-min grid, one parquet per month, same schema 2008-2026 (2008-2017 converted from the teammate's grid, `map_source = "teammate"`; reports `CONVERT_REPORT.md`, `CONVERT_REPORT_CHECKS.md`); `wrds_opens/`: 09:30 opens only, 2008-2017; `databento_mid15m/`: Databento alternative, one parquet per PERMNO | `scripts/data_getter.py` (`modal_app.py` on Modal), `scripts/convert_teammate.py` + `scripts/check_teammate_conversion.py`, `scripts/fetch_sp500_pit_15m.py` | no |
| `features/` | `daily/YYYY-MM.npz` (daily returns + kept mask, internal), `chars_YYYY-MM.parquet` (stock-month characteristics), `pairs_YYYY-MM.parquet` (pair-month features, target, weights), `folds.csv`, `build_log.csv`, `BUILD_REPORT.md` | `scripts/build_features.py`, `scripts/check_features.py` | no |
| `meta/` | `manifest.csv` (exact SQL, rows, time per file), `_schemas.txt`, `README.md` (pull summary), `CHECKS.md` + `checks_monthly.csv` | `scripts/pull_wrds.py` | no |

## Rebuild

```bash
python data/scripts/pull_wrds.py --wrds-user USER                 # CRSP, Compustat, FF, FRED + checks (~2 min)
python data/scripts/pull_wrds.py --checks-only                    # re-run the checks, no WRDS needed
python data/scripts/data_getter.py --start 2008-01 --end 2026-06 --wrds-user USER   # TAQ 15-min grid
modal run data/scripts/modal_app.py --start 2008-01 --end 2026-06                    # same, on Modal

# 2008-2017 from the teammate's grid (2008_2017.parquet, starts 09:45): 09:30 opens, then convert
modal run data/scripts/modal_app.py --opens --spawn --start 2008-01 --end 2017-12    # -> volume /data_wrds_opens
modal volume get taq-15m /data_wrds_opens data/taq/ && mv data/taq/data_wrds_opens data/taq/wrds_opens
python data/scripts/convert_teammate.py --in path/to/2008_2017.parquet              # ~10 min -> data/taq/wrds_15min/
python data/scripts/check_teammate_conversion.py                                    # -> CONVERT_REPORT_CHECKS.md

# overnight returns over the whole 2008-2026 panel -> data/taq/wrds_15min/with_overnight/ (~2 min, no WRDS)
# split days masked with data/crsp/crsp_dsf_v2_*.parquet (from pull_wrds.py)
# drop the excluded share-class tickers (saf.universe.EXCLUDED_TRADING_SYMBOLS) from 2018+ files pulled
# before the rule existed; new pulls and convert_teammate.py already skip them. Then rerun --overnight-only.
python data/scripts/apply_exclusions.py --start 2018-01 --end 2026-06
python data/scripts/data_getter.py --overnight-only
```

Credentials come from `WRDS_PASSWORD` or `~/.pgpass` (never a prompt); Databento from
`DATABENTO_API_KEY` or `data/scripts/.env` (gitignored).

## Feature panel (pair-month)

```bash
python data/scripts/adjust_overnight.py          # overnight over 2008-2026 + CRSP split/dividend adjustment
                                                 # -> taq/wrds_15min/adjusted/ (~8 min)
python data/scripts/build_features.py --start 2019-01 --end 2019-12   # pilot year (~1 min)
python data/scripts/build_features.py            # 2008-01 -> 2026-05 (~6 min + ~6 min daily blocks once)
python data/scripts/check_features.py            # -> features/BUILD_REPORT.md
```

`pairs_YYYY-MM.parquet` holds one row per pair i < j of the S&P 500 members at the last session of
month t with a target: the 25 raw features (RC, RCneg, FRC for d/w/m; ExpRC, ExpRCneg, ExpScRC,
ExpScRCneg for d/w/m/q), `target_RC_next` (RC_m of month t+1), `w_vw`, `mcap_i/j` (ME at tau,
$ thousands), `hist_days_min` (kept sessions in the 500-session window, min over the pair) and
`n_days_month`. Features are stored raw; standardise per fold with `saf.folds.standardize`.


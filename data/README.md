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
| `model_inputs/` | `features/pairs/year=Y/part.parquet` (pair rows under corrlib's names + split variables), `features/columns.json`, `features/market_daily.parquet` (daily HMM input), `features/labels.parquet` | `scripts/build_model_inputs.py` | no |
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

## Model inputs (corrlib)

```bash
python data/scripts/build_model_inputs.py        # features/ -> model_inputs/ (origin months 2009-12 onward)
```

Reads only `features/` (no TAQ, no WRDS), so it runs on the features shared on the team Drive. It
renames the 25 features to corrlib's names (`RCneg_d` -> `RC_d_neg`, `ExpScRCneg_q` -> `ExpScRC_q_neg`),
sets `month` to the origin month-end and `target` = `target_RC_next`, and adds corrlib's split
variables: `sector_i/j`, `same_sector` (same known GICS sector), `cap_i/j` (`mcap`), `cap_rank_i/j`
(rank-mapped `mcap`) and `beta` (raw), `size`, `bm`, `rev`, `mom` (rank-mapped, from
`chars_YYYY-MM.parquet`) for both stocks. `market_daily.parquet` holds, per session, the mean (`rc_ew`,
the HMM input), cap-weighted mean (`rc_vw`, previous month-end caps) and dispersion (`rc_disp`) of the
off-diagonal daily realized correlations of the month's S&P 500 members, and the mean log daily RV
(`rv_ew`). `labels.parquet` gives the first and last session of every target month. corrlib builds its
48/12/6-month windows from these files (`saf.model_inputs`, `docs/corrlib/SPEC.md`).

### Candidate HMM inputs (regime features)

```bash
python data/scripts/build_regime_features.py     # features/ (+ ff/) -> model_inputs/features/regime_daily.parquet
```

Daily series beyond `rc_ew` for the regime HMM (`saf.regime_features`), all causal: PCA spectrum of
the correlation matrix over the last 21 sessions of stacked 15-min returns (`pc1_share`,
`pc2_5_share`, `eff_rank`, `n_factors`), mean daily-return correlation over 63 sessions before and
after regressing on the Fama-French factors (`rho_63`, `rho_res_63`), and market / style factor
series from `ff/factors_daily` (`mkt_vol_21`, `mkt_ret_21`, `mkt_dd_252`, `style_vol_21`,
`fcorr_mkt_hml_63`). The pull has mktrf, smb, hml, umd; RMW and CMA (FF5) are used once added to the
pull. `dvix_5` and `dvix_21` are the 5- and 21-session log changes of the VIX (the level is not
used); download the public FRED series first with `python data/scripts/pull_fred_vix.py`
(`fred/vixcls.csv`). corrlib joins `regime_daily.parquet` onto its daily panel when it sits beside
`market_daily.parquet`; choose the HMM inputs with `python analysis/run_corrlib.py fit --hmm-inputs A,D,Fd`
(sets in `saf/corrlib/regime/inputs.py`, rationale in `docs/corrlib/DECISIONS.md` 16a).

### Denoised features (Leg 2's alternative feature set)

```bash
python data/scripts/build_denoised.py            # features/daily -> features/denoised_bmn/ -> model_inputs/features/denoised/
```

Three stages, each resumable: (1) BMN factor RCov (Bollerslev, Meddahi & Nyawa 2019, the 15-min path
of `feature/denoising-pit`'s `bmn_factor`) for every day of every return block, one
`denoised_bmn/daily/YYYY-MM.npz` per month on that month's stocks (`saf.denoise`); (2) the 25 features
rebuilt from those daily covariances with the raw build's horizons, weights, sector means and FRC, on
exactly the raw `pairs_YYYY-MM.parquet` rows (the semicovariance features stay raw); (3) the same under
corrlib's names in `model_inputs/features/denoised/`, which the loader reads as `Panel.Xd`. Only the
daily blocks and `chars_*.parquet` are needed (no TAQ, WRDS or corrforecast). `--estimator rcov`
reproduces the raw features (a check). On Modal: `modal run analysis/modal_corrlib.py --stage denoise`.

### Sample correlations for the shrinkage benchmark

```bash
python data/scripts/build_sample_corr.py         # features/daily + model_inputs/pairs -> model_inputs/features/sample_corr/
```

`SC_<k>`, k in 10, 42, 63, 126, 252 trading days (`saf.sample_corr.SAMPLE_K`): each pair's realized
correlation over the last k sessions up to the month's end, from the same daily blocks as the RC
features (NaN with fewer than 60% of k common kept days). Only the LW-shrinkage benchmark reads them
(`saf/corrlib/models/shrinkage.py`, DECISIONS 44); without the folder it uses RC_d, RC_w, RC_m. On Modal:
`modal run analysis/modal_corrlib.py --stage samplecorr`.


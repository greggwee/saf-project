# Repository guidelines

Team project for Statistical Aspects of Finance (Columbia). The project replicates and extends
Bollerslev, Li & Tang (Management Science 2026; `Bollerslev.pdf`): 15-minute NBBO midquote returns
plus an overnight return for the point-in-time S&P 500 universe.

The course grades the project on three engineering criteria. Every change must respect them:

1. **Clearly organized, modular code with substantial shared libraries that team members use.**
2. **Sound software development practices**: reasonably sized commits, feature branches, pull requests.
3. **Source-of-truth code files for the project whitepaper and presentation.**

## 1. Code organization and shared library

### Target layout

```
saf/                  # shared Python package: the ONLY place reusable logic lives
  universe.py         # S&P 500 PIT segments, monthly universe, symbol mapping (CRSP -> TAQ/Databento)
  wrds.py             # WRDS connection, ~/.pgpass handling, retrying SQL helper
  wrds_pull.py        # non-TAQ WRDS table specs + pull;  wrds_checks.py: checks on the pull
  grid.py             # 15-min grid constants and construction, NYSE sessions
  returns.py          # intraday log returns, overnight returns, split/dividend adjustment
  realized.py         # daily return blocks, horizon / exponentially weighted realized correlations
  characteristics.py  # monthly stock characteristics;  links.py: members, gvkey, GICS sector
  pairs.py factor.py  # pair-month features (25 BLT features, FRC) and target;  folds.py: yearly folds
  model_inputs.py     # the feature panel in corrlib's input contract (split variables, daily HMM input)
  corrlib/            # the model stage: regimes, two legs, assembly, significance, rolling search
  risk/               # simulated alpha (target IC), D C D risk model, constrained book, validation
  report.py           # LaTeX tables for the paper and slides
src/corrforecast/     # denoising pipeline: daily covariance matrices (docs/denoising_pipeline.md)
data/                 # one subfolder per data source + the scripts that build them (see data/README.md)
  scripts/            # thin CLIs: pull_wrds.py, data_getter.py, modal_app.py, build_features.py, ...
  universe/           # committed: S&P 500 PIT identifier segments
  crsp/ compustat/ ff/ fred/ taq/   # pulled data, gitignored (licences)
  features/ model_inputs/           # built panels, gitignored (shared on the team Drive)
  meta/               # manifests, schemas, checks of the pulls, gitignored
analysis/             # thin scripts: run the model, produce every table/figure of the paper and slides
docs/                 # specifications (docs/corrlib/SPEC.md, docs/risk/SPEC.md, DECISIONS.md)
notebooks/            # exploration only; import from saf/, never define reusable logic here
tests/                # pytest tests for saf/ (tests/corrlib/ for saf.corrlib)
paper/                # whitepaper sources (see section 3)
slides/               # presentation sources (see section 3)
```

### Rules

- **Shared logic goes in `saf/`.** If a function is (or could be) used by two scripts, notebooks or
  team members, it belongs in the package, not copied. Example: segment loading and CRSP symbol
  mapping live once in `saf/universe.py` and both ingestion scripts import them.
- **Setup:** `pip install -r requirements-dev.txt` from the repo root installs the pinned runtime
  (`requirements.txt`: wrds 3.3.0 needs pandas 2.2.x) plus `saf` in editable mode, so it is
  importable from any script or notebook; run tests with `pytest`. Modal jobs install
  `requirements.txt` and ship `saf/` in the image (`modal_app.py`).
- **Scripts are thin.** Entry points parse arguments, call `saf` functions, and write outputs.
  Use `argparse` and a `main()` guarded by `if __name__ == "__main__":`.
- **Notebooks never hold the source of truth.** Anything worth keeping moves into `saf/` or
  `analysis/`. Clear outputs before committing.
- **Small, single-purpose functions** with docstrings stating inputs, outputs, units and
  timezone (all intraday timestamps are `America/New_York`).
- Keep method constants (grid frequency, 27 points/day, 09:30-16:00 ET, half-day sessions,
  staleness threshold) defined once in `saf` and imported, never re-hardcoded.
- No secrets in code or commits. Credentials come from `.env` (gitignored), `~/.pgpass`,
  or Modal secrets. Never print or log them.
- Data lives in `data/<source>/` (crsp, compustat, ff, fred, taq). Pulled data is not committed
  (WRDS/Databento licences); only small reference files such as
  `data/universe/sp500_pit_identifiers_segments.csv`. Document how to regenerate every dataset in
  `data/README.md`. Scripts default to these folders, so no path needs to be passed.
- Python 3, `numpy`/`pandas`/`pyarrow`. Add every new dependency to `requirements.txt` (runtime) or
  `requirements-dev.txt` (tools), and keep `pyproject.toml` bounds in line. Write new code, comments and docstrings in English.
- Add or update `pytest` tests in `tests/` for any `saf/` function with non-trivial logic
  (grid snapping, return computation, symbol mapping, overnight adjustment). Tests run on small
  synthetic data and must not require WRDS or Databento access.

## 2. Development workflow

- **Never commit directly to `main`.** Create a feature branch per task:
  `feature/<topic>`, `fix/<topic>`, `paper/<section>`, `slides/<topic>`.
- **Reasonably sized commits.** One logical change per commit (e.g. "Move load_segments into
  saf.universe" separate from "Add overnight return tests"). Don't mix refactors, new features
  and data changes in one commit. Don't commit generated data or notebook outputs.
- **Commit messages**: imperative subject line under ~70 characters, optional body explaining why.
- **Pull requests for every change to `main`.** A PR has a clear description (what, why, how
  tested), stays focused on one topic, and is reviewed by at least one teammate before merging.
  Keep PRs small enough to review in one sitting.
- Before opening a PR: code runs, tests pass (`pytest`), and no secrets or large files are staged.
- Rebase or merge `main` into the branch to resolve conflicts before review; never force-push to
  `main`.

## 3. Whitepaper and presentation as source code

- The whitepaper lives in `paper/` and the presentation in `slides/` as **text source files**
  (LaTeX or Quarto/Markdown), version-controlled like code. Binary exports (PDF, PPTX) are build
  outputs, not the source of truth.
- **Every number, table and figure in the paper or slides is produced by code** in `analysis/`
  (using `saf/`) and written to `paper/figures/` / `paper/tables/` (and reused by `slides/`).
  Never paste a number or a screenshot by hand.
- Each generated artifact should be traceable: the script name that produces it appears in a
  comment next to where it is included.
- Provide one command (e.g. a `Makefile` target such as `make paper`, `make slides`) that rebuilds
  figures/tables and compiles the documents.
- Changes to the paper and slides follow the same branch + PR workflow as code.

## Reference: current data pipeline

See [data/README.md](data/README.md) for what each folder holds and which script fills it.

- `data/scripts/build_sp500_pit_ids.py` -> `data/universe/`: S&P 500 PIT identifier segments.
- `data/scripts/pull_wrds.py` -> `data/crsp/`, `data/compustat/`, `data/ff/`, `data/fred/`,
  `data/meta/`: every non-TAQ WRDS table for features/targets. Specs in `saf/wrds_pull.py`, checks
  in `saf/wrds_checks.py`.
- `data/scripts/data_getter.py` (+ `modal_app.py` on Modal) -> `data/taq/wrds_15min/`: WRDS TAQ NBBO
  midquotes on the 15-min grid plus overnight returns.
- `data/scripts/fetch_sp500_pit_15m.py` -> `data/taq/databento_mid15m/`: alternative source,
  Databento EQUS.MINI `bbo-1m`.
- `data/scripts/adjust_overnight.py` -> `data/taq/wrds_15min/adjusted/`: CRSP split/dividend
  adjustment of the overnight returns.
- `data/scripts/build_features.py` -> `data/features/`: pair-month panel (25 features, target,
  characteristics, daily blocks).
- `data/scripts/build_model_inputs.py` -> `data/model_inputs/`: corrlib's inputs from the features.
- `analysis/run_corrlib.py` (+ `analysis/modal_corrlib.py` on Modal) -> `results/corrlib_15min/`,
  then `analysis/make_tables.py` -> `paper/tables/`. `make help` lists every step.

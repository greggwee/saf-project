"""Command-line entry point: ``corrforecast <command> ...``.

Examples::

    corrforecast prepare-saf                                      # team data/ -> data/processed
    corrforecast validate configs/denoising/wrds_15min_bmn.yaml   # data contract check
    corrforecast denoise configs/denoising/wrds_15min_bmn.yaml    # -> artifacts/<name>/daily/
    corrforecast synthetic data/synthetic --end 2007-12-31        # demo inputs
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _cmd_validate(args: argparse.Namespace) -> int:
    from corrforecast.config import load_config
    from corrforecast.data.loaders import IntradayReader, load_denoise_inputs

    cfg = load_config(args.config)
    inputs = load_denoise_inputs(cfg.data, cfg.realized.include_overnight)
    reader = IntradayReader.from_config(cfg.data, inputs.assets)
    first = inputs.trading_days[: args.days]
    n = sum(len(f) for _, f in reader.iter_days(first))
    print(
        f"OK: {inputs.n_assets} assets, {len(inputs.trading_days)} trading days; "
        f"{n} intraday rows in the first {len(first)} days."
    )
    return 0


def _cmd_denoise(args: argparse.Namespace) -> int:
    from corrforecast.config import dump_config, load_config
    from corrforecast.realized.compute import compute_daily_matrices

    overrides = {"realized": {"n_jobs": args.n_jobs}} if args.n_jobs else None
    cfg = load_config(args.config, overrides)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, cfg.run_dir / "config.resolved.yaml")
    store = compute_daily_matrices(cfg, overwrite=args.overwrite)
    print(f"done: {store.root}")
    return 0


def _cmd_synthetic(args: argparse.Namespace) -> int:
    from corrforecast.data.synthetic import SyntheticSpec, write_synthetic

    spec = SyntheticSpec(
        n_assets=args.n_assets,
        start=args.start,
        end=args.end,
        obs=args.obs,
        steps_per_day=args.steps_per_day,
        noise_std=args.noise_std,
        noise_factor_std=args.noise_factor_std,
        seed=args.seed,
    )
    paths = write_synthetic(args.out, spec)
    print("\n".join(f"{k}: {v}" for k, v in paths.items()))
    return 0


def _cmd_prepare_saf(args: argparse.Namespace) -> int:
    from corrforecast.data.adapters.saf_pull import prepare

    paths = prepare(
        Path(args.data_dir),
        Path(args.taq_dir),
        Path(args.out),
        Path(args.segments),
        membership=not args.no_membership,
        characteristics=args.characteristics,
    )
    print("\n".join(f"{k}: {v}" for k, v in paths.items()))
    return 0


def build_parser() -> tuple[argparse.ArgumentParser, argparse._SubParsersAction]:
    """The parser with the denoising commands; later stages add their own subcommands."""
    p = argparse.ArgumentParser(
        prog="corrforecast",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser(
        "validate", help="check that the configured inputs satisfy the data contract"
    )
    v.add_argument("config")
    v.add_argument("--days", type=int, default=5, help="number of intraday days to spot-check")
    v.set_defaults(func=_cmd_validate)

    d = sub.add_parser("denoise", help="compute the daily covariance matrices of a run")
    d.add_argument("config")
    d.add_argument(
        "--overwrite", action="store_true", help="recompute years that are already written"
    )
    d.add_argument(
        "--n-jobs", type=int, default=None, help="worker processes (overrides realized.n_jobs)"
    )
    d.set_defaults(func=_cmd_denoise)

    ps = sub.add_parser(
        "prepare-saf", help="build daily/monthly/market inputs from the team's data/ pulls"
    )
    ps.add_argument(
        "--data-dir", default="data", help="repo data/ folder (crsp/, compustat/, ff/ ...)"
    )
    ps.add_argument(
        "--taq-dir",
        default="data/taq/wrds_15min/with_overnight",
        help="intraday grid with ret_overnight_raw (WRDS TAQ or Databento output)",
    )
    ps.add_argument("--segments", default="data/universe/sp500_pit_identifiers_segments.csv")
    ps.add_argument("--out", default="data/processed")
    ps.add_argument(
        "--characteristics",
        default=None,
        help="optional parquet/csv with month, asset_id and extra characteristic columns",
    )
    ps.add_argument(
        "--no-membership",
        action="store_true",
        help="keep every day with intraday data, not only S&P 500 membership days",
    )
    ps.set_defaults(func=_cmd_prepare_saf)

    s = sub.add_parser("synthetic", help="write synthetic inputs that satisfy the data contract")
    s.add_argument("out")
    s.add_argument("--n-assets", type=int, default=12)
    s.add_argument("--start", default="2001-01-01")
    s.add_argument("--end", default="2007-12-31")
    s.add_argument("--obs", choices=["grid", "poisson"], default="grid")
    s.add_argument("--steps-per-day", type=int, default=78)
    s.add_argument("--noise-std", type=float, default=0.0)
    s.add_argument("--noise-factor-std", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=_cmd_synthetic)
    return p, sub


def main(argv: list[str] | None = None) -> int:
    p, _ = build_parser()
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

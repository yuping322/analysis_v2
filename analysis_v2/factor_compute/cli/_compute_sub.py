"""Factor CLI — sub-commands of the 'compute' subparser: api, series."""

from __future__ import annotations

import argparse

from analysis_v2.factor_compute.cli._utils import _to_human, _to_json


def _cmd_series(args: argparse.Namespace) -> int:
    from analysis_v2.factor_compute.cli._utils import read_single_factor
    from analysis_v2.data.router import set_default_timeout

    if hasattr(args, "timeout") and args.timeout:
        set_default_timeout(float(args.timeout))
    result = read_single_factor(args.name, args.symbol, args.end, args.count)
    if args.json:
        print(_to_json(result))
    else:
        _to_human(result, f"Series: {args.name} @ {args.symbol}")
    return 0


def _cmd_api(args: argparse.Namespace) -> int:
    from analysis_v2.factor_compute.cli._utils import read_factors_by_api

    symbols = [s.strip() for s in args.symbols.split(",")]
    factors = [f.strip() for f in args.factors.split(",")]
    if not symbols or not factors:
        print("Error: --symbols and --factors required")
        return 1
    result = read_factors_by_api(
        securities=symbols,
        factors=factors,
        start_date=args.start,
        end_date=args.end,
        count=args.count if not args.start else None,
        winsorize=args.winsorize,
        standardize=args.standardize,
    )
    if args.json:
        print(_to_json(result))
    else:
        _to_human(result, "FactorAPI Result")
    return 0


def register_compute(sub_c: argparse._SubParsersAction) -> None:
    """Register 'api' and 'series' subcommands under the 'compute' subparser."""
    from analysis_v2.core.config import DEFAULT_COUNT

    pca = sub_c.add_parser("api", help="FactorAPI实时查询")
    pca.add_argument("--symbols", type=str, required=True)
    pca.add_argument("--factors", type=str, required=True)
    pca.add_argument("--start", type=str)
    pca.add_argument("--end", type=str)
    pca.add_argument("--count", type=int, default=DEFAULT_COUNT)
    pca.add_argument("--winsorize", action="store_true")
    pca.add_argument("--standardize", action="store_true")
    pca.set_defaults(handler=_cmd_api)

    pcs = sub_c.add_parser("series", help="单因子时序")
    pcs.add_argument("--name", type=str, required=True)
    pcs.add_argument("--symbol", type=str, required=True)
    pcs.add_argument("--end", type=str)
    pcs.add_argument("--count", type=int, default=DEFAULT_COUNT)
    pcs.add_argument("--timeout", type=float, help="数据源调用超时(秒)")
    pcs.set_defaults(handler=_cmd_series)

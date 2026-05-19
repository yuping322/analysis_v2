"""Factor CLI — meta commands: list, audit."""

from __future__ import annotations

import argparse
import json
import logging

logger = logging.getLogger(__name__)

# Shared helpers
from analysis_v2.cli_commands._shared import (
    _display_width,
    _print_table,
    _to_human,
    _to_json,
    get_cache_status,
    list_available_factors,
    list_categories,
    read_cached_factors,
    read_cached_range,
    read_single_factor,
    read_factors_by_api,
)
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE


# ═══ list ══════════════════════════════════════════════════


def _cmd_list(args: argparse.Namespace) -> int:
    if getattr(args, "cache", False):
        return _cmd_cache(args)
    if getattr(args, "audit", False):
        return _cmd_audit(args)
    try:
        if args.categories:
            cats = list_categories()
            if args.json:
                from analysis_v2.factors import FactorRegistry

                out = [
                    {
                        "category": c,
                        "count": len(FactorRegistry.list_factors(category=c)),
                    }
                    for c in cats
                ]
                print(json.dumps(out, indent=2, ensure_ascii=False))
            else:
                print(f"\nFactor categories ({len(cats)}):")
                from analysis_v2.factors import FactorRegistry

                max_w = max(_display_width(c) for c in cats) if cats else 0
                for c in cats:
                    n = len(FactorRegistry.list_factors(category=c))
                    print(
                        f"  {c}{' ' * max(0, max_w - _display_width(c))}  {n} factors"
                    )
            return 0
        df = list_available_factors(category=args.category)
        if df.empty:
            print("No factors found")
            return 0
        if args.json:
            print(df.to_json(orient="records", indent=2, force_ascii=False))
        else:
            print(f"\nAvailable factors ({len(df)}):")
            for cat, group in df.groupby("category"):
                print(f"\n  [{cat}] ({len(group)} factors)")
                _print_table(group[["factor", "factor_intro", "category"]])
        return 0
    except ImportError as e:
        print(f"Error: factor listing module not available: {e}")
        return 1
    except API_EXCEPTIONS as e:
        print(f"Error: {e}")
        return 1


# ═══ cache ══════════════════════════════════════════════════


def _cmd_cache(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.core.config import FACTOR_CACHE_DIR

        if args.status or (not args.date and not args.start and not args.end):
            df = get_cache_status(date=args.date)
            if df.empty:
                print("No cached data")
                return 0
            if args.json:
                pass
            else:
                print(
                    f"\nCache: {FACTOR_CACHE_DIR}  Dates: {len(df)}  "
                    f"Range: {df.iloc[0]['date']} ~ {df.iloc[-1]['date']}"
                )
                _print_table(df)
            return 0

        from analysis_v2.core.field_mapping import normalize_symbol
        symbols = [normalize_symbol(s.strip()) for s in args.symbols.split(",")] if args.symbols else None
        factors = [f.strip() for f in args.factors.split(",")] if args.factors else None
        if args.date:
            result = read_cached_factors(args.date, symbols=symbols, factors=factors)
        elif args.start and args.end:
            result = read_cached_range(args.start, args.end, symbols=symbols)
        else:
            print("Error: specify --date or --start + --end")
            return 1
        if isinstance(result, int):
            return result
        if args.json:
            print(_to_json(result))
        else:
            _to_human(result, "Cached Factors")
        return 0
    except ImportError as e:
        print(f"Error: cache module not available: {e}")
        return 1
    except API_EXCEPTIONS as e:
        print(f"Error: {e}")
        return 1


# ═══ series ════════════════════════════════════════════════


def _cmd_series(args: argparse.Namespace) -> int:
    from analysis_v2.data.router import set_default_timeout

    if hasattr(args, "timeout") and args.timeout:
        set_default_timeout(float(args.timeout))
    result = read_single_factor(args.name, args.symbol, args.end, args.count)
    if args.json:
        print(_to_json(result))
    else:
        _to_human(result, f"Series: {args.name} @ {args.symbol}")
    return 0


# ═══ api ════════════════════════════════════════════════════


def _cmd_api(args: argparse.Namespace) -> int:
    from analysis_v2.core.field_mapping import normalize_symbol
    symbols = [normalize_symbol(s.strip()) for s in args.symbols.split(",")]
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


# ═══ audit ══════════════════════════════════════════════════


def _cmd_audit(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.evaluation.audit import run_audit
    except ImportError:
        print("Error: audit module not available")
        return 1

    result = run_audit(date_str=args.date)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print("\n" + "=" * 60)
    print("  因子审计报告")
    print("=" * 60)
    kf = result["key_factors"]
    print(f"\n[1] 关键因子注册: {kf['found']}/{kf['found'] + kf['missing']}")
    if kf["missing_names"]:
        print(
            f"    缺失 ({len(kf['missing_names'])}): {', '.join(kf['missing_names'][:10])}"
        )
        if len(kf["missing_names"]) > 10:
            print(f"    ... 及 {len(kf['missing_names']) - 10} 个")

    al = result["aliases"]
    print(f"\n[2] 商业别名: {al['ok']} 成功, {al['fail']} 失败")
    if al["fail_names"]:
        print(f"    失败列表: {', '.join(al['fail_names'][:10])}")

    pq = result["parquet"]
    print(f"\n[3] Parquet ({args.date}):")
    if pq["total_cols"] is not None:
        print(f"    我方因子数: {pq['total_cols']}")
        print(f"    商业匹配: {pq['matched']}")
        print(f"    我方缺失: {pq['missing_from_ours']}")
    else:
        print(f"    日期 {args.date} 无 parquet 数据")

    fr = result["financial_risk"]
    print(
        f"\n[4] 财务/风险因子注册: {fr['registered']}/{fr['registered'] + fr['not_registered']}"
    )
    if fr["not_registered_names"]:
        print(
            f"    未注册 ({len(fr['not_registered_names'])}): {', '.join(fr['not_registered_names'][:10])}"
        )

    print()
    return 0


# ═══ info ══════════════════════════════════════════════════


def _cmd_info(args: argparse.Namespace) -> int:
    from analysis_v2.factors import FactorRegistry
    from analysis_v2.factors.base import Factor

    try:
        fac = FactorRegistry.get(args.name)
    except ValueError as e:
        print(f"Error: {e}")
        similar = _suggest_similar(args.name)
        if similar:
            print(f"相似因子: {', '.join(similar[:5])}")
        return 1

    aliases = FactorRegistry.get_aliases(fac.name)

    info = {
        "名称": fac.name,
        "Category": fac.category,
        "Description": fac.description,
        "别名": aliases if aliases else [],
    }

    if isinstance(fac, Factor):
        input_map = fac.batch_input_map()
        cube_sources = [src for src, col, sub in input_map.values()]
        cube_info = {}
        for local_name, (src, col, sub) in input_map.items():
            cube_info[local_name] = f"{src}|{sub} → {col}"
        info["来源 Cube"] = ", ".join(set(cube_sources)) if cube_sources else "—"
        info["输入字段"] = ", ".join(input_map.keys()) if input_map else "—"

        from analysis_v2.factor_batch.group_builder import make_group_key
        try:
            info["计算组键"] = make_group_key(input_map)
        except Exception:
            info["计算组键"] = "—"

    info["slow_varying"] = _check_slow_varying(fac)
    info["min_data_count"] = fac.min_data_count

    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
    else:
        print(f"\n{'─' * 40}")
        for k, v in info.items():
            if isinstance(v, list):
                v = ", ".join(v) if v else "—"
            print(f"  {k}: {v}")
        print(f"{'─' * 40}\n")
    return 0


def _suggest_similar(name: str) -> list[str]:
    from analysis_v2.factors import FactorRegistry

    all_names = FactorRegistry.list_factors()
    name_lower = name.lower()
    return [n for n in all_names if name_lower in n.lower()][:5]


def _check_slow_varying(fac) -> str:
    from analysis_v2.factor_batch.config import needs_backfill

    try:
        return "True" if needs_backfill(fac.name) else "False"
    except Exception:
        return "N/A"


def register(sub: argparse._SubParsersAction) -> None:
    # ── list ─────────────────────────────────────────────────
    pl = sub.add_parser("list", help="列出因子（--cache 查看缓存, --audit 审计注册）")
    pl.add_argument("--categories", action="store_true", help="按分类列出")
    pl.add_argument("--category", type=str, help="指定分类")
    pl.add_argument("--cache", action="store_true", help="查看缓存因子")
    pl.add_argument("--audit", action="store_true", help="审计注册/别名/parquet 状态")
    pl.add_argument("--date", type=str, help="缓存/审计日期")
    pl.add_argument("--start", type=str, help="缓存日期范围起始")
    pl.add_argument("--end", type=str, help="缓存日期范围结束")
    pl.add_argument("--symbols", type=str, help="缓存股票过滤, 逗号分隔")
    pl.add_argument("--factors", type=str, help="缓存因子过滤, 逗号分隔")
    pl.add_argument("--status", action="store_true", help="缓存状态概览")
    pl.add_argument("--json", action="store_true", help="输出 JSON")
    pl.set_defaults(handler=_cmd_list)

    # ── audit ────────────────────────────────────────────────
    pau = sub.add_parser("audit", help="因子审计报告")
    pau.add_argument("--date", type=str, required=True, help="日期 YYYY-MM-DD")
    pau.add_argument("--json", action="store_true", help="输出 JSON")
    pau.set_defaults(handler=_cmd_audit)

    # ── info ──────────────────────────────────────────────────
    pi = sub.add_parser("info", help="查看因子详细信息")
    pi.add_argument("name", type=str, help="因子名称或别名")
    pi.add_argument("--json", action="store_true", help="输出 JSON")
    pi.set_defaults(handler=_cmd_info)

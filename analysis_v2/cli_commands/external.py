"""CLI: external — 外部因子导入与管理"""

from __future__ import annotations

import argparse
import logging

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "external", help="外部因子导入与管理 (expression/panel/stored)"
    )
    sub = p.add_subparsers(dest="action", required=True)

    # ── import ──
    pi = sub.add_parser("import", help="从 JSON 文件导入因子")
    pi.add_argument("--file", "-f", required=True, help="JSON 文件路径")
    pi.add_argument(
        "--category", default="expression", help="因子类别 (默认 expression)"
    )
    pi.add_argument("--limit", type=int, default=None, help="最多导入因子数")
    pi.add_argument("--min-rank-ic", type=float, default=None, help="最低 rank_ic 过滤")
    pi.add_argument("--min-oos-ic", type=float, default=None, help="最低 OOS IC 过滤")
    pi.add_argument("--dry-run", action="store_true", help="预览模式，不实际注册")
    pi.set_defaults(handler=_cmd_import)

    # ── list ──
    pl = sub.add_parser("list", help="列出已注册的外部因子")
    pl.add_argument(
        "--type", choices=["expression", "panel", "stored"], help="按类型筛选"
    )
    pl.add_argument("--verbose", "-v", action="store_true", help="显示详情")
    pl.set_defaults(handler=_cmd_list)

    # ── unregister ──
    pu = sub.add_parser("unregister", help="注销外部因子")
    pu.add_argument("names", nargs="*", help="因子名列表（空=全部）")
    pu.add_argument(
        "--type", choices=["expression", "panel", "stored"], help="按类型筛选"
    )
    pu.add_argument("--force", "-f", action="store_true", help="不确认直接删除")
    pu.set_defaults(handler=_cmd_unregister)


def _cmd_import(args: argparse.Namespace) -> int:
    from analysis_v2.factors.external import register_external_factors

    report = register_external_factors(
        json_path=args.file,
        category=args.category,
        limit=args.limit,
        min_rank_ic=args.min_rank_ic,
        min_oos_ic=args.min_oos_ic,
        dry_run=args.dry_run,
    )

    print(f"Import report: {report.summary}")
    if args.dry_run and report.details:
        print(f"\nPreview ({len(report.details)} factors):")
        for d in report.details:
            print(f"  {d['name']:40s} type={d['type']:10s} cat={d['category']}")
    if report.errors:
        print(f"\nErrors ({len(report.errors)}):")
        for e in report.errors[:10]:
            print(f"  {e}")
    return 0 if report.errors else 1


def _cmd_list(args: argparse.Namespace) -> int:
    from analysis_v2.factors import FactorRegistry

    try:
        names = FactorRegistry.list_factors()
    except Exception as e:
        logger.error("list_factors failed: %s", e)
        return 1

    filter_type = getattr(args, "type", None)
    found = []
    for name in sorted(names):
        try:
            factor = FactorRegistry.get(name)
        except Exception:
            continue
        from analysis_v2.factors.external import (
            PanelExpressionFactor,
            StoredValueFactor,
        )

        if isinstance(factor, PanelExpressionFactor):
            ftype = "panel"
        elif isinstance(factor, StoredValueFactor):
            ftype = "stored"
        elif factor.__class__.__name__ == "ExpressionFactor":
            ftype = "expression"
        else:
            if filter_type:
                continue
            ftype = "other"

        if filter_type and ftype != filter_type:
            continue
        found.append((name, ftype, factor.category, factor.description))

    if not found:
        print("No matching external factors found.")
        return 0

    print(f"{'Name':45s} {'Type':12s} {'Category':15s} Description")
    print("-" * 90)
    for name, ftype, cat, desc in found:
        desc_short = (
            desc[:50]
            if args.verbose
            else (desc[:40] + "..." if len(desc) > 43 else desc)
        )
        print(f"{name:45s} {ftype:12s} {cat:15s} {desc_short}")
    print(f"\nTotal: {len(found)}")
    return 0


def _cmd_unregister(args: argparse.Namespace) -> int:
    from analysis_v2.factors import FactorRegistry
    from analysis_v2.factors.external import PanelExpressionFactor, StoredValueFactor

    all_names = FactorRegistry.list_factors() if not args.names else args.names
    to_remove = []
    for name in all_names:
        try:
            factor = FactorRegistry.get(name)
        except Exception:
            continue
        if isinstance(factor, (PanelExpressionFactor, StoredValueFactor)):
            to_remove.append(name)
        elif factor.__class__.__name__ == "ExpressionFactor":
            if args.type == "expression" or (not args.type and not args.names):
                to_remove.append(name)

    filter_type = getattr(args, "type", None)
    if filter_type:
        type_map = {
            "expression": "ExpressionFactor",
            "panel": "PanelExpressionFactor",
            "stored": "StoredValueFactor",
        }
        target_cls = type_map.get(filter_type)
        to_remove = [
            n
            for n in to_remove
            if FactorRegistry.get(n).__class__.__name__ == target_cls
        ]

    if not to_remove:
        print("No factors to unregister.")
        return 0

    print(f"Will unregister {len(to_remove)} factors:")
    for n in to_remove[:20]:
        print(f"  {n}")
    if len(to_remove) > 20:
        print(f"  ... and {len(to_remove) - 20} more")

    if not args.force:
        confirm = input("Continue? [y/N] ").strip().lower()
        if confirm != "y":
            print("Cancelled.")
            return 0

    count = 0
    for name in to_remove:
        try:
            FactorRegistry.unregister(name)
            count += 1
        except Exception as e:
            logger.warning("Failed to unregister '%s': %s", name, e)

    print(f"Unregistered {count} factors.")
    return 0

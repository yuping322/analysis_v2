"""cheatsheet — Agent / researcher quick reference for existing facilities.

Usage:
    analysis-v2 cheatsheet                # Full reference
    analysis-v2 cheatsheet factors        # Factor list only
    analysis-v2 cheatsheet api            # API functions only
    analysis-v2 cheatsheet domains        # Domain list only
"""

from __future__ import annotations

import argparse
import logging
import textwrap

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("cheatsheet", help="Agent 快速参考：现成设施查询")
    p.add_argument(
        "topic",
        nargs="?",
        default="all",
        choices=["all", "factors", "api", "domains"],
        help="参考主题（默认 all，输出全部）",
    )
    p.set_defaults(handler=_cmd_cheatsheet)


def _cmd_cheatsheet(args: argparse.Namespace) -> int:
    from analysis_v2.core.console import out

    topic = getattr(args, "topic", "all")

    if topic in ("all", "domains"):
        _show_domains(out)
    if topic in ("all", "factors"):
        _show_factor_summary(out)
    if topic in ("all", "api"):
        _show_api_reference(out)
    if topic in ("all", "mapping"):
        _show_mapping_table(out)
    return 0


def _show_domains(out) -> None:
    out("\n" + "=" * 60)
    out("  可用 CLI 命令 (Domains)")
    out("=" * 60)
    out(
        textwrap.dedent("""\
        data      数据管理（下载/同步/审计）
        factor    因子计算/清单/导入
        eval      因子评估/认证/审计
        mine      遗传挖掘/ML/冠军
        backtest  回测/组合/风控
        market    市场状态/评分/新闻
        assess-run 市场评估（4d/8d/15d 维度）
        beta      ETF Beta 轮动策略
        viz       可视化
        theme     主题分析
        attribution 归因分析
        research  因子研究（HTML 报告）
        cheatsheet 本帮助

        查看详情: analysis-v2 <domain> --help
        预计算因子数: analysis-v2 factor list --json | jq 'length'
    """)
    )


def _show_factor_summary(out) -> None:
    out("\n" + "=" * 60)
    out("  因子设施概览")
    out("=" * 60)
    try:
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        avail = cache.list_available("2026-01-01", "2026-07-01")
        if isinstance(avail, dict):
            out(f"  可用因子数: {len(avail.get('factors', []))}")
        elif isinstance(avail, list):
            out(f"  可用因子数: {len(avail)}")
        else:
            out("  可用因子数: (不限)")
        # Show how to use FactorCache
        out(
            textwrap.dedent("""\
        使用:
            from analysis_v2.core import FactorCache
            cache = FactorCache()
            panel = cache.get("pb_ratio", "2026-01-01", "2026-07-01")
            panels = cache.get_many(["pb_ratio", "pe_ratio"], "2026-01-01", "2026-07-01")
            panels, returns = cache.with_returns(["pb_ratio"], "2026-01-01", "2026-07-01")
        """)
        )
    except Exception as e:
        out(f"  (因子缓存不可用: {e})")
        out("  使用: from analysis_v2.core import FactorCache")


def _show_api_reference(out) -> None:
    out("\n" + "=" * 60)
    out("  统一 API (analysis_v2.api)")
    out("=" * 60)
    out(
        textwrap.dedent("""\
        load_factors(dims, start, end)
            → dict[str, dict[str, DataFrame]]  加载因子面板
        load_market_data(start, end)
            → dict[str, DataFrame]              加载 OHLCV 数据
        quick_eval(factors, start, end)
            → DataFrame                         快速 IC 评估
        evaluate_factors(factor_panels, returns)
            → dict                              全面因子评估
        run_assessment(preset, mode)
            → dict                              市场评估 (等同 assess-run)
        factor_availability(dims, start, end)
            → dict[str, dict]                   因子可用性检查
        compute_factors(symbols, start, end)
            → dict                              批量因子计算
        list_dimensions()
            → list[str]                         可用维度列表
        list_presets()
            → dict[str, list[str]]              可用预设

        参考脚本: uv run python3 scripts/_reference_script_eval.py
        完整文档: cat AGENTS.md | grep -A50 "统一 API"
    """)
    )


def _show_mapping_table(out) -> None:
    out("\n" + "=" * 60)
    out("  你要做 → 现成设施")
    out("=" * 60)
    out(
        textwrap.dedent("""\
        ┌─────────────────────────┬─────────────────────────────────────────┐
        │ 你要做                  │ 现成设施                                 │
        ├─────────────────────────┼─────────────────────────────────────────┤
        │ 下载行情数据            │ analysis-v2 data sync                   │
        │ 访问缓存数据            │ FactorCache.get() / get_many()          │
        │ 获取因子面板            │ FactorCache.get() / .with_returns()     │
        │ 批量计算因子            │ analysis-v2 factor pool                 │
        │ 因子 IC/IR 评估        │ FactorEval.ic() / .ic_summary()         │
        │ 分组收益                │ FactorEval.group_returns()              │
        │ Long-Short 收益        │ FactorEval.long_short()                 │
        │ 显著性检验              │ FactorEval.significance()               │
        │ 完整评估报告            │ analysis-v2 eval run                    │
        │ 市场评估                │ analysis-v2 assess-run                  │
        │ 回测                    │ analysis-v2 backtest run                │
        │ 写分析脚本              │ uv run python3 scripts/_reference_*.py  │
        └─────────────────────────┴─────────────────────────────────────────┘

        更多见 AGENTS.md "Agent 复用设施清单（强化版）"
    """)
    )


__all__ = ["register"]

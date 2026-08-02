"""Signal detection subcommands — extracted from timing.py."""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from analysis_v2.core import cli_output
from analysis_v2.core.cli_utils import _print_table


def _normalize_date(s: str | None) -> str | None:
    """Normalize date string from YYYYMMDD to YYYY-MM-DD."""
    if s is None:
        return None
    s = s.strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return s


logger = logging.getLogger(__name__)


def _cmd_list(args: argparse.Namespace) -> int:
    from analysis_v2.signals.base import SignalRegistry

    names = SignalRegistry.list_all()
    if args.category:
        names = [
            n
            for n in names
            if getattr(SignalRegistry.get(n), "signal_type", "") == args.category
        ]

    if args.json:
        import json

        out = []
        for name in names:
            cls = SignalRegistry.get(name)
            out.append(
                {
                    "name": name,
                    "type": getattr(cls, "signal_type", ""),
                    "description": getattr(cls, "description", ""),
                    "timeframe": getattr(cls, "timeframe", "daily"),
                }
            )
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        if not names:
            print("No signals found")
            return 0
        rows = []
        for name in names:
            cls = SignalRegistry.get(name)
            rows.append(
                {
                    "name": name,
                    "type": getattr(cls, "signal_type", ""),
                    "timeframe": getattr(cls, "timeframe", "daily"),
                    "description": getattr(cls, "description", ""),
                }
            )
        cli_output.header(f"Available signals ({len(rows)})")
        _print_table(pd.DataFrame(rows))
    return 0


def _cmd_detect(args: argparse.Namespace) -> int:
    from analysis_v2.signals.base import SignalRegistry

    try:
        signal_cls = SignalRegistry.get(args.name)
    except KeyError as e:
        logger.error("Signal not found: %s", e)
        return 1

    if hasattr(args, "timeout") and args.timeout:
        from analysis_v2.data.router import set_default_timeout

        set_default_timeout(float(args.timeout))

    import time

    start = time.time()
    try:
        signal = signal_cls(data_source=None)
        result = signal.detect(symbol=args.symbol, end_date=_normalize_date(args.end))
        elapsed = time.time() - start
        logger.info("Signal detect took %.1fs", elapsed)
    except Exception as e:
        logger.error(
            "Signal detection failed for %s on %s: %s", args.name, args.symbol, e
        )
        print(f"Error detecting {args.name} on {args.symbol}: {e}")
        return 1

    if not isinstance(result, pd.DataFrame) or result.empty:
        print(f"No signals detected for {args.name} on {args.symbol}")
        return 0
    if args.json:
        print(result.to_json(orient="records", indent=2, date_format="iso"))
    else:
        _print_table(result)
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    from analysis_v2.signals.base import SignalDetector, SignalRegistry

    symbols = (
        [s.strip() for s in args.symbols.split(",")]
        if args.symbols
        else [args.symbol]
        if args.symbol
        else []
    )

    if not symbols:
        print("Error: --symbol or --symbols required")
        return 1

    if hasattr(args, "timeout") and args.timeout:
        from analysis_v2.data.router import set_default_timeout

        set_default_timeout(float(args.timeout))

    if args.category:
        try:
            names = SignalRegistry.list_by_type(args.category)
        except Exception as e:
            logger.error("Cannot list signals by category '%s': %s", args.category, e)
            print(f"Error: {e}")
            return 1
    elif args.name:
        names = [args.name]
    else:
        names = SignalRegistry.list_all()

    if not names:
        print("No signals selected for scan")
        return 1

    print(f"Scanning {len(symbols)} symbol(s) with {len(names)} signal(s)...")
    end_date = _normalize_date(args.end)

    import time

    start = time.time()
    try:
        detector = SignalDetector.from_registry(names, data_source=None)
        elapsed_init = time.time() - start
        logger.info("SignalDetector init took %.1fs", elapsed_init)
    except Exception as e:
        logger.error("Failed to initialize SignalDetector: %s", e)
        print(f"Error: {e}")
        return 1

    if args.json:
        import json

        all_results = {}
        total_symbols = len(symbols)
        for i, sym in enumerate(symbols):
            try:
                sym_start = time.time()
                result = detector.detect_all(sym, end_date)
                sym_elapsed = time.time() - sym_start
                print(
                    f"  [{i + 1}/{total_symbols}] {sym} scanned in {sym_elapsed:.1f}s",
                    file=sys.stderr,
                )
                all_results[sym] = (
                    result.to_dict(orient="records") if not result.empty else []
                )
            except Exception as e:
                logger.warning("Scan failed for %s: %s", sym, e)
                all_results[sym] = {"error": str(e)}
        print(json.dumps(all_results, indent=2, ensure_ascii=False))
    else:
        total_symbols = len(symbols)
        for i, sym in enumerate(symbols):
            print(f"\n[{i + 1}/{total_symbols}] Scanning signals for {sym} ...")
            try:
                sym_start = time.time()
                result = detector.detect_all(sym, end_date)
                sym_elapsed = time.time() - sym_start
                if result.empty:
                    print(f"  No signals detected ({sym_elapsed:.1f}s)")
                else:
                    _print_table(result)
                    print(f"  ({sym_elapsed:.1f}s)")
            except Exception as e:
                print(f"  Scan failed for {sym}: {e}")
    print(f"\nScan complete: {time.time() - start:.1f}s total")
    return 0


def _cmd_entry_overlay(args: argparse.Namespace) -> int:
    """信号入场叠加分析（15 TA 因子 + 打分系统）。"""
    import json as json_mod
    from datetime import datetime, timezone

    from analysis_v2.core.config import TEMP_REPORTS_DIR
    from analysis_v2.core.run_context import (
        get_run_context,
        has_run_context,
        init_run_context,
    )
    from analysis_v2.signals.entry_overlay import (
        PROFILES,
        EntryOverlayConfig,
        EntryOverlayEngine,
        analyze_symbol,
        build_profile_weights,
        load_stock_bars,
        run_grid_search,
    )

    start = _normalize_date(args.start) or "2026-06-01"
    end = _normalize_date(args.end) or "2026-07-09"
    profile = args.profile
    bar_count = args.bar_count if hasattr(args, "bar_count") else 240
    min_score = args.min_score if hasattr(args, "min_score") else 0.58

    # 初始化 RunContext（用于输出目录与 manifest；不影响主流程）
    try:
        ctx = (
            get_run_context()
            if has_run_context()
            else init_run_context(domain="signal", command="entry-overlay")
        )
    except Exception:
        ctx = None

    if args.grid_search:
        symbols = [args.symbol]
        results = run_grid_search(symbols, start, end, list(PROFILES.keys()))
    else:
        results = [analyze_symbol(args.symbol, start, end, profile, bar_count)]

    # 控制台输出
    if args.json:
        out = {
            "type": "entry_overlay",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": {
                "symbol": args.symbol,
                "start": start,
                "end": end,
                "profile": profile,
                "min_score": min_score,
                "bar_count": bar_count,
                "grid_search": args.grid_search,
            },
            "results": results,
        }
        print(json_mod.dumps(out, indent=2, ensure_ascii=False, default=str))
    else:
        for r in results:
            if "error" in r:
                print(f"[{r['symbol']}] error: {r['error']}")
                continue
            r_symbol = r.get("symbol", args.symbol)
            r_profile = r.get("profile", profile)
            cli_output.header(f"Entry Overlay — {r_symbol} (profile={r_profile})")
            if "date_range" in r:
                print(f"区间: {r['date_range']}, bars={r.get('n_bars', 'N/A')}")
            if "latest_close" in r:
                print(
                    f"最新收盘: {r['latest_close']:.2f}  涨幅: {r['latest_change_pct']:.2f}%"
                )
            print(
                f"入场分数: {r.get('score', 0.5):.4f}  建议买入: {'是' if r.get('should_buy', False) else '否'}"
            )
            if "threshold" in r:
                print(f"阈值: {r['threshold']}")
            top = r.get("top_contributors", [])
            if top:
                cli_output.subheader("因子贡献 Top 5")
                rows = [
                    {"factor": c["factor"], "contribution": c["contribution"]}
                    for c in top
                ]
                _print_table(pd.DataFrame(rows))

    # 写入标准三件套到 data_cache/temp/reports/<run_id>/
    if ctx is not None:
        out_dir = ctx.output_dir(TEMP_REPORTS_DIR)
        result_json = {
            "type": "entry_overlay",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": {
                "symbol": args.symbol,
                "start": start,
                "end": end,
                "profile": profile,
                "min_score": min_score,
                "bar_count": bar_count,
                "grid_search": args.grid_search,
            },
            "results": results,
        }
        with open(out_dir / "result.json", "w", encoding="utf-8") as f:
            json_mod.dump(result_json, f, indent=2, ensure_ascii=False, default=str)

        # Markdown 报告
        lines = ["# Entry Overlay 入场叠加分析报告\n"]
        lines.append(f"标的: {args.symbol}\n")
        lines.append(f"区间: {start} → {end}\n")
        lines.append(f"Profile: {profile}, 最低分数: {min_score}\n")
        for r in results:
            if "error" in r:
                lines.append(f"\n## {r['symbol']}: {r['error']}\n")
                continue
            lines.append(f"\n## {r['symbol']}\n")
            if "latest_close" in r:
                lines.append(f"- 最新收盘价: {r['latest_close']:.2f}")
            if "latest_change_pct" in r:
                lines.append(f"- 最新涨幅: {r['latest_change_pct']:.2f}%")
            lines.append(f"- 入场分数: {r['score']:.4f}")
            lines.append(f"- 建议买入: {'是' if r['should_buy'] else '否'}")
            lines.append(f"- Profile: {r['profile']}")
            if "n_bars" in r:
                lines.append(f"- 数据量: {r['n_bars']} bars")
            if "threshold" in r:
                lines.append(f"- 阈值: {r['threshold']}")
            lines.append("")
            top = r.get("top_contributors", [])
            if top:
                lines.append("### 因子贡献 Top 5\n")
                lines.append("| 因子 | 贡献值 |")
                lines.append("|------|--------|")
                for tc in top:
                    lines.append(f"| {tc['factor']} | {tc['contribution']:.4f} |")
            factors = r.get("factors", {})
            if factors:
                lines.append("\n### 最新因子值\n")
                lines.append("| 因子 | 值 |")
                lines.append("|------|-----|")
                for fname, fval in factors.items():
                    lines.append(f"| {fname} | {fval:.4f} |")
        from analysis_v2.core.md2html import write_md_and_html

        write_md_and_html(out_dir / "report.md", "\n".join(lines))

        manifest = {
            "run_id": ctx.run_id,
            "cmd": "signal entry-overlay",
            "args": {
                "symbol": args.symbol,
                "start": start,
                "end": end,
                "profile": profile,
                "grid_search": args.grid_search,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "exit_code": 0,
        }
        with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
            json_mod.dump(manifest, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存到 {out_dir}/")

    # exit code：grid_search 全部缺数据时返回 2，否则 0
    if all("error" in r for r in results):
        return 2
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("signal", help="信号检测：列出/检测/扫描信号")
    p.add_argument("--json", action="store_true")
    sub = p.add_subparsers(dest="action", required=True)

    pl = sub.add_parser("list", help="列出所有信号")
    pl.add_argument("--category", type=str, help="按信号类型筛选")
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(handler=_cmd_list)

    pd_ = sub.add_parser("detect", help="检测单个信号")
    pd_.add_argument("--name", type=str, required=True, help="信号名称")
    pd_.add_argument("--symbol", type=str, required=True, help="股票代码")
    pd_.add_argument("--end", type=str, help="截止日期")
    pd_.add_argument("--json", action="store_true")
    pd_.add_argument("--timeout", type=float, help="数据源调用超时(秒)")
    pd_.set_defaults(handler=_cmd_detect)

    ps = sub.add_parser("scan", help="扫描标的上的所有信号")
    ps.add_argument("--symbol", type=str, help="股票代码")
    ps.add_argument("--symbols", type=str, help="股票代码列表，逗号分隔")
    ps.add_argument("--name", type=str, help="信号名称")
    ps.add_argument("--category", type=str, help="信号类别")
    ps.add_argument("--end", type=str, help="截止日期")
    ps.add_argument("--json", action="store_true")
    ps.add_argument("--timeout", type=float, help="数据源调用超时(秒)")
    ps.set_defaults(handler=_cmd_scan)

    # 按固定股票池批量运行全部（或筛选后的）信号。
    from .signal_routine import register as _register_routine  # noqa: PLC0415

    _register_routine(sub)

    pe = sub.add_parser(
        "entry-overlay",
        help="入场叠加分析（15 TA 因子 + 打分系统）",
    )
    pe.add_argument("--symbol", type=str, required=True, help="标的代码（必填）")
    pe.add_argument(
        "--profile",
        type=str,
        choices=["general", "trend", "reversal"],
        default="general",
        help="因子权重配置（默认 general）",
    )
    pe.add_argument("--start", type=str, help="起始日期 YYYY-MM-DD 或 YYYYMMDD")
    pe.add_argument("--end", type=str, help="结束日期 YYYY-MM-DD 或 YYYYMMDD")
    pe.add_argument("--bar-count", type=int, default=240, help="因子计算回溯 bar 数")
    pe.add_argument("--min-score", type=float, default=0.58, help="买入最低分数")
    pe.add_argument(
        "--grid-search",
        action="store_true",
        help="对 general/trend/reversal × 多阈值做参数搜索",
    )
    pe.add_argument("--json", action="store_true", help="JSON 输出（机器读）")
    pe.set_defaults(handler=_cmd_entry_overlay)

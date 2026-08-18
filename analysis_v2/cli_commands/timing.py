"""Timing engine commands."""

from __future__ import annotations

import argparse
import logging
import re
import sys
from datetime import date

from analysis_v2.core.config import TEMP_CALIBRATION_DIR
from analysis_v2.core.run_context import get_run_context, has_run_context

logger = logging.getLogger(__name__)

_VALID_SYMBOL_RE = re.compile(r"^\d{6}\.(SH|SZ|BJ)$", re.IGNORECASE)


def _validate_symbol(symbol: str) -> str:
    from analysis_v2.core.field_mapping import normalize_symbol

    try:
        norm = normalize_symbol(symbol)
    except ValueError:
        norm = symbol.upper()
    if not _VALID_SYMBOL_RE.match(norm):
        msg = (
            f"Invalid symbol: '{symbol}'. "
            f"Expected format: 6 digits followed by .SH or .SZ (e.g. '600000.SH', '000001.SZ')"
        )
        print(f"Error: {msg}", file=sys.stderr)
        sys.exit(1)
    return norm


# ═══ Helpers ═════════════════════════════════════════════════


def _parse_symbols(args):
    from analysis_v2.core.field_mapping import normalize_symbol
    from analysis_v2.timing_engine.config import DEFAULT_WATCHLIST

    if args.symbols:
        return [
            normalize_symbol(s.strip()) for s in args.symbols.split(",") if s.strip()
        ]
    if args.symbol:
        return [normalize_symbol(args.symbol)]
    return list(DEFAULT_WATCHLIST)


def _parse_positions(positions_str):
    from analysis_v2.core.field_mapping import normalize_symbol
    from analysis_v2.timing_engine.position_monitor import Position

    positions = []
    for token in positions_str.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.split(":")
        if len(parts) != 3:
            print(f"[WARN] 忽略无效持仓格式: {token}", file=sys.stderr)
            continue
        try:
            positions.append(
                Position(
                    symbol=normalize_symbol(parts[0].strip()),
                    entry_price=float(parts[1]),
                    quantity=float(parts[2]),
                )
            )
        except ValueError:
            print(f"[WARN] 忽略无效价格/数量: {token}", file=sys.stderr)
    return positions


def _parse_pairs(pairs_str):
    pairs = []
    for token in pairs_str.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.split("+")
        if len(parts) != 2:
            print(f"[WARN] 忽略无效共振对: {token}", file=sys.stderr)
            continue
        pairs.append(
            (
                parts[0].strip(),
                parts[1].strip(),
                f"{parts[0].strip()}+{parts[1].strip()}",
            )
        )
    return pairs


def _build_output(args):
    from analysis_v2.timing_engine.output import JSONHandler, OutputBus, PrintHandler

    bus = OutputBus()
    bus.subscribe(JSONHandler() if args.json else PrintHandler())
    return bus


# ═══ Commands ════════════════════════════════════════════════


def _run_scan_impl(**kwargs) -> int:
    """Run timing scan from kwargs (for --background support)."""
    import argparse

    ns = argparse.Namespace(**kwargs)
    return _cmd_scan_internal(ns)


def _cmd_scan_internal(args: argparse.Namespace) -> int:
    """Timing scan (shared impl for sync and background paths)."""
    try:
        from analysis_v2.timing_engine.engine import TimingEngine
        from analysis_v2.timing_engine.formatter import OutputFormatter
        from analysis_v2.timing_engine.output import OutputEvent
        from analysis_v2.timing_engine.runner import EngineRunner

        symbols = _parse_symbols(args)
        symbols = [_validate_symbol(s) for s in symbols]
        scan_date = args.date or date.today().isoformat()
        output = _build_output(args)

        engine = TimingEngine(watchlist=symbols)
        if args.positions:
            for pos in _parse_positions(args.positions):
                engine.add_position(pos)

        if args.scan_type == "pre_market":
            results = engine.scan_pre_market(scan_date)
            for sym, sr in results.items():
                output.emit(
                    OutputEvent(
                        type="scan", symbol=sym, timestamp=sr.timestamp, scan_result=sr
                    )
                )
            output.emit(
                OutputEvent(
                    type="summary",
                    symbol="",
                    timestamp="",
                    extra={
                        "decisions": {
                            sym: sr.daily_decision for sym, sr in results.items()
                        },
                        "summaries": {
                            sym: sr.daily_summary for sym, sr in results.items()
                        },
                    },
                )
            )
        elif args.scan_type == "cross":
            if not symbols:
                print("Error: no symbols available for cross scan", file=sys.stderr)
                return 1
            target = args.symbol or symbols[0]
            pairs = _parse_pairs(args.pairs) if args.pairs else None
            results = engine.run_cross_validate(target, pairs=pairs, date=scan_date)
            for r in results:
                output.emit(
                    OutputEvent(
                        type="cross_scan",
                        symbol=target,
                        timestamp=scan_date,
                        extra={"resonance": r},
                    )
                )
                print(OutputFormatter.format_resonance(r))
        else:
            for symbol in symbols:
                sr = engine.scan(
                    symbol,
                    date=scan_date,
                    run_minute=(args.scan_type == "minute"),
                    run_daily=(args.scan_type == "daily"),
                )
                output.emit(
                    OutputEvent(
                        type="scan",
                        symbol=symbol,
                        timestamp=sr.timestamp,
                        scan_result=sr,
                    )
                )
        return 0
    except ImportError as e:
        print(f"Error: timing_engine module not available: {e}")
        return 1
    except Exception as e:
        logger.error("Scan failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_scan(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="timing:scan",
            fn=_run_scan_impl,
            kwargs={
                "symbols": args.symbols,
                "symbol": args.symbol,
                "date": args.date,
                "scan_type": args.scan_type,
                "positions": args.positions,
                "pairs": args.pairs,
                "json": getattr(args, "json", False),
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _cmd_scan_internal(args)


def _cmd_live(args: argparse.Namespace) -> int:
    from analysis_v2.data.context import DataSourceContext
    from analysis_v2.timing_engine.config import LiveConfig, ScheduleConfig
    from analysis_v2.timing_engine.engine import TimingEngine
    from analysis_v2.timing_engine.runner import BarTrigger, EngineRunner, TimerTrigger

    symbols = _parse_symbols(args)
    symbols = [_validate_symbol(s) for s in symbols]
    output = _build_output(args)
    engine = TimingEngine(watchlist=symbols)
    if args.positions:
        for pos in _parse_positions(args.positions):
            engine.add_position(pos)

    schedule_config = ScheduleConfig(
        enable_pre_market=not args.no_pre_market,
        enable_after_hours=not args.no_after_hours,
    )

    if args.trigger == "realtime":
        lc = LiveConfig(
            bestip=not args.no_bestip,
            timeout=args.realtime_timeout,
            server_host=args.realtime_server,
            server_port=args.realtime_port,
            enable_pre_market=not args.no_pre_market,
            enable_after_hours=not args.no_after_hours,
        )
        ds = DataSourceContext.create_realtime_source(
            bestip=lc.bestip,
            timeout=lc.timeout,
            multithread=getattr(lc, "multithread", False),
            server=(lc.server_host, lc.server_port) if lc.server_host else None,
        )
        if not ds.is_available():
            print("[ERROR] 通达信数据源不可用", file=sys.stderr)
            return 1
        trigger = BarTrigger(symbols, ds, live_config=lc)
    else:
        trigger = TimerTrigger(symbols, config=schedule_config)

    runner = EngineRunner(engine, trigger, output)
    print(f"择时扫描启动 — {len(symbols)} 只股票 | 触发: {args.trigger}")
    print("=" * 54)
    try:
        runner.run()
    except KeyboardInterrupt:
        print("\n已停止")
    except Exception as e:
        logger.error("Live runner failed: %s", e)
        print(f"Error: {e}")
        return 1
    return 0


def _run_calibrate_impl(**kwargs) -> int:
    """Run calibration from kwargs (for --background support)."""
    print("Starting calibration...")
    import sys

    sys.stdout.flush()
    try:
        import logging

        from analysis_v2.timing_engine.calibrate_pipeline import run_pipeline

        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s"
        )
        run_pipeline(
            symbol=kwargs.get("symbol", "000001"),
            days=kwargs.get("days", 20),
            quick=kwargs.get("quick", False),
            output_dir=kwargs.get("output"),
        )
        return 0
    except KeyboardInterrupt:
        print("\nCalibration interrupted by user")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


def _cmd_calibrate(args: argparse.Namespace) -> int:
    # Use RunContext output dir when no explicit --output is given
    output = args.output
    if output == str(TEMP_CALIBRATION_DIR) and has_run_context():
        output = str(get_run_context().output_dir(TEMP_CALIBRATION_DIR))

    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="timing:calibrate",
            fn=_run_calibrate_impl,
            kwargs={
                "symbol": args.symbol,
                "days": args.days,
                "quick": args.quick,
                "output": output,
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_calibrate_impl(
        symbol=args.symbol,
        days=args.days,
        quick=args.quick,
        output=output,
    )


def _cmd_golden(args: argparse.Namespace) -> int:
    from pathlib import Path

    from analysis_v2.timing_engine.golden_config import (
        build_golden_config,
        print_golden_config,
    )

    if args.use_default:
        args.input = str(TEMP_CALIBRATION_DIR / "pipeline_result.json")

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: calibration result not found: '{args.input}'")
        print(f"  Default path: {TEMP_CALIBRATION_DIR / 'pipeline_result.json'}")
        print("  Run 'analysis-v2 timing calibrate' first to generate it")
        print("  Or use --use-default to always use the default path")
        return 1

    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
    try:
        config = build_golden_config(path=args.input, output_path=args.output)
        print_golden_config(config)
        return 0
    except Exception as e:
        logger.error("Golden config generation failed: %s", e)
        print(f"Error: {e}")
        return 1


def _run_replay_impl(**kwargs) -> int:
    """Run replay from kwargs (for --background support)."""
    try:
        from datetime import date as _date

        from analysis_v2.timing_engine.replay_verifier import ReplayVerifier

        symbol = kwargs.get("symbol") or "000001.SZ"
        date_str = (kwargs.get("date") or _date.today().isoformat()).replace("-", "")

        verifier = ReplayVerifier(
            symbol, date_str, max_ticks=kwargs.get("max_ticks", 800)
        )
        verifier.run_baseline()
        verifier.run_replay()
        report = verifier.compare()
        verifier.print_report(report)

        if kwargs.get("json", False):
            import json

            print(
                json.dumps(
                    {
                        "symbol": report.symbol,
                        "date": report.date,
                        "baseline_count": report.baseline_count,
                        "replay_count": report.replay_count,
                        "matched": report.matched,
                        "mismatched": report.mismatched,
                        "missing_in_baseline": report.missing_in_baseline,
                        "missing_in_replay": report.missing_in_replay,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        return 0
    except ImportError as e:
        print(f"Error: timing_engine.replay_verifier not available: {e}")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


def _cmd_replay(args: argparse.Namespace) -> int:
    if getattr(args, "background", False):
        from .pipeline import submit_callable

        task_id = submit_callable(
            name="timing:replay",
            fn=_run_replay_impl,
            kwargs={
                "symbol": args.symbol,
                "date": args.date,
                "max_ticks": args.max_ticks,
                "json": getattr(args, "json", False),
            },
            timeout=getattr(args, "timeout", 7200),
        )
        print(f"Task submitted: {task_id}")
        return 0
    return _run_replay_impl(
        symbol=args.symbol,
        date=args.date,
        max_ticks=args.max_ticks,
        json=getattr(args, "json", False),
    )


# ═══ Register ═══════════════════════════════════════════════


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("timing", help="择时引擎：扫描/实盘/校准/回放")
    sub = p.add_subparsers(dest="action", required=True)

    ps = sub.add_parser("scan", help="单次扫描")
    ps.add_argument("--symbols", type=str, help="逗号分隔的股票代码")
    ps.add_argument("--symbol", type=str, help="单只股票代码")
    ps.add_argument("--date", type=str, help="日期 YYYY-MM-DD")
    ps.add_argument(
        "--scan-type",
        default="pre_market",
        choices=["pre_market", "minute", "daily", "cross"],
    )
    ps.add_argument("--positions", type=str, help='持仓 "sym:price:qty,..."')
    ps.add_argument("--pairs", type=str, help='共振对 "sig_a+sig_b,..."')
    ps.add_argument("--json", action="store_true")
    ps.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    ps.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    ps.set_defaults(handler=_cmd_scan)

    pl = sub.add_parser("live", help="持续扫描（实盘）")
    pl.add_argument("--symbols", type=str, help="逗号分隔的股票代码")
    pl.add_argument("--symbol", type=str, help="单只股票代码")
    pl.add_argument("--trigger", default="timer", choices=["timer", "realtime"])
    pl.add_argument("--positions", type=str, help='持仓 "sym:price:qty,..."')
    pl.add_argument("--json", action="store_true")
    pl.add_argument("--realtime-server", type=str, help="通达信服务器IP")
    pl.add_argument("--realtime-port", type=int, default=7709)
    pl.add_argument("--no-bestip", action="store_true")
    pl.add_argument("--realtime-timeout", type=int, default=15)
    pl.add_argument("--no-pre-market", action="store_true")
    pl.add_argument("--no-after-hours", action="store_true")
    pl.set_defaults(handler=_cmd_live)

    pc = sub.add_parser(
        "calibrate", help="信号校准流水线 (collect → calibrate → golden)"
    )
    pc.add_argument("--symbol", default="000001", help="股票代码")
    pc.add_argument("--days", type=int, default=20, help="采集天数")
    pc.add_argument("--quick", action="store_true", help="快速测试 (5天)")
    pc.add_argument("--output", default=str(TEMP_CALIBRATION_DIR), help="输出目录")
    pc.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pc.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pc.set_defaults(handler=_cmd_calibrate)

    pg = sub.add_parser(
        "golden",
        help="从校准结果(pipeline_result.json)生成引擎配置(golden_config.json)",
    )
    pg.add_argument(
        "--input",
        default=str(TEMP_CALIBRATION_DIR / "pipeline_result.json"),
        help=f"校准结果路径 (默认 {TEMP_CALIBRATION_DIR / 'pipeline_result.json'})",
    )
    pg.add_argument(
        "--output",
        default="data_cache/golden_config.json",
        help="输出路径 (默认 data_cache/golden_config.json)",
    )
    pg.add_argument(
        "--use-default", action="store_true", help="强制使用默认校准结果路径"
    )
    pg.set_defaults(handler=_cmd_golden)

    pr = sub.add_parser("replay", help="回放验证")
    pr.add_argument("--symbol", type=str, help="股票代码 (默认 000001.SZ)")
    pr.add_argument("--date", type=str, help="日期 YYYY-MM-DD")
    pr.add_argument("--max-ticks", type=int, default=800)
    pr.add_argument("--json", action="store_true")
    pr.add_argument(
        "--background", action="store_true", help="作为后台任务提交（返回 task_id）"
    )
    pr.add_argument(
        "--timeout", type=int, default=7200, help="后台任务超时秒数（默认 7200）"
    )
    pr.set_defaults(handler=_cmd_replay)

    # ── signal (reparented from standalone signal domain) ─────────
    from . import signal as _signal_mod

    _signal_mod.register(sub)

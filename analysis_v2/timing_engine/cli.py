"""实时择时引擎 - 命令行入口

模式：
  once   单次扫描 (pre_market / minute / daily / cross)
  scan   持续扫描模式 (--trigger timer | realtime)
  replay 回放验证
"""

import argparse
import sys
from datetime import date

from .config import DEFAULT_WATCHLIST, LiveConfig, ScheduleConfig
from .engine import TimingEngine
from .output import OutputBus, PrintHandler, JSONHandler
from .position_monitor import Position


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m analysis_v2.timing_engine",
        description="实时择时引擎",
    )
    parser.add_argument("--mode", required=True,
                        choices=["once", "scan", "replay"],
                        help="运行模式")
    parser.add_argument("--symbols", default=None,
                        help="逗号分隔的股票代码 (e.g. 600519.SH,000858.SZ)")
    parser.add_argument("--symbol", default=None,
                        help="单只股票代码 (cross / replay 模式)")
    parser.add_argument("--date", default=None,
                        help="日期 (YYYY-MM-DD), 默认今天")
    parser.add_argument("--scan-type", default="pre_market",
                        choices=["pre_market", "minute", "daily", "cross"],
                        help="once 模式下的扫描类型")
    parser.add_argument("--trigger", default="timer",
                        choices=["timer", "realtime"],
                        help="scan 模式的触发方式")
    parser.add_argument("--positions", default=None,
                        help='逗号分隔的持仓 "symbol:entry_price:quantity"')
    parser.add_argument("--pairs", default=None,
                        help='逗号分隔的共振对 "signal_a+signal_b"')
    parser.add_argument("--json", action="store_true", dest="json_output",
                        help="JSON输出")
    # 实时/连接相关
    parser.add_argument("--realtime-server", default=None, dest="realtime_server",
                        help="通达信服务器IP (默认: 自动选择最佳)")
    parser.add_argument("--realtime-port", type=int, default=7709, dest="realtime_port",
                        help="通达信服务器端口 (默认: 7709)")
    parser.add_argument("--no-bestip", action="store_true", dest="no_bestip",
                        help="禁用自动选服，使用固定服务器")
    parser.add_argument("--realtime-timeout", type=int, default=15, dest="realtime_timeout",
                        help="连接超时秒数 (默认: 15)")
    parser.add_argument("--no-pre-market", action="store_true", dest="no_pre_market",
                        help="                scan 模式下跳过盘前扫描")
    parser.add_argument("--no-after-hours", action="store_true", dest="no_after_hours",
                        help="                scan 模式下跳过盘后汇总")
    # 回放
    parser.add_argument("--max-ticks", type=int, default=800, dest="max_ticks",
                        help="回放最大逐笔条数")
    return parser.parse_args(argv)


def _parse_symbols(args):
    if args.symbols:
        return [s.strip() for s in args.symbols.split(",") if s.strip()]
    if args.symbol:
        return [args.symbol]
    return list(DEFAULT_WATCHLIST)


def _parse_positions(positions_str):
    positions = []
    for token in positions_str.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.split(":")
        if len(parts) != 3:
            print(f"[WARN] 忽略无效持仓格式: {token} (需 symbol:price:qty)", file=sys.stderr)
            continue
        try:
            positions.append(Position(
                symbol=parts[0].strip(),
                entry_price=float(parts[1]),
                quantity=float(parts[2]),
            ))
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
            print(f"[WARN] 忽略无效共振对: {token} (需 signal_a+signal_b)", file=sys.stderr)
            continue
        pairs.append((parts[0].strip(), parts[1].strip(), f"{parts[0].strip()}+{parts[1].strip()}"))
    return pairs


def _build_output(args) -> OutputBus:
    bus = OutputBus()
    bus.subscribe(JSONHandler() if args.json_output else PrintHandler())
    return bus


# ── once 模式 ───────────────────────────────────────────

def run_once(args):
    symbols = _parse_symbols(args)
    scan_date = args.date or date.today().isoformat()
    output = _build_output(args)

    engine = TimingEngine(watchlist=symbols)
    from .runner import EngineRunner, TriggerEvent

    if args.positions:
        for pos in _parse_positions(args.positions):
            engine.add_position(pos)

    # 单次扫描触发器
    if args.scan_type == "pre_market":
        results = engine.scan_pre_market(scan_date)
        for sym, sr in results.items():
            from .output import OutputEvent
            output.emit(OutputEvent(type="scan", symbol=sym, timestamp=sr.timestamp, scan_result=sr))
        output.emit(OutputEvent(type="summary", symbol="", timestamp="", extra={
            "decisions": {sym: sr.daily_decision for sym, sr in results.items()},
            "summaries": {sym: sr.daily_summary for sym, sr in results.items()},
        }))

    elif args.scan_type == "cross":
        target = args.symbol or symbols[0]
        pairs = _parse_pairs(args.pairs) if args.pairs else None
        results = engine.run_cross_validate(target, pairs=pairs, date=scan_date)
        for r in results:
            from .formatter import OutputFormatter
            print(OutputFormatter.format_resonance(r))

    else:  # minute / daily
        for symbol in symbols:
            sr = engine.scan(
                symbol,
                date=scan_date,
                run_minute=(args.scan_type == "minute"),
                run_daily=(args.scan_type == "daily"),
            )
            from .output import OutputEvent
            output.emit(OutputEvent(type="scan", symbol=symbol, timestamp=sr.timestamp, scan_result=sr))


# ── scan 模式 ──────────────────────────────────────────

def run_scan(args):
    symbols = _parse_symbols(args)
    output = _build_output(args)

    engine = TimingEngine(watchlist=symbols)
    if args.positions:
        for pos in _parse_positions(args.positions):
            engine.add_position(pos)

    from .runner import EngineRunner, TimerTrigger, BarTrigger
    from ..data.abstract_data_source import DataSourceContext

    schedule_config = ScheduleConfig(
        enable_pre_market=not args.no_pre_market,
        enable_after_hours=not args.no_after_hours,
    )

    if args.trigger == "realtime":
        from ..data.mootdx_adapter import MootdxDataSource
        lc = LiveConfig(
            bestip=not args.no_bestip,
            timeout=args.realtime_timeout,
            server_host=args.realtime_server,
            server_port=args.realtime_port,
            enable_pre_market=not args.no_pre_market,
            enable_after_hours=not args.no_after_hours,
        )
        ds = MootdxDataSource(
            bestip=lc.bestip,
            timeout=lc.timeout,
            multithread=lc.multithread,
            server=(lc.server_host, lc.server_port) if lc.server_host else None,
        )
        if not ds.is_available():
            print("[ERROR] 通达信数据源不可用", file=sys.stderr)
            sys.exit(1)

        trigger = BarTrigger(symbols, ds, live_config=lc)
    else:
        trigger = TimerTrigger(symbols, config=schedule_config)

    runner = EngineRunner(engine, trigger, output)

    print(f"择时   扫描启动 — {len(symbols)} 只股票 | 触发: {args.trigger}")
    print("=" * 54)
    try:
        runner.run()
    except KeyboardInterrupt:
        print("\n已停止")


# ── replay 模式 ─────────────────────────────────────────

def run_replay(args):
    symbol = args.symbol or "000001.SZ"
    date_str = (args.date or date.today().isoformat()).replace("-", "")

    from ..data.mootdx_adapter import MootdxDataSource
    from ..realtime.replay_verifier import ReplayVerifier

    verifier = ReplayVerifier(symbol, date_str, max_ticks=args.max_ticks)
    verifier.run_baseline()
    verifier.run_replay()
    report = verifier.compare()
    verifier.print_report(report)

    if args.json_output:
        import json
        print(json.dumps({
            "symbol": report.symbol, "date": report.date,
            "baseline_count": report.baseline_count,
            "replay_count": report.replay_count,
            "matched": report.matched, "mismatched": report.mismatched,
            "missing_in_baseline": report.missing_in_baseline,
            "missing_in_replay": report.missing_in_replay,
        }, ensure_ascii=False, indent=2))


# ── 分发 ─────────────────────────────────────────────────

_MODE_MAP = {
    "once": run_once,
    "scan": run_scan,
    "replay": run_replay,
}


def main(argv=None):
    args = parse_args(argv)
    handler = _MODE_MAP.get(args.mode)
    if handler:
        handler(args)
    else:
        print(f"[ERROR] 未知模式: {args.mode}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

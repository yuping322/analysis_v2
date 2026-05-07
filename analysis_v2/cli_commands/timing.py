"""Timing domain — signal detection + timing engine (merged)."""

import argparse
import logging
import sys
from datetime import date

import pandas as pd

from ._utils import _print_table

logger = logging.getLogger(__name__)


# ═══ Signal Detection ═══════════════════════════════════════

def _cmd_signal_list(args: argparse.Namespace) -> int:
    from analysis_v2.signals.base import SignalRegistry

    names = SignalRegistry.list_all()
    if args.category:
        names = [n for n in names if getattr(SignalRegistry.get(n), "signal_type", "") == args.category]

    if args.json:
        import json
        out = []
        for name in names:
            cls = SignalRegistry.get(name)
            out.append({"name": name, "type": getattr(cls, "signal_type", ""),
                        "description": getattr(cls, "description", ""),
                        "timeframe": getattr(cls, "timeframe", "daily")})
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        if not names:
            print("No signals found")
            return 0
        rows = []
        for name in names:
            cls = SignalRegistry.get(name)
            rows.append({"name": name, "type": getattr(cls, "signal_type", ""),
                          "timeframe": getattr(cls, "timeframe", "daily"),
                          "description": getattr(cls, "description", "")})
        print(f"\nAvailable signals ({len(rows)}):")
        _print_table(pd.DataFrame(rows))
    return 0


def _cmd_signal_detect(args: argparse.Namespace) -> int:
    from analysis_v2.signals.base import SignalRegistry

    try:
        signal_cls = SignalRegistry.get(args.name)
    except KeyError as e:
        logger.error("Signal not found: %s", e)
        return 1

    signal = signal_cls(data_source=None)
    result = signal.detect(symbol=args.symbol, end_date=args.end)
    if result.empty:
        print(f"No signals detected for {args.name} on {args.symbol}")
        return 0
    if args.json:
        import json
        print(result.to_json(orient="records", indent=2, date_format="iso"))
    else:
        _print_table(result)
    return 0


def _cmd_signal_scan(args: argparse.Namespace) -> int:
    from analysis_v2.signals.base import SignalRegistry, SignalDetector

    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else [args.symbol]

    if args.category:
        names = SignalRegistry.list_by_type(args.category)
    elif args.name:
        names = [args.name]
    else:
        names = SignalRegistry.list_all()

    if not names:
        print("No signals selected for scan")
        return 1

    detector = SignalDetector.from_registry(names, data_source=None)

    if args.json:
        import json
        all_results = {}
        for sym in symbols:
            result = detector.detect_all(sym, args.end)
            all_results[sym] = result.to_dict(orient="records") if not result.empty else []
        print(json.dumps(all_results, indent=2, ensure_ascii=False))
    else:
        for sym in symbols:
            print(f"\n=== Scanning signals for {sym} ===")
            result = detector.detect_all(sym, args.end)
            if result.empty:
                print("No signals detected")
            else:
                _print_table(result)
    return 0


# ═══ Timing Engine ══════════════════════════════════════════

def _parse_symbols(args):
    from analysis_v2.timing_engine.config import DEFAULT_WATCHLIST
    if args.symbols:
        return [s.strip() for s in args.symbols.split(",") if s.strip()]
    if args.symbol:
        return [args.symbol]
    return list(DEFAULT_WATCHLIST)


def _parse_positions(positions_str):
    from analysis_v2.timing_engine.position_monitor import Position
    positions = []
    for token in positions_str.split(","):
        token = token.strip()
        if not token: continue
        parts = token.split(":")
        if len(parts) != 3:
            print(f"[WARN] 忽略无效持仓格式: {token}", file=sys.stderr)
            continue
        try:
            positions.append(Position(symbol=parts[0].strip(), entry_price=float(parts[1]), quantity=float(parts[2])))
        except ValueError:
            print(f"[WARN] 忽略无效价格/数量: {token}", file=sys.stderr)
    return positions


def _parse_pairs(pairs_str):
    pairs = []
    for token in pairs_str.split(","):
        token = token.strip()
        if not token: continue
        parts = token.split("+")
        if len(parts) != 2:
            print(f"[WARN] 忽略无效共振对: {token}", file=sys.stderr)
            continue
        pairs.append((parts[0].strip(), parts[1].strip(), f"{parts[0].strip()}+{parts[1].strip()}"))
    return pairs


def _build_output(args):
    from analysis_v2.timing_engine.output import OutputBus, PrintHandler, JSONHandler
    bus = OutputBus()
    bus.subscribe(JSONHandler() if args.json else PrintHandler())
    return bus


def _cmd_scan(args: argparse.Namespace) -> int:
    """Single-scan mode (was timing_engine --mode once)."""
    from analysis_v2.timing_engine.engine import TimingEngine
    from analysis_v2.timing_engine.runner import EngineRunner, TriggerEvent
    from analysis_v2.timing_engine.output import OutputEvent
    from analysis_v2.timing_engine.formatter import OutputFormatter

    symbols = _parse_symbols(args)
    scan_date = args.date or date.today().isoformat()
    output = _build_output(args)

    engine = TimingEngine(watchlist=symbols)
    if args.positions:
        for pos in _parse_positions(args.positions):
            engine.add_position(pos)

    if args.scan_type == "pre_market":
        results = engine.scan_pre_market(scan_date)
        for sym, sr in results.items():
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
            print(OutputFormatter.format_resonance(r))
    else:
        for symbol in symbols:
            sr = engine.scan(symbol, date=scan_date,
                             run_minute=(args.scan_type == "minute"),
                             run_daily=(args.scan_type == "daily"))
            output.emit(OutputEvent(type="scan", symbol=symbol, timestamp=sr.timestamp, scan_result=sr))
    return 0


def _cmd_live(args: argparse.Namespace) -> int:
    """Continuous scanning mode (was timing_engine --mode scan)."""
    from analysis_v2.timing_engine.engine import TimingEngine
    from analysis_v2.timing_engine.runner import EngineRunner, TimerTrigger, BarTrigger
    from analysis_v2.timing_engine.config import ScheduleConfig, LiveConfig
    from analysis_v2.data.abstract_data_source import DataSourceContext

    symbols = _parse_symbols(args)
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
            bestip=not args.no_bestip, timeout=args.realtime_timeout,
            server_host=args.realtime_server, server_port=args.realtime_port,
            enable_pre_market=not args.no_pre_market,
            enable_after_hours=not args.no_after_hours,
        )
        ds = DataSourceContext.create_realtime_source(bestip=lc.bestip, timeout=lc.timeout, multithread=lc.multithread,
                              server=(lc.server_host, lc.server_port) if lc.server_host else None)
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
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    """Run the calibration pipeline."""
    from analysis_v2.timing_engine.calibrate_pipeline import run_pipeline
    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(message)s')
    run_pipeline(symbol=args.symbol, days=args.days, quick=args.quick, output_dir=args.output)
    return 0


def _cmd_golden(args: argparse.Namespace) -> int:
    """Generate golden engine config from calibration results."""
    from analysis_v2.timing_engine.golden_config import build_golden_config, print_golden_config
    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(message)s')
    output_path = args.output
    config = build_golden_config(path=args.input, output_path=output_path)
    print_golden_config(config)
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    """Replay verification mode (was timing_engine --mode replay)."""
    from analysis_v2.timing_engine.replay_verifier import ReplayVerifier

    symbol = args.symbol or "000001.SZ"
    date_str = (args.date or date.today().isoformat()).replace("-", "")

    verifier = ReplayVerifier(symbol, date_str, max_ticks=args.max_ticks)
    verifier.run_baseline()
    verifier.run_replay()
    report = verifier.compare()
    verifier.print_report(report)

    if args.json:
        import json
        print(json.dumps({"symbol": report.symbol, "date": report.date,
                           "baseline_count": report.baseline_count,
                           "replay_count": report.replay_count,
                           "matched": report.matched, "mismatched": report.mismatched,
                           "missing_in_baseline": report.missing_in_baseline,
                           "missing_in_replay": report.missing_in_replay},
                          ensure_ascii=False, indent=2))
    return 0


# ═══ Register ═══════════════════════════════════════════════

def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("time", help="择时相关：信号检测 / 扫描 / 实盘 / 回放")
    sub = p.add_subparsers(dest="action", required=True)

    # ── signal sub-group ──
    sig = sub.add_parser("signal", help="信号检测")
    sig.add_argument("--json", action="store_true")
    sig_sub = sig.add_subparsers(dest="signal_action", required=True)

    sl = sig_sub.add_parser("list", help="列出所有信号")
    sl.add_argument("--category", type=str, help="按信号类型筛选")
    sl.add_argument("--json", action="store_true")
    sl.set_defaults(handler=_cmd_signal_list)

    sd = sig_sub.add_parser("detect", help="检测单个信号")
    sd.add_argument("--name", type=str, required=True, help="信号名称")
    sd.add_argument("--symbol", type=str, required=True, help="股票代码")
    sd.add_argument("--end", type=str, help="截止日期")
    sd.add_argument("--json", action="store_true")
    sd.set_defaults(handler=_cmd_signal_detect)

    ss = sig_sub.add_parser("scan", help="扫描标的上的所有信号")
    ss.add_argument("--symbol", type=str, help="股票代码")
    ss.add_argument("--symbols", type=str, help="股票代码列表，逗号分隔")
    ss.add_argument("--name", type=str, help="信号名称")
    ss.add_argument("--category", type=str, help="信号类别")
    ss.add_argument("--end", type=str, help="截止日期")
    ss.add_argument("--json", action="store_true")
    ss.set_defaults(handler=_cmd_signal_scan)

    # ── scan (once) ──
    ps = sub.add_parser("scan", help="单次扫描")
    ps.add_argument("--symbols", type=str, help="逗号分隔的股票代码")
    ps.add_argument("--symbol", type=str, help="单只股票代码")
    ps.add_argument("--date", type=str, help="日期 YYYY-MM-DD")
    ps.add_argument("--scan-type", default="pre_market", choices=["pre_market", "minute", "daily", "cross"])
    ps.add_argument("--positions", type=str, help='持仓 "sym:price:qty,..."')
    ps.add_argument("--pairs", type=str, help='共振对 "sig_a+sig_b,..."')
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(handler=_cmd_scan)

    # ── live (continuous) ──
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

    # ── calibrate ──
    pc = sub.add_parser("calibrate", help="信号校准流水线 (collect → calibrate → golden)")
    pc.add_argument("--symbol", default="000001", help="股票代码")
    pc.add_argument("--days", type=int, default=20, help="采集天数")
    pc.add_argument("--quick", action="store_true", help="快速测试 (5天)")
    pc.add_argument("--output", default="data", help="输出目录")
    pc.set_defaults(handler=_cmd_calibrate)

    # ── golden-config ──
    pg = sub.add_parser("golden", help="从校准结果(pipeline_result.json)生成引擎配置(golden_config.json)")
    pg.add_argument("--input", default="data/pipeline_result.json", help="校准结果路径 (默认 data/pipeline_result.json)")
    pg.add_argument("--output", default="golden_config.json", help="输出路径 (默认 golden_config.json)")
    pg.set_defaults(handler=_cmd_golden)

    # ── replay ──
    pr = sub.add_parser("replay", help="回放验证")
    pr.add_argument("--symbol", type=str, help="股票代码 (默认 000001.SZ)")
    pr.add_argument("--date", type=str, help="日期 YYYY-MM-DD")
    pr.add_argument("--max-ticks", type=int, default=800)
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(handler=_cmd_replay)

"""实时择时引擎 - 命令行入口

模式：
  once      单次扫描 (pre_market / minute / daily / cross)
  scan      持续扫描模式 (--trigger timer | realtime)
  replay    回放验证
  calibrate 一键校准模式
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
import warnings
from datetime import date

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_CALIBRATION_DIR = os.path.join(PROJECT_ROOT, "data_cache", "calibration")

# 压制第三方库的 FutureWarning / DeprecationWarning 刷屏
warnings.simplefilter("ignore", FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="py_mini_racer")
warnings.filterwarnings("ignore", message=".*pkg_resources.*deprecated.*")

from .config import DEFAULT_WATCHLIST, LiveConfig, ScheduleConfig
from .engine import TimingEngine
from .output import JSONHandler, OutputBus, PrintHandler, SQLiteHandler
from .position_monitor import Position


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m analysis_v2.timing_engine",
        description="实时择时引擎",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["once", "scan", "replay", "calibrate"],
        help="运行模式",
    )
    parser.add_argument(
        "--symbols", default=None, help="逗号分隔的股票代码 (e.g. 600519.SH,000858.SZ)"
    )
    parser.add_argument(
        "--symbol", default=None, help="单只股票代码 (cross / replay 模式)"
    )
    parser.add_argument("--date", default=None, help="日期 (YYYY-MM-DD), 默认今天")
    parser.add_argument(
        "--scan-type",
        default="pre_market",
        choices=["pre_market", "minute", "daily", "cross"],
        help="once 模式下的扫描类型",
    )
    parser.add_argument(
        "--trigger",
        default="timer",
        choices=["timer", "realtime"],
        help="scan 模式的触发方式",
    )
    parser.add_argument(
        "--positions", default=None, help='逗号分隔的持仓 "symbol:entry_price:quantity"'
    )
    parser.add_argument(
        "--pairs", default=None, help='逗号分隔的共振对 "signal_a+signal_b"'
    )
    parser.add_argument(
        "--json", action="store_true", dest="json_output", help="JSON输出"
    )
    parser.add_argument(
        "--sqlite", default=None, help="SQLite 数据库路径 (持久化到本地数据库)"
    )
    parser.add_argument(
        "--ledger",
        action="store_true",
        help="写入信号账本 (paper trading: 触发明细 + 事后归因, 见 attribution ledger-report)",
    )
    parser.add_argument(
        "--config", default=None, help="引擎配置文件 (calibrate 模式生成)"
    )
    # 实时/连接相关
    parser.add_argument(
        "--realtime-server",
        default=None,
        dest="realtime_server",
        help="通达信服务器IP (默认: 自动选择最佳)",
    )
    parser.add_argument(
        "--realtime-port",
        type=int,
        default=7709,
        dest="realtime_port",
        help="通达信服务器端口 (默认: 7709)",
    )
    parser.add_argument(
        "--no-bestip",
        action="store_true",
        dest="no_bestip",
        help="禁用自动选服，使用固定服务器",
    )
    parser.add_argument(
        "--realtime-timeout",
        type=int,
        default=15,
        dest="realtime_timeout",
        help="连接超时秒数 (默认: 15)",
    )
    parser.add_argument(
        "--no-pre-market",
        action="store_true",
        dest="no_pre_market",
        help="                scan 模式下跳过盘前扫描",
    )
    parser.add_argument(
        "--no-after-hours",
        action="store_true",
        dest="no_after_hours",
        help="                scan 模式下跳过盘后汇总",
    )
    # 动态选股
    parser.add_argument(
        "--stock-filter",
        action="store_true",
        dest="stock_filter",
        help="启用动态选股过滤",
    )
    parser.add_argument(
        "--min-volume",
        type=float,
        default=None,
        dest="min_volume",
        help="最小日均成交额（元）",
    )
    parser.add_argument(
        "--max-volatility",
        type=float,
        default=None,
        dest="max_volatility",
        help="最大日波动率",
    )
    parser.add_argument(
        "--regime",
        default=None,
        choices=["trending", "ranging", "volatile", "quiet"],
        help="市场状态，按此过滤信号",
    )
    # 校准模式
    parser.add_argument("--days", type=int, default=20, help="calibrate 模式的训练天数")
    parser.add_argument("--output", default=None, help="calibrate 模式的输出目录")
    parser.add_argument(
        "--bars-file",
        default=None,
        help="calibrate 模式: 本地 CSV 历史日线数据 (columns: date,close,open,high,low,volume,amount)",
    )
    parser.add_argument(
        "--events-file",
        default=None,
        help="calibrate 模式: 预计算的信号事件 CSV (columns: date,signal_name,direction,strength)",
    )
    # 回放
    parser.add_argument(
        "--max-ticks", type=int, default=800, dest="max_ticks", help="回放最大逐笔条数"
    )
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
            print(
                f"[WARN] 忽略无效持仓格式: {token} (需 symbol:price:qty)",
                file=sys.stderr,
            )
            continue
        try:
            positions.append(
                Position(
                    symbol=parts[0].strip(),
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
            print(
                f"[WARN] 忽略无效共振对: {token} (需 signal_a+signal_b)",
                file=sys.stderr,
            )
            continue
        pairs.append(
            (
                parts[0].strip(),
                parts[1].strip(),
                f"{parts[0].strip()}+{parts[1].strip()}",
            )
        )
    return pairs


def _build_output(args) -> OutputBus:
    bus = OutputBus()
    bus.subscribe(JSONHandler() if args.json_output else PrintHandler())
    if args.sqlite:
        bus.subscribe(SQLiteHandler(args.sqlite))
    if getattr(args, "ledger", False):
        from .output import LedgerHandler

        bus.subscribe(LedgerHandler())
    return bus


def _load_config_path(args):
    """返回 --config 参数值。未指定时自动检测 data_cache/calibration/ 下最新的 *_timing_config_*.json。"""
    if args.config:
        return args.config
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))
    default_cal_dir = os.path.join(project_root, "data_cache", "calibration")
    cal_dir = getattr(args, "output", None) or default_cal_dir
    try:
        from pathlib import Path
        files = sorted(
            (str(p) for p in Path(cal_dir).glob("*_timing_config_*.json")),
            reverse=True,
        )
        if files:
            import logging

            logging.getLogger(__name__).info("Auto-detected config: %s", files[0])
            print(f"\n  📄 配置文件: {files[0]}\n")
            return files[0]
    except Exception:
        pass
    return None


def _apply_stock_filter(args, symbols):
    """如果启用，对候选股票做动态过滤。"""
    if not args.stock_filter:
        return symbols
    try:
        from .stock_filter import StockFilter

        sf = StockFilter()
        filtered = sf.filter(
            symbols,
            min_daily_volume=args.min_volume,
            max_volatility=args.max_volatility,
        )
        removed = len(symbols) - len(filtered)
        if removed:
            print(f"[INFO] 动态选股: 移除 {removed}/{len(symbols)} 只股票")
        return filtered
    except Exception as e:
        print(f"[WARN] 动态选股失败: {e}", file=sys.stderr)
        return symbols


# ── once 模式 ───────────────────────────────────────────


def run_once(args):
    symbols = _parse_symbols(args)
    symbols = _apply_stock_filter(args, symbols)
    scan_date = args.date or date.today().isoformat()
    output = _build_output(args)
    config_path = _load_config_path(args)

    engine = TimingEngine(watchlist=symbols, config_path=config_path)

    if args.positions:
        for pos in _parse_positions(args.positions):
            engine.add_position(pos)

    if args.scan_type == "pre_market":
        results = engine.scan_pre_market(scan_date)
        for sym, sr in results.items():
            from .output import OutputEvent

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
                    "summaries": {sym: sr.daily_summary for sym, sr in results.items()},
                },
            )
        )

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
                time=None,
                run_minute=(args.scan_type == "minute"),
                run_daily=(args.scan_type == "daily"),
                regime=args.regime,
            )
            from .output import OutputEvent

            output.emit(
                OutputEvent(
                    type="scan", symbol=symbol, timestamp=sr.timestamp, scan_result=sr
                )
            )


# ── scan 模式 ──────────────────────────────────────────


def run_scan(args):
    symbols = _parse_symbols(args)
    symbols = _apply_stock_filter(args, symbols)
    output = _build_output(args)
    config_path = _load_config_path(args)

    engine = TimingEngine(watchlist=symbols, config_path=config_path)
    if args.positions:
        for pos in _parse_positions(args.positions):
            engine.add_position(pos)

    from ..data.abstract_data_source import DataSourceContext
    from .runner import BarTrigger, EngineRunner, TimerTrigger

    schedule_config = ScheduleConfig(
        enable_pre_market=not args.no_pre_market,
        enable_after_hours=not args.no_after_hours,
    )

    if args.trigger == "realtime":
        lc = LiveConfig(
            timeout=args.realtime_timeout,
            server_host=args.realtime_server or LiveConfig.server_host,
            server_port=args.realtime_port,
            enable_pre_market=not args.no_pre_market,
            enable_after_hours=not args.no_after_hours,
        )
        ds = DataSourceContext.create_realtime_source(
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

    ts = datetime.datetime.now()
    trigger_label = {"realtime": "通达信实时", "timer": "定时轮询"}.get(
        args.trigger, args.trigger
    )
    print()
    print("=" * 54)
    print("  实时择时引擎 v2")
    print(f"  启动: {ts.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  监控: {len(symbols)} 只股票  |  触发: {trigger_label}")
    print("=" * 54)
    print()
    try:
        runner.run()
    except KeyboardInterrupt:
        print("\n已停止")


# ── replay 模式 ─────────────────────────────────────────


def run_replay(args):
    symbol = args.symbol or "000001.SZ"
    date_str = (args.date or date.today().isoformat()).replace("-", "")

    from .replay_verifier import ReplayVerifier

    verifier = ReplayVerifier(symbol, date_str, max_ticks=args.max_ticks)
    verifier.run_baseline()
    verifier.run_replay()
    report = verifier.compare()
    verifier.print_report(report)

    if args.json_output:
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


# ── calibrate 模式 ─────────────────────────────────────


def run_calibrate(args):
    """一键校准 → 生成引擎配置文件。

    支持三种数据获取方式（按优先级）:
      1. --bars-file + --events-file: 完全离线，直接读本地 CSV
      2. --bars-file only: 本地 CSV 提供 bars，信号事件通过引擎扫描
      3. 无参数: 通过 DataSource 在线获取数据

    输出 timing_config.json 可直接用 --config 加载。
    """
    symbols = _parse_symbols(args)
    target = args.symbol or symbols[0]
    days = args.days
    output_dir = args.output or DEFAULT_CALIBRATION_DIR

    import json
    import os

    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)

    from .config import MINUTE_SIGNALS, PRE_MARKET_SIGNALS
    from .signal_selector import SignalSelector
    from .signal_validator import SignalValidator

    print(f"[CALIBRATE] {target} 最近 {days} 个交易日")
    print("=" * 54)

    validator = SignalValidator()
    total_events = 0

    # ── 从本地文件加载信号事件 ──────────────────────────
    if args.events_file:
        ev_df = pd.read_csv(args.events_file)
        print(f"  从 {args.events_file} 加载 {len(ev_df)} 条信号事件")
        for _, row in ev_df.iterrows():
            validator.add_event(
                str(row["signal_name"]),
                str(row["direction"]),
                float(row["strength"]),
                datetime.datetime.strptime(str(row["date"])[:10], "%Y-%m-%d"),
                0,
            )
            total_events += 1
        print(f"  加载 {total_events} 个信号事件")

    # ── 通过引擎在线扫描 ──────────────────────────────
    else:
        from ..data.abstract_data_source import DataSourceContext

        try:
            ds = DataSourceContext.get_data_source()
        except RuntimeError:
            from ..data_v2 import build_production_view

            ds = build_production_view()
            DataSourceContext.set_data_source(ds)

        from .engine import TimingEngine

        engine = TimingEngine(watchlist=[target])

        from ..core.utils import trading_days

        scan_date = args.date or date.today().isoformat()
        end_compact = scan_date.replace("-", "")
        start_compact = (
            datetime.datetime.now() - datetime.timedelta(days=days * 2)
        ).strftime("%Y%m%d")
        dates = trading_days(start=start_compact, end=end_compact)[-days:]

        for dt in dates:
            iso = dt if isinstance(dt, str) else dt.isoformat()[:10]
            try:
                sr = engine.scan(target, date=iso, run_daily=True)
                if sr.daily_signals:
                    for sig in sr.daily_signals:
                        validator.add_event(
                            sig.signal_name, sig.direction, sig.strength, iso, 0
                        )
                        total_events += 1
            except Exception:
                continue
        print(f"  收集到 {total_events} 个信号事件")

    # ── 获取 bars 数据（用于前向收益计算） ─────────────
    bars = []
    if args.bars_file:
        bf = pd.read_csv(args.bars_file)
        time_col = next(
            (c for c in ["date", "time", "timestamp", "datetime"] if c in bf.columns),
            None,
        )
        if time_col:
            bars = [
                {
                    "time": pd.Timestamp(row[time_col]).to_pydatetime()
                    if not isinstance(row[time_col], datetime.datetime)
                    else row[time_col],
                    "close": float(row["close"]),
                }
                for _, row in bf.iterrows()
            ]
            print(f"  从 {args.bars_file} 加载 {len(bars)} 根 bar")
    elif not args.events_file:
        bars_data = ds.get_stock_daily(target, count=days + 20)
        if isinstance(bars_data, pd.DataFrame) and not bars_data.empty:
            bars = [
                {
                    "time": pd.Timestamp(
                        row.get("date", row.get("datetime", row.name))
                    ).to_pydatetime()
                    if not isinstance(
                        row.get("date", row.get("datetime", row.name)),
                        datetime.datetime,
                    )
                    else row.get("date", row.get("datetime", row.name)),
                    "close": float(row["close"]),
                }
                for _, row in bars_data.iterrows()
            ]
        print(f"  下载 {len(bars)} 根 bar")

    # ── 校准 ───────────────────────────────────────────
    results = validator.calibrate(bars, min_events=3)
    validator.print_calibration(results)

    # ── 构建引擎配置 ──────────────────────────────────
    all_signals = list(PRE_MARKET_SIGNALS) + list(MINUTE_SIGNALS)
    cal_data = {}
    for name in all_signals:
        entry = results.get(name)
        if entry:
            cal_data[name] = {
                "hit_rate_1": entry.hit_rate_1,
                "n_events": entry.n_events,
                "optimal_percentile": entry.optimal_percentile,
                "sharpe_1": entry.sharpe_1,
            }
        else:
            cal_data[name] = {"hit_rate_1": 0.5, "n_events": 0}

    selector = SignalSelector()
    selector.load_calibration(cal_data)
    gs = selector.select(min_events=5)
    selector.print_golden(gs)

    engine_cfg = {
        "intraday_signals": gs.active_daily,
        "minute_signals": gs.active_minute,
        "signal_weights": gs.weight_map,
        "anti_signals": [s.name for s in gs.minute + gs.daily if s.tier == "anti"],
    }
    per_signal = {}
    for s in gs.minute + gs.daily:
        if s.tier == "predictive" and s.hit_rate > 0:
            per_signal[s.name] = round(max(0.1, 0.3 - (s.hit_rate - 0.5) * 0.6), 2)
        elif s.tier == "anti" and s.hit_rate > 0:
            per_signal[s.name] = 0.15
    if per_signal:
        engine_cfg["per_signal_min_strength"] = per_signal

    config = {
        "meta": {
            "generated_at": datetime.datetime.now().isoformat(),
            "symbol": target,
            "training_days": days,
            "total_events": total_events,
        },
        "engine": engine_cfg,
    }

    date_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_sym = target.replace(".", "_")
    config_file = f"{output_dir}/{safe_sym}_timing_config_{date_str}.json"
    with open(config_file, "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    # Also save a date-less "latest" copy for easy reference
    latest_file = f"{output_dir}/{safe_sym}_timing_config.json"
    with open(latest_file, "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"\n  ✅ 引擎配置已生成: {config_file}")
    print("  📖 使用方式:")
    print(
        f"     python -m analysis_v2.timing_engine once --symbol {target} --config {config_file}"
    )
    print("     python -m analysis_v2.timing_engine scan")
    print("\n  💡 离线场景:")
    print(f"     在有网络的机器上扫一次 → 把 {output_dir}/ 目录拷贝过来")
    print("     --events-file events.csv --bars-file bars.csv（本地 CSV 直接跑校准）")


# ── 分发 ─────────────────────────────────────────────────

_MODE_MAP = {
    "once": run_once,
    "scan": run_scan,
    "replay": run_replay,
    "calibrate": run_calibrate,
}


def main(argv=None):
    args = parse_args(argv)
    handler = _MODE_MAP.get(args.mode)
    if handler:
        handler(args)
    else:
        print(f"[ERROR] 未知模式: {args.mode}", file=sys.stderr)
        sys.exit(1)


def cli_run(args: argparse.Namespace) -> int:
    """CLI bridge: called by analysis-v2 timing subcommands."""
    mode = args.mode
    if mode == "scan":
        run_once(args)
    elif mode == "live":
        run_scan(args)
    elif mode == "replay":
        run_replay(args)
    elif mode == "calibrate":
        run_calibrate(args)
    return 0


if __name__ == "__main__":
    main()

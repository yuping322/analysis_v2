"""
Realtime tick data pipeline — end-to-end demonstration.

Usage:
    cd analysis_v2
    python -m realtime.demo

Requires:
    pip install mootdx
    Running market hours for real data, or uses demo mode with simulated ticks.

Demo flow:
    1. Initialize MootdxDataSource with RealTimeMixin
    2. Subscribe to tick data for 3 stocks
    3. Feed into TickBuffer
    4. BarBuilder synthesizes OHLCV bars
    5. RealtimeSignalRunner bridges to signal detection
    6. Print statistics
"""

from __future__ import annotations

import logging
import time
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("realtime.demo")

# Suppress mootdx debug logs
logging.getLogger("mootdx").setLevel(logging.WARNING)


def run_demo(mode: str = "auto", duration: int = 30):
    """Run the realtime pipeline demo.

    Args:
        mode: "auto" = try real, fallback to sim. "sim" = simulated only.
        duration: How many seconds to run (real mode only).
    """
    from ..data.abstract_data_source import DataSourceContext
    from .bar_builder import BarBuilder
    from .signal_runner import HybridDataSource, RealtimeSignalRunner
    from .tick_buffer import TickBuffer

    symbols = ["000001", "600036"]
    stats = {"tick_count": 0, "bar_count": 0, "start_time": time.time()}

    # --- Pipeline components ---
    tick_buffer = TickBuffer(max_ticks=5000)
    bar_builder = BarBuilder(freqs=["1min", "5min"])
    signal_runner = RealtimeSignalRunner()

    def on_bar(bar):
        stats["bar_count"] += 1
        print(
            f"  📊 BAR {bar.symbol} {bar.freq}: "
            f"O={bar.open:.2f} H={bar.high:.2f} L={bar.low:.2f} "
            f"C={bar.close:.2f} V={bar.volume}"
        )

    bar_builder.on_bar_completed = on_bar

    # --- Handle mode: sim mode should skip TDX connection ---
    if mode == "sim":
        print("🎯 Running in simulation mode (no TDX connection)...")
        return _run_simulation(bar_builder, tick_buffer, duration=duration)

    # --- Data source ---
    print("🚀 Initializing realtime data source...")
    ds = DataSourceContext.create_realtime_source(
        bestip=False,
        timeout=8,
        multithread=False,
        server=("110.41.147.114", 7709),
    )

    if not ds.is_available():
        print("⚠️  mootdx server unreachable, running simulation mode...")
        return _run_simulation(bar_builder, tick_buffer, duration=10)

    print("✅ Connected to TDX server")

    # --- Tick callback ---
    def on_tick(symbol: str, df):
        n = len(df)
        stats["tick_count"] += n
        tick_buffer.append(symbol, df)
        bar_builder.on_ticks_batch(symbol, df)

    # --- Subscribe ---
    ds.subscribe_ticks(symbols, on_tick)

    print(f"\n📡 Subscribed to {symbols}")
    print(f"⏱  Collecting data for {duration}s...\n")

    # Wait for data
    for i in range(duration):
        time.sleep(1)
        if i % 5 == 0:
            tc = tick_buffer.tick_counts
            print(f"   [{i + 1}s] ticks: {tc}")

    # --- Cleanup ---
    ds.unsubscribe()
    bar_builder.flush()

    print(f"\n{'=' * 50}")
    print("📊 DEMO RESULTS")
    print(f"{'=' * 50}")
    print(f"   Total ticks: {stats['tick_count']}")
    print(f"   Total bars:  {stats['bar_count']}")
    print(f"   Duration:    {time.time() - stats['start_time']:.1f}s")
    print(f"   Per-symbol tick counts: {tick_buffer.tick_counts}")

    # Try HybridDataSource
    print("\n🔌 Testing HybridDataSource...")
    original = DataSourceContext.get_data_source()
    hybrid = HybridDataSource(original, signal_runner)
    DataSourceContext.set_data_source(hybrid)
    print("   HybridDataSource set as global source ✅")

    print(f"\n{'=' * 50}")
    print("🏁 Demo complete!")
    return stats


def _run_simulation(bar_builder, tick_buffer, duration=10):
    """Run with simulated tick data when no connection."""
    from datetime import timedelta

    from analysis_v2.core.types import TickEvent

    symbols = ["000001", "600036"]
    base_time = datetime.now().replace(minute=0, second=0, microsecond=0)
    tick_count = 0
    bar_count = 0

    print(f"\n🔄 Simulating {duration}s of tick data...\n")

    for i in range(duration * 2):
        for sym_idx, symbol in enumerate(symbols):
            price = 10.0 + sym_idx * 28 + (i * 0.01)
            ts = base_time + timedelta(seconds=i)
            tick = TickEvent(
                symbol=symbol,
                price=price,
                volume=1000 + i * 10,
                amount=price * (1000 + i * 10),
                timestamp=ts,
            )
            tick_count += 1
            bar_builder.on_tick(tick)

        if i % 5 == 0:
            tc = {s: tick_count // len(symbols) for s in symbols}
            print(f"   [{i // 2}s] ticks: ~{tc}")

    bar_builder.flush()

    print(f"\n{'=' * 50}")
    print("📊 SIMULATION RESULTS")
    print(f"{'=' * 50}")
    print(f"   Total ticks generated: {tick_count}")
    print(f"{'=' * 50}")
    print("🏁 Demo complete!")
    return {
        "tick_count": tick_count,
        "bar_count": len(bar_builder._bars) if hasattr(bar_builder, "_bars") else 0,
    }


def replay_history(
    symbol: str = "000001", date: str = "20260428", max_ticks: int = 800
) -> dict:
    """用通达信真实历史逐笔数据回放仿真。

    从 mootdx 获取指定股票、指定日期的历史逐笔成交数据，
    回放经过 TickBuffer → BarBuilder 管道，验证端到端正确性。

    Args:
        symbol: 股票代码
        date: 日期 YYYYMMDD
        max_ticks: 最大获取 tick 数量

    Returns:
        统计信息 dict
    """
    from analysis_v2.core.types import TickEvent

    from ..data.abstract_data_source import DataSourceContext
    from .bar_builder import BarBuilder
    from .tick_buffer import TickBuffer

    ds = DataSourceContext.create_realtime_source(
        bestip=False,
        timeout=8,
        multithread=False,
        server=("110.41.147.114", 7709),
    )
    if not ds.is_available():
        print("❌ mootdx server unreachable")
        return {"error": "mootdx server unreachable"}

    client = ds._get_client()
    code = symbol.split(".", maxsplit=1)[0]
    import pandas as pd

    try:
        result = client.transactions(
            symbol=code,
            start=0,
            offset=max_ticks,
            date=date,
        )
    except Exception as e:
        print(f"❌ Failed to fetch history: {e}")
        return {"error": str(e)}

    if result is None:
        print(f"❌ No data for {symbol} on {date}")
        return {"error": "no data"}

    df = pd.DataFrame(result)
    if df.empty:
        print(f"❌ Empty data for {symbol} on {date}")
        return {"error": "empty data"}

    print(f"\n📥 获取到 {symbol} {date} 的 {len(df)} 笔逐笔成交")
    print(f"   列: {list(df.columns)}")
    print(f"   价格范围: {df['price'].min():.2f} ~ {df['price'].max():.2f}")
    print(f"   时间范围: {df['time'].iloc[0]} ~ {df['time'].iloc[-1]}")

    # 管道
    buf = TickBuffer(max_ticks=10000)
    bb = BarBuilder(freqs=["1min", "5min"])
    bars = []
    bb.on_bar_completed = bars.append

    # 转换为 TickEvent 并回放
    tick_count = 0
    for _, row in df.iterrows():
        try:
            time_str = str(row["time"])
            parts = time_str.split(":")
            h, m = int(parts[0]), int(parts[1])
            ts = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)

            tick = TickEvent(
                symbol=code,
                price=float(row["price"]),
                volume=int(row["vol"]),
                amount=float(row["price"]) * int(row["vol"]),
                timestamp=ts,
                direction={0: "neutral", 1: "buy", 2: "sell"}.get(
                    int(row.get("buyorsell", 0)), "neutral"
                ),
            )
            tick_count += 1

            # 通过管道
            buf.append(
                code,
                pd.DataFrame(
                    [
                        {
                            "price": tick.price,
                            "vol": tick.volume,
                            "amount": tick.amount,
                            "time": h * 10000 + m * 100,
                        }
                    ]
                ),
            )
            bb.on_tick(tick)

        except (ValueError, TypeError, KeyError):
            continue

    bb.flush()

    # 统计
    print(f"\n{'=' * 50}")
    print(f"📊 回放结果 — {symbol} {date}")
    print(f"{'=' * 50}")
    print(f"   总 tick 数:     {tick_count}")
    print(f"   缓冲区 tick 数: {sum(buf.tick_counts.values())}")
    print(f"   生成 bar 数:    {len(bars)}")
    print(f"   1min bars:      {sum(1 for b in bars if b.freq == '1min')}")
    print(f"   5min bars:      {sum(1 for b in bars if b.freq == '5min')}")

    if bars:
        print("\n   最近 3 个 bar:")
        for b in bars[-3:]:
            print(
                f"     {b.timestamp.strftime('%H:%M')} {b.freq:4s} "
                f"O={b.open:.2f} H={b.high:.2f} L={b.low:.2f} "
                f"C={b.close:.2f} V={b.volume}"
            )

    print(f"\n{'=' * 50}")
    print("🏁 回放完成!")
    return {
        "tick_count": tick_count,
        "bar_count": len(bars),
        "bars_1min": sum(1 for b in bars if b.freq == "1min"),
        "bars_5min": sum(1 for b in bars if b.freq == "5min"),
    }


def _patch_trading_calendar():
    """Pre-warm: 阻止慢速的 get_trading_calendar 调用。"""
    import pandas as pd

    from ..data import DataSourceContext

    try:
        ds = DataSourceContext.get_data_source()
        ds.get_trading_calendar = lambda **kw: pd.DatetimeIndex([])
        if hasattr(ds, "_sources"):
            for src in ds._sources.values():
                if hasattr(src, "get_trading_calendar"):
                    src.get_trading_calendar = lambda **kw: pd.DatetimeIndex([])
    except RuntimeError:
        pass


def _verify_one(symbol: str, date: str, max_ticks: int, silent: bool = False) -> dict:
    """单只股票验证（静默模式用于并行）。"""
    import time

    from .replay_verifier import ReplayVerifier

    if not silent:
        print(f"\n{'=' * 60}\n  [{symbol}]\n{'=' * 60}")

    verifier = ReplayVerifier(symbol=symbol, date=date, max_ticks=max_ticks)
    try:
        if not silent:
            print("\n📊  阶段一: 跑数据库 Baseline...")
        t0 = time.time()
        verifier.run_baseline()
        bl = verifier._baseline
        bl_m = len(bl.minute_signals) if bl else 0
        bl_d = len(bl.daily_signals) if bl else 0
        if not silent:
            print(
                f"     Baseline 完成: {bl_m} 个分钟信号, {bl_d} 个日线信号 "
                f"({time.time() - t0:.1f}s)"
            )

        if not silent:
            print("\n🔄  阶段二: 增量回放...")
        t0 = time.time()
        verifier.run_replay()
        if not silent:
            print(
                f"     回放完成: {len(verifier._bar_timeline)} 根 bar "
                f"({time.time() - t0:.1f}s)"
            )

        if not silent:
            print("\n⚖️   阶段三: 对比验证...")
        report = verifier.compare()
        if not silent:
            ReplayVerifier.print_report(report)
            verifier.print_timeline()
    except Exception as e:
        if not silent:
            print(f"  ❌ 验证失败: {type(e).__name__}: {e}")
        verifier.close()
        return {
            "symbol": symbol,
            "date": date,
            "ticks": max_ticks,
            "baseline_count": 0,
            "replay_count": 0,
            "matched": 0,
            "mismatched": 0,
            "missing_in_baseline": 0,
            "missing_in_replay": 0,
        }

    verifier.close()
    return {
        "symbol": symbol,
        "date": date,
        "ticks": max_ticks,
        "baseline_count": report.baseline_count,
        "replay_count": report.replay_count,
        "matched": report.matched,
        "mismatched": report.mismatched,
        "missing_in_baseline": report.missing_in_baseline,
        "missing_in_replay": report.missing_in_replay,
    }


def verify_replay(
    symbol: str = "000001", date: str = "20260428", max_ticks: int = 800
) -> dict:
    """回放逐笔成交数据，运行增量信号检测，并与数据库基线对比验证。

    Usage:
        python -m realtime.demo verify 000001 20260428 200

    Returns:
        统计信息 dict
    """
    _patch_trading_calendar()
    print(f"\n🔍 实时因子验证: {symbol} {date} (max_ticks={max_ticks})")
    print(f"{'=' * 60}")
    return _verify_one(symbol, date, max_ticks, silent=False)


def batch_verify(
    symbols_str: str = "watchlist", date: str = "20260428", max_ticks: int = 800
) -> list:
    """批量验证多只股票，每只输出独立对比报告 + 逐bar时间线 + 汇总表格。
    超过 8 只自动启用 4 线程并行加速。

    Usage:
        python -m realtime.demo verify 000001,600036,000858 20260428
        python -m realtime.demo verify watchlist 20260428

    Args:
        symbols_str: 逗号分隔股票代码 或 "watchlist"（使用配置中的默认自选股）
        date: 日期 YYYYMMDD
        max_ticks: 每只股票最大逐笔数量

    Returns:
        每只股票的验证统计列表
    """
    from .config import DEFAULT_WATCHLIST

    if symbols_str.lower() == "watchlist":
        symbols = [s.split(".")[0] for s in DEFAULT_WATCHLIST]
    else:
        symbols = [s.strip() for s in symbols_str.split(",") if s.strip()]

    print(f"\n🔍 批量实时因子验证: {len(symbols)} 只股票, {date}")
    print(f"{'=' * 60}")

    all_stats = []
    for symbol in symbols:
        s = _verify_one(symbol, date, max_ticks, silent=False)
        all_stats.append(s)

    # ── 汇总表格 ──
    print(f"\n{'=' * 72}")
    print(f"  📊 批量验证汇总 ({len(symbols)} stocks)")
    print(f"{'=' * 72}")
    hdr = (
        f"  {'Symbol':<8} {'Baseline':>8} {'Replay':>8} {'Match':>8} "
        f"{'Mismatch':>8} {'BL Only':>8} {'RP Only':>8}"
    )
    sep = (
        f"  {'-' * 6:<8} {'-' * 6:>8} {'-' * 6:>8} {'-' * 6:>8} "
        f"{'-' * 6:>8} {'-' * 6:>8} {'-' * 6:>8}"
    )
    print(hdr)
    print(sep)

    t_bl = t_rp = t_m = t_mm = t_blo = t_rpo = 0
    for s in all_stats:
        bl = s.get("baseline_count", 0)
        rp = s.get("replay_count", 0)
        m = s.get("matched", 0)
        mm = s.get("mismatched", 0)
        blo = s.get("missing_in_replay", 0)
        rpo = s.get("missing_in_baseline", 0)
        t_bl += bl
        t_rp += rp
        t_m += m
        t_mm += mm
        t_blo += blo
        t_rpo += rpo
        print(f"  {s['symbol']:<8} {bl:>8} {rp:>8} {m:>8} {mm:>8} {blo:>8} {rpo:>8}")

    print(sep)
    print(
        f"  {'TOTAL':<8} {t_bl:>8} {t_rp:>8} {t_m:>8} {t_mm:>8} {t_blo:>8} {t_rpo:>8}"
    )
    print(f"{'=' * 72}")

    return all_stats


def multi_day_batch_verify(
    symbols_str: str = "watchlist",
    start_date: str = "20260424",
    end_date: str = "20260430",
) -> None:
    """多日批量验证：对指定日期范围内每个交易日运行信号检测，
    产出日间一致性分析报告（含信号密度、重复触发率、方向比等质量指标）。

    Usage:
        python -m analysis_v2.realtime.demo verify 000001 20260424-20260430
        python -m analysis_v2.realtime.demo verify 000001,600036 20260424-20260430
        python -m analysis_v2.realtime.demo verify watchlist 20260424-20260430
    """
    from .config import DEFAULT_WATCHLIST
    from .multi_day_verifier import MultiDayVerifier, generate_calendar_dates

    if symbols_str.lower() == "watchlist":
        symbols = [s.split(".")[0] for s in DEFAULT_WATCHLIST]
    else:
        symbols = [s.strip() for s in symbols_str.split(",") if s.strip()]

    dates = generate_calendar_dates(start_date, end_date)

    print(
        f"\n🔍 多日批量信号验证: {len(symbols)} 只股票, {len(dates)} 天 "
        f"({start_date} → {end_date})"
    )
    print(f"{'=' * 60}")

    mv = MultiDayVerifier(symbols=symbols, dates=dates)
    mv.run()
    mv.print_report()


if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "auto"

    if mode == "verify":
        symbols_str = sys.argv[2] if len(sys.argv) > 2 else "watchlist"
        date_arg = sys.argv[3] if len(sys.argv) > 3 else "20260428"
        max_ticks = int(sys.argv[4]) if len(sys.argv) > 4 else 800

        # Detect date range "20260424-20260430"
        from .multi_day_verifier import detect_date_range

        dr = detect_date_range(date_arg) if "-" in date_arg else None
        if dr:
            multi_day_batch_verify(
                symbols_str=symbols_str, start_date=dr[0], end_date=dr[1]
            )
        elif "," in symbols_str or symbols_str.lower() == "watchlist":
            batch_verify(symbols_str=symbols_str, date=date_arg, max_ticks=max_ticks)
        else:
            verify_replay(symbol=symbols_str, date=date_arg, max_ticks=max_ticks)
    elif mode in ("replay", "history"):
        symbol = sys.argv[2] if len(sys.argv) > 2 else "000001"
        date = sys.argv[3] if len(sys.argv) > 3 else "20260428"
        replay_history(symbol=symbol, date=date)
    elif mode == "calibrate":
        from .calibrate_pipeline import run_pipeline

        days = int(sys.argv[2]) if len(sys.argv) > 2 else 20
        run_pipeline(
            symbol=sys.argv[3] if len(sys.argv) > 3 else "000001",
            days=days,
            quick="--quick" in sys.argv,
        )
    elif mode == "calibrate-quick":
        from .calibrate_pipeline import run_pipeline

        run_pipeline(days=5, quick=True)
    else:
        duration = int(sys.argv[2]) if len(sys.argv) > 2 else 30
        run_demo(mode=mode, duration=duration)

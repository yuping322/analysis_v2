"""场景5: 回放验证 — 端到端示例

回放历史逐笔成交数据，通过 BarBuilder 合成 K 线，
对比实时合成结果与基线数据，验证信号一致性。

运行:
    python tests/timing_engine_scenarios/test_05_replay.py
    pytest tests/timing_engine_scenarios/test_05_replay.py -v
"""

import sys
from pathlib import Path

_proj_root = str(Path(__file__).resolve().parents[2])
if _proj_root not in sys.path:
    sys.path.insert(0, _proj_root)

import datetime
from unittest.mock import patch

import pandas as pd
import numpy as np

from analysis_v2.timing_engine import (
    TimingEngine, ScanResult, OutputBus, OutputEvent,
)
from analysis_v2.data.abstract_data_source import DataSourceContext
from tests.test_intraday_signals import MockMinuteDataSource

DataSourceContext.set_data_source(MockMinuteDataSource())


def _generate_ticks(n_ticks=200, seed=42):
    """生成模拟逐笔成交数据"""
    np.random.seed(seed)
    base_price = 100.0
    ticks = []
    # 从 09:30 开始，每 2-10 秒一笔
    current_time = datetime.datetime(2026, 4, 30, 9, 30, 0)
    price = base_price

    for i in range(n_ticks):
        delta = np.random.randint(2, 10)
        current_time += datetime.timedelta(seconds=delta)
        if current_time >= datetime.datetime(2026, 4, 30, 15, 0, 0):
            break

        # 价格随机游走
        ret = np.random.normal(0, 0.001)
        price *= (1 + ret)

        # 方向
        direction = np.random.choice(["buy", "sell", "neutral"], p=[0.4, 0.4, 0.2])

        ticks.append({
            "symbol": "600519.SH",
            "price": round(price, 2),
            "volume": int(np.random.randint(100, 5000)),
            "amount": round(price * np.random.randint(100, 5000), 2),
            "timestamp": current_time,
            "direction": direction,
        })
    return ticks


def demo_replay():
    """端到端回放验证演示"""
    from analysis_v2.timing_engine import BarBuilder, BarEvent

    print("=" * 60)
    print("  场景5: 回放验证 — 逐笔回放+K线合成")
    print("=" * 60)

    # 1. 生成模拟逐笔数据
    ticks = _generate_ticks(200)
    print(f"\n  生成 {len(ticks)} 笔逐笔成交")
    print(f"  时间范围: {ticks[0]['timestamp'].strftime('%H:%M:%S')} - "
          f"{ticks[-1]['timestamp'].strftime('%H:%M:%S')}")
    print(f"  价格范围: {min(t['price'] for t in ticks):.2f} - "
          f"{max(t['price'] for t in ticks):.2f}")

    # 2. BarBuilder 合成 K 线
    built_bars = []

    def on_bar(bar):
        built_bars.append(bar)
        print(f"  [Bar] {bar.timestamp.strftime('%H:%M'):>5s} "
              f"O={bar.open:.2f} H={bar.high:.2f} "
              f"L={bar.low:.2f} C={bar.close:.2f} "
              f"V={bar.volume}")

    builder = BarBuilder(freqs=["5min"])
    builder.on_bar_completed = on_bar

    # 3. 喂入逐笔
    print("\n  回放逐笔 → 合成 5min K 线...")
    for tick in ticks:
        from analysis_v2.timing_engine import TickEvent
        te = TickEvent(
            symbol=tick["symbol"],
            price=tick["price"],
            volume=tick["volume"],
            amount=tick["amount"],
            timestamp=tick["timestamp"],
            direction=tick["direction"],
        )
        builder.on_tick(te)
    builder.flush()
    print(f"\n  共合成 {len(built_bars)} 根 K 线")

    # 4. 用合成 K 线触发信号扫描
    if built_bars:
        engine = TimingEngine(watchlist=["600519.SH"])
        print("\n  对合成 K 线执行信号扫描...")
        for bar in built_bars:
            if bar.freq == "5min":
                # 模拟 bar 事件触发 scan
                ts = bar.timestamp.strftime("%Y-%m-%d")
                tm = bar.timestamp.strftime("%H:%M")
                # 用 patch 模拟日线信号
                with patch.object(engine.daily_orchestrator, "detect_all") as mock_d:
                    mock_d.return_value = {"600519.SH": []}
                    sr = engine.scan(
                        "600519.SH",
                        date=ts,
                        time=tm,
                        run_minute=True,
                    )
                if sr.minute_decision:
                    print(f"    {tm} → {sr.minute_decision.direction.upper():8s} "
                          f"置信度={sr.minute_decision.confidence:.0%}")
                else:
                    print(f"    {tm} → NEUTRAL   (无有效分钟信号)")

    # 5. 对比合成数据 vs 基线（MockMinuteDataSource 原始数据）
    print("\n  >> 一致性验证:")
    mock_ds = MockMinuteDataSource()
    baseline = mock_ds.get_stock_minute("600519.SH", "2026-04-30", "5min")
    replay_close = [b.close for b in built_bars]
    if len(replay_close) <= len(baseline):
        baseline_close = baseline["close"].iloc[:len(replay_close)].values
        diffs = abs(np.array(replay_close) - baseline_close)
        avg_diff = np.mean(diffs)
        print(f"    基线 K 线数: {len(baseline)}")
        print(f"    合成 K 线数: {len(built_bars)}")
        print(f"    收盘价平均偏差: {avg_diff:.4f}")
        if avg_diff < 5.0:
            print("    ✓ 合成精度在合理范围内")
        else:
            print("    ⚠ 偏差较大，需检查逐笔合成逻辑")
    else:
        print(f"    基线 {len(baseline)} 根 vs 合成 {len(built_bars)} 根")
        print("    ⚠ K 线数量不匹配（回放数据长度不同）")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    demo_replay()


# ── pytest 入口 ──────────────────────────────────────────

def test_replay_pipeline():
    from analysis_v2.timing_engine import BarBuilder, TickEvent

    ticks = _generate_ticks(50)
    bars = []

    def on_bar(bar):
        bars.append(bar)

    builder = BarBuilder(freqs=["5min"])
    builder.on_bar_completed = on_bar

    for t in ticks:
        te = TickEvent(
            symbol=t["symbol"], price=t["price"], volume=t["volume"],
            amount=t["amount"], timestamp=t["timestamp"], direction=t["direction"],
        )
        builder.on_tick(te)
    builder.flush()

    assert len(bars) > 0
    for bar in bars:
        assert bar.open > 0
        assert bar.high >= bar.low
        assert bar.volume >= 0

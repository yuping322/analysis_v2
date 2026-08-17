"""
完整工作流示例 — 从选股到操作建议的全链路演示（模拟数据版）。

无需外部数据源，所有核心逻辑使用模拟数据演示。
展示:
  1. StockFilter 动态选股
  2. SignalSelector + Calibration 信号筛选
  3. VotingAggregator per-signal threshold + 加权投票
  4. PositionMonitor 持仓追踪 + 仓位建议
  5. SQLiteHandler 持久化
  6. MarketRegime 状态过滤（含真实检测逻辑）
  7. SignalAccumulator 跨周期信号累积（可选）
  8. TimingEngine scan() 全流程
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
from datetime import date, datetime

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))


# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−
# 第一步: 动态选股 — 从候选池中过滤
# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−


def demo_stock_filter():
    print("\n" + "=" * 60)
    print("  Step 1: 动态选股 (StockFilter)")
    print("=" * 60)

    # StockFilter 需要一个 data_source 获取日线数据，
    # 如果 DataSourceContext 没有设置，它会尝试自动创建。
    # 这里我们模拟调用过程（实际使用需要数据源在线）。
    candidates = ["000001.SZ", "600519.SH", "000858.SZ", "600036.SH"]

    print(f"  候选股票: {', '.join(candidates)}")
    print("  过滤条件: min_daily_volume=50_000_000, max_volatility=0.08")
    print("  → 调用 StockFilter.filter(candidates, ...)")
    print("  （跳过实际过滤，需数据源在线）")

    # 模拟过滤结果
    filtered = candidates
    print(f"  过滤后: {', '.join(filtered)}")
    return filtered


# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−
# 第二步: 校准 & 信号筛选
# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−


def demo_calibration():
    print("\n" + "=" * 60)
    print("  Step 2: 信号校准 & GoldenSignal 筛选")
    print("=" * 60)

    # 模拟校准结果
    # 每个信号: hit_rate_1 是 1 根 K 线后的方向正确率
    # predictive  = hit_rate >= 55% 且 n_events >= 5
    # anti        = hit_rate < 45%
    # noise/rare  = 中间或数据不足
    calibration_data = {
        "golden_cross": {
            "hit_rate_1": 0.68,
            "n_events": 20,
            "optimal_percentile": 0.80,
            "sharpe_1": 0.55,
        },
        "ma_cross": {
            "hit_rate_1": 0.58,
            "n_events": 15,
            "optimal_percentile": 0.70,
            "sharpe_1": 0.40,
        },
        "super_trend": {
            "hit_rate_1": 0.65,
            "n_events": 22,
            "optimal_percentile": 0.85,
            "sharpe_1": 0.52,
        },
        "macd_cross": {
            "hit_rate_1": 0.55,
            "n_events": 12,
            "optimal_percentile": 0.65,
            "sharpe_1": 0.30,
        },
        "volume_climax": {
            "hit_rate_1": 0.52,
            "n_events": 8,
            "optimal_percentile": 0.70,
            "sharpe_1": 0.35,
        },
        "rsi_signal": {
            "hit_rate_1": 0.48,
            "n_events": 25,
            "optimal_percentile": 0.60,
            "sharpe_1": 0.20,
        },
        "boll_breakout": {
            "hit_rate_1": 0.42,
            "n_events": 10,
            "optimal_percentile": 0.50,
            "sharpe_1": 0.10,
        },
    }

    from analysis_v2.timing_engine.signal_selector import SignalSelector

    selector = SignalSelector()
    selector.load_calibration(calibration_data)
    gs = selector.select(min_events=5)

    selector.print_golden(gs)
    print("\n  predictive 信号（实战用）:")
    print(f"    日线: {', '.join(gs.active_daily) if gs.active_daily else '(无)'}")
    print(f"    分钟: {', '.join(gs.active_minute) if gs.active_minute else '(无)'}")
    print(f"  权重映射: { {k: round(v, 2) for k, v in gs.weight_map.items()} }")

    return calibration_data


# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−
# 第三步: Per-Signal Strength Threshold 演示
# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−


def demo_per_signal_threshold():
    print("\n" + "=" * 60)
    print("  Step 3: Per-Signal Strength Threshold")
    print("=" * 60)

    # 模拟一组信号结果，包含 strength 不同的情况
    from collections import namedtuple

    from analysis_v2.timing_engine.voting import VotingAggregator

    MockResult = namedtuple(
        "MockResult", "signal_name direction strength symbol date signal_type"
    )

    signals = [
        MockResult("golden_cross", "buy", 0.35, "000001", date.today(), "trend"),
        MockResult("ma_cross", "buy", 0.28, "000001", date.today(), "trend"),
        MockResult("super_trend", "buy", 0.42, "000001", date.today(), "trend"),
        MockResult("rsi_signal", "sell", 0.55, "000001", date.today(), "oscillator"),
        MockResult("volume_climax", "sell", 0.30, "000001", date.today(), "volume"),
    ]

    # 不带 per-signal threshold
    voter_default = VotingAggregator(thresholds=None)
    summary = voter_default.aggregate(signals)
    print(
        f"  默认阈值 (strength_threshold={voter_default._thresholds.strength_threshold}):"
    )
    print(f"    有效信号: {summary.buy_count + summary.sell_count}/{len(signals)}")
    print(
        f"    Hold(被过滤): {sum(1 for s in signals if s.strength < 0.3)} (strength < 0.3)"
    )

    # 带 per-signal threshold
    voter_calibrated = VotingAggregator(
        per_signal_min_strength={
            "golden_cross": 0.25,  # 高命中率，低阈值 = 更容易触发
            "ma_cross": 0.30,
            "super_trend": 0.20,  # 高命中率，更低阈值
            "rsi_signal": 0.50,  # 低命中率，高阈值 = 必须强信号才触发
            "volume_climax": 0.35,
        },
    )
    summary2 = voter_calibrated.aggregate(signals)
    print("\n  校准阈值 (per-signal):")
    for s in signals:
        thr = voter_calibrated._per_signal_min_strength.get(s.signal_name, 0.3)
        passed = s.strength >= thr
        print(
            f"    {s.signal_name:20s} strength={s.strength:.2f}  threshold={thr:.2f}  {'✓' if passed else '✗'}"
        )
    print(f"    有效信号: {summary2.buy_count + summary2.sell_count}/{len(signals)}")

    return voter_calibrated


# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−
# 第四步: 加权投票决策
# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−


def demo_voting(voter_calibrated):
    print("\n" + "=" * 60)
    print("  Step 4: 加权投票决策 (VotingAggregator)")
    print("=" * 60)

    from collections import namedtuple

    MockResult = namedtuple(
        "MockResult", "signal_name direction strength symbol date signal_type"
    )

    # 场景 A: 强烈买入
    print("  ── 场景 A: 强烈买入 ──")
    bull_signals = [
        MockResult("golden_cross", "buy", 0.85, "000001", date.today(), "trend"),
        MockResult("ma_cross", "buy", 0.72, "000001", date.today(), "trend"),
        MockResult("super_trend", "buy", 0.90, "000001", date.today(), "trend"),
        MockResult("macd_cross", "buy", 0.65, "000001", date.today(), "trend"),
    ]
    summary = voter_calibrated.aggregate(bull_signals)
    decision = voter_calibrated.decide(summary)
    print(f"    Buy: {summary.buy_count}  Sell: {summary.sell_count}")
    print(f"    决策: {decision.direction}  置信度: {decision.confidence:.1%}")
    print(f"    理由: {decision.reasons[0]}")

    # 场景 B: 矛盾信号
    print("\n  ── 场景 B: 矛盾信号 ──")
    mixed_signals = [
        MockResult("golden_cross", "buy", 0.60, "000001", date.today(), "trend"),
        MockResult("rsi_signal", "sell", 0.75, "000001", date.today(), "oscillator"),
        MockResult("volume_climax", "sell", 0.65, "000001", date.today(), "volume"),
    ]
    summary2 = voter_calibrated.aggregate(mixed_signals)
    decision2 = voter_calibrated.decide(summary2)
    print(f"    Buy: {summary2.buy_count}  Sell: {summary2.sell_count}")
    print(f"    决策: {decision2.direction}  置信度: {decision2.confidence:.1%}")
    print(f"    理由: {decision2.reasons[0] if decision2.reasons else '(mixed)'}")

    return decision


# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−
# 第五步: 持仓监控 + 仓位建议
# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−


def demo_position(decision):
    print("\n" + "=" * 60)
    print("  Step 5: 持仓监控 + 仓位建议 (PositionMonitor)")
    print("=" * 60)

    from analysis_v2.core.types import Position
    from analysis_v2.timing_engine.position_monitor import PositionMonitor

    pm = PositionMonitor()

    # 添加一个持仓
    pm.add_position(Position(symbol="000001", entry_price=12.50, quantity=8000))
    print("  当前持仓: 000001  8000股 @ ¥12.50 (市值 ¥100,000)")
    print("  总资金: ¥1,000,000  单股上限: 15%")

    # 仓位建议
    sizing = pm.suggest_size(
        symbol="000001",
        confidence=decision.confidence,
        total_capital=1_000_000,
        max_percent=0.15,
    )
    print(f"\n  决策方向: {decision.direction} (置信度 {decision.confidence:.1%})")
    print("  仓位建议:")
    print(f"    建议加仓: {sizing['suggested_qty']} 股")
    print(f"    建议金额: ¥{sizing['suggested_amount']:.0f}")
    print(f"    原因: {sizing['reason']}")

    return pm


# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−
# 第六步: SQLite 持久化
# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−


def demo_sqlite():
    print("\n" + "=" * 60)
    print("  Step 6: SQLite 持久化 (SQLiteHandler)")
    print("=" * 60)

    from analysis_v2.timing_engine.output import OutputBus, OutputEvent, SQLiteHandler

    # 临时数据库
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db_path = tmp.name

    bus = OutputBus()
    bus.subscribe(SQLiteHandler(db_path))

    # 构造一个模拟的 ScanResult
    from analysis_v2.core.types import ScanResult, TradingDecision

    sr = ScanResult(symbol="000001", timestamp=date.today().isoformat())
    sr.daily_decision = TradingDecision(direction="bullish", confidence=0.78)
    sr.direction = "bullish"
    sr.confidence = 0.78

    bus.emit(
        OutputEvent(
            type="scan", symbol="000001", timestamp=sr.timestamp, scan_result=sr
        )
    )

    # 查验写入结果
    import sqlite3

    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT type, symbol, direction, confidence FROM scan_events"
    ).fetchall()
    conn.close()

    print(f"  写入 {len(rows)} 条记录到 scan_events 表:")
    for row in rows:
        print(f"    type={row[0]}  symbol={row[1]}  {row[2]}  conf={row[3]:.0%}")

    os.unlink(db_path)
    print("  临时数据库已清理 ✓")


# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−
# 第七步: Market Regime 过滤
# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−


def demo_regime():
    print("\n" + "=" * 60)
    print("  Step 7: 市场状态过滤 (MarketRegime)")
    print("=" * 60)

    import numpy as np

    from analysis_v2.timing_engine.market_regime import RegimeDetector

    detector = RegimeDetector()

    # 用模拟 K 线构造三种典型行情
    # 注意: high/low 需要合理设置以反映真实市场 ATR%
    # - 上升趋势: 稳定的上涨行情, 日均涨幅 ~0.5%, 日内波动小 (1%)
    # - 窄幅震荡: 几乎没有趋势, 波动极小 (0.5%)
    # - 剧烈波动: 大涨大跌, 日内波动大 (3%)
    np.random.seed(42)  # 确保可重复性
    scenarios = {
        "上升趋势": {
            # 稳定上涨，日均涨幅 0.5%，日内波动 1%
            "close": np.linspace(100, 115, 30) + np.random.normal(0, 0.3, 30),
            "high_offset": 0.005,  # +0.5% above close
            "low_offset": 0.005,  # -0.5% below close
        },
        "窄幅震荡": {
            # 几乎没有趋势，波动极小 0.5%
            "close": 100 + np.random.normal(0, 0.5, 30),
            "high_offset": 0.002,  # +0.2% above close
            "low_offset": 0.002,  # -0.2% below close
        },
        "剧烈波动": {
            # 大涨大跌，日内波动 3%
            "close": 100 + np.random.normal(0, 3.0, 30),
            "high_offset": 0.015,  # +1.5% above close
            "low_offset": 0.015,  # -1.5% below close
        },
    }

    for label, data in scenarios.items():
        closes = data["close"]
        high_offset = data.get("high_offset", 0.02)
        low_offset = data.get("low_offset", 0.02)
        highs = closes * (1 + high_offset)
        lows = closes * (1 - low_offset)
        bars = [
            {"close": float(c), "high": float(h), "low": float(l)}
            for c, h, l in zip(closes, highs, lows, strict=False)
        ]
        rr = detector.detect(bars)
        active = RegimeDetector.get_active_signals(rr.regime)
        print(f"  【{label}】")
        print(
            f"    判定: {rr.regime.value.upper():>10s}  ADX={rr.adx:.1f}  BB={rr.bb_width:.3f}  ATR%={rr.atr_pct:.2f}%"
        )
        print(
            f"    激活信号 ({len(active)}): {', '.join(active[:6])}{'...' if len(active) > 6 else ''}"
        )
        print()


# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−
# 第八步: 跨周期信号累积器（可选）
# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−


def demo_signal_accumulation():
    print("\n" + "=" * 60)
    print("  Step 8: 跨周期信号累积 (SignalAccumulator)")
    print("=" * 60)
    print("  问题: 信号 A 和 B 相隔多周期触发，单次 scan() 永远无法同时投票")
    print("  解决: 用累积器保留多周期信号，强度逐周期衰减，过期回收\n")

    from analysis_v2.core.types import SignalResult
    from analysis_v2.timing_engine.signal_accumulator import SignalAccumulator

    acc = SignalAccumulator(window=4, decay=0.6, expire_strength=0.1)

    # 模拟 6 个周期的扫描
    mock_signals = [
        # cycle 0: 黄金交叉单独触发
        [SignalResult("000001", "golden_cross", "trend", "buy", 0.85, date.today())],
        # cycle 1: 无信号
        [],
        # cycle 2: 无信号
        [],
        # cycle 3: 均线交叉触发
        [SignalResult("000001", "ma_cross", "trend", "buy", 0.72, date.today())],
        # cycle 4: RSI 信号
        [SignalResult("000001", "rsi_signal", "oscillator", "buy", 0.60, date.today())],
        # cycle 5: 无新信号（但前序信号仍在缓冲中衰减）
        [],
    ]

    for i, signals in enumerate(mock_signals):
        accumulated = acc.feed("000001", signals)
        if accumulated:
            details = "  ".join(
                f"{s.signal_name}={s.strength:.2f}(orig={s.metadata.get('original_strength', 0):.2f},age={s.metadata.get('age', 0)})"
                for s in accumulated
            )
            print(f"    cycle {i}: 累积 {len(accumulated)} 个: {details}")
        else:
            print(f"    cycle {i}: (空)")

    print()
    print("  效果: cycle 0 的 golden_cross 衰减到 cycle 3 仍参与投票")
    print("        最终与 ma_cross, rsi_signal 合并决策，置信度更高")


# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−
# 第九步: TimingEngine 完整扫描（模拟数据）
# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−


def demo_timing_engine():
    print("\n" + "=" * 60)
    print("  Step 9: TimingEngine 全流程 (引擎配置文件)")
    print("=" * 60)

    # 构建引擎配置文件（模拟 calibrate 模式输出）
    config = {
        "meta": {
            "generated_at": "2026-05-06T18:00:00",
            "symbol": "000001.SZ",
            "training_days": 20,
        },
        "engine": {
            "intraday_signals": [
                "ma_cross",
                "macd_cross",
                "super_trend",
                "golden_cross",
            ],
            "minute_signals": [],
            "signal_weights": {
                "ma_cross": 1.5,
                "macd_cross": 1.5,
                "super_trend": 1.5,
                "golden_cross": 1.5,
            },
            "per_signal_min_strength": {
                "golden_cross": 0.19,
                "ma_cross": 0.25,
                "super_trend": 0.21,
            },
        },
    }

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(config, tmp)
    config_path = tmp.name
    tmp.close()

    from analysis_v2.timing_engine import TimingEngine

    engine = TimingEngine(watchlist=["000001.SZ"], config_path=config_path)
    os.unlink(config_path)

    print(f"  校准后日线信号数: {len(engine._intraday_signals)}")
    print(f"  校准后分钟信号数: {len(engine._minute_signals)}")

    if engine._voter._per_signal_min_strength:
        print("  Per-signal thresholds:")
        for sig, thr in sorted(engine._voter._per_signal_min_strength.items()):
            print(f"    {sig:20s}: min_strength={thr:.2f}")


# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−
# 汇总
# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−


def main():
    print("=" * 60)
    print("  Timing Engine — 完整工作流演示")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    demo_stock_filter()
    calibration = demo_calibration()
    voter = demo_per_signal_threshold()
    decision = demo_voting(voter)
    demo_position(decision)
    demo_sqlite()
    demo_regime()
    demo_signal_accumulation()
    demo_timing_engine()

    print("\n" + "=" * 60)
    print("  全部演示例完成 ✓")
    print("  核心链路: StockFilter → Calibration")
    print("                      → Voting (per-signal threshold)")
    print("                      → Decision → PositionMonitor")
    print("                      → OutputBus (SQLite)")
    print("                      + MarketRegime 过滤 (真实检测)")
    print("                      + SignalAccumulator 可选累积")
    print("                      + TimingEngine 整合")
    print("=" * 60)


if __name__ == "__main__":
    main()

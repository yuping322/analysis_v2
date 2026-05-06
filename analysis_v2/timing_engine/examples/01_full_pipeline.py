"""
完整工作流示例 — 从选股到操作建议的全链路演示（模拟数据版）。

无需外部数据源，所有核心逻辑使用模拟数据演示。
展示:
  1. StockFilter 动态选股
  2. SignalSelector + Calibration 信号筛选
  3. VotingAggregator per-signal threshold + 加权投票
  4. PositionMonitor 持仓追踪 + 仓位建议
  5. SQLiteHandler 持久化
  6. MarketRegime 状态过滤
  7. TimingEngine scan() 全流程
"""

import json
import logging
import os
import sys
import tempfile
from datetime import datetime, date
from dataclasses import dataclass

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

    from analysis_v2.timing_engine.stock_filter import StockFilter

    # StockFilter 需要一个 data_source 获取日线数据，
    # 如果 DataSourceContext 没有设置，它会尝试自动创建。
    # 这里我们模拟调用过程（实际使用需要数据源在线）。
    candidates = ["000001.SZ", "600519.SH", "000858.SZ", "600036.SH"]

    print(f"  候选股票: {', '.join(candidates)}")
    print(f"  过滤条件: min_daily_volume=50_000_000, max_volatility=0.08")
    print(f"  → 调用 StockFilter.filter(candidates, ...)")
    print(f"  （跳过实际过滤，需数据源在线）")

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
        "golden_cross": {"hit_rate_1": 0.68, "n_events": 20, "optimal_percentile": 0.80, "sharpe_1": 0.55},
        "ma_cross":     {"hit_rate_1": 0.58, "n_events": 15, "optimal_percentile": 0.70, "sharpe_1": 0.40},
        "super_trend":  {"hit_rate_1": 0.65, "n_events": 22, "optimal_percentile": 0.85, "sharpe_1": 0.52},
        "macd_cross":   {"hit_rate_1": 0.55, "n_events": 12, "optimal_percentile": 0.65, "sharpe_1": 0.30},
        "volume_climax":{"hit_rate_1": 0.52, "n_events": 8,  "optimal_percentile": 0.70, "sharpe_1": 0.35},
        "rsi_signal":   {"hit_rate_1": 0.48, "n_events": 25, "optimal_percentile": 0.60, "sharpe_1": 0.20},
        "boll_breakout":{"hit_rate_1": 0.42, "n_events": 10, "optimal_percentile": 0.50, "sharpe_1": 0.10},
    }

    from analysis_v2.timing_engine.signal_selector import SignalSelector
    selector = SignalSelector()
    selector.load_calibration(calibration_data)
    gs = selector.select(min_events=5)

    selector.print_golden(gs)
    print(f"\n  predictive 信号（实战用）:")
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

    from analysis_v2.timing_engine.voting import VotingAggregator

    # 模拟一组信号结果，包含 strength 不同的情况
    from collections import namedtuple
    MockResult = namedtuple("MockResult", "signal_name direction strength symbol date signal_type")

    signals = [
        MockResult("golden_cross", "buy",  0.35, "000001", date.today(), "trend"),
        MockResult("ma_cross",     "buy",  0.28, "000001", date.today(), "trend"),
        MockResult("super_trend",  "buy",  0.42, "000001", date.today(), "trend"),
        MockResult("rsi_signal",   "sell", 0.55, "000001", date.today(), "oscillator"),
        MockResult("volume_climax","sell", 0.30, "000001", date.today(), "volume"),
    ]

    # 不带 per-signal threshold
    voter_default = VotingAggregator(thresholds=None)
    summary = voter_default.aggregate(signals)
    print(f"  默认阈值 (strength_threshold={voter_default._thresholds.strength_threshold}):")
    print(f"    有效信号: {summary.buy_count + summary.sell_count}/{len(signals)}")
    print(f"    Hold(被过滤): {sum(1 for s in signals if s.strength < 0.3)} (strength < 0.3)")

    # 带 per-signal threshold
    voter_calibrated = VotingAggregator(
        per_signal_min_strength={
            "golden_cross": 0.25,   # 高命中率，低阈值 = 更容易触发
            "ma_cross":     0.30,
            "super_trend":  0.20,   # 高命中率，更低阈值
            "rsi_signal":   0.50,   # 低命中率，高阈值 = 必须强信号才触发
            "volume_climax": 0.35,
        },
    )
    summary2 = voter_calibrated.aggregate(signals)
    print(f"\n  校准阈值 (per-signal):")
    for s in signals:
        thr = voter_calibrated._per_signal_min_strength.get(s.signal_name, 0.3)
        passed = s.strength >= thr
        print(f"    {s.signal_name:20s} strength={s.strength:.2f}  threshold={thr:.2f}  {'✓' if passed else '✗'}")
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
    MockResult = namedtuple("MockResult", "signal_name direction strength symbol date signal_type")

    # 场景 A: 强烈买入
    print("  ── 场景 A: 强烈买入 ──")
    bull_signals = [
        MockResult("golden_cross",  "buy",  0.85, "000001", date.today(), "trend"),
        MockResult("ma_cross",      "buy",  0.72, "000001", date.today(), "trend"),
        MockResult("super_trend",   "buy",  0.90, "000001", date.today(), "trend"),
        MockResult("macd_cross",    "buy",  0.65, "000001", date.today(), "trend"),
    ]
    summary = voter_calibrated.aggregate(bull_signals)
    decision = voter_calibrated.decide(summary)
    print(f"    Buy: {summary.buy_count}  Sell: {summary.sell_count}")
    print(f"    决策: {decision.direction}  置信度: {decision.confidence:.1%}")
    print(f"    理由: {decision.reasons[0]}")

    # 场景 B: 矛盾信号
    print(f"\n  ── 场景 B: 矛盾信号 ──")
    mixed_signals = [
        MockResult("golden_cross", "buy",  0.60, "000001", date.today(), "trend"),
        MockResult("rsi_signal",   "sell", 0.75, "000001", date.today(), "oscillator"),
        MockResult("volume_climax","sell", 0.65, "000001", date.today(), "volume"),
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

    from analysis_v2.timing_engine.position_monitor import PositionMonitor
    from analysis_v2.core.types import Position

    pm = PositionMonitor()

    # 添加一个持仓
    pm.add_position(Position(symbol="000001", entry_price=12.50, quantity=8000))
    print(f"  当前持仓: 000001  8000股 @ ¥12.50 (市值 ¥100,000)")
    print(f"  总资金: ¥1,000,000  单股上限: 15%")

    # 仓位建议
    sizing = pm.suggest_size(
        symbol="000001",
        confidence=decision.confidence,
        total_capital=1_000_000,
        max_percent=0.15,
    )
    print(f"\n  决策方向: {decision.direction} (置信度 {decision.confidence:.1%})")
    print(f"  仓位建议:")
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
    from analysis_v2.core.types import ScanResult, TradingDecision, VoteSummary
    sr = ScanResult(symbol="000001", timestamp=date.today().isoformat())
    sr.daily_decision = TradingDecision(direction="bullish", confidence=0.78)
    sr.direction = "bullish"
    sr.confidence = 0.78

    bus.emit(OutputEvent(type="scan", symbol="000001", timestamp=sr.timestamp, scan_result=sr))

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

    from analysis_v2.timing_engine.market_regime import Regime, REGIME_MAP

    for regime in [Regime.TRENDING, Regime.RANGING, Regime.VOLATILE]:
        signals = REGIME_MAP.get(regime, [])
        print(f"  {regime.value:>10s} → {len(signals):>2d} 个信号: {', '.join(signals[:5])}{'...' if len(signals) > 5 else ''}")


# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−
# 第八步: TimingEngine 完整扫描（模拟数据）
# −−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−−

def demo_timing_engine():
    print("\n" + "=" * 60)
    print("  Step 8: TimingEngine 全流程 (带校准)")
    print("=" * 60)

    calibration_data = {
        "golden_cross": {"hit_rate_1": 0.68, "n_events": 20, "optimal_percentile": 0.80, "sharpe_1": 0.55},
        "ma_cross":     {"hit_rate_1": 0.58, "n_events": 15, "optimal_percentile": 0.70, "sharpe_1": 0.40},
        "super_trend":  {"hit_rate_1": 0.65, "n_events": 22, "optimal_percentile": 0.85, "sharpe_1": 0.52},
        "rsi_signal":   {"hit_rate_1": 0.48, "n_events": 25, "optimal_percentile": 0.60, "sharpe_1": 0.20},
    }

    from analysis_v2.timing_engine import TimingEngine

    engine = TimingEngine(
        watchlist=["000001.SZ"],
        calibration_data=calibration_data,
    )

    print(f"  校准后日线信号数: {len(engine._intraday_signals)}")
    print(f"  校准后分钟信号数: {len(engine._minute_signals)}")

    if engine._voter._per_signal_min_strength:
        print(f"  Per-signal thresholds:")
        for sig, thr in sorted(engine._voter._per_signal_min_strength.items()):
            hr = calibration_data.get(sig, {}).get("hit_rate_1", 0)
            print(f"    {sig:20s}: min_strength={thr:.2f}  (命中率={hr:.0%})")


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
    demo_timing_engine()

    print("\n" + "=" * 60)
    print("  全部演示例完成 ✓")
    print("  核心链路: StockFilter → Calibration")
    print("                      → Voting (per-signal threshold)")
    print("                      → Decision → PositionMonitor")
    print("                      → OutputBus (SQLite)")
    print("                      + MarketRegime 过滤")
    print("                      + TimingEngine 整合")
    print("=" * 60)


if __name__ == "__main__":
    main()

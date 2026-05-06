#!/usr/bin/env python3
"""
信号择时综合示例
展示如何使用 signals 库和 timing_engine 进行完整的量化择时分析。
Usage:
    python examples/signal_timing_example.py
"""
import logging
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Any

import pandas as pd
import numpy as np

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("example.signal_timing")


def step1_list_signals():
    """步骤 1: 列出所有可用信号"""
    from analysis_v2.signals import SignalRegistry

    logger.info("=" * 60)
    logger.info("步骤 1: 列出所有可用信号")
    logger.info("=" * 60)

    all_signals = SignalRegistry.list_all()
    logger.info(f"总共有 {len(all_signals)} 个信号")

    # 按类型统计
    categories: Dict[str, int] = {}
    for name in all_signals:
        signal = SignalRegistry.get(name)
        cat = getattr(signal, "signal_type", "unknown")
        categories[cat] = categories.get(cat, 0) + 1

    print("\n按类型统计:")
    for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
        print(f"  {cat:20s} : {count:3d} 个")

    # 展示一些常用信号
    common_signals = [
        "golden_cross", "death_cross", "macd_cross", "rsi_signal",
        "volume_breakout", "breakout", "super_trend"
    ]

    print("\n常用信号示例:")
    for name in common_signals:
        if name in all_signals:
            signal = SignalRegistry.get(name)
            desc = getattr(signal, "description", "")
            print(f"  {name:20s} : {desc}")

    return all_signals


def step2_detect_single_signal():
    """步骤 2: 检测单个信号"""
    from analysis_v2.signals import SignalRegistry

    logger.info("\n" + "=" * 60)
    logger.info("步骤 2: 检测单个信号")
    logger.info("=" * 60)

    symbol = "000001.SZ"
    signal_name = "golden_cross"

    logger.info(f"检测 {symbol} 的 {signal_name} 信号...")

    try:
        signal_cls = SignalRegistry.get(signal_name)
        signal = signal_cls(data_source=None)
        result = signal.detect(symbol=symbol)

        if result.empty:
            print(f"\n{symbol} 未检测到 {signal_name} 信号")
        else:
            print(f"\n{symbol} 的 {signal_name} 信号检测结果:")
            print(result.tail(10))
            print(f"\n共 {len(result)} 个历史信号点")

        return result

    except Exception as e:
        logger.error(f"信号检测失败: {e}")
        return pd.DataFrame()


def step3_scan_multiple_signals():
    """步骤 3: 扫描多个信号"""
    from analysis_v2.signals import SignalRegistry, SignalDetector

    logger.info("\n" + "=" * 60)
    logger.info("步骤 3: 扫描多个信号")
    logger.info("=" * 60)

    symbols = ["000001.SZ", "000002.SZ", "600519.SH"]
    signals_to_scan = ["golden_cross", "death_cross", "macd_cross", "rsi_signal", "volume_breakout"]

    logger.info(f"扫描 {len(symbols)} 只股票，{len(signals_to_scan)} 个信号...")

    try:
        detector = SignalDetector.from_registry(signals_to_scan, data_source=None)

        scan_results = {}
        for symbol in symbols:
            print(f"\n{'-' * 60}")
            print(f"扫描 {symbol}")
            print(f"{'-' * 60}")

            result = detector.detect_all(symbol)
            scan_results[symbol] = result

            if result.empty:
                print("  未检测到任何信号")
            else:
                print(f"  检测到 {len(result)} 个信号点")
                print(f"  最新信号:\n{result.tail(3)}")

        return scan_results

    except Exception as e:
        logger.error(f"信号扫描失败: {e}")
        return {}


def step4_timing_engine_scan():
    """步骤 4: 使用择时引擎进行综合扫描"""
    from analysis_v2.timing_engine import TimingEngine

    logger.info("\n" + "=" * 60)
    logger.info("步骤 4: 使用择时引擎进行综合扫描")
    logger.info("=" * 60)

    watchlist = ["600519.SH", "000858.SZ", "000001.SZ"]
    logger.info(f"监控股票池: {watchlist}")

    engine = TimingEngine(watchlist=watchlist)

    results = []
    for symbol in watchlist:
        print(f"\n{'-' * 60}")
        print(f"{symbol} 综合分析")
        print(f"{'-' * 60}")

        try:
            # 日线扫描
            scan_result = engine.scan(symbol, run_minute=False, run_daily=True)

            # 输出结果
            print(f"整体方向: {scan_result.direction.upper()}")
            print(f"置信度: {scan_result.confidence:.1%}")

            if scan_result.daily_decision:
                dec = scan_result.daily_decision
                print(f"日线决策: {dec.direction.upper()} (置信度 {dec.confidence:.1%})")

            if scan_result.daily_summary:
                sum_ = scan_result.daily_summary
                print(f"信号统计: 买{sum_.buy_count}, 卖{sum_.sell_count}, 持有{sum_.hold_count}")

            results.append((symbol, scan_result))

        except Exception as e:
            logger.error(f"{symbol} 扫描失败: {e}")

    return results


def step5_voting_analysis():
    """步骤 5: 多信号投票机制分析"""
    from analysis_v2.timing_engine import TimingEngine
    from analysis_v2.timing_engine.voting import VotingAggregator
    from analysis_v2.timing_engine.config import SIGNAL_WEIGHTS, vote_thresholds

    logger.info("\n" + "=" * 60)
    logger.info("步骤 5: 多信号投票机制分析")
    logger.info("=" * 60)

    print(f"\n预定义信号权重 (前 10):")
    sorted_weights = sorted(SIGNAL_WEIGHTS.items(), key=lambda x: -x[1])
    for name, weight in sorted_weights[:10]:
        print(f"  {name:30s}: {weight:.2f}")

    print(f"\n投票阈值配置:")
    print(f"  多头阈值倍数 (bullish_multiplier): {vote_thresholds.bullish_multiplier:.2f}")
    print(f"  空头阈值倍数 (bearish_multiplier): {vote_thresholds.bearish_multiplier:.2f}")
    print(f"  最小买入信号数 (min_buy_signals): {vote_thresholds.min_buy_signals}")
    print(f"  最小卖出信号数 (min_sell_signals): {vote_thresholds.min_sell_signals}")
    print(f"  信号强度阈值 (strength_threshold): {vote_thresholds.strength_threshold:.2f}")


def step6_resonance_detection():
    """步骤 6: 共振信号检测"""
    from analysis_v2.timing_engine import TimingEngine

    logger.info("\n" + "=" * 60)
    logger.info("步骤 6: 共振信号检测")
    logger.info("=" * 60)

    symbol = "000001.SZ"
    logger.info(f"检测 {symbol} 的信号共振...")

    try:
        engine = TimingEngine(watchlist=[symbol])
        resonance_results = engine.run_cross_validate(symbol)

        if resonance_results:
            print(f"\n检测到 {len(resonance_results)} 个共振信号:")
            for res in resonance_results:
                print(f"  - {res.signal_a} + {res.signal_b}: {res.direction.upper()}")

        return resonance_results

    except Exception as e:
        logger.error(f"共振检测失败: {e}")
        return []


def create_portfolio_suggestion(timing_results):
    """根据择时结果创建投资组合建议"""
    logger.info("\n" + "=" * 60)
    logger.info("投资组合建议")
    logger.info("=" * 60)

    bullish = []
    bearish = []
    neutral = []

    for symbol, result in timing_results:
        if result.direction == "bullish":
            bullish.append((symbol, result.confidence))
        elif result.direction == "bearish":
            bearish.append((symbol, result.confidence))
        else:
            neutral.append(symbol)

    # 按置信度排序
    bullish.sort(key=lambda x: -x[1])
    bearish.sort(key=lambda x: -x[1])

    print("\n多头建议:")
    if bullish:
        for sym, conf in bullish:
            print(f"  {sym:10s} (置信度 {conf:.1%})")
    else:
        print("  无")

    print("\n空头建议:")
    if bearish:
        for sym, conf in bearish:
            print(f"  {sym:10s} (置信度 {conf:.1%})")
    else:
        print("  无")

    print("\n中性观望:")
    if neutral:
        for sym in neutral:
            print(f"  {sym}")
    else:
        print("  无")


def main() -> int:
    """主函数"""
    print("\n" + "=" * 60)
    print("信号择时综合示例")
    print("=" * 60)

    try:
        # 步骤 1
        all_signals = step1_list_signals()

        # 步骤 2
        single_result = step2_detect_single_signal()

        # 步骤 3
        scan_results = step3_scan_multiple_signals()

        # 步骤 4
        timing_results = step4_timing_engine_scan()

        # 步骤 5
        step5_voting_analysis()

        # 步骤 6
        resonance_results = step6_resonance_detection()

        # 组合建议
        if timing_results:
            create_portfolio_suggestion(timing_results)

        print("\n" + "=" * 60)
        print("示例运行完成！")
        print("=" * 60)

        return 0

    except Exception as e:
        logger.error(f"示例运行失败: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

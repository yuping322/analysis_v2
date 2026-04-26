#!/usr/bin/env python3
"""
Qlib Alpha 因子数据可用性检查脚本

检查 alpha101_001~101_101, alpha191_001~191_191 共292个因子的数据可用性。
抽样检查代表性因子。
"""

import sys
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry


def setup_data_source():
    """设置数据源"""
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)
    return ds


def check_factor_data(factor_name, symbol, end_date="2026-04-25", count=310):
    """
    检查单个因子的数据可用性

    Returns:
        dict: {
            "factor": factor_name,
            "symbol": symbol,
            "status": "success" | "error" | "no_data",
            "message": str,
            "sample_values": list or None
        }
    """
    factor = FactorRegistry.get(factor_name)
    if factor is None:
        return {
            "factor": factor_name,
            "symbol": symbol,
            "status": "error",
            "message": f"因子 {factor_name} 未找到",
            "sample_values": None
        }

    try:
        result = factor.compute(symbol, end_date=end_date, count=count)

        if isinstance(result, pd.DataFrame):
            if result.empty:
                return {
                    "factor": factor_name,
                    "symbol": symbol,
                    "status": "no_data",
                    "message": "返回空 DataFrame",
                    "sample_values": None
                }
            # 取最后几行作为样本
            sample = result.iloc[-3:].values.flatten().tolist()
        elif isinstance(result, pd.Series):
            if result.empty:
                return {
                    "factor": factor_name,
                    "symbol": symbol,
                    "status": "no_data",
                    "message": "返回空 Series",
                    "sample_values": None
                }
            # 取最后3个值作为样本
            sample = result.tail(3).values.flatten().tolist()
        else:
            sample = None

        # 检查是否有有效值
        if sample and all(pd.isna(v) for v in sample):
            return {
                "factor": factor_name,
                "symbol": symbol,
                "status": "no_data",
                "message": "所有值均为 NaN",
                "sample_values": sample
            }

        return {
            "factor": factor_name,
            "symbol": symbol,
            "status": "success",
            "message": "计算成功",
            "sample_values": sample
        }

    except Exception as e:
        return {
            "factor": factor_name,
            "symbol": symbol,
            "status": "error",
            "message": f"计算异常: {str(e)[:100]}",
            "sample_values": None
        }


def get_sample_factors():
    """
    获取抽样检查的代表性因子列表

    按类别分组抽样：
    - Alpha101: 从001~101中抽取15个代表性因子
    - Alpha191: 从001~191中抽取15个代表性因子
    """
    # Alpha101 因子编号
    alpha101_all = list(range(1, 102))  # 1-101
    # 抽样策略：均匀抽样，覆盖不同类型
    alpha101_sample = [1, 6, 11, 21, 31, 41, 51, 61, 71, 81, 91, 95, 97, 99, 101]

    # Alpha191 因子编号
    alpha191_all = list(range(1, 192))  # 1-191
    # 抽样策略：均匀抽样
    alpha191_sample = [1, 6, 11, 21, 31, 41, 51, 61, 71, 81, 91, 101, 121, 151, 181]

    return alpha101_sample, alpha191_sample


def run_checks():
    """运行所有检查"""
    print("=" * 70)
    print("Qlib Alpha 因子数据可用性检查")
    print("=" * 70)

    # 设置数据源
    ds = setup_data_source()

    # 测试股票列表
    symbols = ["000001.XSHE", "600519.XSHG", "000002.XSHE", "600036.XSHG", "000858.XSHE"]
    end_date = "2026-04-25"

    # 获取抽样因子列表
    alpha101_sample, alpha191_sample = get_sample_factors()

    # 检查基础行情数据
    print("\n" + "=" * 70)
    print("第一步：检查基础行情数据")
    print("=" * 70)

    for symbol in symbols:
        df = ds.get_stock_daily(symbol, end_date=end_date, count=10, adjust="qfq")
        if df.empty:
            print(f"  [警告] {symbol}: 无行情数据")
        else:
            cols = list(df.columns)
            print(f"  [OK] {symbol}: {len(df)} 条记录, 列: {cols[:5]}...")

    # 检查 Alpha101 因子
    print("\n" + "=" * 70)
    print(f"第二步：抽样检查 Alpha101 因子 (共检查 {len(alpha101_sample)} 个)")
    print("=" * 70)

    alpha101_results = []
    for idx in alpha101_sample:
        factor_name = f"alpha101_{idx:03d}"
        print(f"\n  [{idx:03d}] 检查 {factor_name}...")

        results_for_factor = []
        for symbol in symbols:
            result = check_factor_data(factor_name, symbol, end_date=end_date)
            results_for_factor.append(result)

            if result["status"] == "success":
                print(f"      {symbol}: OK")
            elif result["status"] == "no_data":
                print(f"      {symbol}: 无数据 - {result['message']}")
            else:
                print(f"      {symbol}: 错误 - {result['message']}")

        # 统计该因子的成功率
        success_count = sum(1 for r in results_for_factor if r["status"] == "success")
        alpha101_results.append({
            "factor": factor_name,
            "total": len(symbols),
            "success": success_count,
            "results": results_for_factor
        })

    # 检查 Alpha191 因子
    print("\n" + "=" * 70)
    print(f"第三步：抽样检查 Alpha191 因子 (共检查 {len(alpha191_sample)} 个)")
    print("=" * 70)

    alpha191_results = []
    for idx in alpha191_sample:
        factor_name = f"alpha191_{idx:03d}"
        print(f"\n  [{idx:03d}] 检查 {factor_name}...")

        results_for_factor = []
        for symbol in symbols:
            result = check_factor_data(factor_name, symbol, end_date=end_date)
            results_for_factor.append(result)

            if result["status"] == "success":
                print(f"      {symbol}: OK")
            elif result["status"] == "no_data":
                print(f"      {symbol}: 无数据 - {result['message']}")
            else:
                print(f"      {symbol}: 错误 - {result['message']}")

        # 统计该因子的成功率
        success_count = sum(1 for r in results_for_factor if r["status"] == "success")
        alpha191_results.append({
            "factor": factor_name,
            "total": len(symbols),
            "success": success_count,
            "results": results_for_factor
        })

    # 输出汇总报告
    print("\n" + "=" * 70)
    print("汇总报告")
    print("=" * 70)

    print("\n【Alpha101 因子检查结果】")
    total_success = 0
    total_checked = 0
    for r in alpha101_results:
        status_icon = "✓" if r["success"] == r["total"] else ("部分" if r["success"] > 0 else "✗")
        print(f"  {r['factor']}: {status_icon} ({r['success']}/{r['total']})")
        total_success += r["success"]
        total_checked += r["total"]

    print(f"\n  总计: {total_success}/{total_checked} 成功 ({100*total_success/total_checked:.1f}%)")

    print("\n【Alpha191 因子检查结果】")
    total_success = 0
    total_checked = 0
    for r in alpha191_results:
        status_icon = "✓" if r["success"] == r["total"] else ("部分" if r["success"] > 0 else "✗")
        print(f"  {r['factor']}: {status_icon} ({r['success']}/{r['total']})")
        total_success += r["success"]
        total_checked += r["total"]

    print(f"\n  总计: {total_success}/{total_checked} 成功 ({100*total_success/total_checked:.1f}%)")

    # 列出有问题的因子
    print("\n【需要关注的问题】")
    problems_found = False

    for r in alpha101_results:
        if r["success"] < r["total"]:
            problems_found = True
            for detail in r["results"]:
                if detail["status"] != "success":
                    print(f"  {r['factor']} @ {detail['symbol']}: {detail['message']}")

    for r in alpha191_results:
        if r["success"] < r["total"]:
            problems_found = True
            for detail in r["results"]:
                if detail["status"] != "success":
                    print(f"  {r['factor']} @ {detail['symbol']}: {detail['message']}")

    if not problems_found:
        print("  所有检查均通过！")

    print("\n" + "=" * 70)

    return alpha101_results, alpha191_results


if __name__ == "__main__":
    run_checks()
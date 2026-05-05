#!/usr/bin/env python3
"""
因子随机抽样验证脚本
从已注册的因子中随机抽样，验证其计算是否正常
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import os
import random
from datetime import datetime, timedelta
from pathlib import Path

# 设置工作目录
WORKSPACE = "/sessions/amazing-affectionate-bell/mnt/analysis_v2"
sys.path.insert(0, WORKSPACE)
os.chdir(WORKSPACE)

import pandas as pd
import numpy as np

# Mock the data source to avoid akshare dependency
from analysis_v2.data.abstract_data_source import DataSourceContext

class MockDataSource:
    @staticmethod
    def get_stock_daily(symbol, end_date=None, count=250):
        if end_date is None:
            end_date = datetime.now()
        else:
            end_date = pd.to_datetime(end_date)
        dates = pd.date_range(end=end_date, periods=count, freq='B')
        np.random.seed(42)
        base_price = 10.0
        returns = np.random.normal(0, 0.02, count)
        close = base_price * (1 + returns).cumprod()
        high = close * (1 + np.random.uniform(0, 0.03, count))
        low = close * (1 - np.random.uniform(0, 0.03, count))
        open_ = low + np.random.uniform(0, 1, count) * (high - low)
        volume = np.random.randint(1000000, 10000000, count)
        return pd.DataFrame({
            'open': open_, 'high': high, 'low': low,
            'close': close, 'volume': volume
        }, index=dates)

    @staticmethod
    def get_valuation(*args, **kwargs):
        return pd.DataFrame()

    @staticmethod
    def get_financial(*args, **kwargs):
        return pd.DataFrame()

    @staticmethod
    def get_finance_indicators(*args, **kwargs):
        return pd.DataFrame()

    @staticmethod
    def get_index_daily(*args, **kwargs):
        return pd.DataFrame()

    @staticmethod
    def get_index_components(*args, **kwargs):
        return []

    @staticmethod
    def get_market_spot(*args, **kwargs):
        return pd.DataFrame()

    @staticmethod
    def get_trading_calendar(*args, **kwargs):
        return []

    @staticmethod
    def get_stock_info(*args, **kwargs):
        return pd.DataFrame()

    @staticmethod
    def get_money_flow(*args, **kwargs):
        return pd.DataFrame()

    @staticmethod
    def get_north_money(*args, **kwargs):
        return pd.DataFrame()

    @staticmethod
    def get_margin_trading(*args, **kwargs):
        return pd.DataFrame()

DataSourceContext._data_source = MockDataSource()

# 导入因子相关模块
from analysis_v2.factors.base import FactorRegistry, FactorBase
from analysis_v2.factors.factory import register_all_talib

print("=" * 60)
print("因子随机抽样验证")
print("=" * 60)
print(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"工作目录: {os.getcwd()}")
print()

# 1. 加载因子注册表
print("[1] 加载因子注册表...")

# 注册所有因子 (如果尚未注册)
try:
    factors_before = len(FactorRegistry.list_factors())
    print(f"   当前已注册因子数: {factors_before}")
except:
    factors_before = 0

# 导入因子模块以触发注册 (only basic ones that don't need extra dependencies!)
try:
    from analysis_v2.factors import momentum, technical, return_derived, price_position
    # Skip: volatility_extended (needs numba), trend_efficiency (needs numba),
    # volume/money_flow, barra, style_*, financials, analyst, industry,
    # intraday*, sentiment, macro, northbound, events, candlestick, custom
    print("   因子模块导入完成")
except Exception as e:
    print(f"   部分因子模块导入失败: {e}")

# 尝试注册talib因子
try:
    register_all_talib(skip=["CDLDOJI", "CDL3WHITE"])
    print("   TA-Lib 因子注册完成")
except Exception as e:
    print(f"   TA-Lib 因子注册失败: {e}")

factors = FactorRegistry.list_factors()
print(f"   总因子数: {len(factors)}")

# 按类别分组
categories = {}
for name in factors:
    f = FactorRegistry.get(name)
    cat = f.category if f.category else "unknown"
    if cat not in categories:
        categories[cat] = []
    categories[cat].append(name)

print(f"   类别数: {len(categories)}")
for cat, names in sorted(categories.items()):
    print(f"      {cat}: {len(names)} 个因子")

print()

# 2. 随机抽样
print("[2] 随机抽样 (seed=42)...")
random.seed(42)

# 确定样本数
TOTAL_SAMPLES = 20 if len(factors) > 500 else min(20, len(factors))
SAMPLE_PER_CATEGORY = max(1, TOTAL_SAMPLES // max(1, len(categories)))
SAMPLES_PER_CATEGORY = {cat: min(SAMPLE_PER_CATEGORY, len(names)) for cat, names in categories.items()}

sampled_factors = []
for cat, names in categories.items():
    n_samples = SAMPLES_PER_CATEGORY.get(cat, 1)
    selected = random.sample(names, min(n_samples, len(names)))
    sampled_factors.extend(selected)

# 确保至少20个样本 (如果可能)
if len(sampled_factors) < TOTAL_SAMPLES and len(factors) >= TOTAL_SAMPLES:
    remaining = set(factors) - set(sampled_factors)
    additional = random.sample(list(remaining), min(TOTAL_SAMPLES - len(sampled_factors), len(remaining)))
    sampled_factors.extend(additional)

sampled_factors = sampled_factors[:TOTAL_SAMPLES]
print(f"   抽样数量: {len(sampled_factors)}")
print(f"   抽样因子: {sampled_factors[:5]}... (前5个)")
print()

# 3. 选择测试日期
print("[3] 选择测试日期...")
end_date = datetime.now().strftime("%Y-%m-%d")
test_dates = [
    (datetime.now() - timedelta(days=i*30)).strftime("%Y-%m-%d")
    for i in range(3)
]
print(f"   测试日期: {test_dates}")
print()

# 4. 执行因子计算验证
print("[4] 执行因子计算验证...")
print("-" * 60)

test_symbol = "000001.XSHE"
validation_results = []

def validate_factor(factor_name, symbol, end_date):
    """验证单个因子"""
    result = {
        "factor_name": factor_name,
        "symbol": symbol,
        "end_date": end_date,
        "status": "PASS",
        "return_type": None,
        "nan_ratio": 0.0,
        "index_type": None,
        "value_range": None,
        "error": None,
        "priority": None
    }

    try:
        factor = FactorRegistry.get(factor_name)
        if factor is None:
            result["status"] = "FAIL"
            result["error"] = "因子不存在"
            result["priority"] = "P1"
            return result

        # 调用compute
        computed = factor.compute(symbol, end_date=end_date, count=100)

        # 验证返回类型
        if isinstance(computed, pd.Series):
            result["return_type"] = "Series"
            series_data = computed
        elif isinstance(computed, pd.DataFrame):
            result["return_type"] = "DataFrame"
            series_data = computed.iloc[:, 0] if not computed.empty else pd.Series(dtype=float)
        else:
            result["status"] = "FAIL"
            result["error"] = f"未知的返回类型: {type(computed)}"
            result["priority"] = "P1"
            return result

        # 验证索引类型
        if not series_data.empty:
            index_types = [type(i).__name__ for i in series_data.index[:5]]
            result["index_type"] = index_types[0] if index_types else "unknown"

            # 验证时间对齐
            if hasattr(series_data.index, 'to_period') or hasattr(series_data.index, 'year'):
                # DatetimeIndex 检测
                pass

        # 验证 NaN 比例
        if len(series_data) > 0:
            nan_count = series_data.isna().sum()
            result["nan_ratio"] = nan_count / len(series_data)
        else:
            result["nan_ratio"] = 1.0

        # 判断优先级
        if result["nan_ratio"] > 0.5:
            result["priority"] = "P2"
        else:
            result["priority"] = "PASS"

        # 验证值域
        if not series_data.empty and result["nan_ratio"] < 1.0:
            valid_data = series_data.dropna()
            if len(valid_data) > 0:
                min_val = valid_data.min()
                max_val = valid_data.max()
                result["value_range"] = (float(min_val), float(max_val))

                # 特殊因子值域检测
                if factor_name.upper().find("RSI") >= 0:
                    if max_val > 100 or min_val < 0:
                        result["priority"] = "P1" if result["priority"] == "PASS" else result["priority"]

        return result

    except Exception as e:
        result["status"] = "FAIL"
        result["error"] = str(e)
        result["priority"] = "P0"
        return result

# 执行验证
for factor_name in sampled_factors:
    print(f"   测试因子: {factor_name}")
    result = validate_factor(factor_name, test_symbol, test_dates[0])
    validation_results.append(result)
    status_mark = "✓" if result["status"] == "PASS" else "✗"
    print(f"      {status_mark} {result['status']} | NaN比例: {result['nan_ratio']:.2%} | 优先级: {result.get('priority', 'N/A')}")

print("-" * 60)
print()

# 5. 生成报告
print("[5] 生成验证报告...")

# 统计结果
pass_count = sum(1 for r in validation_results if r["status"] == "PASS")
fail_count = sum(1 for r in validation_results if r["status"] == "FAIL")
p0_count = sum(1 for r in validation_results if r.get("priority") == "P0")
p1_count = sum(1 for r in validation_results if r.get("priority") == "P1")
p2_count = sum(1 for r in validation_results if r.get("priority") == "P2")

# 生成报告内容
timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
report_lines = []
report_lines.append(f"# 因子随机抽样验证报告")
report_lines.append(f"")
report_lines.append(f"**执行时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report_lines.append(f"**工作目录**: {WORKSPACE}")
report_lines.append(f"**总因子数**: {len(factors)}")
report_lines.append(f"**抽样数量**: {len(sampled_factors)}")
report_lines.append(f"**测试标的**: {test_symbol}")
report_lines.append(f"**测试日期**: {test_dates[0]}")
report_lines.append(f"")
report_lines.append(f"## 统计摘要")
report_lines.append(f"")
report_lines.append(f"| 指标 | 值 |")
report_lines.append(f"|------|-----|")
report_lines.append(f"| 通过 | {pass_count} |")
report_lines.append(f"| 失败 | {fail_count} |")
report_lines.append(f"| P0 (崩溃) | {p0_count} |")
report_lines.append(f"| P1 (错误) | {p1_count} |")
report_lines.append(f"| P2 (边界) | {p2_count} |")
report_lines.append(f"| 通过率 | {pass_count/len(validation_results)*100:.1f}% |" if validation_results else "| 通过率 | N/A |")
report_lines.append(f"")
report_lines.append(f"## 详细结果")
report_lines.append(f"")
report_lines.append(f"| 因子名称 | 返回类型 | NaN比例 | 值域范围 | 优先级 | 状态 | 错误信息 |")
report_lines.append(f"|----------|----------|---------|----------|---------|------|----------|")

for r in validation_results:
    nan_str = f"{r['nan_ratio']:.1%}" if r['nan_ratio'] is not None else "N/A"
    range_str = f"[{r['value_range'][0]:.2f}, {r['value_range'][1]:.2f}]" if r.get('value_range') else "N/A"
    error_str = r['error'][:50] + "..." if r.get('error') and len(r['error']) > 50 else r.get('error', "")
    report_lines.append(f"| {r['factor_name']} | {r.get('return_type', 'N/A')} | {nan_str} | {range_str} | {r.get('priority', 'N/A')} | {r['status']} | {error_str} |")

report_lines.append(f"")
report_lines.append(f"## 类别覆盖率分析")
report_lines.append(f"")
for cat, names in sorted(categories.items()):
    sampled_in_cat = [f for f in sampled_factors if f in names]
    report_lines.append(f"- **{cat}**: {len(sampled_in_cat)}/{len(names)} 因子被抽样")

report_lines.append(f"")
report_lines.append(f"## 发现的问题")
report_lines.append(f"")

p0_issues = [r for r in validation_results if r.get("priority") == "P0"]
p1_issues = [r for r in validation_results if r.get("priority") == "P1"]
p2_issues = [r for r in validation_results if r.get("priority") == "P2"]

if p0_issues:
    report_lines.append(f"### P0 - 崩溃/异常")
    for r in p0_issues:
        report_lines.append(f"- **{r['factor_name']}**: {r['error']}")
    report_lines.append(f"")

if p1_issues:
    report_lines.append(f"### P1 - 数值错误或类型错误")
    for r in p1_issues:
        report_lines.append(f"- **{r['factor_name']}**: {r['error']}")
    report_lines.append(f"")

if p2_issues:
    report_lines.append(f"### P2 - 边界条件问题")
    for r in p2_issues:
        report_lines.append(f"- **{r['factor_name']}**: NaN比例={r['nan_ratio']:.1%}")
    report_lines.append(f"")

if not any([p0_issues, p1_issues, p2_issues]):
    report_lines.append(f"未发现明显问题。")

report_lines.append(f"")
report_lines.append(f"---")
report_lines.append(f"*此报告由自动化验证系统生成*")

# 写入报告文件
docs_dir = Path(WORKSPACE) / "docs"
docs_dir.mkdir(exist_ok=True)
report_path = docs_dir / f"factor-validation-{timestamp}.md"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"   报告已保存: {report_path}")
print()
print("=" * 60)
print("验证完成")
print("=" * 60)
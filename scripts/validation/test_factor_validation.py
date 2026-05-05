
#!/usr/bin/env python3
"""Very simple test to see what's happening with FactorRegistry"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import os
from unittest.mock import MagicMock

# Mock missing modules BEFORE any project imports!
_missing = ['akshare', 'duckdb', 'talib', 'jk2bt', 'ta', 'openpyxl',
            'sklearn', 'joblib', 'psutil', 'requests',
            'redis', 'pymongo', 'sqlalchemy', 'clickhouse_driver',
            'loguru', 'tqdm']
for m in _missing:
    if m not in sys.modules:
        sys.modules[m] = MagicMock()

class _NumbaMock:
    @staticmethod
    def njit(*args, **kwargs):
        def deco(f):
            return f
sys.modules['numba'] = _NumbaMock()

scipy_mock = MagicMock()
scipy_mock.stats = MagicMock()
scipy_mock.optimize = MagicMock()
scipy_mock.ndimage = MagicMock()
sys.modules['scipy'] = scipy_mock
sys.modules['scipy.stats'] = scipy_mock.stats
sys.modules['scipy.optimize'] = scipy_mock.optimize
sys.modules['scipy.ndimage'] = scipy_mock.ndimage

import random
from datetime import datetime, timedelta
from pathlib import Path

WORKSPACE = "/sessions/sleepy-vibrant-babbage/mnt/analysis_v2"
sys.path.insert(0, WORKSPACE)
os.chdir(WORKSPACE)

import pandas as pd
import numpy as np

# Let's directly import from analysis_v2 package properly!
print("[1] Setting up mock data source first...")
from analysis_v2.data.abstract_data_source import DataSourceContext

class MockDataSource:
    @staticmethod
    def get_stock_daily(symbol, end_date=None, count=250, **kwargs):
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
        turnover_rate = np.random.uniform(0.01, 0.05, count)
        return pd.DataFrame({
            'open': open_, 'high': high, 'low': low, 'close': close,
            'volume': volume, 'turnover_rate': turnover_rate
        }, index=dates)

    @staticmethod
    def get_valuation(*args, **kwargs): return pd.DataFrame()
    @staticmethod
    def get_financial(*args, **kwargs): return pd.DataFrame()
    @staticmethod
    def get_index_stocks(*args, **kwargs): return []
    @staticmethod
    def get_industry(*args, **kwargs): return pd.DataFrame()
    @staticmethod
    def get_north_money_holdings(*args, **kwargs): return pd.DataFrame()
    @staticmethod
    def get_index_daily(*args, **kwargs): return pd.DataFrame()
    @staticmethod
    def get_trading_calendar(*args, **kwargs): return pd.DatetimeIndex([])

DataSourceContext._data_source = MockDataSource()
print("   Mock data source set up successfully!")

print("\n[2] Importing FactorRegistry and factors...")
from analysis_v2.factors import FactorRegistry

# Just trigger factor registration!
from analysis_v2.factors import technical

factors_list = FactorRegistry.list_factors()
print(f"   Total factors: {len(factors_list)}")

# Group by category!
categories = {}
for name in factors_list:
    try:
        factor = FactorRegistry.get(name)
        cat = factor.category if hasattr(factor, 'category') and factor.category else "unknown"
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(name)
    except Exception as e:
        print(f"   Skip {name}: {e}")

print(f"   Categories: {list(categories.keys())}")

# Random sampling!
print("\n[3] Sampling factors...")
random.seed(42)
sampled_factors = []

TOTAL_SAMPLES = min(20, len(factors_list))
# Prioritize technical factors!
if 'technical' in categories:
    tech_names = categories['technical']
    tech_sample = random.sample(tech_names, min(len(tech_names), TOTAL_SAMPLES))
    sampled_factors.extend(tech_sample)
# Add from other categories if needed!
if len(sampled_factors) < TOTAL_SAMPLES:
    for cat, names in categories.items():
        if cat != 'technical' and names and len(sampled_factors) < TOTAL_SAMPLES:
            take = max(1, min(len(names), TOTAL_SAMPLES - len(sampled_factors)))
            sampled_factors.extend(random.sample(names, take))
sampled_factors = sampled_factors[:TOTAL_SAMPLES]
print(f"   Sampled {len(sampled_factors)} factors: {sampled_factors}")

# Test dates!
test_dates = [(datetime.now() - timedelta(days=30*i)).strftime("%Y-%m-%d") for i in range(3)]
test_symbol = "000001.XSHE"
print(f"\n[4] Testing {len(sampled_factors)} factors with {len(test_dates)} dates...")

validation_results = []
all_issues = []

for name in sampled_factors:
    print(f"  Testing: {name}...", end="", flush=True)
    factor_issues = []
    factor = FactorRegistry.get(name)
    try:
        for test_date in test_dates:
            try:
                computed = factor.compute(test_symbol, end_date=test_date, count=100)

                # Check return type!
                if isinstance(computed, pd.Series):
                    series_data = computed
                elif isinstance(computed, pd.DataFrame):
                    series_data = computed.iloc[:, 0] if not computed.empty else pd.Series(dtype=float)
                else:
                    factor_issues.append({
                        "priority": "P1",
                        "issue": "Invalid return type",
                        "date": test_date,
                        "details": f"Expected Series or DataFrame, got {type(computed)}"
                    })
                    continue

                # Check NaN ratio!
                if len(series_data) > 0:
                    nan_ratio = series_data.isna().sum() / len(series_data)
                    if nan_ratio > 0.5:
                        factor_issues.append({
                            "priority": "P2",
                            "issue": "High NaN ratio",
                            "date": test_date,
                            "details": f"NaN ratio: {nan_ratio:.2%}"
                        })

                # Check index!
                if not pd.api.types.is_datetime64_any_dtype(series_data.index):
                    factor_issues.append({
                        "priority": "P2",
                        "issue": "Index not datetime type",
                        "date": test_date,
                        "details": f"Index dtype: {series_data.index.dtype}"
                    })

                # Check RSI range!
                if "rsi" in name.lower() and len(series_data.dropna()) > 0:
                    min_val = series_data.min()
                    max_val = series_data.max()
                    if min_val < 0 or max_val > 100:
                        factor_issues.append({
                            "priority": "P1",
                            "issue": "Value out of expected range",
                            "date": test_date,
                            "details": f"RSI should be 0-100, found {min_val}-{max_val}"
                        })

            except Exception as e:
                factor_issues.append({
                    "priority": "P0",
                    "issue": "Exception during computation",
                    "date": test_date,
                    "details": f"{type(e).__name__}: {str(e)}"
                })

        passed = len(factor_issues) == 0
        mark = "✓" if passed else f"✗ {len(factor_issues)} issues"
        print(f" {mark}")

        validation_results.append({
            "factor_name": name,
            "category": next((cat for cat, names in categories.items() if name in names), "unknown"),
            "passed": passed,
            "issues": factor_issues
        })

        for issue in factor_issues:
            all_issues.append({
                "factor": name,
                "category": next((cat for cat, names in categories.items() if name in names), "unknown"),
                **issue
            })
    except Exception as e:
        print(f" ✗ Fatal: {type(e).__name__}")
        issue = {
            "priority": "P0",
            "issue": "Fatal factor issue",
            "date": None,
            "details": f"{type(e).__name__}: {str(e)}"
        }
        validation_results.append({
            "factor_name": name,
            "category": "unknown",
            "passed": False,
            "issues": [issue]
        })
        all_issues.append({
            "factor": name,
            "category": "unknown",
            **issue
        })

print("\n[5] Generating report...")

timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
docs_dir = Path(WORKSPACE)/"docs"
docs_dir.mkdir(exist_ok=True)
report_path = docs_dir/f"factor-validation-{timestamp}.md"

total = len(validation_results)
passed_count = sum(1 for r in validation_results if r['passed'])
failed_count = total - passed_count
p0 = [i for i in all_issues if i['priority'] == "P0"]
p1 = [i for i in all_issues if i['priority'] == "P1"]
p2 = [i for i in all_issues if i['priority'] == "P2"]

report_lines = [
    "# 因子随机抽样验证报告",
    "",
    f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    f"**随机种子**: 42",
    f"**测试标的**: {test_symbol}",
    "",
    "## 摘要",
    "",
    f"- 总因子数: {len(factors_list)}",
    f"- 抽样因子数: {total}",
    f"- 通过: {passed_count} ({passed_count/total*100:.1f}%)",
    f"- 失败: {failed_count} ({failed_count/total*100:.1f}%)",
    "",
    "### 问题统计",
    "",
    f"- P0 (崩溃/异常): {len(p0)}",
    f"- P1 (数值错误): {len(p1)}",
    f"- P2 (边界问题): {len(p2)}",
    "",
    "## 抽样因子列表",
    "",
    "| 因子名称 | 类别 | 状态 |",
    "| -------- | ---- | ---- |"
]

for r in validation_results:
    status = "✓ 通过" if r['passed'] else f"✗ 失败 ({len(r['issues'])} 问题)"
    report_lines.append(f"| {r['factor_name']} | {r['category']} | {status} |")

if all_issues:
    report_lines.extend([
        "", "## 问题详情", ""
    ])

    if p0:
        report_lines.extend([
            "### P0 - 崩溃/异常", "",
            "| 因子 | 问题 | 日期 | 详情 |",
            "| ---- | ---- | ---- | ---- |"
        ])
        for issue in p0:
            report_lines.append(
                f"| {issue['factor']} | {issue['issue']} | {issue.get('date', '-')} | {issue['details']} |"
            )
        report_lines.append("")

    if p1:
        report_lines.extend([
            "### P1 - 数值错误", "",
            "| 因子 | 问题 | 日期 | 详情 |",
            "| ---- | ---- | ---- | ---- |"
        ])
        for issue in p1:
            report_lines.append(
                f"| {issue['factor']} | {issue['issue']} | {issue.get('date', '-')} | {issue['details']} |"
            )
        report_lines.append("")

    if p2:
        report_lines.extend([
            "### P2 - 边界问题", "",
            "| 因子 | 问题 | 日期 | 详情 |",
            "| ---- | ---- | ---- | ---- |"
        ])
        for issue in p2:
            report_lines.append(
                f"| {issue['factor']} | {issue['issue']} | {issue.get('date', '-')} | {issue['details']} |"
            )
        report_lines.append("")

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"Report saved to: {report_path}")

print("\n" + "="*80)
print("Validation complete!")
print(f"Passed: {passed_count}/{total}, Issues: {len(all_issues)}")
print("="*80)
print("\nReport summary:\n")
print("\n".join(report_lines))

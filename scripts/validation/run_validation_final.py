#!/usr/bin/env python
"""Final factor validation with proper mocks"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import os
from unittest.mock import MagicMock

# ── Mock missing modules BEFORE any project imports ──────────────
_missing = ['akshare', 'duckdb', 'talib', 'jk2bt', 'ta', 'openpyxl',
            'sklearn', 'joblib', 'psutil', 'requests',
            'redis', 'pymongo', 'sqlalchemy', 'clickhouse_driver',
            'loguru', 'tqdm']
for m in _missing:
    if m not in sys.modules:
        sys.modules[m] = MagicMock()

# numba
class _NumbaMock:
    @staticmethod
    def njit(*args, **kwargs):
        def deco(f):
            return f
        return deco
sys.modules['numba'] = _NumbaMock()

# scipy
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

# ── Setup mock data source ──────────────────────────────────────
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
            'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume
        }, index=dates)
    @staticmethod
    def get_valuation(*args, **kwargs): return pd.DataFrame()
    @staticmethod
    def get_financial(*args, **kwargs): return pd.DataFrame()

from importlib.machinery import SourceFileLoader
data_dir = os.path.join(WORKSPACE, "analysis_v2", "data")
sys.path.insert(0, data_dir)
abstract_module_path = os.path.join(data_dir, "abstract_data_source.py")
abstract_module = SourceFileLoader("abstract_data_source", abstract_module_path).load_module()
DataSourceContext = abstract_module.DataSourceContext
DataSourceContext._data_source = MockDataSource()

# Now import factors!
factors_dir = os.path.join(WORKSPACE, "analysis_v2", "factors")
sys.path.insert(0, factors_dir)
base_module = SourceFileLoader("base", os.path.join(factors_dir, "base.py")).load_module()
FactorRegistry = base_module.FactorRegistry

print("[1] Importing all factor modules...")
factors_to_import = [
    "technical", "momentum", "return_derived", "price_position",
    "volatility", "quality", "liquidity", "sentiment", "alpha191"
]

for factor_file in factors_to_import:
    try:
        fpath = os.path.join(factors_dir, f"{factor_file}.py")
        if os.path.exists(fpath):
            module = SourceFileLoader(factor_file, fpath).load_module()
            print(f"   ✓ Imported {factor_file}.py")
    except Exception as e:
        print(f"   ✗ Failed to import {factor_file}.py: {e}")

factors_list = FactorRegistry.list_factors()
print(f"\nTotal factors registered: {len(factors_list)}")

# Group factors by category
categories = {}
for name in factors_list:
    try:
        factor = FactorRegistry.get(name)
        cat = factor.category if hasattr(factor, 'category') and factor.category else "unknown"
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(name)
    except Exception as e:
        pass

print(f"Categories found: {list(categories.keys())}")

# ── Random sampling ────────────────────────────────────────────
print("\n[2] Random sampling (seed=42)...")
random.seed(42)

TOTAL_SAMPLES = min(20, len(factors_list))
sampled_factors = []

# Sample from each category
for cat, names in categories.items():
    if names:
        take = max(1, min(len(names), TOTAL_SAMPLES // len(categories)))
        sampled_factors.extend(random.sample(names, take))

# Add more if needed
if len(sampled_factors) < TOTAL_SAMPLES:
    remaining = list(set(factors_list) - set(sampled_factors))
    if remaining:
        sampled_factors.extend(random.sample(remaining, min(TOTAL_SAMPLES - len(sampled_factors), len(remaining))))

sampled_factors = sampled_factors[:TOTAL_SAMPLES]
print(f"Sampled {len(sampled_factors)} factors:")
for f in sampled_factors:
    print(f"   - {f}")

# ── Select test dates ─────────────────────────────────────────
print("\n[3] Selecting test dates...")
test_dates = [(datetime(2024, 6, 30) - timedelta(days=30*i)).strftime("%Y-%m-%d") for i in range(3)]
test_symbol = "000001.XSHE"
print(f"Test dates: {test_dates}")
print(f"Test symbol: {test_symbol}")

# ── Run validation ─────────────────────────────────────────────
print("\n[4] Executing validation...")
print("-"*80)

validation_results = []
all_issues = []

def validate_factor(factor_name, symbol, end_dates):
    issues = []
    factor = FactorRegistry.get(factor_name)
    if not factor:
        issues.append({
            "priority": "P0", "issue": "Factor not found", "date": None, "details": "Could not retrieve from registry"
        })
        return False, issues

    for end_date in end_dates:
        try:
            computed = factor.compute(symbol, end_date=end_date, count=100)

            # Check return type
            if isinstance(computed, pd.Series):
                series_data = computed
            elif isinstance(computed, pd.DataFrame):
                series_data = computed.iloc[:,0] if not computed.empty else pd.Series(dtype=float)
            else:
                issues.append({
                    "priority": "P1", "issue": "Invalid return type", "date": end_date,
                    "details": f"Expected Series/DataFrame, got {type(computed)}"
                })
                continue

            # Check NaN ratio
            if len(series_data) > 0:
                nan_ratio = series_data.isna().sum() / len(series_data)
                if nan_ratio > 0.5:
                    issues.append({
                        "priority": "P2", "issue": "High NaN ratio", "date": end_date,
                        "details": f"NaN ratio: {nan_ratio:.2%}"
                    })

            # Check datetime index
            if not pd.api.types.is_datetime64_any_dtype(series_data.index):
                issues.append({
                    "priority": "P2", "issue": "Index not datetime", "date": end_date,
                    "details": f"Index dtype: {series_data.index.dtype}"
                })

            # Check value range for RSI
            if "rsi" in factor_name.lower() and len(series_data.dropna()) > 0:
                min_val = series_data.min()
                max_val = series_data.max()
                if max_val > 100 or min_val < 0:
                    issues.append({
                        "priority": "P1", "issue": "Value out of range", "date": end_date,
                        "details": f"RSI should be 0-100, got {min_val}-{max_val}"
                    })

        except Exception as e:
            issues.append({
                "priority": "P0", "issue": "Exception during computation", "date": end_date,
                "details": f"{type(e).__name__}: {str(e)}"
            })

    return len(issues) == 0, issues

for name in sampled_factors:
    print(f"  [{len(validation_results)+1}/{len(sampled_factors)}] Validating {name}...", end=" ", flush=True)
    passed, issues = validate_factor(name, test_symbol, test_dates)
    if passed:
        print("✓ Passed")
    else:
        print(f"✗ Found {len(issues)} issues")

    validation_results.append({
        "factor_name": name,
        "category": next((c for c, ns in categories.items() if name in ns), "unknown"),
        "passed": passed,
        "issues": issues
    })

    for issue in issues:
        all_issues.append({
            "factor": name,
            "category": next((c for c, ns in categories.items() if name in ns), "unknown"),
            **issue
        })

print("-"*80)

# ── Generate report ───────────────────────────────────────────
print("\n[5] Generating report...")

total = len(validation_results)
passed_count = sum(1 for r in validation_results if r["passed"])
failed_count = total - passed_count

p0 = [i for i in all_issues if i["priority"] == "P0"]
p1 = [i for i in all_issues if i["priority"] == "P1"]
p2 = [i for i in all_issues if i["priority"] == "P2"]

timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
docs_dir = Path(WORKSPACE)/"docs"
docs_dir.mkdir(exist_ok=True)
report_path = docs_dir/f"factor-validation-{timestamp}.md"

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
    "|---------|------|------|"
]

for r in validation_results:
    status = "✓ 通过" if r["passed"] else f"✗ 失败 ({len(r['issues'])} 问题)"
    report_lines.append(f"| {r['factor_name']} | {r['category']} | {status} |")

report_lines.append("")

if all_issues:
    report_lines.append("## 问题详情")
    report_lines.append("")

    if p0:
        report_lines.append("### P0 - 崩溃/异常")
        report_lines.append("")
        report_lines.append("| 因子 | 问题 | 日期 | 详情 |")
        report_lines.append("|------|------|------|------|")
        for issue in p0:
            report_lines.append(f"| {issue['factor']} | {issue['issue']} | {issue.get('date', '-')} | {issue['details']} |")
        report_lines.append("")

    if p1:
        report_lines.append("### P1 - 数值错误")
        report_lines.append("")
        report_lines.append("| 因子 | 问题 | 日期 | 详情 |")
        report_lines.append("|------|------|------|------|")
        for issue in p1:
            report_lines.append(f"| {issue['factor']} | {issue['issue']} | {issue.get('date', '-')} | {issue['details']} |")
        report_lines.append("")

    if p2:
        report_lines.append("### P2 - 边界问题")
        report_lines.append("")
        report_lines.append("| 因子 | 问题 | 日期 | 详情 |")
        report_lines.append("|------|------|------|------|")
        for issue in p2:
            report_lines.append(f"| {issue['factor']} | {issue['issue']} | {issue.get('date', '-')} | {issue['details']} |")
        report_lines.append("")

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"Report saved to: {report_path}")
print()
print("="*80)
print("Validation complete!")
print(f"Passed: {passed_count}/{total}, Issues: {len(all_issues)}")
print("="*80)
print()
print("Report summary:")
print()
print("\n".join(report_lines))


#!/usr/bin/env python3
"""Simple factor validation that bypasses __init__.py files"""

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

# Mock numba!
class _NumbaMock:
    @staticmethod
    def njit(*args, **kwargs):
        def deco(f):
            return f
sys.modules['numba'] = _NumbaMock()

# Mock scipy!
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

# First, set up a mock data source context by directly importing abstract_data_source!
# We'll import it directly as a file, not via the package!
data_dir = os.path.join(WORKSPACE, "analysis_v2", "data")
sys.path.insert(0, data_dir)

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

# Now import abstract_data_source manually!
abstract_module_path = os.path.join(data_dir, "abstract_data_source.py")
from importlib.machinery import SourceFileLoader
abstract_module = SourceFileLoader("abstract_data_source", abstract_module_path).load_module()
DataSourceContext = abstract_module.DataSourceContext
DataSourceContext._data_source = MockDataSource()

# Now import base.py directly!
factors_dir = os.path.join(WORKSPACE, "analysis_v2", "factors")
sys.path.insert(0, factors_dir)
base_module = SourceFileLoader("base", os.path.join(factors_dir, "base.py")).load_module()
FactorRegistry = base_module.FactorRegistry
FactorBase = base_module.FactorBase
ExpressionFactor = base_module.ExpressionFactor

# Import core config to get DEFAULT_COUNT
core_dir = os.path.join(WORKSPACE, "analysis_v2", "core")
sys.path.insert(0, core_dir)
config_module = SourceFileLoader("config", os.path.join(core_dir, "config.py")).load_module()
DEFAULT_COUNT = config_module.DEFAULT_COUNT

# Now import individual factor modules directly!
print("[1] Importing factor modules...")
factors_list = []

# First, import technical.py!
technical_module = SourceFileLoader("technical", os.path.join(factors_dir, "technical.py")).load_module()
factors_list.extend(FactorRegistry.list_factors())
print(f"   Imported technical.py, now {len(factors_list)} factors registered!")

print(f"\nTotal factors registered: {len(factors_list)}")

# Group factors by category!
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

# Random sampling!
print("\n[2] Random sampling (seed=42)...")
random.seed(42)

TOTAL_SAMPLES = min(20, len(factors_list))
sampled_factors = []
for cat, names in categories.items():
    if names:
        take = max(1, min(len(names), TOTAL_SAMPLES // len(categories)))
        sampled_factors.extend(random.sample(names, take))

if len(sampled_factors) < TOTAL_SAMPLES:
    remaining = list(set(factors_list) - set(sampled_factors))
    if remaining:
        sampled_factors.extend(random.sample(remaining, min(TOTAL_SAMPLES - len(sampled_factors), len(remaining))))

sampled_factors = sampled_factors[:TOTAL_SAMPLES]
print(f"Sampled {len(sampled_factors)} factors: {sampled_factors}")

# Select test dates!
print("\n[3] Selecting test dates...")
test_dates = [(datetime.now() - timedelta(days=30*i)).strftime("%Y-%m-%d") for i in range(3)]
test_symbol = "000001.XSHE"
print(f"Test dates: {test_dates}, Test symbol: {test_symbol}")

# Now run validation!
print("\n[4] Executing validation...")
print("-"*60)

validation_results = []

def validate_factor(factor_name, symbol, end_date):
    result = {
        "factor_name": factor_name, "status": "PASS",
        "return_type": None, "nan_ratio": 0.0,
        "error": None, "priority": None
    }
    try:
        factor = FactorRegistry.get(factor_name)
        if not factor:
            result["status"] = "FAIL"
            result["error"] = "Factor not found"
            return result

        computed = factor.compute(symbol, end_date=end_date, count=100)

        # Validate return type!
        if isinstance(computed, pd.Series):
            result["return_type"] = "Series"
            series_data = computed
        elif isinstance(computed, pd.DataFrame):
            result["return_type"] = "DataFrame"
            series_data = computed.iloc[:,0] if not computed.empty else pd.Series(dtype=float)
        else:
            result["status"] = "FAIL"
            result["error"] = f"Unknown type: {type(computed)}"
            result["priority"] = "P1"
            return result

        # Compute NaN ratio!
        if len(series_data) > 0:
            nan_count = series_data.isna().sum()
            result["nan_ratio"] = nan_count / len(series_data)
            if result["nan_ratio"] > 0.5:
                result["priority"] = "P2"

        # Check value range for RSI!
        if "RSI" in factor_name.upper() and len(series_data.dropna()) > 0:
            min_val = series_data.min()
            max_val = series_data.max()
            if max_val > 100 or min_val < 0:
                result["priority"] = "P1"

        return result
    except Exception as e:
        result["status"] = "FAIL"
        result["error"] = str(e)
        result["priority"] = "P0"
        return result

for name in sampled_factors:
    print(f"  Testing: {name}")
    res = validate_factor(name, test_symbol, test_dates[0])
    validation_results.append(res)
    mark = "✓" if res["status"] == "PASS" else "✗"
    print(f"    {mark} {res['status']} | NaN: {res['nan_ratio']:.2%} | Priority: {res.get('priority', 'N/A')}")

print("-"*60)

# Generate report!
print("\n[5] Generating report...")
timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
docs_dir = Path(WORKSPACE)/"docs"
docs_dir.mkdir(exist_ok=True)
report_path = docs_dir/f"factor-validation-{timestamp}.md"

# Summary stats!
pass_count = sum(1 for r in validation_results if r["status"] == "PASS")
fail_count = sum(1 for r in validation_results if r["status"] == "FAIL")
p0 = sum(1 for r in validation_results if r.get("priority") == "P0")
p1 = sum(1 for r in validation_results if r.get("priority") == "P1")
p2 = sum(1 for r in validation_results if r.get("priority") == "P2")

report_lines = [
    "# 因子随机抽样验证报告",
    "",
    f"**执行时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    f"**总因子数**: {len(factors_list)}",
    f"**抽样数**: {len(sampled_factors)}",
    "",
    "## 统计摘要",
    "",
    "| 指标 | 值 |",
    "| ---- | --- |",
    f"| 通过 | {pass_count} |",
    f"| 失败 | {fail_count} |",
    f"| P0 (崩溃) | {p0} |",
    f"| P1 (错误) | {p1} |",
    f"| P2 (边界) | {p2} |",
    "",
    "## 详细结果",
    "",
    "| 因子名 | 类型 | NaN比例 | 优先级 | 状态 | 错误 |",
    "| ------ | ---- | ------- | ------ | ---- | ---- |"
]

for r in validation_results:
    nan_str = f"{r['nan_ratio']:.1%}"
    err_str = (r['error'][:40] + "..." if r['error'] and len(r['error'])>40 else r['error']) or ""
    report_lines.append(
        f"| {r['factor_name']} | {r['return_type'] or 'N/A'} | {nan_str} | {r.get('priority', 'N/A')} | {r['status']} | {err_str} |"
    )

report_lines.extend([
    "", "## 问题列表", ""
])

if p0:
    report_lines.append("### P0 - 崩溃")
    for r in validation_results:
        if r.get("priority") == "P0":
            report_lines.append(f"- {r['factor_name']}: {r['error']}")
    report_lines.append("")

if p1:
    report_lines.append("### P1 - 错误")
    for r in validation_results:
        if r.get("priority") == "P1":
            report_lines.append(f"- {r['factor_name']}: {r['error'] or 'Value out of range'}")
    report_lines.append("")

if p2:
    report_lines.append("### P2 - 边界问题")
    for r in validation_results:
        if r.get("priority") == "P2":
            report_lines.append(f"- {r['factor_name']}: NaN比例 {r['nan_ratio']:.1%}")
    report_lines.append("")

if not (p0 or p1 or p2):
    report_lines.append("未发现问题！")

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"Report saved to: {report_path}")
print("\nValidation complete!")

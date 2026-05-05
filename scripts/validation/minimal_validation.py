
#!/usr/bin/env python3
"""Minimal factor validation script with mocked data source"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import os
import random
from datetime import datetime, timedelta
from pathlib import Path

# Set workspace
WORKSPACE = "/sessions/amazing-affectionate-bell/mnt/analysis_v2"
sys.path.insert(0, WORKSPACE)
os.chdir(WORKSPACE)

import pandas as pd
import numpy as np

# FIRST: Mock all the data modules BEFORE importing analysis_v2!
# Create mock modules to avoid akshare dependency
class MockModule:
    pass

# Mock analysis_v2.data
data_module = MockModule()
data_module.get_stock_daily = lambda *args, **kwargs: pd.DataFrame()
data_module.get_valuation = lambda *args, **kwargs: pd.DataFrame()
data_module.get_index_valuation = lambda *args, **kwargs: pd.DataFrame()
data_module.get_financial = lambda *args, **kwargs: pd.DataFrame()
data_module.get_finance_indicators = lambda *args, **kwargs: pd.DataFrame()
data_module.get_index_daily = lambda *args, **kwargs: pd.DataFrame()
data_module.get_index_components = lambda *args, **kwargs: []
data_module.get_market_spot = lambda *args, **kwargs: pd.DataFrame()
data_module.get_trading_calendar = lambda *args, **kwargs: []
data_module.get_stock_info = lambda *args, **kwargs: pd.DataFrame()
data_module.get_money_flow = lambda *args, **kwargs: pd.DataFrame()
data_module.get_north_money = lambda *args, **kwargs: pd.DataFrame()
data_module.get_margin_trading = lambda *args, **kwargs: pd.DataFrame()

# Mock analysis_v2.data.abstract_data_source
abstract_module = MockModule()
class MockDataSourceContext:
    _data_source = None
    @classmethod
    def get_data_source(cls):
        if cls._data_source is None:
            class MockDS:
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
                def get_valuation(*args, **kwargs): return pd.DataFrame()
                @staticmethod
                def get_financial(*args, **kwargs): return pd.DataFrame()
            cls._data_source = MockDS()
        return cls._data_source
abstract_module.DataSourceContext = MockDataSourceContext

# Now patch sys.modules
sys.modules['analysis_v2'] = MockModule()
sys.modules['analysis_v2.data'] = data_module
sys.modules['analysis_v2.data.abstract_data_source'] = abstract_module
sys.modules['analysis_v2.data.akshare_adapter'] = MockModule()
sys.modules['analysis_v2.core'] = MockModule()
sys.modules['analysis_v2.core.config'] = MockModule()
from analysis_v2.core.config import DEFAULT_COUNT
sys.modules['analysis_v2.core.config'].DEFAULT_COUNT = 250

print("=" * 60)
print("Factor Random Sampling Validation")
print("=" * 60)
print(f"Execution time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Workspace: {os.getcwd()}")
print()

# 1. Load factor registry
print("[1] Loading factor registry...")

# Now import factors after mocking
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factors.factory import register_all_talib

# Import factor modules to trigger registration
try:
    # Import factor modules
    import analysis_v2.factors.technical
    import analysis_v2.factors.technical_talib
    import analysis_v2.factors.momentum
    import analysis_v2.factors.volume
    import analysis_v2.factors.money_flow
    import analysis_v2.factors.volatility_extended
    import analysis_v2.factors.trend_efficiency
    import analysis_v2.factors.return_derived
    import analysis_v2.factors.price_position
    print("  Factor modules imported successfully")
except Exception as e:
    print(f"  Some factor modules failed to import: {e}")

# Try to register TA-Lib factors
try:
    register_all_talib(skip=["CDLDOJI", "CDL3WHITE"])
    print("  TA-Lib factors registered")
except Exception as e:
    print(f"  TA-Lib factors registration failed: {e}")

factors = FactorRegistry.list_factors()
print(f"  Total factors: {len(factors)}")

# Group by category
categories = {}
for name in factors:
    try:
        f = FactorRegistry.get(name)
        cat = f.category if f.category else "unknown"
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(name)
    except Exception as e:
        pass

print(f"  Categories found: {len(categories)}")
for cat, names in sorted(categories.items()):
    print(f"    {cat}: {len(names)} factors")
print()

# 2. Random sampling
print("[2] Random sampling (seed=42)...")
random.seed(42)

TOTAL_SAMPLES = 20 if len(factors) > 500 else min(20, len(factors))
SAMPLE_PER_CATEGORY = max(1, TOTAL_SAMPLES // max(1, len(categories)))
SAMPLES_PER_CATEGORY = {cat: min(SAMPLE_PER_CATEGORY, len(names)) for cat, names in categories.items()}

sampled_factors = []
for cat, names in categories.items():
    n_samples = SAMPLES_PER_CATEGORY.get(cat, 1)
    selected = random.sample(names, min(n_samples, len(names)))
    sampled_factors.extend(selected)

if len(sampled_factors) < TOTAL_SAMPLES and len(factors) >= TOTAL_SAMPLES:
    remaining = set(factors) - set(sampled_factors)
    additional = random.sample(list(remaining), min(TOTAL_SAMPLES - len(sampled_factors), len(remaining)))
    sampled_factors.extend(additional)

sampled_factors = sampled_factors[:TOTAL_SAMPLES]
print(f"  Sampled {len(sampled_factors)} factors")
print(f"  Sample factor names: {sampled_factors[:5]}... (first 5)")
print()

# 3. Select test dates
print("[3] Selecting test dates...")
end_date = datetime.now()
test_dates = [
    (end_date - timedelta(days=i*30)).strftime("%Y-%m-%d")
    for i in range(3)
]
print(f"  Test dates: {test_dates}")
print()

# 4. Execute validation
print("[4] Executing validation...")
print("-" * 60)
test_symbol = "000001.XSHE"
validation_results = []

def validate_factor(factor_name, symbol, end_date):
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
            result["error"] = "Factor not found"
            result["priority"] = "P1"
            return result

        # Call compute method
        computed = factor.compute(symbol, end_date=end_date, count=100)

        # Validate return type
        if isinstance(computed, pd.Series):
            result["return_type"] = "Series"
            series_data = computed
        elif isinstance(computed, pd.DataFrame):
            result["return_type"] = "DataFrame"
            series_data = computed.iloc[:, 0] if not computed.empty else pd.Series(dtype=float)
        else:
            result["status"] = "FAIL"
            result["error"] = f"Unknown return type: {type(computed)}"
            result["priority"] = "P1"
            return result

        # Validate index type
        if not series_data.empty:
            result["index_type"] = type(series_data.index).__name__

        # Validate NaN ratio
        if len(series_data) > 0:
            nan_count = series_data.isna().sum()
            result["nan_ratio"] = nan_count / len(series_data)
        else:
            result["nan_ratio"] = 1.0

        if result["nan_ratio"] > 0.5:
            result["priority"] = "P2"
        else:
            result["priority"] = "PASS"

        # Validate value range
        if not series_data.empty and result["nan_ratio"] < 1.0:
            valid_data = series_data.dropna()
            if len(valid_data) > 0:
                min_val = valid_data.min()
                max_val = valid_data.max()
                result["value_range"] = (float(min_val), float(max_val))

                # RSI specific check
                if "RSI" in factor_name.upper():
                    if max_val > 100 or min_val < 0:
                        result["priority"] = "P1" if result["priority"] == "PASS" else result["priority"]

        return result

    except Exception as e:
        result["status"] = "FAIL"
        result["error"] = str(e)
        result["priority"] = "P0"
        return result

for factor_name in sampled_factors:
    print(f"  Testing: {factor_name}")
    result = validate_factor(factor_name, test_symbol, test_dates[0])
    validation_results.append(result)
    status_mark = "✓" if result["status"] == "PASS" else "✗"
    print(f"    {status_mark} {result['status']} | NaN: {result['nan_ratio']:.2%} | Priority: {result.get('priority', 'N/A')}")
print("-" * 60)
print()

# 5. Generate report
print("[5] Generating report...")
pass_count = sum(1 for r in validation_results if r["status"] == "PASS")
fail_count = sum(1 for r in validation_results if r["status"] == "FAIL")
p0_count = sum(1 for r in validation_results if r.get("priority") == "P0")
p1_count = sum(1 for r in validation_results if r.get("priority") == "P1")
p2_count = sum(1 for r in validation_results if r.get("priority") == "P2")

timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
report_lines = []
report_lines.append(f"# Factor Random Sampling Validation Report")
report_lines.append(f"")
report_lines.append(f"**Execution time**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report_lines.append(f"**Workspace**: {WORKSPACE}")
report_lines.append(f"**Total factors**: {len(factors)}")
report_lines.append(f"**Sampled**: {len(sampled_factors)}")
report_lines.append(f"**Test symbol**: {test_symbol}")
report_lines.append(f"**Test date**: {test_dates[0]}")
report_lines.append(f"")
report_lines.append(f"## Summary Statistics")
report_lines.append(f"")
report_lines.append(f"| Metric | Value |")
report_lines.append(f"|--------|-------|")
report_lines.append(f"| Passed | {pass_count} |")
report_lines.append(f"| Failed | {fail_count} |")
report_lines.append(f"| P0 (crashes) | {p0_count} |")
report_lines.append(f"| P1 (errors) | {p1_count} |")
report_lines.append(f"| P2 (warnings) | {p2_count} |")
if validation_results:
    report_lines.append(f"| Pass rate | {pass_count/len(validation_results)*100:.1f}% |")
else:
    report_lines.append(f"| Pass rate | N/A |")
report_lines.append(f"")
report_lines.append(f"## Detailed Results")
report_lines.append(f"")
report_lines.append(f"| Factor Name | Return Type | NaN Ratio | Value Range | Priority | Status | Error Message |")
report_lines.append(f"|-------------|-------------|-----------|-------------|----------|--------|---------------|")

for r in validation_results:
    nan_str = f"{r['nan_ratio']:.1%}" if r['nan_ratio'] is not None else "N/A"
    range_str = f"[{r['value_range'][0]:.2f}, {r['value_range'][1]:.2f}]" if r.get('value_range') else "N/A"
    error_str = (r['error'][:50] + "...") if r.get('error') and len(r['error']) > 50 else r.get('error', "")
    report_lines.append(f"| {r['factor_name']} | {r.get('return_type', 'N/A')} | {nan_str} | {range_str} | {r.get('priority', 'N/A')} | {r['status']} | {error_str} |")

report_lines.append(f"")
report_lines.append(f"## Category Coverage")
report_lines.append(f"")
for cat, names in sorted(categories.items()):
    sampled_in_cat = [f for f in sampled_factors if f in names]
    report_lines.append(f"- **{cat}**: {len(sampled_in_cat)}/{len(names)} factors sampled")

report_lines.append(f"")
report_lines.append(f"## Issues Found")
report_lines.append(f"")
p0_issues = [r for r in validation_results if r.get("priority") == "P0"]
p1_issues = [r for r in validation_results if r.get("priority") == "P1"]
p2_issues = [r for r in validation_results if r.get("priority") == "P2"]

if p0_issues:
    report_lines.append(f"### P0 - Crashes/Exceptions")
    for r in p0_issues:
        report_lines.append(f"- **{r['factor_name']}**: {r['error']}")
    report_lines.append(f"")
if p1_issues:
    report_lines.append(f"### P1 - Value or Type Errors")
    for r in p1_issues:
        report_lines.append(f"- **{r['factor_name']}**: {r['error']}")
    report_lines.append(f"")
if p2_issues:
    report_lines.append(f"### P2 - Boundary Issues")
    for r in p2_issues:
        report_lines.append(f"- **{r['factor_name']}**: NaN ratio={r['nan_ratio']:.1%}")
    report_lines.append(f"")

if not any([p0_issues, p1_issues, p2_issues]):
    report_lines.append(f"No significant issues found.")

report_lines.append(f"")
report_lines.append(f"---")
report_lines.append(f"*Generated by automated validation system*")

docs_dir = Path(WORKSPACE) / "docs"
docs_dir.mkdir(exist_ok=True)
report_path = docs_dir / f"factor-validation-{timestamp}.md"

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"  Report saved at: {report_path}")
print()
print("=" * 60)
print("Validation completed")
print("=" * 60)

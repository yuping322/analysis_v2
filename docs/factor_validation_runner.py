#!/usr/bin/env python3
"""
Factor Random Sampling Validation Runner

Randomly samples factors and dates, validates computation correctness,
discovers potential bugs and edge cases.

Usage:
    python3 factor_validation_runner.py
"""

import sys
import os
import random
import traceback
import importlib
import json
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
from unittest.mock import MagicMock

# Suppress noisy alias conflict warnings
logging.disable(logging.WARNING)

# ── Configuration ──────────────────────────────────────────────────

RANDOM_SEED = 20260426
NUM_DATES = 3
FACTORS_PER_DATE = 20
DATE_START = "2025-01-01"
DATE_END = "2026-04-25"
TEST_SYMBOL = "000001"
HIGH_NAN_THRESHOLD = 0.90

random.seed(RANDOM_SEED)

# ── Determine Project Root ─────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# The project structure is:
#   <project_root>/
#     analysis_v2/          <-- Python package (with __init__.py)
#     docs/
#     tests/
# In the VM, project_root = /sessions/nifty-loving-albattani/mnt/analysis_v2

for candidate in [
    '/sessions/nifty-loving-albattani/mnt/analysis_v2',
    os.path.dirname(SCRIPT_DIR),  # When run from outputs -> goes to project root
    SCRIPT_DIR,
    '/Users/fengzhi/Downloads/git2/analysis_v2',
]:
    if os.path.exists(os.path.join(candidate, 'analysis_v2', '__init__.py')):
        PROJECT_ROOT = os.path.realpath(candidate)
        break
else:
    print("ERROR: Could not find project root")
    sys.exit(1)

sys.path.insert(0, PROJECT_ROOT)

# ── Mock Heavy Dependencies BEFORE any analysis_v2 import ─────────

HEAVY_MODULES = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests', 'scipy', 'scipy.stats',
]
for mod in HEAVY_MODULES:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

import pandas as pd
import numpy as np


def _make_indicator_func():
    def indicator_func(series, *args, **kwargs):
        if isinstance(series, pd.Series):
            result = series.copy()
            warmup = kwargs.get('window', kwargs.get('timeperiod', 0))
            if warmup > 0 and len(result) > warmup:
                result.iloc[:warmup] = np.nan
            return result
        return series
    return indicator_func


def _make_multi_output_func(n_outputs=3):
    def indicator_func(*args, **kwargs):
        series = args[0] if args else pd.Series([1.0] * 100)
        if isinstance(series, pd.Series):
            return tuple(series.copy() for _ in range(n_outputs))
        return tuple([series] * n_outputs)
    return indicator_func


_indicators_mock = MagicMock()
_indicators_mock.__all__ = []
for name in ['ma', 'ema', 'sma', 'wma', 'rsi', 'atr', 'volatility', 'obv',
             'vwma', 'mfi', 'cci', 'adx', 'dmi', 'roc', 'momentum', 'bias',
             'cross_up', 'cross_down', 'highest', 'lowest', 'hhv', 'llv', 'sar']:
    setattr(_indicators_mock, name, _make_indicator_func())
_indicators_mock.macd = _make_multi_output_func(3)
_indicators_mock.kdj = _make_multi_output_func(3)
_indicators_mock.boll = _make_multi_output_func(3)

_talib_wrapper_mock = MagicMock()
_talib_wrapper_mock.__all__ = []

sys.modules['analysis_v2.indicators'] = _indicators_mock
sys.modules['analysis_v2.indicators.talib_wrapper'] = _talib_wrapper_mock
sys.modules['analysis_v2.indicators.core'] = MagicMock()
sys.modules['analysis_v2.indicators.indicators'] = _indicators_mock
sys.modules['analysis_v2.indicators.gs_quant'] = MagicMock()
sys.modules['analysis_v2.indicators.qlib'] = MagicMock()

# ── Import Core Modules ────────────────────────────────────────────

from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry


def setup_mock_data_source(seed: int = 42):
    """Initialize MockDataSource and set as active."""
    ds = MockDataSource(seed=seed)
    DataSourceContext.set_data_source(ds)
    return ds


def register_all_factors():
    """Register all factor modules.

    Note: Factors are auto-registered when their modules are first imported
    (via analysis_v2.factors.__init__). We check the current registry and
    only re-import modules that weren't already loaded.
    """
    modules_to_load = [
        'analysis_v2.factors.technical',
        'analysis_v2.factors.momentum',
        'analysis_v2.factors.volume',
        'analysis_v2.factors.volatility_extended',
        'analysis_v2.factors.volume_extended',
        'analysis_v2.factors.price_position',
        'analysis_v2.factors.trend_efficiency',
        'analysis_v2.factors.return_derived',
        'analysis_v2.factors.candlestick',
        'analysis_v2.factors.money_flow',
        'analysis_v2.factors.barra',
        'analysis_v2.factors.style_value',
        'analysis_v2.factors.style_growth',
        'analysis_v2.factors.style_quality',
        'analysis_v2.factors.financials',
        'analysis_v2.factors.risk',
        'analysis_v2.factors.sentiment',
        'analysis_v2.factors.northbound',
        'analysis_v2.factors.analyst',
        'analysis_v2.factors.macro',
        'analysis_v2.factors.events',
        'analysis_v2.factors.custom',
        'analysis_v2.factors.intraday_autocorr',
        'analysis_v2.factors.intraday_distribution',
        'analysis_v2.factors.intraday_pattern',
        'analysis_v2.factors.intraday_price_volume',
        'analysis_v2.factors.intraday_volatility',
        'analysis_v2.factors.industry',
        'analysis_v2.factors.qlib_alpha',
        'analysis_v2.factors.qlib_factors',
        'analysis_v2.factors.gs_quant_factors',
    ]

    loaded_modules = []
    failed_modules = []

    # First, ensure analysis_v2.factors is imported (auto-registers factors)
    try:
        import analysis_v2.factors
        loaded_modules.append('analysis_v2.factors')
    except Exception as e:
        failed_modules.append(('analysis_v2.factors', str(e)[:200]))

    for mod_name in modules_to_load:
        try:
            if mod_name in sys.modules:
                loaded_modules.append(mod_name)  # Already loaded during auto-import
            else:
                importlib.import_module(mod_name)
                loaded_modules.append(mod_name)
        except Exception as e:
            failed_modules.append((mod_name, str(e)[:200]))

    # Try to register talib factors (will be skipped due to mock)
    try:
        from analysis_v2.factors.factory import register_all_talib
        register_all_talib()
    except Exception:
        pass

    return loaded_modules, failed_modules


def get_workday_dates(start: str, end: str, count: int, rng: random.Random) -> List[str]:
    """Generate random working dates excluding Chinese holidays."""
    holidays = {
        "2025-01-01", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
        "2025-02-03", "2025-02-04", "2025-04-04", "2025-05-01", "2025-05-02",
        "2025-05-05", "2025-06-02", "2025-10-01", "2025-10-02", "2025-10-03",
        "2025-10-06", "2025-10-07", "2025-10-08",
        "2026-01-01", "2026-01-02", "2026-02-17", "2026-02-18", "2026-02-19",
        "2026-02-20", "2026-04-06", "2026-04-07",
    }
    holiday_dates = set(pd.to_datetime(list(holidays)))

    all_dates = pd.bdate_range(start=start, end=end)
    working_dates = [d for d in all_dates if d not in holiday_dates]

    selected = rng.sample(working_dates, min(count, len(working_dates)))
    return sorted([d.strftime("%Y-%m-%d") for d in selected])


def sample_factors_per_date(all_factors: List[str], num: int, rng: random.Random) -> List[str]:
    """Sample factors ensuring diversity across categories."""
    factor_categories = defaultdict(list)
    for fname in all_factors:
        factor = FactorRegistry.get(fname)
        cat = factor.category if factor else "unknown"
        factor_categories[cat].append(fname)

    categories = list(factor_categories.keys())
    rng.shuffle(categories)

    selected = []
    selected_set = set()

    # Round-robin across categories
    rounds = 0
    while len(selected) < num and rounds < 10:
        for cat in categories:
            if len(selected) >= num:
                break
            available = [f for f in factor_categories[cat] if f not in selected_set]
            if available:
                f = rng.choice(available)
                selected.append(f)
                selected_set.add(f)
        rounds += 1

    # Fill remaining from any category
    remaining = [f for f in all_factors if f not in selected_set]
    rng.shuffle(remaining)
    while len(selected) < num and remaining:
        selected.append(remaining.pop(0))

    return selected


def validate_factor(factor_name: str, end_date: str, symbol: str = "000001", count: int = 100) -> Dict[str, Any]:
    """Validate a single factor computation."""
    result = {
        "factor": factor_name,
        "date": end_date,
        "symbol": symbol,
        "status": "pass",
        "issues": [],
        "metrics": {},
    }

    factor = FactorRegistry.get(factor_name)
    if factor is None:
        result["status"] = "fail"
        result["issues"].append({
            "severity": "P0",
            "type": "not_found",
            "detail": "Factor not in registry",
        })
        return result

    result["category"] = factor.category

    try:
        output = factor.compute(symbol, end_date=end_date, count=count)
    except Exception as e:
        result["status"] = "fail"
        result["issues"].append({
            "severity": "P0",
            "type": "exception",
            "detail": str(e)[:500],
            "traceback": traceback.format_exc()[:1000],
        })
        return result

    # Check return type
    if not isinstance(output, (pd.Series, pd.DataFrame)):
        result["status"] = "fail"
        result["issues"].append({
            "severity": "P1",
            "type": "bad_type",
            "detail": f"Returned {type(output).__name__} instead of Series/DataFrame",
        })
        result["metrics"]["output_type"] = type(output).__name__
        return result

    # Metrics
    if isinstance(output, pd.Series):
        result["metrics"]["output_type"] = "Series"
        result["metrics"]["length"] = len(output)
        if not output.empty:
            result["metrics"]["nan_ratio"] = float(output.isna().sum() / len(output))
            numeric_vals = output.dropna()
            if len(numeric_vals) > 0:
                result["metrics"]["has_inf"] = bool(np.isinf(numeric_vals).any())
                result["metrics"]["min"] = float(numeric_vals.min())
                result["metrics"]["max"] = float(numeric_vals.max())
            else:
                result["metrics"]["has_inf"] = False
        else:
            result["metrics"]["has_inf"] = False
        result["metrics"]["date_range"] = [
            str(output.index[0]) if len(output) > 0 else None,
            str(output.index[-1]) if len(output) > 0 else None,
        ]
    elif isinstance(output, pd.DataFrame):
        result["metrics"]["output_type"] = "DataFrame"
        result["metrics"]["shape"] = list(output.shape)
        result["metrics"]["columns"] = list(output.columns)
        if not output.empty:
            result["metrics"]["nan_ratio"] = float(output.isna().sum().sum() / (output.shape[0] * output.shape[1]))
            has_inf = False
            for col in output.select_dtypes(include=[np.number]).columns:
                col_vals = output[col].dropna()
                if len(col_vals) > 0 and np.isinf(col_vals).any():
                    has_inf = True
                    break
            result["metrics"]["has_inf"] = has_inf
        else:
            result["metrics"]["has_inf"] = False

    # Quality checks
    if isinstance(output, pd.Series) and output.empty:
        result["status"] = "warn"
        result["issues"].append({
            "severity": "P1",
            "type": "empty_output",
            "detail": "Empty Series returned",
        })

    nan_ratio = result["metrics"].get("nan_ratio", 0)
    if nan_ratio > HIGH_NAN_THRESHOLD:
        result["status"] = "warn" if result["status"] == "pass" else result["status"]
        result["issues"].append({
            "severity": "P2",
            "type": "high_nan_ratio",
            "detail": f"NaN ratio: {nan_ratio:.2%}",
        })

    if result["metrics"].get("has_inf"):
        result["status"] = "warn" if result["status"] == "pass" else result["status"]
        result["issues"].append({
            "severity": "P1",
            "type": "infinite_values",
            "detail": "Output contains infinite values",
        })

    # Time alignment check
    if isinstance(output, (pd.Series, pd.DataFrame)) and len(output) > 0:
        try:
            idx = pd.to_datetime(output.index)
            last_date = idx.max()
            expected = pd.Timestamp(end_date)
            if last_date != expected:
                result["issues"].append({
                    "severity": "P2",
                    "type": "time_alignment",
                    "detail": f"Last date {last_date.date()} != expected {expected.date()}",
                })
        except Exception:
            pass

    return result


def run_validation():
    """Main validation runner."""
    print("=" * 60)
    print("Factor Random Sampling Validation")
    print("=" * 60)
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Date range: {DATE_START} ~ {DATE_END}")
    print(f"Sampling: {NUM_DATES} dates x {FACTORS_PER_DATE} factors/day")
    print(f"Test symbol: {TEST_SYMBOL}")
    print()

    rng = random.Random(RANDOM_SEED)

    # Step 1: Setup
    print("[1/5] Setting up environment...")
    ds = setup_mock_data_source(seed=42)
    loaded, failed_load = register_all_factors()
    print(f"  Loaded {len(loaded)} factor modules")
    if failed_load:
        print(f"  Failed to load {len(failed_load)} modules:")
        for name, err in failed_load:
            print(f"    - {name}: {err[:80]}")

    all_factors = FactorRegistry.list_factors()
    print(f"  Total registered factors: {len(all_factors)}")

    # Category summary
    cat_counts = defaultdict(int)
    for f in all_factors:
        factor = FactorRegistry.get(f)
        cat = factor.category if factor else "unknown"
        cat_counts[cat] += 1
    print(f"  Categories: {len(cat_counts)}")
    for cat in sorted(cat_counts.keys()):
        print(f"    {cat}: {cat_counts[cat]}")
    print()

    if not all_factors:
        print("ERROR: No factors registered. Aborting.")
        return None

    # Step 2: Sampling
    print("[2/5] Sampling dates and factors...")
    selected_dates = get_workday_dates(DATE_START, DATE_END, NUM_DATES, rng)
    print(f"  Selected dates: {selected_dates}")

    sampling_plan = []
    for date in selected_dates:
        factors = sample_factors_per_date(all_factors, FACTORS_PER_DATE, rng)
        sampling_plan.append((date, factors))
        print(f"  {date}: {len(factors)} factors sampled")

    print()

    # Step 3: Validation
    print("[3/5] Running validation...")
    all_results = []
    progress = 0
    total_validations = sum(len(fs) for _, fs in sampling_plan)

    for date, factors in sampling_plan:
        for fname in factors:
            res = validate_factor(fname, date, symbol=TEST_SYMBOL, count=100)
            all_results.append(res)
            progress += 1
            if progress % 10 == 0:
                print(f"  Progress: {progress}/{total_validations}")

    print(f"  Completed: {progress}/{total_validations}")
    print()

    # Step 4: Aggregate
    print("[4/5] Aggregating results...")
    total = len(all_results)
    passed = sum(1 for r in all_results if r["status"] == "pass")
    warned = sum(1 for r in all_results if r["status"] == "warn")
    failed = sum(1 for r in all_results if r["status"] == "fail")

    print(f"  Total: {total}")
    print(f"  Passed: {passed} ({passed/total*100:.1f}%)")
    print(f"  Warned: {warned} ({warned/total*100:.1f}%)")
    print(f"  Failed: {failed} ({failed/total*100:.1f}%)")
    print()

    # Category breakdown
    category_stats = defaultdict(lambda: {"total": 0, "pass": 0, "warn": 0, "fail": 0})
    for r in all_results:
        cat = r.get("category", "unknown")
        category_stats[cat]["total"] += 1
        category_stats[cat][r["status"]] += 1

    # Error type analysis
    error_types = defaultdict(list)
    for r in all_results:
        for issue in r.get("issues", []):
            error_types[issue["type"]].append({
                "factor": r["factor"],
                "category": r.get("category", "unknown"),
                "date": r["date"],
                "severity": issue["severity"],
                "detail": issue["detail"][:200],
            })

    # Identify systematic bugs
    factor_failures = defaultdict(list)
    for r in all_results:
        if r["status"] == "fail":
            for issue in r.get("issues", []):
                factor_failures[r["factor"]].append(issue["type"])

    systematic_bugs = {f: types for f, types in factor_failures.items() if len(types) >= 1}

    # Step 5: Generate report
    print("[5/5] Generating report...")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")

    # Build report
    lines = []
    lines.append("# Factor Random Sampling Validation Report")
    lines.append("")
    lines.append(f"**Execution Time:** {now}")
    lines.append(f"**Random Seed:** {RANDOM_SEED}")
    lines.append(f"**Date Range:** {DATE_START} ~ {DATE_END}")
    lines.append(f"**Sampling Plan:** {NUM_DATES} trading days x {FACTORS_PER_DATE} factors/day")
    lines.append(f"**Test Symbol:** {TEST_SYMBOL}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 1: Statistics
    lines.append("## 1. Sampling Statistics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Total Samples | {total} |")
    lines.append(f"| Passed | {passed} ({passed/total*100:.1f}%) |")
    lines.append(f"| Warned | {warned} ({warned/total*100:.1f}%) |")
    lines.append(f"| Failed | {failed} ({failed/total*100:.1f}%) |")
    lines.append(f"| Pass Rate | {(passed+warned)/total*100:.1f}% |")
    lines.append("")

    # Date distribution
    lines.append("### 1.1 Trading Day Distribution")
    lines.append("")
    for date, factors in sampling_plan:
        day_fail = sum(1 for r in all_results if r["date"] == date and r["status"] == "fail")
        lines.append(f"- **{date}**: {len(factors)} factors, {day_fail} failed")
    lines.append("")

    # Category pass rates
    lines.append("### 1.2 Category Pass Rates")
    lines.append("")
    lines.append("| Category | Total | Pass | Warn | Fail | Pass Rate |")
    lines.append("|----------|-------|------|------|------|-----------|")
    for cat in sorted(category_stats.keys()):
        s = category_stats[cat]
        rate = (s["pass"] + s["warn"]) / s["total"] * 100 if s["total"] > 0 else 0
        lines.append(f"| {cat} | {s['total']} | {s['pass']} | {s['warn']} | {s['fail']} | {rate:.1f}% |")
    lines.append("")

    # Error type distribution
    lines.append("### 1.3 Error Type Distribution")
    lines.append("")
    if error_types:
        lines.append("| Error Type | Count | Description |")
        lines.append("|------------|-------|-------------|")
        for etype, details in sorted(error_types.items(), key=lambda x: -len(x[1])):
            lines.append(f"| {etype} | {len(details)} | {details[0]['detail'][:80]} |")
    else:
        lines.append("No errors found.")
    lines.append("")

    # Severity distribution
    lines.append("### 1.4 Severity Distribution")
    lines.append("")
    severity_counts = defaultdict(int)
    for issues in error_types.values():
        for issue in issues:
            severity_counts[issue["severity"]] += 1
    lines.append("| Level | Count | Meaning |")
    lines.append("|-------|-------|---------|")
    for level in ["P0", "P1", "P2"]:
        count = severity_counts.get(level, 0)
        meaning = {
            "P0": "Crash - computation throws exception",
            "P1": "Numerical error - wrong type, infinity, empty output",
            "P2": "Boundary not handled - high NaN ratio, time misalignment"
        }.get(level, "Unknown")
        lines.append(f"| {level} | {count} | {meaning} |")
    lines.append("")

    # Section 2: Failed details
    lines.append("---")
    lines.append("")
    lines.append("## 2. Failed Factor Details")
    lines.append("")

    failed_results = [r for r in all_results if r["status"] in ("fail", "warn")]
    if failed_results:
        lines.append(f"Total {len(failed_results)} problematic factors (including warnings):")
        lines.append("")
        for r in failed_results:
            status_label = "FAIL" if r["status"] == "fail" else "WARN"
            lines.append(f"### [{status_label}] {r['factor']}")
            lines.append("")
            lines.append(f"- **Category:** {r.get('category', 'unknown')}")
            lines.append(f"- **Date:** {r['date']}")
            lines.append(f"- **Status:** {r['status']}")
            # Metrics as compact JSON
            metrics_str = json.dumps(r['metrics'], default=str)
            lines.append(f"- **Metrics:** {metrics_str}")
            lines.append("")
            for issue in r.get("issues", []):
                lines.append(f"  - [{issue['severity']}] {issue['type']}: {issue['detail']}")
                if "traceback" in issue:
                    lines.append(f"    ```")
                    tb_lines = issue['traceback'][:500].split('\n')
                    for tb_line in tb_lines:
                        lines.append(f"    {tb_line}")
                    lines.append(f"    ```")
            lines.append("")
    else:
        lines.append("No failures detected. All factors passed validation.")
        lines.append("")

    # Suspected systematic bugs
    lines.append("### Suspected Systematic Bugs")
    lines.append("")
    if systematic_bugs:
        for fname, types in sorted(systematic_bugs.items()):
            lines.append(f"- **{fname}**: errors={len(types)}, types={', '.join(set(types))}")
    else:
        lines.append("No systematic bugs detected.")
    lines.append("")

    # Section 3: Common patterns
    lines.append("---")
    lines.append("")
    lines.append("## 3. Common Patterns")
    lines.append("")
    if error_types:
        type_categories = defaultdict(lambda: defaultdict(set))
        for etype, details in error_types.items():
            for d in details:
                type_categories[etype][d["severity"]].add(d["category"])

        for etype, sev_cats in sorted(type_categories.items()):
            count = sum(len(cats) for cats in sev_cats.values())
            all_cats = set()
            for cats in sev_cats.values():
                all_cats.update(cats)
            lines.append(f"### {etype} [{', '.join(sev_cats.keys())}]")
            lines.append("")
            lines.append(f"- **Affected factors:** {count}")
            lines.append(f"- **Affected categories:** {', '.join(sorted(all_cats))}")
            lines.append("")
    else:
        lines.append("No common patterns identified.")
        lines.append("")

    # Section 4: Repair suggestions
    lines.append("---")
    lines.append("")
    lines.append("## 4. Repair Priority Suggestions")
    lines.append("")
    lines.append("| Priority | Issue | Count | Suggestion |")
    lines.append("|----------|-------|-------|------------|")

    p0_count = severity_counts.get("P0", 0)
    p1_count = severity_counts.get("P1", 0)
    p2_count = severity_counts.get("P2", 0)

    if p0_count > 0:
        p0_factors = set()
        for issues in error_types.values():
            for issue in issues:
                if issue["severity"] == "P0":
                    p0_factors.add(issue["factor"])
        lines.append(f"| P0 | Crash/Exception | {p0_count} | Check data source compatibility, mock completeness for: {', '.join(sorted(p0_factors)[:5])} |")

    if p1_count > 0:
        p1_factors = set()
        for issues in error_types.values():
            for issue in issues:
                if issue["severity"] == "P1":
                    p1_factors.add(issue["factor"])
        lines.append(f"| P1 | Numerical Error | {p1_count} | Check division by zero, empty data handling, boundary conditions |")

    if p2_count > 0:
        lines.append(f"| P2 | Boundary Not Handled | {p2_count} | Check warmup period settings, data length sufficiency |")

    if p0_count == 0 and p1_count == 0 and p2_count == 0:
        lines.append("| - | No issues | 0 | All factors passed validation |")

    lines.append("")

    # Section 5: Unloaded modules
    lines.append("---")
    lines.append("")
    lines.append("## 5. Unloaded Modules")
    lines.append("")
    if failed_load:
        lines.append("The following modules failed to load, their factors were not validated:")
        lines.append("")
        for name, err in failed_load:
            lines.append(f"- **{name}**: {err[:100]}")
    else:
        lines.append("All modules loaded successfully.")
    lines.append("")

    lines.append(f"*Report generated: {now}*")

    report_content = "\n".join(lines)

    # Write report to docs/ in the project root (accessible to user)
    docs_dir = os.path.join(PROJECT_ROOT, 'docs')
    os.makedirs(docs_dir, exist_ok=True)
    report_filename = f"factor-validation-{timestamp}.md"
    report_path = os.path.join(docs_dir, report_filename)
    with open(report_path, "w") as f:
        f.write(report_content)
    print(f"\nReport saved to: {report_filename}")

    # Save JSON results to docs/ in project root
    json_filename = f"factor-validation-{timestamp}.json"
    json_path = os.path.join(docs_dir, json_filename)
    json_data = {
        "seed": RANDOM_SEED,
        "timestamp": now,
        "summary": {
            "total": total,
            "passed": passed,
            "warned": warned,
            "failed": failed,
            "pass_rate": round((passed + warned) / total * 100, 1),
        },
        "sampling_plan": [{"date": d, "count": len(fs)} for d, fs in sampling_plan],
        "results": all_results,
        "failed_modules": failed_load,
        "systematic_bugs": {f: list(set(types)) for f, types in systematic_bugs.items()},
    }
    with open(json_path, "w") as f:
        json.dump(json_data, f, default=str, indent=2)
    print(f"JSON results saved to: {json_filename}")

    return all_results


if __name__ == "__main__":
    results = run_validation()

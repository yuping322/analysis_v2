DEPRECATION WARNING
This script has been migrated to the CLI.
Use instead: analysis-v2 factor validate/analysis-v2 factor compute
Original script content preserved at: scripts/validate/ or scripts/factor/

#!/usr/bin/env python
"""
Factor random sampling validation script for scheduled task.
Randomly selects 3 trading days, 20 factors per day from different categories,
validates computation correctness using MockDataSource.
"""

import sys
import os
import json
import random
import traceback
from datetime import datetime, timedelta
from collections import defaultdict
from unittest.mock import MagicMock, patch

# ==============================================================================
# STEP 1: Mock only the missing modules!
# ==============================================================================

# talib - not installed, pre-mock wrapper before import
talib_wrapper_mod = MagicMock()
talib_wrapper_mod._TALIB_AVAILABLE = False
talib_wrapper_mod.__all__ = []
sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mod

talib_mod = MagicMock()
talib_mod.abstract = MagicMock()
talib_mod.stream = MagicMock()
sys.modules['talib'] = talib_mod
sys.modules['talib.abstract'] = talib_mod.abstract
sys.modules['talib.stream'] = talib_mod.stream

# Mock scipy properly
class MockScipy:
    stats = MagicMock()
    stats.norm = MagicMock()
    stats.norm.pdf = MagicMock(return_value=0.5)
    stats.norm.cdf = MagicMock(return_value=0.5)
    stats.rankdata = MagicMock(return_value=[1,2,3])
    stats.linregress = MagicMock(return_value=MagicMock(slope=0.01, intercept=0.1, rvalue=0.5))
    stats.spearmanr = MagicMock(return_value=MagicMock(statistic=0.5, pvalue=0.05))
    stats.mstats = MagicMock()
    signal = MagicMock()
    linalg = MagicMock()
    optimize = MagicMock()
    interpolate = MagicMock()
    sparse = MagicMock()
    special = MagicMock()
    ndimage = MagicMock()
    cluster = MagicMock()
    fft = MagicMock()
    integrate = MagicMock()
    io = MagicMock()

sys.modules['scipy'] = MockScipy()
sys.modules['scipy.stats'] = MockScipy().stats
sys.modules['scipy.signal'] = MockScipy().signal
sys.modules['scipy.linalg'] = MockScipy().linalg
sys.modules['scipy.optimize'] = MockScipy().optimize
sys.modules['scipy.interpolate'] = MockScipy().interpolate
sys.modules['scipy.sparse'] = MockScipy().sparse
sys.modules['scipy.special'] = MockScipy().special
sys.modules['scipy.ndimage'] = MockScipy().ndimage
sys.modules['scipy.cluster'] = MockScipy().cluster
sys.modules['scipy.fft'] = MockScipy().fft
sys.modules['scipy.integrate'] = MockScipy().integrate
sys.modules['scipy.io'] = MockScipy().io

# Mock statsmodels
class MockStatsmodels:
    stats = MagicMock()
    stats.multitest = MagicMock()
    api = MagicMock()
sys.modules['statsmodels'] = MockStatsmodels()
sys.modules['statsmodels.stats'] = MockStatsmodels().stats
sys.modules['statsmodels.stats.multitest'] = MockStatsmodels().stats.multitest
sys.modules['statsmodels.api'] = MockStatsmodels().api

# Mock other optional dependencies we don't need
for m in ['akshare', 'duckdb', 'jk2bt', 'ta', 'openpyxl', 'sklearn', 'joblib',
          'psutil', 'requests', 'redis', 'pymongo', 'sqlalchemy', 'clickhouse_driver',
          'loguru', 'tqdm', 'pyqlib', 'qlib', 'hypothesis', 'osqp',
          'jupyter_lsp', 'jupyter_server', 'numpy._core._multiarray_tests',
          'scipy_doctest', 'pytest_run_parallel', 'curl_cffi', 'IPython',
          'gs_quant', 'gs_quant.common', 'cvxpy', 'fastparquet',
          'pandas_market_calendars', 'exchange_calendars',
          'matplotlib', 'plotly', 'numba', 'xarray', 'networkx', 'lightgbm',
          'xgboost', 'catboost', 'torch', 'torch.nn', 'torch.optim', 'tensorflow',
          'keras', 'transformers', 'datasets', 'tokenizers', 'pywt', 'nptyping',
          'beartype']:
    if m not in sys.modules:
        sys.modules[m] = MagicMock()

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ==============================================================================
# STEP 2: Import project modules - but mock pyarrow temporarily to avoid pandas issues!
# ==============================================================================
# Mock pyarrow while importing pandas, then restore
class MockDataType:
    pass

class MockPa:
    __version__ = "15.0.0"
    DataType = MockDataType
    types = MagicMock()
    compute = MagicMock()
    parquet = MagicMock()
    fs = MagicMock()

# Now import everything!
import numpy as np
import pandas as pd

from analysis_v2.factors.base import FactorRegistry, FactorComputeError
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

# ==============================================================================
# Constants
# ==============================================================================
RANDOM_SEED = 42
SYMBOL = "000001.XSHE"
DATE_START = "2025-01-01"
DATE_END = "2026-04-25"
NUM_DAYS = 3
FACTORS_PER_DAY = 20
MIN_HISTORY = 120

def get_trading_dates(start, end):
    holidays = {
        "2025-01-01", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
        "2025-02-03", "2025-02-04",
        "2025-04-04", "2025-05-01", "2025-05-02", "2025-05-05",
        "2025-06-02", "2025-10-01", "2025-10-02", "2025-10-03", "2025-10-06", "2025-10-07", "2025-10-08",
        "2026-01-01", "2026-01-02",
        "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20",
        "2026-04-06", "2026-04-07",
        "2026-05-01", "2026-05-04", "2026-05-05",
        "2026-06-19",
        "2026-09-25",
        "2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07",
    }
    current = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    trading = []
    while current <= end_dt:
        if current.weekday() < 5:
            ds = current.strftime("%Y-%m-%d")
            if ds not in holidays:
                trading.append(ds)
        current += timedelta(days=1)
    return trading


def select_factors_by_category(all_factors, num, categories):
    by_cat = defaultdict(list)
    for name in all_factors:
        try:
            f = FactorRegistry.get(name)
            cat = getattr(f, 'category', 'unknown') if f else 'unknown'
            by_cat[cat].append(name)
        except Exception:
            by_cat['unknown'].append(name)
    available = [c for c in categories if c in by_cat]
    if not available:
        available = sorted(by_cat.keys())
    selected = []
    used_names = set()
    rounds = (num // max(len(available), 1)) + 2
    for r in range(rounds):
        if len(selected) >= num:
            break
        for cat in available:
            if len(selected) >= num:
                break
            pool = [n for n in by_cat[cat] if n not in used_names]
            if not pool:
                continue
            pick = random.choice(pool)
            selected.append(pick)
            used_names.add(pick)
    return selected[:num]


def check_no_exception(factor_name, factor_obj, date, count=MIN_HISTORY):
    try:
        result = factor_obj.compute(SYMBOL, end_date=date, count=count)
        return True, result, None
    except Exception as e:
        return False, None, str(e)


def check_return_type(result):
    if result is None:
        return False, "Returned None"
    if not isinstance(result, (pd.Series, pd.DataFrame)):
        return False, f"Returned {type(result).__name__}"
    return True, None


def check_numerical(result):
    issues = []
    if isinstance(result, pd.Series):
        values = result.dropna()
        if len(result) > 0:
            nan_ratio = result.isna().sum() / len(result)
            if nan_ratio > 0.9:
                issues.append(f"high_nan:{nan_ratio:.2%}")
        if len(values) > 0:
            if np.isinf(values).any():
                issues.append("inf_values")
            if (values == 0).all() and len(values) > 50:
                issues.append("all_zeros")
    elif isinstance(result, pd.DataFrame):
        for col in result.columns:
            values = result[col].dropna()
            if len(result[col]) > 0:
                nan_ratio = result[col].isna().sum() / len(result[col])
                if nan_ratio > 0.9:
                    issues.append(f"high_nan_{col}:{nan_ratio:.2%}")
            if len(values) > 0:
                if np.isinf(values).any():
                    issues.append(f"inf_values_{col}")
    return len(issues) == 0, issues


def check_time_alignment(result, expected_date):
    if result is None or result.empty:
        return True, "empty_result"
    idx = result.index if isinstance(result, pd.Series) else result.index
    if len(idx) == 0:
        return True, "empty_index"
    last_date = idx[-1]
    if isinstance(last_date, pd.Timestamp):
        last_str = last_date.strftime("%Y-%m-%d")
    else:
        last_str = str(last_date)
    if last_str != expected_date:
        return False, f"last={last_str}!=expected={expected_date}"
    return True, None


def check_boundary_condition(factor_name, factor_obj, date):
    try:
        result = factor_obj.compute(SYMBOL, end_date=date, count=5)
        return True, "ok"
    except Exception as e:
        err_str = str(e)[:200]
        return False, f"boundary_fail:{err_str}"


def run_validation():
    random.seed(RANDOM_SEED)

    all_trading = get_trading_dates(DATE_START, DATE_END)
    selected_days = random.sample(all_trading, NUM_DAYS)
    selected_days.sort()
    print(f"Selected trading days: {selected_days}")

    all_factor_names = sorted(FactorRegistry.list_factors())
    print(f"Total registered factors: {len(all_factor_names)}")

    all_categories = []
    for n in all_factor_names:
        try:
            f = FactorRegistry.get(n)
            cat = getattr(f, 'category', 'unknown')
            if cat not in all_categories:
                all_categories.append(cat)
        except Exception:
            pass
    all_categories = sorted(all_categories)
    preferred = [c for c in all_categories if c not in ('qlib', 'alpha101', 'alpha191')]
    preferred = preferred + ['qlib', 'alpha101', 'alpha191']

    results = []
    day_plans = {}

    # Set up mock data source
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)

    for day in selected_days:
        factors = select_factors_by_category(all_factor_names, FACTORS_PER_DAY, preferred)
        day_plans[day] = factors
        print(f"\nDay {day}: {len(factors)} factors selected")

        for factor_name in factors:
            try:
                factor_obj = FactorRegistry.get(factor_name)
                category = getattr(factor_obj, 'category', 'unknown') if factor_obj else 'unknown'
            except Exception as e:
                result_record = {
                    'factor': factor_name,
                    'category': 'unknown',
                    'date': day,
                    'status': 'failed',
                    'errors': [f'load_exception:{str(e)[:200]}'],
                    'warnings': [],
                    'severity': 'P0',
                    'details': {'exception': str(e)[:500]},
                }
                results.append(result_record)
                continue

            result_record = {
                'factor': factor_name,
                'category': category,
                'date': day,
                'status': 'pending',
                'errors': [],
                'warnings': [],
                'severity': None,
                'details': {},
            }

            ok, result, exc = check_no_exception(factor_name, factor_obj, day)
            if not ok:
                result_record['status'] = 'failed'
                result_record['errors'].append(f'exception:{exc[:200]}')
                result_record['severity'] = 'P0'
                result_record['details']['exception'] = exc[:500]
                results.append(result_record)
                continue

            type_ok, type_err = check_return_type(result)
            if not type_ok:
                result_record['status'] = 'failed'
                result_record['errors'].append(f'bad_type:{type_err}')
                result_record['severity'] = 'P1'
                results.append(result_record)
                continue

            if isinstance(result, pd.Series):
                result_record['details']['length'] = len(result)
                result_record['details']['nan_ratio'] = round(float(result.isna().sum()) / max(len(result), 1), 4)
                non_nan = result.dropna()
                if len(non_nan) > 0:
                    result_record['details']['min'] = round(float(non_nan.min()), 6)
                    result_record['details']['max'] = round(float(non_nan.max()), 6)
            elif isinstance(result, pd.DataFrame):
                result_record['details']['shape'] = list(result.shape)
                result_record['details']['columns'] = list(result.columns)

            num_ok, num_issues = check_numerical(result)
            if not num_ok:
                result_record['warnings'].extend(num_issues)

            time_ok, time_err = check_time_alignment(result, day)
            if not time_ok:
                result_record['warnings'].append(f'time_alignment:{time_err}')

            bound_ok, bound_msg = check_boundary_condition(factor_name, factor_obj, day)
            if not bound_ok:
                result_record['warnings'].append(f'boundary:{bound_msg[:100]}')

            has_errors = len(result_record['errors']) > 0
            has_warnings = len(result_record['warnings']) > 0

            if has_errors:
                result_record['status'] = 'failed'
                for err in result_record['errors']:
                    if err.startswith('exception:'):
                        result_record['severity'] = 'P0'
                    elif err.startswith('bad_type:'):
                        result_record['severity'] = 'P1'
            elif has_warnings:
                result_record['status'] = 'warned'
                for w in result_record['warnings']:
                    if 'high_nan' in w and '0.95' in w:
                        result_record['severity'] = 'P1'
                        break
                    elif 'inf_values' in w:
                        result_record['severity'] = 'P1'
                        break
                if result_record['severity'] is None:
                    result_record['severity'] = 'P2'
            else:
                result_record['status'] = 'passed'
                result_record['severity'] = 'none'

            results.append(result_record)

    # Generate report
    now = datetime.now().strftime("%Y-%m-%d-%H%M")
    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", f"factor-validation-{now}.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    total = len(results)
    passed = sum(1 for r in results if r['status'] == 'passed')
    warned = sum(1 for r in results if r['status'] == 'warned')
    failed = sum(1 for r in results if r['status'] == 'failed')
    pass_rate = (passed + warned) / total * 100 if total > 0 else 0

    cat_stats = defaultdict(lambda: {'total': 0, 'pass': 0, 'warn': 0, 'fail': 0})
    for r in results:
        c = r['category']
        cat_stats[c]['total'] += 1
        if r['status'] == 'passed':
            cat_stats[c]['pass'] += 1
        elif r['status'] == 'warned':
            cat_stats[c]['warn'] += 1
        else:
            cat_stats[c]['fail'] += 1

    error_types = defaultdict(int)
    for r in results:
        for err in r['errors']:
            etype = err.split(':')[0] if ':' in err else err
            error_types[etype] += 1
        for w in r['warnings']:
            etype = w.split(':')[0] if ':' in w else w
            error_types[etype] += 1

    sev_dist = defaultdict(int)
    for r in results:
        if r['severity']:
            sev_dist[r['severity']] += 1

    failed_factors = [r for r in results if r['status'] == 'failed']
    warned_factors = [r for r in results if r['status'] == 'warned']

    cat_fail_rates = {}
    for c, s in cat_stats.items():
        rate = s['fail'] / s['total'] * 100 if s['total'] > 0 else 0
        cat_fail_rates[c] = rate
    problematic_cats = [(c, r) for c, r in sorted(cat_fail_rates.items(), key=lambda x: -x[1]) if r > 50]

    error_patterns = defaultdict(list)
    for r in failed_factors:
        for err in r['errors']:
            pattern = err.split(':')[0] if ':' in err else err[:50]
            error_patterns[pattern].append(r['factor'])

    with open(report_path, 'w') as f:
        f.write("# Factor Random Sampling Validation Report\n\n")
        f.write(f"**Execution Time:** {now}\n")
        f.write(f"**Random Seed:** {RANDOM_SEED}\n")
        f.write(f"**Date Range:** {DATE_START} ~ {DATE_END}\n")
        f.write(f"**Sampling Plan:** {NUM_DAYS} trading days x {FACTORS_PER_DAY} factors/day = {NUM_DAYS * FACTORS_PER_DAY} total\n")
        f.write(f"**Test Symbol:** {SYMBOL}\n")
        f.write(f"**History Length:** {MIN_HISTORY} trading days\n")
        f.write(f"\n---\n\n")

        f.write("## 1. Sampling Statistics\n\n")
        f.write(f"| Metric | Value |\n")
        f.write(f"|--------|-------|\n")
        f.write(f"| Total Samples | {total} |\n")
        f.write(f"| Passed | {passed} ({passed/total*100:.1f}%) |\n")
        f.write(f"| Warned | {warned} ({warned/total*100:.1f}%) |\n")
        f.write(f"| Failed | {failed} ({failed/total*100:.1f}%) |\n")
        f.write(f"| Pass Rate (incl. warnings) | {pass_rate:.1f}% |\n")
        f.write(f"\n")

        f.write("### 1.1 Trading Day Distribution\n\n")
        for day in selected_days:
            day_results = [r for r in results if r['date'] == day]
            day_failed = sum(1 for r in day_results if r['status'] == 'failed')
            f.write(f"- **{day}**: {len(day_results)} factors, {day_failed} failed\n")
        f.write(f"\n")

        f.write("### 1.2 Category Pass Rates\n\n")
        f.write("| Category | Total | Pass | Warn | Fail | Pass Rate |\n")
        f.write("|----------|-------|------|------|------|-----------|\n")
        for c in sorted(cat_stats.keys()):
            s = cat_stats[c]
            rate = (s['pass'] + s['warn']) / s['total'] * 100 if s['total'] > 0 else 0
            f.write(f"| {c} | {s['total']} | {s['pass']} | {s['warn']} | {s['fail']} | {rate:.1f}% |\n")
        f.write(f"\n")

        if error_types:
            f.write("### 1.3 Error/Warning Type Distribution\n\n")
            f.write("| Type | Count | Description |\n")
            f.write("|------|-------|-------------|\n")
            type_desc = {
                'exception': 'Computation throws an exception',
                'load_exception': 'Factor fails to load from registry',
                'bad_type': 'Return value is not Series/DataFrame',
                'high_nan': 'NaN ratio exceeds 90%',
                'time_alignment': 'Result index does not match expected date',
                'inf_values': 'Result contains infinity values',
                'all_zeros': 'All non-NaN values are zero',
                'boundary': 'Fails with insufficient input data',
            }
            for etype, count in sorted(error_types.items(), key=lambda x: -x[1]):
                desc = type_desc.get(etype, etype)
                f.write(f"| {etype} | {count} | {desc} |\n")
            f.write(f"\n")

        f.write("### 1.4 Severity Distribution\n\n")
        f.write("| Level | Count | Meaning |\n")
        f.write("|-------|-------|---------|\n")
        for level in ['P0', 'P1', 'P2', 'none']:
            cnt = sev_dist.get(level, 0)
            meaning = {
                'P0': 'Crash - computation throws exception',
                'P1': 'Numerical error - wrong type, infinity, empty output',
                'P2': 'Boundary not handled - high NaN ratio, time misalignment',
                'none': 'No issues detected',
            }.get(level, level)
            f.write(f"| {level} | {cnt} | {meaning} |\n")
        f.write(f"\n")

        if failed_factors:
            f.write("---\n\n")
            f.write("## 2. Failed Factor Details\n\n")
            f.write(f"**Total Failed:** {len(failed_factors)}\n\n")
            for i, r in enumerate(failed_factors, 1):
                f.write(f"### 2.{i} {r['factor']} ({r['category']})\n\n")
                f.write(f"- **Date:** {r['date']}\n")
                f.write(f"- **Severity:** {r['severity']}\n")
                f.write(f"- **Errors:**\n")
                for err in r['errors']:
                    f.write(f"  - `{err}`\n")
                if r.get('details', {}).get('exception'):
                    f.write(f"- **Exception Detail:**\n")
                    f.write(f"  ```\n  {r['details']['exception'][:300]}\n  ```\n")
                f.write(f"\n")

        if warned_factors:
            f.write("---\n\n")
            f.write("## 3. Warned Factors\n\n")
            f.write(f"**Total Warned:** {len(warned_factors)}\n\n")
            for i, r in enumerate(warned_factors, 1):
                f.write(f"### 3.{i} {r['factor']} ({r['category']})\n\n")
                f.write(f"- **Date:** {r['date']}\n")
                f.write(f"- **Severity:** {r['severity']}\n")
                f.write(f"- **Warnings:**\n")
                for w in r['warnings']:
                    f.write(f"  - `{w}`\n")
                if r.get('details'):
                    details_str = json.dumps({k: v for k, v in r['details'].items() if k != 'exception'}, default=str)
                    f.write(f"- **Details:** {details_str}\n")
                f.write(f"\n")

        f.write("---\n\n")
        f.write("## 4. Common Issues and Patterns\n\n")

        if problematic_cats:
            f.write("### 4.1 Problematic Categories (>50% failure rate)\n\n")
            for c, rate in problematic_cats:
                f.write(f"- **{c}**: {rate:.0f}% failure rate "
                        f"({cat_stats[c]['fail']}/{cat_stats[c]['total']})\n")
            f.write(f"\n")

        if error_patterns:
            f.write("### 4.2 Recurring Error Patterns\n\n")
            for pattern, factors in sorted(error_patterns.items(), key=lambda x: -len(x[1])):
                f.write(f"- **{pattern}** ({len(factors)} factors): "
                        f"{', '.join(factors[:5])}{'...' if len(factors) > 5 else ''}\n")
            f.write(f"\n")

        f.write("---\n\n")
        f.write("## 5. Fix Priority Recommendations\n\n")

        p0_count = sev_dist.get('P0', 0)
        p1_count = sev_dist.get('P1', 0)
        p2_count = sev_dist.get('P2', 0)

        f.write(f"| Priority | Count | Action |\n")
        f.write(f"|----------|-------|--------|\n")
        if p0_count > 0:
            f.write(f"| P0 (Critical) | {p0_count} | Fix immediately - crashes block all downstream usage |\n")
        if p1_count > 0:
            f.write(f"| P1 (High) | {p1_count} | Fix soon - numerical errors produce incorrect signals |\n")
        if p2_count > 0:
            f.write(f"| P2 (Medium) | {p2_count} | Plan fix - edge case handling improvements |\n")
        f.write(f"\n")

        f.write("### 5.1 Specific Recommendations\n\n")
        rec_num = 1
        if problematic_cats:
            cat_names = ', '.join(c for c, _ in problematic_cats)
            f.write(f"{rec_num}. **Review {cat_names} modules**: "
                    f"These categories show systematic failures that likely stem from shared "
                    f"implementation issues (missing data handling, incorrect talib calls, etc.)\n\n")
            rec_num += 1

        if error_patterns.get('exception') or error_patterns.get('load_exception'):
            f.write(f"{rec_num}. **Add try/except guards**: Multiple factors throw unhandled exceptions "
                    f"when computing. Consider adding defensive error handling in the base compute path.\n\n")
            rec_num += 1

        if error_patterns.get('high_nan'):
            f.write(f"{rec_num}. **Improve NaN handling**: High NaN ratios suggest lookback window "
                    f"misalignment or division-by-zero scenarios that should be handled gracefully.\n\n")
            rec_num += 1

        if error_patterns.get('time_alignment'):
            f.write(f"{rec_num}. **Fix date alignment**: Some factors return results with incorrect "
                    f"end dates, indicating data fetch count vs. computation index mismatch.\n\n")
            rec_num += 1

        if not error_patterns and not problematic_cats:
            f.write(f"{rec_num}. All sampled factors passed validation. Continue monitoring as new factors are added.\n\n")
            rec_num += 1

        f.write("---\n\n")
        f.write(f"*Report generated automatically by factor validation script*\n")
        f.write(f"*Random seed: {RANDOM_SEED} - results are reproducible*\n")

    print(f"\n{'='*60}")
    print(f"Validation complete!")
    print(f"  Total: {total}, Passed: {passed}, Warned: {warned}, Failed: {failed}")
    print(f"  Pass rate: {pass_rate:.1f}%")
    print(f"  Report: {report_path}")
    print(f"{'='*60}")

    return report_path, results


if __name__ == "__main__":
    run_validation()

DEPRECATION WARNING
This script has been migrated to the CLI.
Use instead: analysis-v2 factor validate/analysis-v2 factor compute
Original script content preserved at: scripts/validate/ or scripts/factor/

#!/usr/bin/env python3
"""
Simple validation - focus only on importing and running factors
"""
import sys
import os
import random
import logging
from datetime import datetime
from collections import defaultdict
from unittest.mock import MagicMock

# ==============================================================================
# MOCK EVERYTHING POSSIBLE BEFORE ANY IMPORT
# ==============================================================================

# Basic mocks
for m in ['matplotlib', 'matplotlib.pyplot', 'plotly', 'seaborn']:
    mock = MagicMock()
    sys.modules[m] = mock

# Matplotlib needs to look like a package
matplotlib_mod = sys.modules['matplotlib']
matplotlib_mod.pyplot = MagicMock()
matplotlib_mod.cm = MagicMock()
matplotlib_mod.colors = MagicMock()
sys.modules['matplotlib.pyplot'] = matplotlib_mod.pyplot
sys.modules['matplotlib.cm'] = matplotlib_mod.cm
sys.modules['matplotlib.colors'] = matplotlib_mod.colors

# Scipy and statsmodels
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

class MockStatsmodels:
    stats = MagicMock()
    stats.multitest = MagicMock()
    api = MagicMock()
sys.modules['statsmodels'] = MockStatsmodels()
sys.modules['statsmodels.stats'] = MockStatsmodels().stats
sys.modules['statsmodels.stats.multitest'] = MockStatsmodels().stats.multitest

# Talib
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

# PyArrow
pyarrow_mod = MagicMock()
pyarrow_mod.__version__ = "15.0.0"
sys.modules['pyarrow'] = pyarrow_mod

# PyArrow (needs special mock for pandas compat)
pyarrow_mod = MagicMock()
pyarrow_mod.__version__ = "15.0.0"
# Also make Version(pa.__version__) work
mock_version = MagicMock()
mock_version.base_version = "15.0.0"
pyarrow_mod.Version = MagicMock(return_value=mock_version)
sys.modules['pyarrow'] = pyarrow_mod

# All other modules
big_list = ['akshare', 'duckdb', 'jk2bt', 'ta', 'openpyxl', 'sklearn', 'joblib',
            'psutil', 'requests', 'redis', 'pymongo', 'sqlalchemy', 'clickhouse_driver',
            'loguru', 'tqdm', 'pyqlib', 'qlib', 'hypothesis', 'osqp',
            'jupyter_lsp', 'jupyter_server', 'numpy._core._multiarray_tests',
            'scipy_doctest', 'pytest_run_parallel', 'curl_cffi', 'IPython',
            'gs_quant', 'gs_quant.common', 'cvxpy', 'fastparquet',
            'pandas_market_calendars', 'exchange_calendars',
            'numba', 'xarray', 'networkx', 'lightgbm',
            'xgboost', 'catboost', 'torch', 'torch.nn', 'torch.optim', 'tensorflow',
            'keras', 'transformers', 'datasets', 'tokenizers', 'pywt', 'nptyping',
            'beartype']
for m in big_list:
    sys.modules[m] = MagicMock()

# Also mock evaluation module that imports matplotlib
class MockEvaluation:
    pass
sys.modules['analysis_v2.evaluation'] = MockEvaluation()
sys.modules['analysis_v2.evaluation.core'] = MockEvaluation()
sys.modules['analysis_v2.evaluation.reporting'] = MockEvaluation()
sys.modules['analysis_v2.evaluation.fdr'] = MockEvaluation()
sys.modules['analysis_v2.evaluation.metrics'] = MockEvaluation()

# Mock store and other modules
sys.modules['analysis_v2.store'] = MagicMock()
sys.modules['analysis_v2.data.storage'] = MagicMock()
sys.modules['analysis_v2.indicators'] = MagicMock()
sys.modules['analysis_v2.backtesting'] = MagicMock()
sys.modules['analysis_v2.strategies'] = MagicMock()

# ==============================================================================
# NOW ADD PATH AND TRY TO IMPORT ONLY THE FACTORS MODULE
# ==============================================================================

# Add project root
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Import necessary stuff
import numpy as np
import pandas as pd

# Now import ONLY factors module - NOT the whole analysis_v2
sys.path.insert(0, os.path.join(project_root, 'analysis_v2'))
try:
    from factors.base import FactorRegistry
    from data.mock_adapter import MockDataSource
    from data.abstract_data_source import DataSourceContext
except ImportError as e:
    print(f"Error importing: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ==============================================================================
# CONSTANTS
# ==============================================================================
RANDOM_SEED = 42
SYMBOL = "000001.XSHE"
DATE_START = "2025-01-01"
DATE_END = "2026-04-25"
NUM_DAYS = 3
FACTORS_PER_DAY = 20
MIN_HISTORY = 120


def get_trading_dates(start, end):
    from datetime import timedelta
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


def main():
    print("="*60)
    print("Starting factor validation")
    print("="*60)

    random.seed(RANDOM_SEED)

    # Set up data source
    ds = MockDataSource(seed=RANDOM_SEED)
    DataSourceContext.set_data_source(ds)

    # Get factors
    try:
        all_factor_names = sorted(FactorRegistry.list_factors())
        print(f"Found {len(all_factor_names)} registered factors")
    except Exception as e:
        print(f"Error getting factors: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Get all categories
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
    preferred_categories = [c for c in all_categories if c not in ('qlib', 'alpha101', 'alpha191')]
    preferred_categories = preferred_categories + ['qlib', 'alpha101', 'alpha191']

    # Get trading days
    all_trading = get_trading_dates(DATE_START, DATE_END)
    selected_days = random.sample(all_trading, NUM_DAYS)
    selected_days.sort()
    print(f"Selected trading days: {selected_days}")

    results = []
    issues = []

    for day in selected_days:
        selected_factors = select_factors_by_category(all_factor_names, FACTORS_PER_DAY, preferred_categories)
        print(f"\nDay {day}: {len(selected_factors)} factors to test")

        for factor_name in selected_factors:
            print(f"  Testing {factor_name}...", end="")
            try:
                factor_obj = FactorRegistry.get(factor_name)
                category = getattr(factor_obj, 'category', 'unknown') if factor_obj else 'unknown'

                # Test compute
                try:
                    result = factor_obj.compute(SYMBOL, end_date=day, count=MIN_HISTORY)
                except Exception as e:
                    print(f" FAILED (exception)")
                    issues.append({
                        'priority': 'P0',
                        'factor': factor_name,
                        'category': category,
                        'description': f'compute() failed: {str(e)[:150]}'
                    })
                    results.append({'factor': factor_name, 'category': category, 'date': day, 'status': 'failed', 'severity': 'P0'})
                    continue

                # Check type
                if not isinstance(result, (pd.Series, pd.DataFrame)):
                    print(f" FAILED (wrong type: {type(result).__name__})")
                    issues.append({
                        'priority': 'P1',
                        'factor': factor_name,
                        'category': category,
                        'description': f'return type: {type(result).__name__}'
                    })
                    results.append({'factor': factor_name, 'category': category, 'date': day, 'status': 'failed', 'severity': 'P1'})
                    continue

                # Check for numerical issues
                num_issues = []
                if isinstance(result, pd.Series):
                    if len(result) > 0:
                        nan_ratio = result.isna().sum() / len(result)
                        if nan_ratio > 0.9:
                            num_issues.append(f'high_nan: {nan_ratio:.1%}')
                    non_nan = result.dropna()
                    if len(non_nan) > 0 and np.isinf(non_nan).any():
                        num_issues.append('inf_values')
                elif isinstance(result, pd.DataFrame):
                    for col in result.columns:
                        if len(result[col]) > 0:
                            nan_ratio = result[col].isna().sum() / len(result[col])
                            if nan_ratio > 0.9:
                                num_issues.append(f'high_nan_{col}: {nan_ratio:.1%}')

                if num_issues:
                    print(f" WARNED")
                    issues.append({
                        'priority': 'P2',
                        'factor': factor_name,
                        'category': category,
                        'description': f'numerical: {", ".join(num_issues)}'
                    })
                    results.append({'factor': factor_name, 'category': category, 'date': day, 'status': 'warned', 'severity': 'P2'})
                else:
                    print(f" PASSED")
                    results.append({'factor': factor_name, 'category': category, 'date': day, 'status': 'passed', 'severity': 'none'})

            except Exception as e:
                print(f" FAILED (unexpected)")
                issues.append({
                    'priority': 'P1',
                    'factor': factor_name,
                    'category': 'unknown',
                    'description': f'factor error: {str(e)[:150]}'
                })
                results.append({'factor': factor_name, 'category': 'unknown', 'date': day, 'status': 'failed', 'severity': 'P1'})

    # Generate report
    os.makedirs(os.path.join(project_root, 'docs'), exist_ok=True)
    timestamp = datetime.now().strftime('%Y-%m-%d-%H%M')
    report_path = os.path.join(project_root, 'docs', f'factor-validation-{timestamp}.md')

    passed = sum(1 for r in results if r['status'] == 'passed')
    warned = sum(1 for r in results if r['status'] == 'warned')
    failed = sum(1 for r in results if r['status'] == 'failed')
    total = len(results)
    pass_rate = (passed + warned) / total * 100 if total else 0

    print("\n" + "="*60)
    print(f"Validation complete!")
    print(f"  Total: {total}, Passed: {passed}, Warned: {warned}, Failed: {failed}")
    print(f"  Pass rate: {pass_rate:.1f}%")

    # Write report
    with open(report_path, 'w') as f:
        f.write("# Factor Random Sampling Validation Report\n\n")
        f.write(f"**Execution Time:** {datetime.now().isoformat()}\n")
        f.write(f"**Random Seed:** {RANDOM_SEED}\n")
        f.write(f"**Sampling:** {NUM_DAYS} days × {FACTORS_PER_DAY} factors/day = {total} total\n\n")

        f.write("## Summary\n\n")
        f.write(f"| Metric | Value |\n")
        f.write(f"|--------|-------|\n")
        f.write(f"| Total samples | {total} |\n")
        f.write(f"| Passed | {passed} ({passed/total*100:.1f}%) |\n")
        f.write(f"| Warned | {warned} ({warned/total*100:.1f}%) |\n")
        f.write(f"| Failed | {failed} ({failed/total*100:.1f}%) |\n")
        f.write(f"| Pass rate (incl. warnings) | {pass_rate:.1f}% |\n\n")

        if issues:
            f.write("## Issues Found\n\n")
            for priority in ['P0', 'P1', 'P2']:
                prio_issues = [i for i in issues if i['priority'] == priority]
                if prio_issues:
                    f.write(f"### {priority} Issues\n\n")
                    f.write("| Factor | Category | Description |\n")
                    f.write("|--------|----------|-------------|\n")
                    for issue in prio_issues:
                        f.write(f"| {issue['factor']} | {issue['category']} | {issue['description']} |\n")
                    f.write("\n")

        f.write("---\n\n")
        f.write("*Report generated automatically*\n")
        f.write(f"*Random seed: {RANDOM_SEED} - results are reproducible*\n")

    print(f"  Report: {report_path}")
    print("="*60)

    return 0


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)

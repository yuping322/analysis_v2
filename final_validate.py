DEPRECATION WARNING
This script has been migrated to the CLI.
Use instead: analysis-v2 factor validate/analysis-v2 factor compute
Original script content preserved at: scripts/validate/ or scripts/factor/

#!/usr/bin/env python3
"""
Final validation script - imports factors directly
"""
import sys
import os

# FIRST: MOCK evaluation and store modules BEFORE ANYTHING ELSE
# Create module mocks with contents
from types import ModuleType

# Mock store module
class MockStoreModule(ModuleType):
    class StoreManager:
        pass
class MockParquetModule(ModuleType):
    pass

store_mod = MockStoreModule('analysis_v2.store')
store_mod.manager = MockStoreModule('analysis_v2.store.manager')
store_mod.manager.StoreManager = MockStoreModule.StoreManager
store_mod.parquet = MockParquetModule('analysis_v2.store.parquet')

sys.modules['analysis_v2.store'] = store_mod
sys.modules['analysis_v2.store.manager'] = store_mod.manager
sys.modules['analysis_v2.store.parquet'] = store_mod.parquet

# Mock storage module
class MockStorageModule(ModuleType):
    class StorageDataSource:
        pass

storage_mod = MockStorageModule('analysis_v2.data.storage')
sys.modules['analysis_v2.data.storage'] = storage_mod

# Mock evaluation module - needs to export all symbols that __init__.py tries to import
class MockEvaluationModule(ModuleType):
    class Evaluator: pass
    class EvaluationResult: pass
    class QualityGate: pass
    class FDRController: pass
    class OverfittingDetector: pass
    class FactorMonitor: pass
    class FactorScorer: pass
    class FactorSelector: pass
    # FactorRegistry is actually in factors.base, but __init__.py imports it from evaluation!
    # We'll set it to a dummy class for now - we'll import the real one later
    class FactorRegistry: pass
    @staticmethod
    def create_tear_sheet(*args, **kwargs): pass
    @staticmethod
    def create_summary_table(*args, **kwargs): pass
    @staticmethod
    def ic_half_life(*args, **kwargs): pass
    @staticmethod
    def quantize_factor(*args, **kwargs): pass

eval_mod = MockEvaluationModule('analysis_v2.evaluation')
eval_mod.Evaluator = MockEvaluationModule.Evaluator
eval_mod.EvaluationResult = MockEvaluationModule.EvaluationResult
eval_mod.QualityGate = MockEvaluationModule.QualityGate
eval_mod.FDRController = MockEvaluationModule.FDRController
eval_mod.OverfittingDetector = MockEvaluationModule.OverfittingDetector
eval_mod.FactorMonitor = MockEvaluationModule.FactorMonitor
eval_mod.FactorScorer = MockEvaluationModule.FactorScorer
eval_mod.FactorSelector = MockEvaluationModule.FactorSelector
eval_mod.FactorRegistry = MockEvaluationModule.FactorRegistry
eval_mod.create_tear_sheet = MockEvaluationModule.create_tear_sheet
eval_mod.create_summary_table = MockEvaluationModule.create_summary_table
eval_mod.ic_half_life = MockEvaluationModule.ic_half_life
eval_mod.quantize_factor = MockEvaluationModule.quantize_factor
eval_mod.core = MockEvaluationModule('analysis_v2.evaluation.core')
eval_mod.reporting = MockEvaluationModule('analysis_v2.evaluation.reporting')
eval_mod.fdr = MockEvaluationModule('analysis_v2.evaluation.fdr')
eval_mod.metrics = MockEvaluationModule('analysis_v2.evaluation.metrics')
eval_mod.visualization = MockEvaluationModule('analysis_v2.evaluation.visualization')
sys.modules['analysis_v2.evaluation'] = eval_mod
sys.modules['analysis_v2.evaluation.core'] = eval_mod.core
sys.modules['analysis_v2.evaluation.reporting'] = eval_mod.reporting
sys.modules['analysis_v2.evaluation.fdr'] = eval_mod.fdr
sys.modules['analysis_v2.evaluation.metrics'] = eval_mod.metrics
sys.modules['analysis_v2.evaluation.visualization'] = eval_mod.visualization

# Mock other modules
class MockMiningModule(ModuleType):
    class FactorGenerator: pass
    class GeneticMiner: pass
    @staticmethod
    def mine_and_evaluate(*args, **kwargs): pass
    @staticmethod
    def mine_with_fdr(*args, **kwargs): pass

mining_mod = MockMiningModule('analysis_v2.mining')
mining_mod.FactorGenerator = MockMiningModule.FactorGenerator
mining_mod.GeneticMiner = MockMiningModule.GeneticMiner
mining_mod.mine_and_evaluate = MockMiningModule.mine_and_evaluate
mining_mod.mine_with_fdr = MockMiningModule.mine_with_fdr
sys.modules['analysis_v2.mining'] = mining_mod

sys.modules['analysis_v2.backtesting'] = MockEvaluationModule('analysis_v2.backtesting')

# Mock all optional dependencies
from unittest.mock import MagicMock
for mod_name in [
    'akshare', 'duckdb', 'jk2bt', 'ta', 'openpyxl', 'sklearn', 'joblib',
    'psutil', 'requests', 'redis', 'pymongo', 'sqlalchemy', 'clickhouse_driver',
    'loguru', 'tqdm', 'pyqlib', 'qlib', 'hypothesis', 'osqp',
    'jupyter_lsp', 'jupyter_server', 'numpy._core._multiarray_tests',
    'scipy_doctest', 'pytest_run_parallel', 'curl_cffi', 'IPython',
    'gs_quant', 'gs_quant.common', 'cvxpy', 'fastparquet',
    'pandas_market_calendars', 'exchange_calendars',
    'numba', 'xarray', 'networkx', 'lightgbm',
    'xgboost', 'catboost', 'torch', 'torch.nn', 'torch.optim', 'tensorflow',
    'keras', 'transformers', 'datasets', 'tokenizers', 'pywt', 'nptyping',
    'beartype', 'matplotlib', 'matplotlib.pyplot', 'plotly'
]:
    sys.modules[mod_name] = MagicMock()

# Now add project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Now import only what we need - bypassing main __init__.py
import random
import logging
from datetime import datetime
from collections import defaultdict
from unittest.mock import MagicMock

# Mock talib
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

# Import numpy and pandas
import numpy as np
import pandas as pd

# NOW IMPORT FACTORS - directly from factors package
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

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
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)

    logger.info("="*60)
    logger.info("Starting factor validation")
    logger.info("="*60)

    random.seed(RANDOM_SEED)

    # Set up mock data source
    ds = MockDataSource(seed=RANDOM_SEED)
    DataSourceContext.set_data_source(ds)

    # Get all factors
    all_factor_names = sorted(FactorRegistry.list_factors())
    logger.info(f"Found {len(all_factor_names)} registered factors")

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
    logger.info(f"Selected trading days: {selected_days}")

    results = []
    issues = []

    for day in selected_days:
        selected_factors = select_factors_by_category(all_factor_names, FACTORS_PER_DAY, preferred_categories)
        logger.info(f"Day {day}: {len(selected_factors)} factors to test")

        for factor_name in selected_factors:
            try:
                factor_obj = FactorRegistry.get(factor_name)
                category = getattr(factor_obj, 'category', 'unknown') if factor_obj else 'unknown'

                # Test compute without exception
                try:
                    result = factor_obj.compute(SYMBOL, end_date=day, count=MIN_HISTORY)
                except Exception as e:
                    issues.append({
                        'priority': 'P0',
                        'factor': factor_name,
                        'category': category,
                        'description': f'compute() failed: {str(e)[:200]}'
                    })
                    results.append({
                        'factor': factor_name, 'category': category, 'date': day,
                        'status': 'failed', 'severity': 'P0'
                    })
                    continue

                # Check return type
                if not isinstance(result, (pd.Series, pd.DataFrame)):
                    issues.append({
                        'priority': 'P1',
                        'factor': factor_name, 'category': category,
                        'description': f'bad return type: {type(result).__name__}'
                    })
                    results.append({
                        'factor': factor_name, 'category': category, 'date': day,
                        'status': 'failed', 'severity': 'P1'
                    })
                    continue

                # Check numerical issues
                numerical_issues = []
                if isinstance(result, pd.Series):
                    if len(result) > 0:
                        nan_ratio = result.isna().sum() / len(result)
                        if nan_ratio > 0.9:
                            numerical_issues.append(f'high_nan: {nan_ratio:.2%}')
                    non_nan = result.dropna()
                    if len(non_nan) > 0 and np.isinf(non_nan).any():
                        numerical_issues.append('inf_values')
                elif isinstance(result, pd.DataFrame):
                    for col in result.columns:
                        if len(result[col]) > 0:
                            nan_ratio = result[col].isna().sum() / len(result[col])
                            if nan_ratio > 0.9:
                                numerical_issues.append(f'high_nan_{col}: {nan_ratio:.2%}')
                        non_nan = result[col].dropna()
                        if len(non_nan) > 0 and np.isinf(non_nan).any():
                            numerical_issues.append(f'inf_values_{col}')

                if numerical_issues:
                    issues.append({
                        'priority': 'P2', 'factor': factor_name,
                        'category': category,
                        'description': f'numerical issues: {", ".join(numerical_issues)}'
                    })

                # Check time alignment
                time_ok = True
                time_desc = ""
                if result is not None and not result.empty:
                    idx = result.index
                    if len(idx) > 0:
                        last_date = idx[-1]
                        last_str = last_date.strftime("%Y-%m-%d") if isinstance(last_date, pd.Timestamp) else str(last_date)
                        if last_str != day:
                            time_ok = False
                            time_desc = f'time misalignment: last date {last_str}, expected {day}'

                if not time_ok:
                    issues.append({
                        'priority': 'P2', 'factor': factor_name,
                        'category': category, 'description': time_desc
                    })

                # Check boundary condition with count=5
                try:
                    _ = factor_obj.compute(SYMBOL, end_date=day, count=5)
                except Exception as e:
                    issues.append({
                        'priority': 'P2', 'factor': factor_name,
                        'category': category,
                        'description': f'boundary failed (count=5): {str(e)[:200]}'
                    })

                status = 'passed' if not numerical_issues and time_ok else 'warned'
                severity = 'none' if status == 'passed' else 'P2'
                results.append({
                    'factor': factor_name, 'category': category, 'date': day,
                    'status': status, 'severity': severity
                })

            except Exception as e:
                issues.append({
                    'priority': 'P1',
                    'factor': factor_name,
                    'category': 'unknown',
                    'description': f'error getting factor: {str(e)}'
                })
                results.append({
                    'factor': factor_name,
                    'category': 'unknown',
                    'date': day,
                    'status': 'failed',
                    'severity': 'P1'
                })

    # Generate report
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs'), exist_ok=True)
    timestamp = datetime.now().strftime('%Y-%m-%d-%H%M')
    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', f'factor-validation-{timestamp}.md')

    # Stats
    p0_issues = [i for i in issues if i['priority'] == 'P0']
    p1_issues = [i for i in issues if i['priority'] == 'P1']
    p2_issues = [i for i in issues if i['priority'] == 'P2']
    passed = sum(1 for r in results if r['status'] == 'passed')
    warned = sum(1 for r in results if r['status'] == 'warned')
    failed = sum(1 for r in results if r['status'] == 'failed')
    total = len(results)
    pass_rate = (passed + warned)/total*100 if total > 0 else 0

    # Category stats
    cat_stats = defaultdict(lambda: {'total':0, 'pass':0, 'warn':0, 'fail':0})
    for r in results:
        cat = r['category']
        cat_stats[cat]['total'] +=1
        if r['status'] == 'passed': cat_stats[cat]['pass'] +=1
        elif r['status'] == 'warned': cat_stats[cat]['warn'] +=1
        else: cat_stats[cat]['fail'] +=1

    # Write report
    with open(report_path, 'w') as f:
        f.write("# Factor Random Sampling Validation Report\n\n")
        f.write(f"**Execution Time:** {datetime.now().isoformat()}\n")
        f.write(f"**Random Seed:** {RANDOM_SEED}\n")
        f.write(f"**Date Range:** {DATE_START} ~ {DATE_END}\n")
        f.write(f"**Sampling:** {NUM_DAYS} days × {FACTORS_PER_DAY} factors/day = {total} total\n\n")

        f.write("## Summary\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        f.write(f"| Total samples | {total} |\n")
        f.write(f"| Passed | {passed} ({passed/total*100:.1f}%) |\n")
        f.write(f"| Warned | {warned} ({warned/total*100:.1f}%) |\n")
        f.write(f"| Failed | {failed} ({failed/total*100:.1f}%) |\n")
        f.write(f"| Pass rate (incl. warnings) | {pass_rate:.1f}% |\n\n")

        f.write("### Trading Days\n\n")
        for day in selected_days:
            day_results = [r for r in results if r['date'] == day]
            day_failed = sum(1 for r in day_results if r['status'] == 'failed')
            f.write(f"- **{day}**: {len(day_results)} factors, {day_failed} failed\n")
        f.write("\n")

        f.write("### Category Pass Rates\n\n")
        f.write("| Category | Total | Pass | Warn | Fail | Pass Rate |\n")
        f.write("|----------|-------|------|------|------|-----------|\n")
        for c in sorted(cat_stats.keys()):
            s = cat_stats[c]
            rate = (s['pass'] + s['warn'])/s['total']*100 if s['total'] > 0 else 0
            f.write(f"| {c} | {s['total']} | {s['pass']} | {s['warn']} | {s['fail']} | {rate:.1f}% |\n")
        f.write("\n")

        f.write("### Severity Distribution\n\n")
        f.write("| Level | Count | Meaning |\n")
        f.write("|-------|-------|---------|\n")
        sev_counts = defaultdict(int)
        for r in results: sev_counts[r['severity']] +=1
        for level in ['P0','P1','P2','none']:
            meaning = {'P0': 'Crash - computation throws exception',
                       'P1': 'Numerical error - wrong type, etc.',
                       'P2': 'Boundary issues - high NaN, time alignment, etc.',
                       'none': 'No issues'}.get(level, level)
            f.write(f"| {level} | {sev_counts.get(level,0)} | {meaning} |\n")
        f.write("\n")

        if issues:
            f.write("---\n\n## Issues Found\n\n")
            for priority in ['P0', 'P1', 'P2']:
                prio_issues = [i for i in issues if i['priority'] == priority]
                if prio_issues:
                    f.write(f"### {priority} Issues\n\n")
                    f.write("| Factor | Category | Description |\n")
                    f.write("|--------|----------|-------------|\n")
                    for issue in prio_issues:
                        f.write(f"| {issue['factor']} | {issue['category']} | {issue['description']} |\n")
                    f.write("\n")

        f.write("---\n\n## Detailed Results\n\n")
        for day in selected_days:
            f.write(f"### Day: {day}\n\n")
            day_results = [r for r in results if r['date'] == day]
            f.write("| Factor | Category | Status | Severity |\n")
            f.write("|--------|----------|--------|----------|\n")
            for r in day_results:
                f.write(f"| {r['factor']} | {r['category']} | {r['status']} | {r['severity']} |\n")
            f.write("\n")

        f.write("---\n\n")
        f.write("*Report generated automatically*\n")
        f.write(f"*Random seed: {RANDOM_SEED} - results are reproducible*\n")

    logger.info("="*60)
    logger.info("Validation complete!")
    logger.info(f"  Total: {total}, Passed: {passed}, Warned: {warned}, Failed: {failed}")
    logger.info(f"  Report: {report_path}")
    logger.info("="*60)

    return 0

if __name__ == '__main__':
    sys.exit(main())

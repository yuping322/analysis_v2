DEPRECATION WARNING
This script has been migrated to the CLI.
Use instead: analysis-v2 factor validate/analysis-v2 factor compute
Original script content preserved at: scripts/validate/ or scripts/factor/

#!/usr/bin/env python3
"""
Factor Random Sampling Validation - Task Execution
Directly implements the requirements from the scheduled task
"""
import os
import sys
import random
import logging
from datetime import datetime, timedelta
from unittest.mock import MagicMock
from collections import defaultdict

# ==============================================================================
# EXTENSIVE MOCKING BEFORE ANY IMPORTS
# ==============================================================================

# Mock all heavy dependencies
for mod_name in [
    'matplotlib', 'matplotlib.pyplot', 'plotly', 'seaborn',
    'scipy', 'scipy.stats', 'scipy.signal', 'scipy.linalg',
    'statsmodels', 'statsmodels.stats', 'statsmodels.stats.multitest',
    'talib', 'talib.abstract', 'talib.stream',
    'pyarrow', 'pyarrow.compute', 'pyarrow.parquet',
    'akshare', 'duckdb', 'jk2bt', 'ta', 'openpyxl',
    'sklearn', 'joblib', 'psutil', 'requests', 'redis', 'pymongo',
    'sqlalchemy', 'clickhouse_driver', 'loguru', 'tqdm',
    'pyqlib', 'qlib', 'hypothesis', 'osqp',
    'numba', 'xarray', 'networkx', 'lightgbm', 'xgboost', 'catboost',
    'torch', 'torch.nn', 'torch.optim', 'tensorflow', 'keras',
    'transformers', 'datasets', 'tokenizers', 'pywt', 'nptyping', 'beartype',
    'pandas_market_calendars', 'exchange_calendars',
    'cvxpy', 'fastparquet', 'gs_quant', 'gs_quant.common'
]:
    sys.modules[mod_name] = MagicMock()

# Mock pyarrow specially
mock_pa = MagicMock()
mock_pa.__version__ = "15.0.0"
mock_version = MagicMock()
mock_version.base_version = "15.0.0"
mock_pa.Version = MagicMock(return_value=mock_version)
sys.modules['pyarrow'] = mock_pa
sys.modules['pyarrow.compute'] = MagicMock()
sys.modules['pyarrow.parquet'] = MagicMock()

# Add project path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Now import only what we need with mocks in place
import numpy as np
import pandas as pd

# Mock the entire analysis_v2 package structure except factors
for mod_name in [
    'analysis_v2', 'analysis_v2.store', 'analysis_v2.data',
    'analysis_v2.evaluation', 'analysis_v2.backtesting',
    'analysis_v2.strategies', 'analysis_v2.indicators'
]:
    sys.modules[mod_name] = MagicMock()

# Now create a proper mock data source
class MockDataSource:
    def __init__(self, seed=42):
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def get_price(self, symbol, start_date, end_date, **kwargs):
        # Generate mock price data
        days = (pd.to_datetime(end_date) - pd.to_datetime(start_date)).days + 1
        dates = pd.date_range(start=start_date, end=end_date, freq='B')
        n = len(dates)
        base_price = 10.0
        returns = self.rng.normal(0.001, 0.02, n)
        prices = base_price * (1 + returns).cumprod()
        df = pd.DataFrame({
            'open': prices * (1 + self.rng.uniform(-0.01, 0.01, n)),
            'high': prices * (1 + self.rng.uniform(0, 0.02, n)),
            'low': prices * (1 - self.rng.uniform(0, 0.02, n)),
            'close': prices,
            'volume': self.rng.randint(100000, 1000000, n)
        }, index=dates)
        return df

    def get_bars(self, symbol, end_date, count, **kwargs):
        start_date = (pd.to_datetime(end_date) - timedelta(days=count*2)).strftime('%Y-%m-%d')
        return self.get_price(symbol, start_date, end_date)

    def get_financial_indicator(self, *args, **kwargs):
        dates = pd.date_range(end=kwargs.get('end_date', datetime.now()), periods=10, freq='Q')
        return pd.Series(self.rng.randn(10), index=dates)

# Set up data source context
from importlib.abc import MetaPathFinder, Loader
import importlib

# Now directly import the factor base module by manipulating sys.path
factors_path = os.path.join(project_root, 'analysis_v2', 'factors')
sys.path.insert(0, factors_path)

# Mock the data source imports
mock_data_module = MagicMock()
mock_data_module.MockDataSource = MockDataSource
mock_data_module.DataSourceContext = MagicMock()
mock_data_module.DataSourceContext.get_data_source = MagicMock(return_value=MockDataSource())
sys.modules['data'] = mock_data_module
sys.modules['data.mock_adapter'] = mock_data_module
sys.modules['data.abstract_data_source'] = mock_data_module

# Now try to import base.py directly
try:
    import base
    from base import FactorRegistry, FactorBase
    print("Successfully imported FactorRegistry!")
except Exception as e:
    print(f"Error importing base: {e}")
    # Let's look at what's in the factors directory
    print(f"Files in factors: {os.listdir(factors_path)}")
    # Try to read and execute base.py
    base_path = os.path.join(factors_path, 'base.py')
    with open(base_path, 'r', encoding='utf-8') as f:
        base_code = f.read()
    # Create a module and execute
    base_module = type(sys)('base')
    base_module.__file__ = base_path
    sys.modules['base'] = base_module
    # Mock imports inside base.py
    sys.modules['typing'] = __import__('typing')
    sys.modules['logging'] = __import__('logging')
    sys.modules['abc'] = __import__('abc')
    sys.modules['functools'] = __import__('functools')
    sys.modules['dataclasses'] = __import__('dataclasses')
    sys.modules['enum'] = __import__('enum')
    sys.modules['inspect'] = __import__('inspect')
    sys.modules['pathlib'] = __import__('pathlib')
    sys.modules['warnings'] = __import__('warnings')
    sys.modules['numpy'] = np
    sys.modules['pandas'] = pd
    # Execute the base module
    exec(base_code, base_module.__dict__)
    FactorRegistry = base_module.FactorRegistry
    FactorBase = base_module.FactorBase
    print("Successfully loaded FactorRegistry via exec!")

# Now import all factor modules to register them
factor_files = [f for f in os.listdir(factors_path) if f.endswith('.py') and f not in ('__init__.py', 'base.py', 'factory.py', 'api.py', 'pipeline.py')]

print(f"\nTrying to import {len(factor_files)} factor modules...")
registered_factors = []

for factor_file in factor_files:
    mod_name = factor_file[:-3]  # Remove .py
    mod_path = os.path.join(factors_path, factor_file)
    try:
        # Read and execute each factor module
        with open(mod_path, 'r', encoding='utf-8') as f:
            code = f.read()
        # Create module
        mod = type(sys)(mod_name)
        mod.__file__ = mod_path
        sys.modules[mod_name] = mod
        # Set up imports
        mod.__dict__['FactorRegistry'] = FactorRegistry
        mod.__dict__['FactorBase'] = FactorBase
        mod.__dict__['np'] = np
        mod.__dict__['pd'] = pd
        mod.__dict__['MagicMock'] = MagicMock
        # Mock additional common imports
        for dep in ['talib', 'scipy', 'scipy.stats']:
            mod.__dict__[dep] = MagicMock()
        try:
            exec(code, mod.__dict__)
            print(f"  ✓ {mod_name}")
        except Exception as e:
            print(f"  ✗ {mod_name}: {type(e).__name__}")
    except Exception as e:
        print(f"  ✗ {mod_name} (read error): {e}")

# ==============================================================================
# ACTUAL VALIDATION TASK
# ==============================================================================

RANDOM_SEED = 42
TEST_SYMBOL = "000001.XSHE"
NUM_FACTORS = 20
NUM_DATES = 3

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

logger.info("="*60)
logger.info("FACTOR RANDOM SAMPLING VALIDATION")
logger.info("="*60)

# Get list of registered factors
try:
    all_factors = FactorRegistry.list_factors()
    logger.info(f"Total registered factors: {len(all_factors)}")

    # Get categories
    factor_dict = defaultdict(list)
    for name in all_factors:
        try:
            factor = FactorRegistry.get(name)
            cat = getattr(factor, 'category', 'unknown')
            factor_dict[cat].append(name)
        except Exception:
            factor_dict['unknown'].append(name)

    logger.info(f"Categories: {list(factor_dict.keys())}")
    for cat, factors in factor_dict.items():
        logger.info(f"  - {cat}: {len(factors)} factors")

except Exception as e:
    logger.error(f"Error getting factors: {e}")
    all_factors = []
    factor_dict = {}

# Generate test dates
def get_test_dates(num_dates):
    base = datetime.now()
    dates = []
    for i in range(num_dates):
        dt = base - timedelta(days=(i+1)*30)
        dates.append(dt.strftime('%Y-%m-%d'))
    return dates

test_dates = get_test_dates(NUM_DATES)
logger.info(f"Test dates: {test_dates}")

# Sample factors - stratified by category
sampled_factors = []
if factor_dict:
    # Get at least one from each category if possible
    categories = list(factor_dict.keys())
    for cat in categories:
        if factor_dict[cat] and len(sampled_factors) < NUM_FACTORS:
            pick = random.choice(factor_dict[cat])
            sampled_factors.append((cat, pick))
    # Fill remaining randomly
    remaining = [(cat, f) for cat, factors in factor_dict.items() for f in factors if (cat, f) not in sampled_factors]
    while len(sampled_factors) < NUM_FACTORS and remaining:
        pick = random.choice(remaining)
        sampled_factors.append(pick)
        remaining.remove(pick)
    # If still not enough, pad with duplicates (unlikely)
    while len(sampled_factors) < NUM_FACTORS:
        sampled_factors.append(random.choice(sampled_factors))

logger.info(f"Sampled {len(sampled_factors)} factors:")
for cat, factor in sampled_factors:
    logger.info(f"  - {factor} ({cat})")

# Set up mock data source
ds = MockDataSource(seed=RANDOM_SEED)

# Run validation
results = []
issues = []

for cat, factor_name in sampled_factors:
    for test_date in test_dates:
        logger.info(f"Testing {factor_name} ({cat}) on {test_date}...")

        try:
            factor_obj = FactorRegistry.get(factor_name)

            # Patch factor to use mock data
            if hasattr(factor_obj, 'data_source'):
                factor_obj.data_source = ds

            # Test compute method
            start_time = datetime.now()
            try:
                result = factor_obj.compute(TEST_SYMBOL, end_date=test_date)
                duration = (datetime.now() - start_time).total_seconds() * 1000

                # Check return type
                if not isinstance(result, (pd.Series, pd.DataFrame)):
                    issues.append({
                        'priority': 'P1',
                        'factor': factor_name,
                        'category': cat,
                        'description': f'Invalid return type: {type(result).__name__}'
                    })
                    results.append({
                        'factor': factor_name, 'category': cat, 'date': test_date,
                        'success': False, 'error': 'Wrong return type', 'duration_ms': duration
                    })
                    continue

                # Check NaN ratio
                nan_ratio = None
                if isinstance(result, pd.Series):
                    if len(result) > 0:
                        nan_ratio = result.isna().sum() / len(result)
                elif isinstance(result, pd.DataFrame):
                    if len(result) > 0 and len(result.columns) > 0:
                        nan_ratio = result.iloc[:, 0].isna().sum() / len(result)

                if nan_ratio is not None and nan_ratio > 0.5 and cat != 'financials':
                    issues.append({
                        'priority': 'P2',
                        'factor': factor_name,
                        'category': cat,
                        'description': f'High NaN ratio: {nan_ratio:.1%}'
                    })

                # Check index type
                index_valid = True
                if isinstance(result, (pd.Series, pd.DataFrame)) and len(result) > 0:
                    if not pd.api.types.is_datetime64_any_dtype(result.index):
                        index_valid = False
                        issues.append({
                            'priority': 'P2',
                            'factor': factor_name,
                            'category': cat,
                            'description': 'Index not datetime type'
                        })

                results.append({
                    'factor': factor_name, 'category': cat, 'date': test_date,
                    'success': True, 'return_type': type(result).__name__,
                    'nan_ratio': nan_ratio, 'index_valid': index_valid,
                    'duration_ms': duration
                })
                logger.info(f"  ✓ PASSED ({duration:.1f}ms)")

            except Exception as e:
                duration = (datetime.now() - start_time).total_seconds() * 1000
                issues.append({
                    'priority': 'P0',
                    'factor': factor_name,
                    'category': cat,
                    'description': f'Compute failed: {type(e).__name__}: {str(e)[:100]}'
                })
                results.append({
                    'factor': factor_name, 'category': cat, 'date': test_date,
                    'success': False, 'error': str(e), 'duration_ms': duration
                })
                logger.info(f"  ✗ FAILED: {type(e).__name__}")

        except Exception as e:
            issues.append({
                'priority': 'P0',
                'factor': factor_name,
                'category': cat,
                'description': f'Factor load failed: {type(e).__name__}: {str(e)[:100]}'
            })
            results.append({
                'factor': factor_name, 'category': cat, 'date': test_date,
                'success': False, 'error': str(e), 'duration_ms': None
            })
            logger.info(f"  ✗ LOAD FAILED: {type(e).__name__}")

# ==============================================================================
# GENERATE REPORT
# ==============================================================================

logger.info("\n" + "="*60)
logger.info("GENERATING REPORT")
logger.info("="*60)

# Create docs directory if needed
os.makedirs(os.path.join(project_root, 'docs'), exist_ok=True)

timestamp = datetime.now().strftime('%Y-%m-%d-%H%M')
report_path = os.path.join(project_root, 'docs', f'factor-validation-{timestamp}.md')

# Calculate summary
success_count = sum(1 for r in results if r['success'])
total_count = len(results)
success_rate = (success_count / total_count * 100) if total_count > 0 else 0

# Count issues by priority
p0_issues = [i for i in issues if i['priority'] == 'P0']
p1_issues = [i for i in issues if i['priority'] == 'P1']
p2_issues = [i for i in issues if i['priority'] == 'P2']

# Build report
md = f"""# Factor Random Sampling Validation Report

**Generated:** {datetime.now().isoformat()}
**Random Seed:** {RANDOM_SEED}
**Test Symbol:** {TEST_SYMBOL}

## Executive Summary

| Metric | Value |
|--------|-------|
| Total Tests | {total_count} |
| Successful | {success_count} ({success_rate:.1f}%) |
| Failed | {total_count - success_count} |
| P0 Issues | {len(p0_issues)} |
| P1 Issues | {len(p1_issues)} |
| P2 Issues | {len(p2_issues)} |

## Test Configuration

- **Factors Sampled:** {len(sampled_factors)}
- **Test Dates per Factor:** {NUM_DATES}
- **Test Dates:** {', '.join(test_dates)}

## Factor Coverage

"""

if factor_dict:
    md += "| Category | Total | Sampled |\n"
    md += "|----------|-------|---------|\n"
    for cat in sorted(factor_dict.keys()):
        total_in_cat = len(factor_dict[cat])
        sampled_in_cat = sum(1 for c, _ in sampled_factors if c == cat)
        md += f"| {cat} | {total_in_cat} | {sampled_in_cat} |\n"

md += "\n## Sampled Factors\n\n"
md += "| Factor | Category |\n"
md += "|--------|----------|\n"
for cat, factor in sorted(sampled_factors):
    md += f"| {factor} | {cat} |\n"

if issues:
    md += "\n## Issues Found\n\n"

    for priority, title, issue_list in [
        ('P0', 'Critical - Crashes/Exceptions', p0_issues),
        ('P1', 'High - Type/Value Errors', p1_issues),
        ('P2', 'Medium - Boundary Conditions', p2_issues)
    ]:
        if issue_list:
            md += f"### {priority}: {title} ({len(issue_list)})\n\n"
            md += "| Factor | Category | Description |\n"
            md += "|--------|----------|-------------|\n"
            for issue in issue_list:
                md += f"| {issue['factor']} | {issue['category']} | {issue['description']} |\n"
            md += "\n"

# Detailed results
md += "\n## Detailed Results\n\n"
md += "| Date | Factor | Category | Status | Duration (ms) |\n"
md += "|------|--------|----------|--------|---------------|\n"
for r in results:
    status = "✓ PASS" if r['success'] else "✗ FAIL"
    dur = f"{r['duration_ms']:.1f}" if r['duration_ms'] else "-"
    md += f"| {r['date']} | {r['factor']} | {r['category']} | {status} | {dur} |\n"

md += "\n---\n\n"
md += "*Report generated by automated factor validation task*\n"
md += "*Sampling is reproducible using the random seed*\n"

# Write report
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(md)

logger.info(f"\nReport written to: {report_path}")
logger.info(f"Success rate: {success_rate:.1f}%")
logger.info(f"Issues found: {len(issues)} (P0: {len(p0_issues)}, P1: {len(p1_issues)}, P2: {len(p2_issues)})")
logger.info("="*60)

# Final exit code - fail if any P0 issues
sys.exit(1 if p0_issues else 0)

#!/usr/bin/env python3
"""
Custom test runner for test_edge_case_pipeline_20260427.py.
Bypasses pytest (not available) and mocks heavy dependencies.
"""
from __future__ import annotations

import sys, os, json, types, importlib
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = '/sessions/keen-vigilant-mccarthy/mnt/analysis_v2'

for _mod in ['akshare', 'talib', 'talib.abstract', 'talib.stream',
             'numba', 'duckdb', 'requests']:
    if _mod not in sys.modules:
        sys.modules[_mod] = types.ModuleType(_mod)

talib_wrapper_mock = types.ModuleType('analysis_v2.indicators.talib_wrapper')
talib_wrapper_mock.__all__ = []
sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mock

class MockPytest:
    @staticmethod
    def fixture(scope='function', autouse=False, params=None, ids=None, name=None):
        def decorator(fn): return fn
        return decorator
    class mark:
        @staticmethod
        def skip(reason=''):
            def decorator(fn): return fn
            return decorator
        @staticmethod
        def skipif(condition, reason=''):
            def decorator(fn): return fn
            return decorator
        @staticmethod
        def xfail(condition=None, reason='', strict=False, raises=None):
            def decorator(fn): return fn
            return decorator
sys.modules['pytest'] = MockPytest()

sys.path.insert(0, PROJECT_ROOT)

for pkg_name, pkg_path in [
    ('analysis_v2', os.path.join(PROJECT_ROOT, 'analysis_v2')),
    ('analysis_v2.core', os.path.join(PROJECT_ROOT, 'analysis_v2/core')),
    ('analysis_v2.data', os.path.join(PROJECT_ROOT, 'analysis_v2/data')),
    ('analysis_v2.daily_job', os.path.join(PROJECT_ROOT, 'analysis_v2/daily_job')),
    ('analysis_v2.factors', os.path.join(PROJECT_ROOT, 'analysis_v2/factors')),
    ('analysis_v2.indicators', os.path.join(PROJECT_ROOT, 'analysis_v2/indicators')),
    ('analysis_v2.risk', os.path.join(PROJECT_ROOT, 'analysis_v2/risk')),
    ('analysis_v2.signals', os.path.join(PROJECT_ROOT, 'analysis_v2/signals')),
]:
    if pkg_name not in sys.modules:
        pkg_mod = types.ModuleType(pkg_name)
        pkg_mod.__path__ = [pkg_path]
        sys.modules[pkg_name] = pkg_mod

import importlib.util
config_spec = importlib.util.spec_from_file_location(
    'analysis_v2.core.config',
    os.path.join(PROJECT_ROOT, 'analysis_v2/core/config.py')
)
config_mod = importlib.util.module_from_spec(config_spec)
config_spec.loader.exec_module(config_mod)
config_mod.FACTOR_CACHE_DIR = '/tmp/test_edge_case_pipeline_cache'
config_mod.LOOKBACK_DAYS = 50
sys.modules['analysis_v2.core.config'] = config_mod

data_pkg = sys.modules['analysis_v2.data']
data_pkg.get_stock_daily_batch = lambda *a, **k: {}
data_pkg.get_valuation = lambda *a, **k: pd.DataFrame()
data_pkg.get_index_daily = lambda *a, **k: pd.DataFrame()
data_pkg.get_market_spot = lambda *a, **k: pd.DataFrame()
data_pkg.get_financial = lambda *a, **k: pd.DataFrame()
data_pkg.get_finance_indicators = lambda *a, **k: pd.DataFrame()
data_pkg.get_dividend = lambda *a, **k: pd.DataFrame()
data_pkg.get_index_components = lambda *a, **k: []
data_pkg.get_industry_classification = lambda *a, **k: pd.DataFrame()
data_pkg.get_money_flow = lambda *a, **k: pd.DataFrame()
data_pkg.get_north_money = lambda *a, **k: pd.DataFrame()
data_pkg.get_north_money_holdings = lambda *a, **k: pd.DataFrame()
data_pkg.get_stock_info = lambda *a, **k: {}
data_pkg.get_bond_yield = lambda *a, **k: pd.DataFrame()
data_pkg.get_trading_calendar = lambda *a, **k: pd.DatetimeIndex([])
data_pkg.get_shareholder_data = lambda *a, **k: pd.DataFrame()
data_pkg.get_analyst_forecast = lambda *a, **k: pd.DataFrame()
data_pkg.get_macro_indicator = lambda *a, **k: pd.DataFrame()

abs_ds_spec = importlib.util.spec_from_file_location(
    'analysis_v2.data.abstract_data_source',
    os.path.join(PROJECT_ROOT, 'analysis_v2/data/abstract_data_source.py')
)
abs_ds_mod = importlib.util.module_from_spec(abs_ds_spec)
abs_ds_spec.loader.exec_module(abs_ds_mod)
sys.modules['analysis_v2.data.abstract_data_source'] = abs_ds_mod
data_pkg.abstract_data_source = abs_ds_mod

daily_job_config = types.ModuleType('analysis_v2.daily_job.config')
daily_job_config.DEFAULT_SYMBOLS = ['000001.SZ']
daily_job_config.ALL_FACTORS = []
daily_job_config.POSTPROCESS = {'winsorize': True, 'neutralize': False, 'standardize': True}
daily_job_config.LOOKBACK_DAYS = 50
daily_job_config.INDICES = ['000001.SH']
daily_job_config.FACTOR_CACHE_DIR = '/tmp/test_edge_case_pipeline_cache'
sys.modules['analysis_v2.daily_job.config'] = daily_job_config

for mod_name, mod_file in [
    ('analysis_v2.daily_job.data_loader', 'analysis_v2/daily_job/data_loader.py'),
    ('analysis_v2.daily_job.factor_computer', 'analysis_v2/daily_job/factor_computer.py'),
    ('analysis_v2.daily_job.runner', 'analysis_v2/daily_job/runner.py'),
]:
    spec = importlib.util.spec_from_file_location(mod_name, os.path.join(PROJECT_ROOT, mod_file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules[mod_name] = mod
    setattr(sys.modules['analysis_v2.daily_job'], mod_name.split('.')[-1], mod)

results = []
passed = 0
failed = 0
errors_count = 0

def run_test(name, func):
    global passed, failed, errors_count
    try:
        func()
        passed += 1
        results.append({"name": name, "status": "PASS"})
        print(f"  PASS: {name}")
    except AssertionError as e:
        failed += 1
        results.append({"name": name, "status": "FAIL", "detail": str(e)[:500]})
        print(f"  FAIL: {name}")
        print(f"        {e}")
    except Exception as e:
        errors_count += 1
        results.append({"name": name, "status": "ERROR", "detail": f"{type(e).__name__}: {e}"[:500]})
        print(f"  ERROR: {name}")
        print(f"         {type(e).__name__}: {e}")

print("=" * 70)
print("TEST SUITE 1: DataLoader with pathological symbol lists")
print("=" * 70)

DataLoader = sys.modules['analysis_v2.daily_job.data_loader'].DataLoader

def test_empty_symbol_list():
    loader = DataLoader()
    result = loader.load_all('2025-04-01', [])
    assert result is not None
    assert loader.has_data == False

def test_symbol_list_with_none():
    loader = DataLoader()
    result = loader.load_all('2025-04-01', [None])
    assert result is not None

def test_symbol_list_with_integer():
    loader = DataLoader()
    result = loader.load_all('2025-04-01', [123, 456])
    assert result is not None

def test_symbol_list_with_empty_string():
    loader = DataLoader()
    result = loader.load_all('2025-04-01', [''])
    assert result is not None

run_test("DL: empty_symbol_list", test_empty_symbol_list)
run_test("DL: symbol_list_with_none", test_symbol_list_with_none)
run_test("DL: symbol_list_with_integer", test_symbol_list_with_integer)
run_test("DL: symbol_list_with_empty_string", test_symbol_list_with_empty_string)

print("\n" + "=" * 70)
print("TEST SUITE 2: FactorComputer with pathological inputs")
print("=" * 70)

FactorComputer = sys.modules['analysis_v2.daily_job.factor_computer'].FactorComputer

def test_empty_factor_list():
    fc = FactorComputer(factor_names=[])
    mock_loader = types.SimpleNamespace()
    mock_loader.has_data = True
    result = fc.compute('2025-04-01', ['000001.SZ'], data_loader=mock_loader)
    assert result is not None
    assert result.df.empty

def test_duplicate_symbols():
    fc = FactorComputer(factor_names=[])
    mock_loader = types.SimpleNamespace()
    mock_loader.has_data = True
    result = fc.compute('2025-04-01', ['000001.SZ', '000001.SZ', '000001.SZ'], data_loader=mock_loader)
    assert result is not None
    if 'symbol' in result.df.columns and not result.df.empty:
        unique_symbols = result.df['symbol'].nunique()
        assert unique_symbols <= 1

run_test("FC: empty_factor_list", test_empty_factor_list)
run_test("FC: duplicate_symbols", test_duplicate_symbols)

print("\n" + "=" * 70)
print("TEST SUITE 3: run_daily with pathological date inputs")
print("=" * 70)

run_daily = sys.modules['analysis_v2.daily_job.runner'].run_daily

def test_invalid_date_format_slash():
    try:
        result = run_daily('2025/04/31', symbols=['000001.SZ'])
        if isinstance(result, dict):
            assert result.get('status') == 'error'
    except ValueError:
        pass
    except Exception as e:
        raise AssertionError(f"run_daily crashed with {type(e).__name__} on invalid date format: {e}")

def test_invalid_date_text():
    try:
        result = run_daily('yesterday', symbols=['000001.SZ'])
        if isinstance(result, dict):
            assert result.get('status') == 'error'
    except ValueError:
        pass
    except Exception as e:
        raise AssertionError(f"run_daily crashed with {type(e).__name__} on text date: {e}")

def test_future_date():
    future = '2099-12-31'
    try:
        result = run_daily(future, symbols=['000001.SZ'])
        if isinstance(result, dict) and result.get('status') != 'error':
            df = result.get('df')
            if df is not None and isinstance(df, pd.DataFrame):
                assert df.empty
    except Exception as e:
        if 'no data' in str(e).lower() or 'empty' in str(e).lower():
            pass
        else:
            raise AssertionError(f"run_daily crashed on future date: {e}")

run_test("RD: invalid_date_format_slash", test_invalid_date_format_slash)
run_test("RD: invalid_date_text", test_invalid_date_text)
run_test("RD: future_date", test_future_date)

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"  Passed:  {passed}")
print(f"  Failed:  {failed}")
print(f"  Errors:  {errors_count}")
print(f"  Total:   {passed + failed + errors_count}")
print()

output_dir = Path('/sessions/keen-vigilant-mccarthy/mnt/outputs')
output_dir.mkdir(parents=True, exist_ok=True)
result_path = output_dir / 'edge_case_pipeline_results_20260427.json'
result_path.write_text(json.dumps(results, indent=2))
print(f"Results saved to: {result_path}")

sys.exit(1 if (failed + errors_count) > 0 else 0)

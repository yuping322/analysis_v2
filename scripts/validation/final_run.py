#!/usr/bin/env python
"""Run the original factor_validation with mock data source"""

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

# Add workspace to path
WORKSPACE = "/sessions/gracious-beautiful-maxwell/mnt/analysis_v2"
sys.path.insert(0, WORKSPACE)

import pandas as pd
import numpy as np
from datetime import datetime

# ── Setup mock data source first! ─────────────────────────────────
from importlib.machinery import SourceFileLoader
data_dir = os.path.join(WORKSPACE, "analysis_v2", "data")
sys.path.insert(0, data_dir)
abstract_module_path = os.path.join(data_dir, "abstract_data_source.py")
abstract_module = SourceFileLoader("abstract_data_source", abstract_module_path).load_module()
DataSourceContext = abstract_module.DataSourceContext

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
    @staticmethod
    def get_index_stocks(*args, **kwargs): return []
    @staticmethod
    def get_industry(*args, **kwargs): return pd.DataFrame()

DataSourceContext.set_data_source(MockDataSource())
print("Mock data source set!")

# Now import the original validation script and run it!
sys.path.insert(0, WORKSPACE)
sys.argv = ['factor_validation.py']

with open(os.path.join(WORKSPACE, "factor_validation.py"), encoding='utf-8') as f:
    code = compile(f.read(), "factor_validation.py", 'exec')
    exec(code, globals(), locals())

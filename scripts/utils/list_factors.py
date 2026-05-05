#!/usr/bin/env python3
"""List all registered factors"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Mock missing modules first
from unittest.mock import MagicMock

_missing_modules = [
    'akshare', 'duckdb', 'talib', 'jk2bt', 'ta', 'openpyxl',
    'sklearn', 'joblib', 'psutil', 'requests', 'redis',
    'pymongo', 'sqlalchemy', 'clickhouse_driver', 'loguru',
    'tqdm', 'qlib', 'pandas_market_calendars',
]

for mod_name in _missing_modules:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = MagicMock()

# Mock numba
class MockNumba:
    @staticmethod
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

sys.modules['numba'] = MockNumba()

# Mock scipy
mock_scipy = MagicMock()
mock_scipy.stats = MagicMock()
mock_scipy.optimize = MagicMock()
mock_scipy.ndimage = MagicMock()
sys.modules['scipy'] = mock_scipy
sys.modules['scipy.stats'] = mock_scipy.stats
sys.modules['scipy.optimize'] = mock_scipy.optimize
sys.modules['scipy.ndimage'] = mock_scipy.ndimage


# Now import the factor system
try:
    from alt_data_pipeline.factors import (
        technical,
        momentum,
        risk,
        style_value,
        style_growth,
        style_quality,
        financials,
        northbound,
        custom,
        sentiment,
        barra,
        qlib_alpha,
        volume,
        technical_talib,
        candlestick,
        volatility_extended,
        money_flow,
        price_position,
        volume_extended,
        trend_efficiency,
        return_derived,
        gs_quant_factors,
        qlib_factors,
        analyst,
        events,
        macro,
        industry,
    )
    from alt_data_pipeline.factors.base import FactorRegistry

    all_factors = FactorRegistry.list_factors()

    print("="*80)
    print(f"Total registered factors: {len(all_factors)}")
    print("="*80)
    print()

    # Group by category
    factors_by_cat = {}
    for name in all_factors:
        factor = FactorRegistry.get(name)
        if factor:
            cat = getattr(factor, 'category', 'unknown')
            if cat not in factors_by_cat:
                factors_by_cat[cat] = []
            factors_by_cat[cat].append(name)

    for cat in sorted(factors_by_cat.keys()):
        print(f"{cat} ({len(factors_by_cat[cat])}):")
        for name in sorted(factors_by_cat[cat]):
            print(f"  - {name}")
        print()


except Exception as e:
    import traceback
    print("Error:", e)
    traceback.print_exc()
    sys.exit(1)

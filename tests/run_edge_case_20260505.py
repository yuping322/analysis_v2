
import pandas as pd
import numpy as np
from analysis_v2.factors import (
    VolumeTurnover,
    TechnicalMFI
)

print("Running edge case tests (division by zero)...")

print("\n1. Test VolumeTurnover with all zero volume...")
dates = pd.date_range(start='2020-01-01', periods=100, freq='D')
symbols = ['000001.SZ', '000002.SZ', '000004.SZ']
index = pd.MultiIndex.from_product([symbols, dates], names=['symbol', 'date'])
df = pd.DataFrame({
    'open': np.random.rand(len(index)) * 100,
    'high': np.random.rand(len(index)) * 100,
    'low': np.random.rand(len(index)) * 100,
    'close': np.random.rand(len(index)) * 100,
    'volume': np.zeros(len(index)),
    'amount': np.zeros(len(index))
}, index=index).sort_index()

factor = VolumeTurnover()
try:
    result = factor.compute(df)
    print(f"   ✓ Success! Result shape: {result.shape}")
    print(f"   Has inf values: {np.isinf(result).any()}")
    print(f"   Has NaN values: {result.isna().any()}")
except Exception as e:
    print(f"   ✗ Failed: {e}")

print("\n2. Test MFI with zero volume...")
dates = pd.date_range(start='2020-01-01', periods=50, freq='D')
symbols = ['000001.SZ']
data = pd.DataFrame({
    'open': np.linspace(10, 20, 50),
    'high': np.linspace(11, 21, 50),
    'low': np.linspace(9, 19, 50),
    'close': np.linspace(10, 20, 50),
    'volume': np.zeros(50),
    'amount': np.zeros(50)
}, index=pd.MultiIndex.from_product([symbols, dates], names=['symbol', 'date']))

factor = TechnicalMFI()
try:
    result = factor.compute(data)
    print(f"   ✓ Success! Result shape: {result.shape}")
    print(f"   Has inf values: {np.isinf(result).any()}")
    print(f"   Has NaN values: {result.isna().any()}")
except Exception as e:
    print(f"   ✗ Failed: {e}")

print("\n3. Test VolumeTurnover with some zero volume...")
dates = pd.date_range(start='2020-01-01', periods=60, freq='D')
symbols = ['000001.SZ', '600000.SH']
volume = np.random.rand(120) * 1e6
volume[::5] = 0  # every 5th element is zero
data = pd.DataFrame({
    'open': np.random.rand(120) * 50,
    'high': np.random.rand(120) * 50 + 5,
    'low': np.random.rand(120) * 45,
    'close': np.random.rand(120) * 50,
    'volume': volume,
    'amount': volume * 10
}, index=pd.MultiIndex.from_product([symbols, dates], names=['symbol', 'date']))

factor = VolumeTurnover()
try:
    result = factor.compute(data)
    print(f"   ✓ Success! Result shape: {result.shape}")
    print(f"   Has inf values: {np.isinf(result).any()}")
    print(f"   Has NaN values: {result.isna().any()}")
except Exception as e:
    print(f"   ✗ Failed: {e}")

print("\nAll tests done!")

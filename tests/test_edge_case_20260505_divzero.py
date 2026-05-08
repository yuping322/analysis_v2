
import pandas as pd
import numpy as np
import pytest
# from analysis_v2.factors.base import Factor
from analysis_v2.factors import (
    MomentumClose020,
    VolatilityStd060,
    VolumeTurnover,
    TechnicalMFI
)

def test_factor_with_zero_denominator():
    """Test factor that might divide by volume, amount, etc."""
    # Create test data with zero volume
    dates = pd.date_range(start='2020-01-01', periods=100, freq='D')
    symbols = ['000001.SZ', '000002.SZ', '000004.SZ']

    data = {
        'open': np.random.rand(len(dates), len(symbols)) * 100,
        'high': np.random.rand(len(dates), len(symbols)) * 100,
        'low': np.random.rand(len(dates), len(symbols)) * 100,
        'close': np.random.rand(len(dates), len(symbols)) * 100,
        'volume': np.zeros((len(dates), len(symbols))),  # All zeros!
        'amount': np.zeros((len(dates), len(symbols)))
    }

    # Use a DataFrame with MultiIndex instead of Panel
    index = pd.MultiIndex.from_product([symbols, dates], names=['symbol', 'date'])
    df = pd.DataFrame({
        'open': data['open'].flatten('F'),
        'high': data['high'].flatten('F'),
        'low': data['low'].flatten('F'),
        'close': data['close'].flatten('F'),
        'volume': data['volume'].flatten('F'),
        'amount': data['amount'].flatten('F')
    }, index=index).sort_index()

    # Test VolumeTurnover
    factor = VolumeTurnover()
    result = factor.compute(df)
    assert isinstance(result, pd.Series)
    # Should not raise, and should have finite or NaN values, not inf
    assert not np.isinf(result).any()

def test_mfi_with_zero_volume():
    """Test Money Flow Index when volume is zero."""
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
    result = factor.compute(data)
    assert not np.isinf(result).any()

def test_turnover_with_zero_volume():
    """Test VolumeTurnover specifically with zero volume."""
    dates = pd.date_range(start='2020-01-01', periods=60, freq='D')
    symbols = ['000001.SZ', '600000.SH']

    data = pd.DataFrame({
        'open': np.random.rand(120) * 50,
        'high': np.random.rand(120) * 50 + 5,
        'low': np.random.rand(120) * 45,
        'close': np.random.rand(120) * 50,
        'volume': np.zeros(120),
        'amount': np.zeros(120)
    }, index=pd.MultiIndex.from_product([symbols, dates], names=['symbol', 'date']))

    factor = VolumeTurnover()
    try:
        result = factor.compute(data)
        assert not np.isinf(result).any()
        print("Test passed, no inf values!")
    except Exception as e:
        pytest.fail(f"Test failed with exception: {e}")

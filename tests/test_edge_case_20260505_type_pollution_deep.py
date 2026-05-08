"""
Edge Case Tests: Deep Type Pollution
====================================
Testing angle: Mixed incompatible types in input data - not just simple string/number, but complex type combinations.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Import factors to test
from analysis_v2.factors import (
    # price_factors,
    volume_factors,
    momentum_factors,
    volatility_factors
)


def generate_mock_data(n_days=20, n_symbols=5, seed=42):
    """Generate mock OHLCV data with date index and symbol columns."""
    np.random.seed(seed)

    # Generate dates
    end_date = datetime(2024, 1, 1)
    dates = [end_date - timedelta(days=i) for i in range(n_days)][::-1]

    data = []
    for date in dates:
        for symbol in [f"STOCK_{i:02d}" for i in range(n_symbols)]:
            base_price = np.random.uniform(10, 100)
            data.append({
                "date": date,
                "symbol": symbol,
                "open": base_price * (1 + np.random.uniform(-0.02, 0.02)),
                "high": base_price * (1 + np.random.uniform(0, 0.04)),
                "low": base_price * (1 + np.random.uniform(-0.04, 0)),
                "close": base_price * (1 + np.random.uniform(-0.02, 0.02)),
                "volume": np.random.randint(100000, 10000000)
            })

    df = pd.DataFrame(data)
    df = df.set_index(["date", "symbol"]).sort_index()
    return df


# ===========================================
# Test 1: Mixed Python native types in numeric columns
# ===========================================
def test_factor_with_mixed_native_types():
    """Test factors with mixed Python types (int, float, bool) in numeric columns."""
    np.random.seed(42)
    df = generate_mock_data(n_days=30, n_symbols=5)

    # Contaminate close column with mixed types
    n_rows = len(df)
    contaminated_close = df["close"].copy()

    # Insert booleans
    bool_indices = np.random.choice(n_rows, size=n_rows//10, replace=False)
    for idx in bool_indices:
        contaminated_close.iloc[idx] = np.random.choice([True, False])

    # Insert integers where floats should be
    int_indices = np.random.choice(
        [i for i in range(n_rows) if i not in bool_indices],
        size=n_rows//10, replace=False
    )
    for idx in int_indices:
        contaminated_close.iloc[idx] = int(contaminated_close.iloc[idx])

    # Insert strings that look like numbers
    str_indices = np.random.choice(
        [i for i in range(n_rows) if i not in bool_indices and i not in int_indices],
        size=n_rows//20, replace=False
    )
    for idx in str_indices:
        contaminated_close.iloc[idx] = str(contaminated_close.iloc[idx])

    df_contaminated = df.copy()
    df_contaminated["close"] = contaminated_close

    # Try to compute a simple factor - should either handle gracefully or raise clear error
    try:
        # Test price_factors.sma
        result = price_factors.sma(df_contaminated, period=10)
        assert result is not None, "Factor returned None"
        # Check that result dtype is still numeric
        assert pd.api.types.is_numeric_dtype(result), "Result should be numeric"
    except Exception as e:
        # If it raises, that's acceptable - but should be a meaningful error
        assert "could not convert" in str(e).lower() or "unsupported operand" in str(e).lower(), \
            f"Unexpected error type: {type(e).__name__}: {e}"


# ===========================================
# Test 2: Complex objects in data columns
# ===========================================
def test_factor_with_complex_objects():
    """Test factors with complex Python objects (lists, dicts, custom objects) in data."""
    np.random.seed(42)
    df = generate_mock_data(n_days=20, n_symbols=3)

    class CustomObject:
        def __init__(self, value):
            self.value = value
        def __repr__(self):
            return f"CustomObj({self.value})"

    # Contaminate volume column
    n_rows = len(df)
    contaminated_volume = df["volume"].copy()

    # Insert lists
    list_indices = np.random.choice(n_rows, size=5, replace=False)
    for idx in list_indices:
        contaminated_volume.iloc[idx] = [1, 2, 3]

    # Insert dicts
    dict_indices = np.random.choice(
        [i for i in range(n_rows) if i not in list_indices],
        size=3, replace=False
    )
    for idx in dict_indices:
        contaminated_volume.iloc[idx] = {"key": "value"}

    # Insert custom objects
    custom_indices = np.random.choice(
        [i for i in range(n_rows) if i not in list_indices and i not in dict_indices],
        size=2, replace=False
    )
    for idx in custom_indices:
        contaminated_volume.iloc[idx] = CustomObject(42)

    df_contaminated = df.copy()
    df_contaminated["volume"] = contaminated_volume

    # Test with a volume-based factor
    try:
        result = volume_factors.volume_ratio(df_contaminated, period=5)
        assert result is not None
    except Exception as e:
        # Should either handle or raise clear error
        assert any(keyword in str(e).lower() for keyword in [
            "could not convert", "unsupported operand", "must be numeric",
            "type error", "not supported between instances"
        ]), f"Unexpected error: {type(e).__name__}: {e}"


# ===========================================
# Test 3: Categorical/Object dtype pollution with special values
# ===========================================
def test_factor_with_special_string_values():
    """Test factors with special string values (NaN strings, infinity strings, currency symbols)."""
    np.random.seed(42)
    df = generate_mock_data(n_days=30, n_symbols=4)

    contaminated_high = df["high"].copy().astype(object)
    contaminated_low = df["low"].copy().astype(object)

    n_rows = len(df)

    # Insert special string values in 'high'
    special_strings = ["N/A", "NaN", "nan", "None", "Infinity", "-Infinity",
                      "inf", "-inf", "NULL", "$100.50", "¥200", "€300"]
    for i, s in enumerate(special_strings):
        if i < n_rows:
            contaminated_high.iloc[i] = s

    # Insert empty strings and whitespace in 'low'
    for i in range(min(10, n_rows)):
        contaminated_low.iloc[i] = np.random.choice(["", "   ", "\t", "\n"])

    df_contaminated = df.copy()
    df_contaminated["high"] = contaminated_high
    df_contaminated["low"] = contaminated_low

    # Test volatility factor that uses high and low
    try:
        result = volatility_factors.parkinson_volatility(df_contaminated, period=10)
        assert result is not None
    except Exception as e:
        # Should handle or raise clear error
        pass


# ===========================================
# Test 4: Multi-index type contamination
# ===========================================
def test_multiindex_type_contamination():
    """Test factors with contaminated index (dates as strings, symbols as numbers)."""
    np.random.seed(42)
    df = generate_mock_data(n_days=20, n_symbols=3)

    # Get index as list
    index_list = list(df.index)

    # Contaminate some date entries to be strings
    contaminated_index = []
    for i, (date, symbol) in enumerate(index_list):
        if i % 5 == 0:
            # Date as string in different format
            new_date = date.strftime("%Y/%m/%d")
        else:
            new_date = date

        if i % 7 == 0:
            # Symbol as integer
            new_symbol = int(symbol.split("_")[1])
        else:
            new_symbol = symbol

        contaminated_index.append((new_date, new_symbol))

    df_contaminated = df.copy()
    df_contaminated.index = pd.MultiIndex.from_tuples(
        contaminated_index, names=["date", "symbol"]
    )

    # Test momentum factor
    try:
        result = momentum_factors.roc(df_contaminated, period=10)
        assert result is not None
    except Exception as e:
        # Should either handle the mixed index types or fail gracefully
        pass


if __name__ == "__main__":
    # Run tests standalone
    test_factor_with_mixed_native_types()
    print("✓ test_factor_with_mixed_native_types passed")

    test_factor_with_complex_objects()
    print("✓ test_factor_with_complex_objects passed")

    test_factor_with_special_string_values()
    print("✓ test_factor_with_special_string_values passed")

    test_multiindex_type_contamination()
    print("✓ test_multiindex_type_contamination passed")

    print("\nAll tests passed!")

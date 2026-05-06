DEPRECATION WARNING
This script has been migrated to the CLI.
Use instead: analysis-v2 factor validate/analysis-v2 factor compute
Original script content preserved at: scripts/validate/ or scripts/factor/

#!/usr/bin/env python3
"""
Manual test script to run the index anomaly edge case tests.
"""

import sys
import os

# Add the analysis_v2 root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from unittest.mock import MagicMock

print("=" * 60)
print("Testing Index Anomaly Edge Cases")
print("=" * 60)

print("\n[1] Testing: MACrossSignal with duplicate dates")
try:
    from analysis_v2.signals import MACrossSignal

    dates = pd.to_datetime([
        "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-03",
        "2024-01-04", "2024-01-05", "2024-01-06", "2024-01-07",
        "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11",
        "2024-01-12", "2024-01-13", "2024-01-14", "2024-01-15",
    ])
    np.random.seed(42)
    close = 100 + np.cumsum(np.random.normal(0, 1, len(dates)))
    df = pd.DataFrame({
        "open": close * 0.995,
        "high": close * 1.015,
        "low": close * 0.985,
        "close": close,
        "volume": np.random.randint(1_000_000, 100_000_000, len(dates)),
    }, index=dates)
    mock_ds = MagicMock()
    mock_ds.get_stock_daily.return_value = df
    signal = MACrossSignal(fast=5, slow=10, data_source=mock_ds)
    result = signal.detect("000001.SZ", end_date="2024-01-15")
    print(f"  ✅ Success! Result shape: {result.shape}")
except Exception as e:
    print(f"  ❌ Failed: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

print("\n[2] Testing: ExpressionFactor with shuffled data")
try:
    from analysis_v2.factors.base import ExpressionFactor
    from unittest.mock import patch

    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    np.random.seed(42)
    shuffled_dates = dates[np.random.permutation(60)]
    close = 100 + np.cumsum(np.random.normal(0, 1, 60))
    df = pd.DataFrame({
        "open": close * 0.995,
        "high": close * 1.015,
        "low": close * 0.985,
        "close": close,
        "volume": np.random.randint(1_000_000, 100_000_000, 60),
    }, index=shuffled_dates)
    mock_ds = MagicMock()
    mock_ds.get_stock_daily.return_value = df
    with patch("analysis_v2.factors.base.DataSourceContext") as mock_ctx:
        mock_ctx.get_data_source.return_value = mock_ds
        factor = ExpressionFactor(
            name="test_shuffled_sma",
            expression="SMA(close, 20)",
            description="Test"
        )
        result = factor.compute("TEST_SYM")
    print(f"  ✅ Success! Result len: {len(result)}")
except Exception as e:
    print(f"  ❌ Failed: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

print("\n[3] Testing: DojiSignal with integer index")
try:
    from analysis_v2.signals import DojiSignal

    idx = pd.RangeIndex(0, 60, step=1)
    close = 100 + np.cumsum(np.random.normal(0, 1, 60))
    df = pd.DataFrame({
        "open": close * 0.995, "high": close * 1.015, "low": close * 0.985,
        "close": close, "volume": np.random.randint(1_000_000, 100_000_000, 60)
    }, index=idx)
    mock_ds = MagicMock()
    mock_ds.get_stock_daily.return_value = df
    signal = DojiSignal(data_source=mock_ds)
    result = signal.detect("TEST_SYM", end_date="2024-03-01")
    print(f"  ✅ Success! Result shape: {result.shape}")
except Exception as e:
    print(f"  ❌ Failed: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("Test script complete.")
print("=" * 60)

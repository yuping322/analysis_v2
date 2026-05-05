#!/usr/bin/env python
"""More edge case tests for drawdown functions."""

import numpy as np
import pandas as pd

# Import the standalone functions
from test_drawdown_functions_standalone import (
    compute_drawdown,
    compute_max_drawdown,
    compute_recovery_time,
    monitor_drawdown_from_prices,
)


print("=" * 80)
print("MORE EDGE CASE TESTS")
print("=" * 80)
bugs_found = []

# --------------------------------------------------------------------------
# Test A: String index that actually fails on int() conversion
# --------------------------------------------------------------------------
print("\n" + "-" * 60)
print("Test A: String index that CANNOT be converted to int")
print("-" * 60)
try:
    prices = pd.Series(
        [100, 95, 90, 95, 100],
        index=["date1", "date2", "date3", "date4", "date5"]  # THESE ARE NOT INTEGERS!
    )
    result = compute_max_drawdown(prices)
    print(f"Result: {result}")
    print("  ✓ Wait, it worked? Let's look at recovery_days calculation...")
except Exception as e:
    print(f"  ✗ BUG FOUND: {type(e).__name__}: {e}")
    bugs_found.append(("Test A", f"String index (non-integer): {type(e).__name__}: {e}"))

# Wait, let's test with a scenario where recovery_days calculation triggers
print("\n" + "-" * 60)
print("Test A2: String index with recovery_days calculation needed")
print("-" * 60)
try:
    prices = pd.Series(
        [100, 90, 95, 100],  # Recovery happens on day 3
        index=["d0", "d1", "d2", "d3"]
    )
    result = compute_max_drawdown(prices)
    print(f"Result: {result}")
except Exception as e:
    print(f"  ✗ BUG CONFIRMED: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    bugs_found.append(("Test A2", f"Recovery calculation with string index: {type(e).__name__}: {e}"))

# --------------------------------------------------------------------------
# Test B: compute_recovery_time with string index
# --------------------------------------------------------------------------
print("\n" + "-" * 60)
print("Test B: compute_recovery_time with string index")
print("-" * 60)
try:
    prices = pd.Series(
        [100, 95, 90, 95, 100],
        index=["d0", "d1", "d2", "d3", "d4"]
    )
    result = compute_recovery_time(prices)
    print(f"Result: {result}")
except Exception as e:
    print(f"  ✗ BUG FOUND: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    bugs_found.append(("Test B", f"compute_recovery_time with string index: {type(e).__name__}: {e}"))

# --------------------------------------------------------------------------
# Test C: Float index
# --------------------------------------------------------------------------
print("\n" + "-" * 60)
print("Test C: Float index")
print("-" * 60)
try:
    prices = pd.Series(
        [100, 95, 90, 95, 100],
        index=[1.5, 2.5, 3.5, 4.5, 5.5]
    )
    result = compute_max_drawdown(prices)
    print(f"Result: {result}")
    print(f"  recovery_days = {result['recovery_days']}")
    print(f"  → int(5.5) - int(3.5) = 5 - 3 = 2, which is correct in value count but wrong as 'days'")
    bugs_found.append(("Test C", "Float index: int(float) truncates, concept of 'days' is invalid"))
except Exception as e:
    print(f"  ✗ ERROR: {type(e).__name__}: {e}")

# --------------------------------------------------------------------------
# Test D: Duplicate code in compute_max_drawdown
# --------------------------------------------------------------------------
print("\n" + "-" * 60)
print("Test D: Verify redundant code path executes")
print("-" * 60)
prices = pd.Series(
    [100, 95, 90, 95, 100],
    index=pd.date_range("2024-01-01", periods=5)
)
result = compute_max_drawdown(prices)
print(f"Result: {result}")
print("  → Note: compute_drawdown is called TWICE, cummax calculated multiple times")
print("  → This is redundant but not a bug")

# --------------------------------------------------------------------------
# Test E: NaN values in price series
# --------------------------------------------------------------------------
print("\n" + "-" * 60)
print("Test E: NaN values in price series")
print("-" * 60)
try:
    prices = pd.Series(
        [100, 95, np.nan, 90, 95, 100],
        index=pd.date_range("2024-01-01", periods=6)
    )
    dd = compute_drawdown(prices)
    print(f"Drawdown series:\n{dd}")
    mdd = compute_max_drawdown(prices)
    print(f"Max drawdown: {mdd}")
    bugs_found.append(("Test E", "NaN handling not fully tested - behavior should be documented"))
except Exception as e:
    print(f"  ✗ ERROR: {type(e).__name__}: {e}")
    bugs_found.append(("Test E", f"NaN values: {type(e).__name__}: {e}"))

# --------------------------------------------------------------------------
# Test F: Infinite values
# --------------------------------------------------------------------------
print("\n" + "-" * 60)
print("Test F: Infinite values in price series")
print("-" * 60)
try:
    prices = pd.Series(
        [100, np.inf, 90, -np.inf, 100],
        index=pd.date_range("2024-01-01", periods=5)
    )
    dd = compute_drawdown(prices)
    print(f"Drawdown series:\n{dd}")
    mdd = compute_max_drawdown(prices)
    print(f"Max drawdown: {mdd}")
except Exception as e:
    print(f"  ✗ ERROR: {type(e).__name__}: {e}")
    bugs_found.append(("Test F", f"Infinite values: {type(e).__name__}: {e}"))

# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
print("\n" + "=" * 80)
print("ADDITIONAL BUGS FOUND")
print("=" * 80)
if bugs_found:
    for i, (test_name, bug_desc) in enumerate(bugs_found, 1):
        print(f"{i}. [{test_name}] {bug_desc}")
else:
    print("No additional bugs found")

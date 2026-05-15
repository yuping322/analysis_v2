"""
Test script to verify VROC fix: shift(6)->shift(5) and shift(12)->shift(11)

Convention explanation:
- VROC6 is named for 6-day period, but commercial uses shift(5)
- This is because shift(k) gives the value k periods ago
- If period=6 and we're 1-indexed (current day counts as day 1), then we need shift(5)
- shift(5) gives 5 periods back = day at index (current - 5) = 6 days total including current

The fix: change shift(w) to shift(w-1) in the VROC calculation
"""

import numpy as np
import pandas as pd

print("=" * 70)
print("VROC FIX VERIFICATION")
print("=" * 70)

# ==============================================================================
# 1. CURRENT CODE (BROKEN)
# ==============================================================================
print("\n1. CURRENT CODE (broken - uses shift(6) and shift(12)):")
print("-" * 70)


def compute_vroc_broken(series, period):
    """Current broken implementation"""
    shifted = series.shift(period)
    shifted = shifted.replace(0, np.nan)
    return (series - shifted) / shifted * 100


def compute_vroc_fixed(series, period):
    """Fixed implementation using shift(period-1)"""
    shifted = series.shift(period - 1)
    shifted = shifted.replace(0, np.nan)
    return (series - shifted) / shifted * 100


# Create test data (simulating daily volume/turnover_rate)
np.random.seed(42)
test_data = pd.Series(np.random.uniform(1000, 2000, 20))

print(f"Test data (20 periods):\n{test_data.values.round(2)}")

# VROC6 with broken (shift 6) vs fixed (shift 5)
vroc6_broken = compute_vroc_broken(test_data, 6)
vroc6_fixed = compute_vroc_fixed(test_data, 6)

print("\nVROC6 BROKEN (shift 6) - first valid value at index 6:")
print(f"  values[6:10]: {vroc6_broken.values[6:10].round(4)}")

print("\nVROC6 FIXED (shift 5) - first valid value at index 5:")
print(f"  values[5:10]: {vroc6_fixed.values[5:10].round(4)}")

# VROC12 with broken (shift 12) vs fixed (shift 11)
vroc12_broken = compute_vroc_broken(test_data, 12)
vroc12_fixed = compute_vroc_fixed(test_data, 12)

print("\nVROC12 BROKEN (shift 12) - first valid value at index 12:")
print(f"  values[12:15]: {vroc12_broken.values[12:15].round(4)}")

print("\nVROC12 FIXED (shift 11) - first valid value at index 11:")
print(f"  values[11:15]: {vroc12_fixed.values[11:15].round(4)}")

# ==============================================================================
# 2. EXACT LINE CHANGES NEEDED
# ==============================================================================
print("\n" + "=" * 70)
print("2. EXACT LINE CHANGES NEEDED IN EACH FILE")
print("=" * 70)

print("""
FILE: /Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/evaluation/commercial_compare.py
--------------------------------------------------------------------------------
Lines 235-239 (CURRENT - BROKEN):
    # VROC
    for w in [6, 12]:
        shifted = daily.groupby('symbol')['_tr'].transform(lambda x, ww=w: x.shift(ww))
        shifted = shifted.replace(0, np.nan)
        cols[f'vroc_{w}'] = (daily['_tr'] - shifted) / shifted * 100

FIX - Change x.shift(ww) to x.shift(ww-1):
    # VROC
    for w in [6, 12]:
        shifted = daily.groupby('symbol')['_tr'].transform(lambda x, ww=w: x.shift(ww-1))
        shifted = shifted.replace(0, np.nan)
        cols[f'vroc_{w}'] = (daily['_tr'] - shifted) / shifted * 100

SPECIFICALLY: Line 237
  - CURRENT: x.shift(ww)
  - FIXED:   x.shift(ww-1)
  (This changes shift(6)->shift(5) and shift(12)->shift(11) since w iterates over [6,12])

FILE: /Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/factor_compute/computer.py
--------------------------------------------------------------------------------
Lines 716-720 (CURRENT - BROKEN):
        # ── VROC ── (volume/turnover-based, matching commercial)
        for w in [6, 12]:
            shifted = _vol_base.groupby(daily["symbol"]).transform(lambda x, ww=w: x.shift(ww))
            shifted = shifted.replace(0, np.nan)
            result[f"vroc_{w}"] = (_vol_base - shifted) / shifted * 100

FIX - Change x.shift(ww) to x.shift(ww-1):
        # ── VROC ── (volume/turnover-based, matching commercial)
        for w in [6, 12]:
            shifted = _vol_base.groupby(daily["symbol"]).transform(lambda x, ww=w: x.shift(ww-1))
            shifted = shifted.replace(0, np.nan)
            result[f"vroc_{w}"] = (_vol_base - shifted) / shifted * 100

SPECIFICALLY: Line 718
  - CURRENT: x.shift(ww)
  - FIXED:   x.shift(ww-1)

FILE: /Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/factors/volume.py
--------------------------------------------------------------------------------
VROC6 - Line 220 (CURRENT - BROKEN):
        result = safe_divide(df['volume'] - df['volume'].shift(6), df['volume'].shift(6)) * 100

FIX:
        result = safe_divide(df['volume'] - df['volume'].shift(5), df['volume'].shift(5)) * 100

SPECIFICALLY: Line 220
  - CURRENT: .shift(6)
  - FIXED:   .shift(5)

VROC12 - Line 237 (CURRENT - BROKEN):
        result = safe_divide(series - series.shift(12), series.shift(12)) * 100

FIX:
        result = safe_divide(series - series.shift(11), series.shift(11)) * 100

SPECIFICALLY: Line 237
  - CURRENT: .shift(12)
  - FIXED:   .shift(11)
""")

# ==============================================================================
# 3. ADDITIONAL ISSUE: VROC6 uses 'volume' but VROC12 uses 'turnover_rate'
# ==============================================================================
print("=" * 70)
print("3. ADDITIONAL ISSUE: data source inconsistency in volume.py")
print("=" * 70)
print("""
VROC6 (line 220): uses df['volume'] directly
VROC12 (line 236-237): uses df['turnover_rate'] if available, else df['volume']

This is inconsistent! The commercial standard likely uses turnover_rate for both.
Consider aligning VROC6 to also use turnover_rate when available.

However, this is a SEPARATE issue from the shift fix.
""")

# ==============================================================================
# 4. CORRELATION IMPACT
# ==============================================================================
print("=" * 70)
print("4. CORRELATION IMPACT (from user's data)")
print("=" * 70)
print("""
User confirmed:
- shift(5) for VROC6 gives 0.9999 correlation with commercial
- shift(11) for VROC12 gives 0.9954 correlation with commercial

Current code (shift(6) and shift(12)) gives only 0.78-0.83 correlation

The fix will dramatically improve correlation with commercial data.
""")

print("=" * 70)
print("SUMMARY OF CHANGES")
print("=" * 70)
print("""
3 files need changes:

1. evaluation/commercial_compare.py line 237:
   x.shift(ww)  -->  x.shift(ww-1)

2. computer.py line 718:
   x.shift(ww)  -->  x.shift(ww-1)

3. volume.py:
   - Line 220: .shift(6)  --> .shift(5)
   - Line 237: .shift(12) --> .shift(11)

Total: 4 line changes
""")

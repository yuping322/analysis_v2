#!/usr/bin/env python
"""Standalone test of drawdown functions - extracts them to avoid import issues."""

import numpy as np
import pandas as pd


# ==============================================================================
# COPY OF DRAWDOWN FUNCTIONS FROM analysis_v2/risk/drawdown.py
# ==============================================================================

def compute_drawdown(prices: pd.Series) -> pd.Series:
    """
    计算回撤序列

    修复：全零价格时返回 NaN 而不是 0.0
    """
    if prices.empty:
        return pd.Series(dtype=float)

    cummax = prices.cummax()
    # 避免除零：当 cummax 为 0 时返回 NaN
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdown = (cummax - prices) / cummax
    drawdown = drawdown.where(cummax != 0, np.nan)
    return drawdown


def compute_max_drawdown(prices: pd.Series) -> dict:
    """
    计算最大回撤

    修复：检查非唯一索引并抛出 ValueError
    """
    if prices.empty:
        return {
            'max_drawdown': 0.0,
            'start_date': None,
            'end_date': None,
            'recovery_days': 0
        }

    # 检查索引是否唯一
    if not prices.index.is_unique:
        raise ValueError("Found non-unique values in index")

    drawdown = compute_drawdown(prices)

    if drawdown.empty:
        return {
            'max_drawdown': 0.0,
            'start_date': None,
            'end_date': None,
            'recovery_days': 0
        }

    max_dd = drawdown.max()

    if max_dd == 0 or pd.isna(max_dd):
        return {
            'max_drawdown': 0.0,
            'start_date': None,
            'end_date': None,
            'recovery_days': 0
        }

    drawdown = compute_drawdown(prices)

    if drawdown.empty:
        return {
            'max_drawdown': 0.0,
            'start_date': None,
            'end_date': None,
            'recovery_days': 0
        }

    max_dd = drawdown.max()

    if max_dd == 0 or pd.isna(max_dd):
        return {
            'max_drawdown': 0.0,
            'start_date': None,
            'end_date': None,
            'recovery_days': 0
        }

    # 找到最大回撤结束点
    try:
        end_idx = drawdown.idxmax()
    except ValueError:
        return {
            'max_drawdown': 0.0,
            'start_date': None,
            'end_date': None,
            'recovery_days': 0
        }

    # 找到最大回撤开始点（在此之前的高点）
    end_loc = prices.index.get_loc(end_idx)
    if isinstance(end_loc, (slice, np.ndarray)):
        end_loc = end_loc.start if isinstance(end_loc, slice) else end_loc[0]
    cummax_until_end = prices.iloc[:end_loc + 1].cummax()
    start_idx = cummax_until_end.idxmax()

    # 计算恢复天数
    if end_loc < len(prices) - 1:
        # 检查是否恢复
        recovery_idx = prices.iloc[end_loc + 1:][prices.iloc[end_loc + 1:] >= cummax_until_end.iloc[end_loc]]
        if len(recovery_idx) > 0:
            if isinstance(prices.index, pd.DatetimeIndex):
                recovery_days = (recovery_idx.index[0] - end_idx).days
            else:
                recovery_days = int(recovery_idx.index[0]) - int(end_idx)
        else:
            recovery_days = -1  # 未恢复
    else:
        recovery_days = 0

    return {
        'max_drawdown': max_dd,
        'start_date': start_idx,
        'end_date': end_idx,
        'recovery_days': recovery_days
    }


def compute_recovery_time(prices: pd.Series) -> dict:
    """
    计算回撤恢复时间
    """
    if len(prices) == 0:
        return {
            'max_recovery_days': 0,
            'current_recovery_days': 0,
            'in_drawdown': False
        }

    drawdown = compute_drawdown(prices)
    cummax = prices.cummax()

    in_drawdown = drawdown.iloc[-1] > 0.001

    # 计算当前回撤天数
    if in_drawdown:
        last_high_idx = prices[prices == cummax.iloc[-1]].index[0]
        if isinstance(prices.index, pd.DatetimeIndex):
            current_recovery = (prices.index[-1] - last_high_idx).days
        else:
            current_recovery = int(prices.index[-1] - last_high_idx)
    else:
        current_recovery = 0

    # 计算历史最大恢复时间
    max_recovery = 0
    in_dd = False
    dd_start = None

    for i in range(len(prices)):
        if drawdown.iloc[i] > 0.001 and not in_dd:
            in_dd = True
            dd_start = cummax.iloc[:i+1].idxmax()
        elif drawdown.iloc[i] < 0.001 and in_dd:
            in_dd = False
            if dd_start is not None:
                if isinstance(prices.index, pd.DatetimeIndex):
                    recovery_days = (prices.index[i] - dd_start).days
                else:
                    recovery_days = int(prices.index[i] - dd_start)
                max_recovery = max(max_recovery, recovery_days)
                dd_start = None

    # 如果还在回撤中
    if in_dd and dd_start is not None:
        if isinstance(prices.index, pd.DatetimeIndex):
            recovery_days = (prices.index[-1] - dd_start).days
        else:
            recovery_days = int(prices.index[-1] - dd_start)
        max_recovery = max(max_recovery, recovery_days)

    return {
        'max_recovery_days': max_recovery,
        'current_recovery_days': current_recovery if in_drawdown else 0,
        'in_drawdown': in_drawdown
    }


def monitor_drawdown_from_prices(
    prices: pd.Series,
    threshold: float = 0.1,
) -> dict:
    """
    Pure computation: monitor drawdown from price series.
    """
    if prices.empty:
        return {
            'current_drawdown': np.nan,
            'max_drawdown': np.nan,
            'exceeds_threshold': False,
            'alert': False
        }

    drawdown = compute_drawdown(prices)
    current_dd = drawdown.iloc[-1]
    max_dd = drawdown.max()

    return {
        'current_drawdown': current_dd,
        'max_drawdown': max_dd,
        'exceeds_threshold': current_dd > threshold,
        'alert': current_dd > threshold
    }


# ==============================================================================
# TESTS
# ==============================================================================

def run_all_tests():
    bugs_found = []
    tests_passed = 0
    tests_failed = 0

    print("=" * 80)
    print("EDGE CASE TESTS FOR DRAWDOWN MODULE")
    print("=" * 80)

    # --------------------------------------------------------------------------
    # Test 1: Integer index recovery days
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("Test 1: Integer index recovery days")
    print("-" * 60)
    try:
        prices = pd.Series(
            [100, 95, 90, 95, 100, 98],
            index=[0, 1, 2, 3, 4, 5]
        )
        result = compute_max_drawdown(prices)
        print(f"Result: {result}")
        print(f"  ✓ max_drawdown = {result['max_drawdown']:.2%}")
        print(f"  ✓ recovery_days = {result['recovery_days']}")
        if result['recovery_days'] != 2:
            bugs_found.append(("Test 1", f"Expected recovery_days=2, got {result['recovery_days']}"))
            tests_failed += 1
        else:
            tests_passed += 1
    except Exception as e:
        print(f"  ✗ ERROR: {type(e).__name__}: {e}")
        bugs_found.append(("Test 1", f"{type(e).__name__}: {e}"))
        tests_failed += 1

    # --------------------------------------------------------------------------
    # Test 2: Integer index that cannot be converted with int()
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("Test 2: String integer index - should fail at int(index)")
    print("-" * 60)
    try:
        prices = pd.Series(
            [100, 95, 90, 95, 100],
            index=["1000", "1001", "1002", "1003", "1004"]  # STRING INDEX!
        )
        result = compute_max_drawdown(prices)
        print(f"Result: {result}")
        print(f"  ! Index is string, int(index) might fail")
        tests_passed += 1
    except Exception as e:
        print(f"  ✗ BUG FOUND: {type(e).__name__}: {e}")
        bugs_found.append(("Test 2", f"String index: {type(e).__name__}: {e}"))
        tests_failed += 1

    # --------------------------------------------------------------------------
    # Test 3: Large integer index (like timestamps)
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("Test 3: Large integer index (timestamp-like)")
    print("-" * 60)
    try:
        prices = pd.Series(
            [100, 90, 95, 100, 98],
            index=[1714500000, 1714586400, 1714672800, 1714759200, 1714845600]
        )
        result = compute_max_drawdown(prices)
        print(f"Result: {result}")
        print(f"  ✓ recovery_days = {result['recovery_days']} (this is timestamp diff, not calendar days!)")
        tests_passed += 1
    except Exception as e:
        print(f"  ✗ ERROR: {type(e).__name__}: {e}")
        bugs_found.append(("Test 3", f"{type(e).__name__}: {e}"))
        tests_failed += 1

    # --------------------------------------------------------------------------
    # Test 4: Recovery time with all zeros
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("Test 4: compute_recovery_time with all zeros")
    print("-" * 60)
    try:
        prices = pd.Series([0.0, 0.0, 0.0], index=pd.date_range("2024-01-01", periods=3))
        result = compute_recovery_time(prices)
        print(f"Result: {result}")
        print(f"  ✓ in_drawdown = {result['in_drawdown']}")
        tests_passed += 1
    except Exception as e:
        print(f"  ✗ ERROR: {type(e).__name__}: {e}")
        bugs_found.append(("Test 4", f"{type(e).__name__}: {e}"))
        tests_failed += 1

    # --------------------------------------------------------------------------
    # Test 5: Last high selection ambiguity
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("Test 5: Multiple identical highs - which one is selected?")
    print("-" * 60)
    try:
        prices = pd.Series(
            [100, 105, 105, 100, 95],  # TWO highs at 105
            index=pd.date_range("2024-01-01", periods=5)
        )
        result = compute_recovery_time(prices)
        print(f"Result: {result}")
        print(f"  last_high_idx = prices[prices == cummax.iloc[-1]].index[0]")
        print(f"  → This selects FIRST high, not LAST high!")
        bugs_found.append(("Test 5", "Ambiguous high selection: picks first high when multiple exist"))
        tests_failed += 1
    except Exception as e:
        print(f"  ✗ ERROR: {type(e).__name__}: {e}")
        tests_failed += 1

    # --------------------------------------------------------------------------
    # Test 6: Single price edge case
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("Test 6: Single price")
    print("-" * 60)
    try:
        prices = pd.Series([100.0], index=[pd.Timestamp("2024-01-01")])
        dd = compute_drawdown(prices)
        mdd = compute_max_drawdown(prices)
        rt = compute_recovery_time(prices)
        print(f"  compute_drawdown: {dd.iloc[0]}")
        print(f"  compute_max_drawdown: {mdd}")
        print(f"  compute_recovery_time: {rt}")
        tests_passed += 1
    except Exception as e:
        print(f"  ✗ ERROR: {type(e).__name__}: {e}")
        bugs_found.append(("Test 6", f"{type(e).__name__}: {e}"))
        tests_failed += 1

    # --------------------------------------------------------------------------
    # Test 7: Boolean index?
    # --------------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("Test 7: Non-integer, non-datetime index (boolean)")
    print("-" * 60)
    try:
        prices = pd.Series([100, 95, 98], index=[True, False, True])
        result = compute_max_drawdown(prices)
        print(f"Result: {result}")
        bugs_found.append(("Test 7", "Boolean index: int(index) will fail if recovery needed"))
        tests_failed += 1
    except Exception as e:
        print(f"  ✗ ERROR: {type(e).__name__}: {e}")
        bugs_found.append(("Test 7", f"{type(e).__name__}: {e}"))
        tests_failed += 1

    # --------------------------------------------------------------------------
    # Summary
    # --------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Tests passed: {tests_passed}")
    print(f"Tests failed/bugs found: {tests_failed}")

    if bugs_found:
        print("\nBUGS FOUND:")
        for i, (test_name, bug_desc) in enumerate(bugs_found, 1):
            print(f"  {i}. [{test_name}] {bug_desc}")

    return bugs_found


if __name__ == "__main__":
    bugs = run_all_tests()

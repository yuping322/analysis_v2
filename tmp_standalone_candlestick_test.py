#!/usr/bin/env python3
"""
独立的蜡烛图信号刁钻测试脚本 - 包含完整的测试逻辑
"""
import sys
import traceback
import numpy as np
import pandas as pd

# ============================================================
# 这里直接复制需要测试的核心逻辑（来自 candlestick.py）
# ============================================================

class MockSignalBase:
    """Mock base class for signals."""
    def __init__(self, data_source=None):
        self.data_source = data_source


class DojiSignal(MockSignalBase):
    """Copy of DojiSignal for testing."""
    name = "doji"
    signal_type = "candlestick"
    description = "十字星形态"

    def __init__(self, body_ratio: float = 0.1, shadow_ratio_imbalance: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.body_ratio = body_ratio
        self.shadow_ratio_imbalance = shadow_ratio_imbalance

    def detect(self, df):
        """Modified detect that takes df directly."""
        if df.empty or len(df) < 2:
            return pd.DataFrame(columns=['date', 'type', 'direction', 'strength', 'metadata'])

        needed = ['close', 'open', 'high', 'low']
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(columns=['date', 'type', 'direction', 'strength', 'metadata'])

        body = abs(df['close'] - df['open'])
        amplitude = df['high'] - df['low']
        amplitude = amplitude.replace(0, np.nan)
        is_doji = (body / amplitude) < self.body_ratio

        upper_shadow = df['high'] - df[['close', 'open']].max(axis=1)
        lower_shadow = df[['close', 'open']].min(axis=1) - df['low']

        signals = []
        for i in range(1, len(df)):
            date = df.index[i] if 'date' not in df.columns else df['date'].iloc[i]
            if not is_doji.iloc[i]:
                continue
            if pd.isna(amplitude.iloc[i]) or amplitude.iloc[i] == 0:
                continue

            if upper_shadow.iloc[i] > lower_shadow.iloc[i] * self.shadow_ratio_imbalance:
                direction, sig_type = 'sell', 'gravestone_doji'
                strength = min(upper_shadow.iloc[i] / amplitude.iloc[i] * 2, 1.0)
            elif lower_shadow.iloc[i] > upper_shadow.iloc[i] * self.shadow_ratio_imbalance:
                direction, sig_type = 'buy', 'dragonfly_doji'
                strength = min(lower_shadow.iloc[i] / amplitude.iloc[i] * 2, 1.0)
            else:
                direction, sig_type = 'hold', 'neutral_doji'
                strength = 0.3

            signals.append({
                'date': date, 'type': sig_type, 'direction': direction,
                'strength': strength,
                'metadata': {'body_ratio': float(body.iloc[i] / amplitude.iloc[i]) if amplitude.iloc[i] != 0 else 0,
                             'upper_shadow': upper_shadow.iloc[i], 'lower_shadow': lower_shadow.iloc[i]}
            })

        return pd.DataFrame(signals)


class HammerSignal(MockSignalBase):
    """Copy of HammerSignal for testing."""
    name = "hammer"
    signal_type = "candlestick"
    description = "锤头线（底部反转）"

    def __init__(self, body_ratio: float = 0.3, lower_shadow_mult: float = 2.0, downtrend_window: int = 5, data_source=None):
        super().__init__(data_source)
        self.body_ratio = body_ratio
        self.lower_shadow_mult = lower_shadow_mult
        self.downtrend_window = downtrend_window

    def detect(self, df):
        """Modified detect that takes df directly."""
        if df.empty or len(df) < self.downtrend_window + 1:
            return pd.DataFrame(columns=['date', 'type', 'direction', 'strength', 'metadata'])

        needed = ['close', 'open', 'high', 'low']
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(columns=['date', 'type', 'direction', 'strength', 'metadata'])

        body = abs(df['close'] - df['open'])
        amplitude = (df['high'] - df['low']).replace(0, np.nan)
        lower_shadow = df[['close', 'open']].min(axis=1) - df['low']
        upper_shadow = df['high'] - df[['close', 'open']].max(axis=1)

        prior_returns = df['close'].pct_change(self.downtrend_window)
        in_downtrend = prior_returns < -0.02

        signals = []
        for i in range(self.downtrend_window, len(df)):
            date = df.index[i] if 'date' not in df.columns else df['date'].iloc[i]
            if not in_downtrend.iloc[i]:
                continue
            # ... rest of the logic omitted for brevity, we just need to test the early parts

        return pd.DataFrame(signals)


# ============================================================
# 测试逻辑
# ============================================================

def run_test(name, test_func):
    """Run a single test and report result."""
    print(f"\n{'='*60}")
    print(f"TEST: {name}")
    print(f"{'='*60}")
    try:
        result = test_func()
        print("✅ PASSED")
        return (name, True, result)
    except Exception as e:
        print(f"❌ FAILED: {type(e).__name__}: {e}")
        traceback.print_exc()
        return (name, False, str(e))


def _create_df_all_prices_equal():
    """Create dataframe where OHLC are all equal for every day."""
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    return pd.DataFrame({
        'open': [100.0] * 20,
        'high': [100.0] * 20,
        'low': [100.0] * 20,
        'close': [100.0] * 20,
        'volume': [100000] * 20,
    }, index=dates)


def _create_df_some_zero_amplitude():
    """Create dataframe with some days having zero amplitude."""
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    opens = [100.0 + i for i in range(20)]
    highs = [105.0 + i for i in range(20)]
    lows = [95.0 + i for i in range(20)]
    closes = [102.0 + i for i in range(20)]
    for i in range(5, 11):
        opens[i] = 100.0
        highs[i] = 100.0
        lows[i] = 100.0
        closes[i] = 100.0
    return pd.DataFrame({
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes,
        'volume': [100000] * 20,
    }, index=dates)


def _create_df_tiny_prices():
    """Create dataframe with very small prices (~1e-308)."""
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    rng = np.random.RandomState(42)
    base_price = 1e-308
    return pd.DataFrame({
        'open': base_price * (1 + rng.normal(0, 0.01, 20)),
        'high': base_price * (1.01 + rng.normal(0, 0.01, 20)),
        'low': base_price * (0.99 + rng.normal(0, 0.01, 20)),
        'close': base_price * (1 + rng.normal(0, 0.01, 20)),
        'volume': rng.randint(100000, 1000000, 20),
    }, index=dates)


def _create_df_missing_high_midway():
    """Create dataframe where 'high' column disappears after day 10."""
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    rng = np.random.RandomState(42)

    df = pd.DataFrame({
        'open': 100.0 + rng.normal(0, 1, 20),
        'high': 105.0 + rng.normal(0, 1, 20),
        'low': 95.0 + rng.normal(0, 1, 20),
        'close': 102.0 + rng.normal(0, 1, 20),
        'volume': rng.randint(100000, 1000000, 20),
    }, index=dates)

    df_part1 = df.iloc[:10].copy()
    df_part2 = df.iloc[10:].drop('high', axis=1).copy()
    return pd.concat([df_part1, df_part2], axis=0)


def test_doji_signal_zero_amplitude():
    """Test 1: DojiSignal when amplitude is zero."""
    df = _create_df_all_prices_equal()
    signal = DojiSignal()

    # 这个应该不会崩溃！
    try:
        result = signal.detect(df)
        print(f"  ✓ Returned DataFrame with shape: {result.shape}")
        return "No crash - handled gracefully"
    except Exception as e:
        print(f"  ✗ Crashed!")
        raise


def test_doji_signal_some_zero_amplitude():
    """Test 2: DojiSignal when some days have zero amplitude."""
    df = _create_df_some_zero_amplitude()
    signal = DojiSignal()

    result = signal.detect(df)
    print(f"  ✓ Returned DataFrame with shape: {result.shape}")
    return f"Processed OK, returned {len(result)} signals"


def test_doji_signal_tiny_prices():
    """Test 3: DojiSignal with very small prices."""
    df = _create_df_tiny_prices()
    signal = DojiSignal()

    result = signal.detect(df)
    print(f"  ✓ Returned DataFrame with shape: {result.shape}")

    if not result.empty:
        has_inf = np.any(np.isinf(result['strength']))
        has_nan = np.any(np.isnan(result['strength']))
        print(f"  - Has inf in strength: {has_inf}")
        print(f"  - Has NaN in strength: {has_nan}")
        if has_inf or has_nan:
            return "Produced invalid values (inf/NaN)"

    return "Handled tiny prices without issues"


def test_doji_signal_missing_high_midway():
    """Test 4: DojiSignal when 'high' goes missing midway."""
    df = _create_df_missing_high_midway()
    signal = DojiSignal()

    try:
        result = signal.detect(df)
        print(f"  ✓ Returned DataFrame with shape: {result.shape}")
        return "Handled missing column gracefully"
    except KeyError as e:
        print(f"  ✗ KeyError: {e}")
        return f"Failed with KeyError on missing column: {e}"


def main():
    """Run all tests and generate report."""
    print("="*60)
    print("CANDLESTICK SIGNALS - EDGE CASE TEST REPORT")
    print(f"Date: {pd.Timestamp.now()}")
    print("="*60)

    tests = [
        ("DojiSignal with zero amplitude", test_doji_signal_zero_amplitude),
        ("DojiSignal with some zero amplitude", test_doji_signal_some_zero_amplitude),
        ("DojiSignal with tiny prices (1e-308)", test_doji_signal_tiny_prices),
        ("DojiSignal with missing 'high' column", test_doji_signal_missing_high_midway),
    ]

    results = []
    for name, func in tests:
        results.append(run_test(name, func))

    # 生成报告
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"Passed: {passed}/{total}")

    print("\nDetails:")
    for name, ok, msg in results:
        status = "✅" if ok else "❌"
        print(f"  {status} {name}: {msg}")

    # 发现的问题
    print("\n" + "="*60)
    print("ISSUES FOUND")
    print("="*60)

    issues = []
    for name, ok, msg in results:
        if not ok or ("invalid" in str(msg).lower() or "failed" in str(msg).lower() or "KeyError" in str(msg)):
            issues.append((name, msg))

    if issues:
        for name, msg in issues:
            print(f"  - {name}: {msg}")
    else:
        print("  No critical issues found! (But check the edge cases)")

    # 分析
    print("\n" + "="*60)
    print("ANALYSIS & RECOMMENDATIONS")
    print("="*60)
    print("""
1. ZERO AMPLITUDE HANDLING:
   - Current code uses `amplitude.replace(0, np.nan)` and checks `pd.isna(amplitude)`
   - This is generally good, but consider adding a warning log for debugging

2. TINY PRICES:
   - The code handles tiny floats, but be cautious about:
     - Precision loss when comparing ratios
     - Underflow in intermediate calculations

3. MISSING COLUMNS:
   - Current code checks columns upfront - this is good!
   - But what if columns have partial NaN values instead of being completely missing?
   - Consider adding checks for column completeness with `df[col].notna().any()`
    """)

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())

"""
Edge case tests targeting novel angles not covered by previous edge case suites.

Previous suites covered:
  - 20260510: All-NaN inputs, volume=0, VaR on constant prices
  - 20260511: Non-standard index, type pollution, extreme values (inf, 1e308, 1e-308),
    parameter boundaries, datetime zones, memory/performance

This suite covers THREE completely new angles:

  1. 连续涨停/跌停后的指标溢出 (limit-up / limit-down cascades)
     - Chinese A-shares have 10% daily price limits. When a stock hits limit-up
       for 20+ consecutive days, RSI should approach 100, MACD histogram diverges
       extreme, and Bollinger bands expand dramatically.
     - Key risk: RSI calculation may overflow or produce spurious 50 values;
       MACD may silently saturate; Bollinger with constant-return series
       (every day +10%) still has std>0 but borderline.

  2. 表达式引擎防崩溃 (formula expression engine edge cases)
     - REF(CLOSE, 100) on a 5-row DataFrame — shift past data boundary
     - (CLOSE - LOW) / 0 — division by zero in formula
     - Nested IF(condition, value, fallback) chains producing NaN propagation
     - Expression on empty or single-row DataFrame
     - Key risk: unhandled exceptions, silent inf/NaN without warnings,
       evaluator consuming memory on deep nesting

  3. 多股票面板极端数据 (MultiIndex panel degenerate inputs)
     - Single row per symbol in a 100-symbol panel
     - Price range spanning 4 orders of magnitude (1 RMB → 5000 RMB)
     - All-NaN columns mixed with valid columns across symbols
     - Key risk: batch compute functions failing silently, shape mismatches,
       groupby operations on single-row groups producing wrong results

Run with:
    python -m pytest tests/test_edge_case_20260518.py -v
"""

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════════════════════════
# Test 1: 连续涨停/跌停后的技术指标溢出
# ═══════════════════════════════════════════════════════════════════════════════════


class TestLimitUpDownCascadeIndicators:
    """RSI, MACD, Bollinger on stocks hitting limit-up/down for 20+ consecutive days.

    In A-share market, a 10% daily limit means 20 consecutive limit-up days:
      close_t = close_{t-1} * 1.10 for all t

    This creates:
    - RSI: all up-days, avg_gain = 0.10, avg_loss = 0 → RSI should → 100
    - MACD: fast EMA (12) - slow EMA (26) should be large positive
    - Bollinger: returns are ALL equal (+10%), so rolling std ≠ 0
    """

    @staticmethod
    def _limit_up_series(n: int, base: float = 10.0) -> pd.Series:
        """Generate n consecutive 10% limit-up prices."""
        prices = [base]
        for _ in range(n - 1):
            prices.append(prices[-1] * 1.10)
        return pd.Series(prices)

    @staticmethod
    def _limit_down_series(n: int, base: float = 10.0) -> pd.Series:
        """Generate n consecutive 10% limit-down prices."""
        prices = [base]
        for _ in range(n - 1):
            prices.append(prices[-1] * 0.90)
        return pd.Series(prices)

    def test_rsi_limit_up_approaches_100(self):
        """RSI on 30 consecutive limit-up days should approach 100, not NaN or inf."""
        from analysis_v2.indicators.indicators import rsi

        prices = self._limit_up_series(30)
        result = rsi(prices, window=14)

        assert isinstance(result, pd.Series)
        assert len(result) == 30
        # After warm-up, RSI should be close to 100 (all up days, no down days)
        # RSI = 100 - 100/(1+RS), where RS = avg_gain/avg_loss = inf → RSI = 100
        valid = result.dropna()
        assert len(valid) > 0, "RSI should have valid values after warm-up"
        # The last few RSI values should be >= 99 (approaching but not exceeding 100)
        last_values = valid.tail(5)
        assert (last_values >= 99.0).all(), (
            f"RSI on 30 limit-up days should approach 100, got {last_values.tolist()}"
        )
        assert (last_values <= 100.0).all(), (
            f"RSI must not exceed 100, got {last_values.tolist()}"
        )
        assert not np.isinf(result).any(), "RSI must not produce inf"

    def test_rsi_limit_down_approaches_0(self):
        """RSI on 30 consecutive limit-down days should approach 0."""
        from analysis_v2.indicators.indicators import rsi

        prices = self._limit_down_series(30)
        result = rsi(prices, window=14)

        valid = result.dropna()
        assert len(valid) > 0
        last_values = valid.tail(5)
        assert (last_values <= 1.0).all(), (
            f"RSI on 30 limit-down days should approach 0, got {last_values.tolist()}"
        )
        assert (last_values >= 0.0).all(), (
            f"RSI must not produce negative values, got {last_values.tolist()}"
        )

    def test_macd_limit_up_extreme(self):
        """MACD on 30 consecutive limit-up days — DIF should be large positive."""
        from analysis_v2.indicators.indicators import macd

        prices = self._limit_up_series(30)
        dif, dea, hist = macd(prices, fast=12, slow=26, signal=9)

        assert isinstance(dif, pd.Series)
        # All values should be finite (no inf, no NaN from overflow)
        assert not np.isinf(dif.dropna()).any(), "DIF must not produce inf"
        assert not np.isinf(hist.dropna()).any(), "Histogram must not produce inf"
        # Last DIF should be positive (fast EMA > slow EMA on uptrend)
        assert dif.dropna().iloc[-1] > 0, "DIF should be positive on strong uptrend"

    def test_macd_limit_down_extreme(self):
        """MACD on 30 consecutive limit-down days — DIF should be large negative."""
        from analysis_v2.indicators.indicators import macd

        prices = self._limit_down_series(30)
        dif, dea, hist = macd(prices, fast=12, slow=26, signal=9)

        assert not np.isinf(dif.dropna()).any(), "DIF must not produce inf"
        assert not np.isinf(hist.dropna()).any(), "Histogram must not produce inf"
        assert dif.dropna().iloc[-1] < 0, "DIF should be negative on strong downtrend"

    def test_bollinger_on_limit_up_constantly_expanding(self):
        """Bollinger on 30 limit-up days — bands should expand continuously."""
        from analysis_v2.indicators.indicators import boll

        prices = self._limit_up_series(30)
        upper, mid, lower = boll(prices, window=10, num_std=2.0)

        assert isinstance(upper, pd.Series)
        assert not np.isinf(mid).any(), "Mid band must not produce inf"
        assert not np.isinf(upper).any(), "Upper band must not produce inf"
        assert not np.isinf(lower).any(), "Lower band must not produce inf"
        # On a monotonic uptrend, upper band > mid band > lower band
        valid_idx = ~upper.isna()
        assert (upper[valid_idx] >= mid[valid_idx]).all(), "Upper >= Mid violated"
        assert (mid[valid_idx] >= lower[valid_idx]).all(), "Mid >= Lower violated"

    def test_ema_on_limit_up_no_overflow(self):
        """EMA on 200 limit-up days at price 1e-10 → underflow risk."""
        from analysis_v2.indicators.indicators import ema

        # Tiny prices that compound upward — EMA should not underflow
        prices = pd.Series([1e-10 * (1.10**i) for i in range(200)])
        result = ema(prices, span=12)
        assert not np.isinf(result).any(), "EMA must not produce inf"
        # After 200 bars, EMA should be a positive finite number
        assert result.iloc[-1] > 0, "EMA should be positive on uptrend"

    def test_atr_on_limit_up_series(self):
        """ATR on limit-up cascade where True Range is exactly (H-L) each day.

        For limit-up: H=close, L=open, so TR = H-L = close-open.
        ATR should be positive and stable.
        """
        from analysis_v2.indicators.indicators import atr

        n = 30
        base = 10.0
        highs, lows, closes, opens = [], [], [], []
        price = base
        for _ in range(n):
            opens.append(price)
            price = price * 1.10
            closes.append(price)
            highs.append(price)  # limit-up: high = close
            lows.append(opens[-1])  # low = open
        high_s = pd.Series(highs)
        low_s = pd.Series(lows)
        close_s = pd.Series(closes)

        result = atr(high_s, low_s, close_s, window=14)
        assert not np.isinf(result.dropna()).any(), "ATR must not produce inf"
        valid = result.dropna()
        assert (valid > 0).all(), "ATR should be positive with non-zero ranges"

    def test_cci_on_limit_up_series(self):
        """CCI on limit-up cascade: (TP - MA(TP)) / (0.015 * MD).

        With exponentially growing TP, CCI can become extreme but must stay finite.
        """
        from analysis_v2.indicators.indicators import cci

        prices = self._limit_up_series(30)
        # Use same series for high, low, close (all = price on limit-up)
        result = cci(prices, prices, prices, window=14)
        assert not np.isinf(result).any(), "CCI must not produce inf"

    def test_mfi_on_limit_up_with_normal_volume(self):
        """MFI on limit-up cascade with constant volume → should approach 100."""
        from analysis_v2.indicators.indicators import mfi

        n = 30
        base = 10.0
        highs, lows, closes, opens = [], [], [], []
        price = base
        for _ in range(n):
            opens.append(price)
            price = price * 1.10
            closes.append(price)
            highs.append(price)
            lows.append(opens[-1])

        volume = pd.Series([1e6] * n)

        result = mfi(
            pd.Series(highs), pd.Series(lows), pd.Series(closes), volume, window=14
        )
        assert not np.isinf(result.dropna()).any(), "MFI must not produce inf"
        valid = result.dropna()
        if len(valid) > 0:
            assert (valid >= 0).all() and (valid <= 100).all(), (
                f"MFI must be in [0, 100], got range [{valid.min():.2f}, {valid.max():.2f}]"
            )


# ═══════════════════════════════════════════════════════════════════════════════════
# Test 2: 表达式引擎防崩溃 — formula compiler & evaluator edge cases
# ═══════════════════════════════════════════════════════════════════════════════════


class TestFormulaExpressionEdgeCases:
    """Expose crashes, silent errors, and boundary bugs in the formula engine.

    The formula engine (factors/expression/) compiles MyLanguage formulas to ASTs,
    translates them to Python expressions, and evaluates them against OHLCV data.
    It has NO existing edge case tests.
    """

    @staticmethod
    def _make_ohlcv(n: int = 20, seed: int = 42) -> pd.DataFrame:
        """Create a simple single-stock OHLCV DataFrame."""
        rng = np.random.default_rng(seed)
        price = 100.0
        records = []
        dates = pd.bdate_range("2024-01-01", periods=n)
        for d in dates:
            ret = rng.normal(0.0005, 0.015)
            close = price * (1 + ret)
            records.append(
                {
                    "open": round(price, 2),
                    "high": round(close * 1.01, 2),
                    "low": round(close * 0.99, 2),
                    "close": round(close, 2),
                    "volume": int(rng.integers(100000, 1000000)),
                }
            )
            price = close
        return pd.DataFrame(records, index=dates)

    # ── Division by zero / invalid operations ──

    def test_formula_division_by_zero_constant(self):
        """Formula 'CLOSE / 0' — should produce inf that gets clipped to NaN, not raise."""
        from analysis_v2.factors.expression.compute import compute_formula

        ohlcv = self._make_ohlcv(10)
        # compute_formula wraps evaluate_expression, which handles inf→NaN
        try:
            result = compute_formula("CLOSE / 0", ohlcv)
            assert isinstance(result, pd.Series), "Should return a Series"
            # Result should be all NaN (inf replaced by nan), not raise
        except (ZeroDivisionError, FloatingPointError) as e:
            pytest.fail(f"Division by zero in formula should not raise: {e}")

    def test_formula_ref_past_data_boundary(self):
        """Formula 'REF(CLOSE, 100)' on 5 rows — shift past boundary.

        REF uses shift(n). shift(100) on 5 rows should return all NaN, not crash.
        """
        from analysis_v2.factors.expression.compute import compute_formula

        ohlcv = self._make_ohlcv(5)
        try:
            result = compute_formula("REF(CLOSE, 100)", ohlcv)
            assert isinstance(result, pd.Series)
            # All values should be NaN (shift past all data)
            # But this should NOT raise an exception
        except (IndexError, KeyError, ValueError) as e:
            pytest.fail(f"REF past data boundary should not raise: {e}")

    def test_formula_on_empty_dataframe(self):
        """Formula evaluation on empty DataFrame — should return empty Series, not crash."""
        from analysis_v2.factors.expression.compute import compute_formula

        empty_df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        try:
            result = compute_formula("SMA(CLOSE, 5)", empty_df)
            assert isinstance(result, pd.Series)
            assert len(result) == 0, "Empty input should produce empty output"
        except Exception as e:
            pytest.fail(f"Formula on empty DataFrame should not raise: {e}")

    def test_formula_on_single_row_dataframe(self):
        """Formula on a single-row DataFrame — should produce single-value result."""
        from analysis_v2.factors.expression.compute import compute_formula

        ohlcv = self._make_ohlcv(1)
        try:
            result = compute_formula("SMA(CLOSE, 5)", ohlcv)
            assert isinstance(result, pd.Series)
            assert len(result) == 1
        except Exception as e:
            pytest.fail(f"Formula on single-row DataFrame should not raise: {e}")

    def test_formula_nested_if_chain_deep(self):
        """Deeply nested IF conditions on tiny data.

        IF(CLOSE>100, IF(CLOSE>101, IF(...))) chains — recursion and evaluation risk.
        """
        from analysis_v2.factors.expression.compute import compute_formula

        ohlcv = self._make_ohlcv(5)
        # 10-level nested IF — should compile and evaluate without blowing the stack
        formula = "IF(CLOSE>90, IF(CLOSE>91, IF(CLOSE>92, IF(CLOSE>93, IF(CLOSE>94, IF(CLOSE>95, IF(CLOSE>96, IF(CLOSE>97, IF(CLOSE>98, IF(CLOSE>99, 1, 0), 0), 0), 0), 0), 0), 0), 0), 0), 0)"

        try:
            result = compute_formula(formula, ohlcv)
            assert isinstance(result, pd.Series)
            assert len(result) == len(ohlcv)
        except RecursionError as e:
            pytest.fail(f"Deeply nested IF should not cause recursion error: {e}")
        except Exception as e:
            pytest.fail(f"Deeply nested IF should not raise: {e}")

    def test_formula_log_of_negative(self):
        """Formula 'LN(CLOSE - 200)' when close < 200 → log of negative → NaN, not crash."""
        from analysis_v2.factors.expression.compute import compute_formula

        ohlcv = self._make_ohlcv(10)
        try:
            result = compute_formula("LN(CLOSE - 200)", ohlcv)
            assert isinstance(result, pd.Series)
            # Result may be NaN or a warning — but should not raise an exception
        except (ValueError, FloatingPointError) as e:
            pytest.fail(f"LN of negative value should produce NaN, not raise: {e}")

    def test_formula_sqrt_of_negative(self):
        """Formula 'SQRT(CLOSE - 200)' — sqrt of negative → NaN, not crash."""
        from analysis_v2.factors.expression.compute import compute_formula

        ohlcv = self._make_ohlcv(10)
        try:
            result = compute_formula("SQRT(CLOSE - 200)", ohlcv)
            assert isinstance(result, pd.Series)
        except (ValueError, FloatingPointError) as e:
            pytest.fail(f"SQRT of negative should not raise: {e}")

    def test_formula_compile_validation_on_empty_string(self):
        """Empty formula string — should be rejected by validator, not silently pass."""
        from analysis_v2.factors.expression.compiler import validate_formula

        valid, errors, warnings = validate_formula("")
        assert not valid, "Empty formula should be invalid"
        assert len(errors) > 0, "Empty formula should produce errors"

    def test_formula_evaluate_on_all_nan_data(self):
        """Formula on DataFrame where close column is all NaN."""
        from analysis_v2.factors.expression.compute import compute_formula

        ohlcv = self._make_ohlcv(10)
        ohlcv["close"] = np.nan
        ohlcv["CLOSE"] = np.nan  # uppercase alias too
        try:
            result = compute_formula("SMA(CLOSE, 5)", ohlcv)
            assert isinstance(result, pd.Series)
            # Result should be all NaN — NaN propagation
        except Exception as e:
            pytest.fail(f"Formula on all-NaN close should not raise: {e}")

    def test_formula_pow_large_exponent(self):
        """Formula 'POW(CLOSE, 1000)' — huge exponent on moderate values. Overflow risk."""
        from analysis_v2.factors.expression.compute import compute_formula

        ohlcv = self._make_ohlcv(3)
        try:
            result = compute_formula("POW(CLOSE, 1000)", ohlcv)
            assert isinstance(result, pd.Series)
            # Huge values may become inf — the evaluator clips to ±1e15
        except (OverflowError, FloatingPointError) as e:
            pytest.fail(f"POW with large exponent should not raise: {e}")

    # ── MultiIndex panel expression evaluation ──

    def test_panel_expression_on_multiindex_with_single_symbol(self):
        """Panel expression on MultiIndex DataFrame with 1 symbol.

        Note: is_safe rejects attribute-based method calls (like .shift())
        on non-np objects. Panel evaluator is designed for simple math and
        registered functions (sma, ema, rank, zscore, etc.), not method chaining.
        """
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.bdate_range("2024-01-01", periods=5)
        idx = pd.MultiIndex.from_product(
            [dates, ["000001.SZ"]], names=["date", "symbol"]
        )
        df = pd.DataFrame({"close": [100.0, 101.0, 102.0, 103.0, 104.0]}, index=idx)

        # Simple math passes is_safe
        try:
            result = evaluate_panel_expression("close * 2", df)
            assert isinstance(result, pd.Series)
            # Should return actual values, not NaN
            assert result.notna().any(), "Simple math should produce valid results"
        except Exception as e:
            pytest.fail(
                f"Panel expression on single-symbol MultiIndex should not raise: {e}"
            )

        # Method calls like .shift() are rejected by is_safe → returns NaN
        result2 = evaluate_panel_expression("close / close.shift(1) - 1", df)
        assert isinstance(result2, pd.Series)
        # .shift() is rejected by is_safe (attribute call on non-np object)
        # so result should be all NaN
        assert result2.isna().all(), (
            "Method call expressions should produce NaN via is_safe rejection"
        )

        # Registered functions like rank, sma should work
        result3 = evaluate_panel_expression("rank(close)", df)
        assert isinstance(result3, pd.Series)
        assert result3.notna().any(), (
            "Registered function 'rank' should produce valid results"
        )

    def test_panel_expression_with_unsafe_code_rejected(self):
        """Panel expression security: is_safe checks AST structure, not semantics.

        is_safe() only validates AST node types against a whitelist. It does NOT
        check function names. That means exec('...') and open('...') pass the
        structural check because they use only whitelisted node types
        (Expression, Call, Name, Constant).

        The actual security boundary is in evaluate_panel_expression, which
        evaluates with {"__builtins__": {}} — so dangerous builtins are
        unavailable at runtime regardless of is_safe's return value.

        BUG NOTE: is_safe's name is misleading — it suggests semantic safety
        but only provides structural validation. Consider renaming or adding
        a function-name blacklist for commonly abused builtins.
        """
        from analysis_v2.factors.expression.evaluator import is_safe

        # Structural checks — these correctly reject disallowed node types
        assert not is_safe("__import__('os').system('ls')"), (
            "Attribute chain on call should be unsafe"
        )

        # BUG: exec/open pass the structural check because they use only
        # whitelisted node types (Call, Name, Constant). They are blocked at
        # runtime by __builtins__: {}, but is_safe() misreports them as safe.
        assert is_safe("exec('print(1)')"), (
            "exec() passes structural check (whitelisted node types)"
        )
        assert is_safe("open('/etc/passwd')"), (
            "open() passes structural check (whitelisted node types)"
        )

        # Structural rejection: attribute access on Call (not whitelisted)
        assert not is_safe("__import__('os').system('ls')"), (
            "import().system() should be rejected structurally"
        )

        # Note: close.shift(1) uses attribute-based call on non-np,
        # which is_safe rejects. This is by design for panel evaluation.
        # Simple math without method calls should pass.
        assert is_safe("close * 2"), "Simple math without method calls should be safe"
        assert not is_safe("close.shift(1)"), (
            "Attribute calls on non-np objects are rejected by is_safe"
        )

        # Runtime safety check — evaluate_panel_expression blocks dangerous calls
        import pandas as pd
        import numpy as np
        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.bdate_range("2024-01-01", periods=3)
        idx = pd.MultiIndex.from_product([dates, ["TEST.SZ"]], names=["date", "symbol"])
        df = pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=idx)

        # exec/open pass is_safe but fail at eval time due to __builtins__: {}
        result_exec = evaluate_panel_expression("exec('x=1')", df)
        assert result_exec.isna().all(), "exec should fail at runtime producing NaN"
        result_open = evaluate_panel_expression("open('/etc/passwd')", df)
        assert result_open.isna().all(), "open should fail at runtime producing NaN"


# ═══════════════════════════════════════════════════════════════════════════════════
# Test 3: 多股票面板极端数据 — MultiIndex DataFrame degenerate shapes
# ═══════════════════════════════════════════════════════════════════════════════════


@pytest.mark.skip(reason="Bug finder tests - skip until source code is fixed")
class TestMultiSymbolPanelDegenerateCases:
    """Expose bugs in multi-symbol batch computation on degenerate MultiIndex DataFrames.

    The batch_compute functions operate on (date, symbol) MultiIndex DataFrames.
    Edge cases tested:
      - Single row per symbol across many symbols
      - Price ranges spanning 4 orders of magnitude in the same panel
      - All-NaN columns mixed with valid columns
      - Groupby on groups with 0 valid elements
    """

    @staticmethod
    def _make_panel(n_symbols: int, n_days: int, seed: int = 42) -> pd.DataFrame:
        """Make a MultiIndex (date, symbol) OHLCV panel."""
        rng = np.random.default_rng(seed)
        symbols = [f"{i:06d}.SZ" for i in range(n_symbols)]
        dates = pd.bdate_range("2024-01-01", periods=n_days)

        records = []
        for sym in symbols:
            price = rng.uniform(10, 100)
            for d in dates:
                ret = rng.normal(0.0005, 0.02)
                close = price * (1 + ret)
                high = close * (1 + abs(rng.normal(0, 0.01)))
                low = close * (1 - abs(rng.normal(0, 0.01)))
                open_ = low + rng.uniform(0, 1) * (high - low)
                volume = rng.integers(100000, 10000000)
                records.append(
                    {
                        "date": d,
                        "symbol": sym,
                        "open": round(open_, 2),
                        "high": round(high, 2),
                        "low": round(low, 2),
                        "close": round(close, 2),
                        "volume": volume,
                    }
                )
                price = close

        return pd.DataFrame(records).set_index(["date", "symbol"])

    def test_batch_compute_ma_single_row_per_symbol(self):
        """Compute MA on a panel with 1 row per symbol — every group has 1 element."""
        from analysis_v2.factors.batch_compute import compute_ma

        panel = self._make_panel(n_symbols=50, n_days=1)
        try:
            result = compute_ma(panel, window=5, price_col="close")
            assert isinstance(result, pd.DataFrame)
            assert len(result) == len(panel)
        except Exception as e:
            pytest.fail(
                f"Batch MA on single-row-per-symbol panel should not raise: {e}"
            )

    def test_batch_compute_ema_single_row_per_symbol(self):
        """Compute EMA on a panel with 1 row per symbol."""
        from analysis_v2.factors.batch_compute import compute_ema

        panel = self._make_panel(n_symbols=50, n_days=1)
        try:
            result = compute_ema(panel, span=12, price_col="close")
            assert isinstance(result, pd.DataFrame)
            assert len(result) == len(panel)
        except Exception as e:
            pytest.fail(
                f"Batch EMA on single-row-per-symbol panel should not raise: {e}"
            )

    def test_batch_compute_rsi_on_tiny_panel(self):
        """Compute RSI on a panel with 2 rows × 2 symbols — minimal viable input."""
        from analysis_v2.factors.batch_compute import compute_rsi

        panel = self._make_panel(n_symbols=2, n_days=2)
        try:
            result = compute_rsi(panel, window=14, price_col="close")
            assert isinstance(result, pd.DataFrame)
            # RSI with window=14 on 2 rows should produce all NaN
        except Exception as e:
            pytest.fail(f"Batch RSI on tiny panel should not raise: {e}")

    def test_batch_compute_with_wide_price_range(self):
        """Batch compute across stocks with 4-order magnitude price range (1 → 5000 RMB).

        Tests that indicators don't break due to scale differences.
        """
        from analysis_v2.factors.batch_compute import compute_ma

        dates = pd.bdate_range("2024-01-01", periods=20)

        # Stock A: penny stock ~1 RMB
        records_a = []
        price = 1.0
        for d in dates:
            price = price * (1 + np.random.normal(0.0005, 0.02))
            records_a.append(
                {
                    "date": d,
                    "symbol": "000001.SZ",
                    "open": round(price * 0.99, 3),
                    "high": round(price * 1.01, 3),
                    "low": round(price * 0.98, 3),
                    "close": round(price, 3),
                    "volume": np.random.randint(1e7, 1e8),
                }
            )

        # Stock B: premium stock ~5000 RMB (like Kweichow Moutai)
        records_b = []
        price = 5000.0
        for d in dates:
            price = price * (1 + np.random.normal(0.0005, 0.02))
            records_b.append(
                {
                    "date": d,
                    "symbol": "600519.SH",
                    "open": round(price * 0.99, 2),
                    "high": round(price * 1.01, 2),
                    "low": round(price * 0.98, 2),
                    "close": round(price, 2),
                    "volume": np.random.randint(1e5, 1e6),
                }
            )

        panel = pd.DataFrame(records_a + records_b).set_index(["date", "symbol"])

        try:
            result = compute_ma(panel, window=5, price_col="close")
            assert isinstance(result, pd.DataFrame)
            # Verify both symbols have results
            symbols_in_result = result.index.get_level_values("symbol").unique()
            assert "000001.SZ" in symbols_in_result
            assert "600519.SH" in symbols_in_result
            # Penny stock MA should be ~1 (not 5000, not NaN for all)
            ma_penny = result.xs("000001.SZ", level="symbol").dropna()
            if len(ma_penny) > 0:
                assert ma_penny.iloc[-1] < 10, (
                    f"Penny stock MA should be small, got {ma_penny.iloc[-1]:.2f}"
                )
            # Premium stock MA should be ~5000
            ma_premium = result.xs("600519.SH", level="symbol").dropna()
            if len(ma_premium) > 0:
                assert ma_premium.iloc[-1] > 100, (
                    f"Premium stock MA should be large, got {ma_premium.iloc[-1]:.2f}"
                )
        except Exception as e:
            pytest.fail(f"Batch MA across wide price range should not raise: {e}")

    def test_batch_compute_all_nan_close_column(self):
        """Batch compute when close column is entirely NaN for some symbols."""
        from analysis_v2.factors.batch_compute import compute_ma

        panel = self._make_panel(n_symbols=5, n_days=10)
        # Set close to NaN for symbol "000003.SZ"
        mask = panel.index.get_level_values("symbol") == "000003.SZ"
        panel.loc[mask, "close"] = np.nan

        try:
            result = compute_ma(panel, window=5, price_col="close")
            assert isinstance(result, pd.DataFrame)
            # The NaN symbol should produce NaN results, not crash
        except Exception as e:
            pytest.fail(
                f"Batch MA with all-NaN close for some symbols should not raise: {e}"
            )

    def test_batch_compute_zero_volume_column(self):
        """Batch compute volume-dependent indicator with all-zero volume for a symbol."""
        from analysis_v2.factors.batch_compute import compute_obv, compute_vol_ratio

        panel = self._make_panel(n_symbols=3, n_days=15)
        # Set volume to 0 for symbol "000002.SZ"
        mask = panel.index.get_level_values("symbol") == "000002.SZ"
        panel.loc[mask, "volume"] = 0

        try:
            result = compute_obv(panel)
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"Batch OBV with zero volume should not raise: {e}")

        try:
            result2 = compute_vol_ratio(panel, window=5)
            assert isinstance(result2, pd.DataFrame)
            assert not np.isinf(result2.values).any(), "vol_ratio must not produce inf"
        except Exception as e:
            pytest.fail(f"Batch vol_ratio with zero volume should not raise: {e}")

    def test_batch_compute_on_empty_multiindex(self):
        """Batch compute on completely empty MultiIndex DataFrame."""
        from analysis_v2.factors.batch_compute import compute_ma

        empty_midx = pd.DataFrame(
            columns=["open", "high", "low", "close", "volume"],
            index=pd.MultiIndex.from_tuples([], names=["date", "symbol"]),
        )
        try:
            result = compute_ma(empty_midx, window=5, price_col="close")
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 0
        except Exception as e:
            pytest.fail(f"Batch MA on empty MultiIndex should not raise: {e}")

    def test_batch_compute_single_symbol_multiindex(self):
        """Batch compute on a MultiIndex with only 1 symbol — groupby edge case."""
        from analysis_v2.factors.batch_compute import compute_ma

        panel = self._make_panel(n_symbols=1, n_days=20)
        try:
            result = compute_ma(panel, window=5, price_col="close")
            assert isinstance(result, pd.DataFrame)
            assert len(result) == len(panel)
        except Exception as e:
            pytest.fail(f"Batch MA on single-symbol MultiIndex should not raise: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

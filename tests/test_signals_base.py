"""
Comprehensive tests for analysis_v2.signals.base module.

Tests cover edge cases, boundary conditions, error handling, and incorrect behavior.
Each test is designed to catch real implementation bugs.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import pytest

from analysis_v2.signals.base import SignalBase, SignalDetector
from analysis_v2.data.abstract_data_source import AbstractDataSource, DataSourceContext


# ─── Helpers ──────────────────────────────────────────────────────────────────


class ConcreteSignal(SignalBase):
    """A concrete signal implementation for testing."""

    name = "test_signal"
    signal_type = "test"
    description = "A test signal"

    def __init__(self, data_source=None, return_df=None):
        super().__init__(data_source)
        self._return_df = return_df

    def detect(self, symbol, end_date=None):
        if self._return_df is not None:
            return self._return_df
        return pd.DataFrame({
            "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "type": ["buy", "sell"],
            "direction": [1, -1],
            "strength": [0.8, 0.6],
            "metadata": [{}, {}],
        })


class AnotherSignal(SignalBase):
    """Another concrete signal for multi-signal tests."""

    name = "another_signal"
    signal_type = "momentum"
    description = "Another test signal"

    def __init__(self, data_source=None, return_df=None):
        super().__init__(data_source)
        self._return_df = return_df

    def detect(self, symbol, end_date=None):
        if self._return_df is not None:
            return self._return_df
        return pd.DataFrame({
            "date": pd.to_datetime(["2024-01-03"]),
            "type": ["hold"],
            "direction": [0],
            "strength": [0.5],
            "metadata": [{}],
        })


class FailingSignal(SignalBase):
    """A signal that raises an exception on detect."""

    name = "failing_signal"
    signal_type = "error"
    description = "A signal that always fails"

    def detect(self, symbol, end_date=None):
        raise RuntimeError("Signal detection failed")


class MockDataSource(AbstractDataSource):
    """Minimal mock data source for testing."""

    def get_stock_daily(self, symbol, start_date=None, end_date=None, count=None, adjust="qfq"):
        return pd.DataFrame()

    def get_stock_daily_batch(self, symbols, start_date=None, end_date=None, count=None, adjust="qfq"):
        return {}

    def get_stock_minute(self, symbol, date, freq="5min"):
        return pd.DataFrame()

    def get_call_auction(self, symbol, date):
        return pd.DataFrame()

    def get_valuation(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_valuation_batch(self, symbols, start_date=None, end_date=None):
        return {}

    def get_index_valuation(self, index_symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_financial(self, symbol, table, period="quarterly"):
        return pd.DataFrame()

    def get_finance_indicators(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_dividend(self, symbol):
        return pd.DataFrame()

    def get_index_daily(self, symbol, start_date=None, end_date=None, count=None):
        return pd.DataFrame()

    def get_index_components(self, index_symbol, date):
        return []

    def get_industry_daily(self, industry_name, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_industry_list(self, level="sw_l1"):
        return []

    def get_industry_classification(self, symbols, level="sw_l1"):
        return pd.DataFrame()

    def get_bond_yield(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_market_spot(self, date):
        return pd.DataFrame()

    def get_money_flow(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_north_money(self, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_north_money_holdings(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_analyst_forecast(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_shareholder_data(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_macro_indicator(self, indicator_type, start_date=None, end_date=None):
        return pd.DataFrame()

    def get_trading_calendar(self, start_date=None, end_date=None):
        return pd.DatetimeIndex([])

    def get_stock_info(self, symbol):
        return {}

    def get_margin_trading(self, symbol, start_date=None, end_date=None):
        return pd.DataFrame()


# ─── SignalBase: Abstract method enforcement ─────────────────────────────────


class TestSignalBaseAbstractEnforcement:
    """Tests that SignalBase properly enforces abstract methods."""

    def test_cannot_instantiate_abstract_signal_base(self):
        """SignalBase should not be directly instantiated."""
        with pytest.raises(TypeError):
            SignalBase()

    def test_cannot_instantiate_without_detect(self):
        """A subclass that does not implement detect cannot be instantiated."""
        class IncompleteSignal(SignalBase):
            name = "incomplete"
            signal_type = "test"
            description = "Missing detect method"

        with pytest.raises(TypeError):
            IncompleteSignal()

    def test_can_instantiate_with_detect(self):
        """A subclass implementing detect can be instantiated."""
        signal = ConcreteSignal()
        assert signal is not None
        assert isinstance(signal, SignalBase)

    def test_detect_returns_dataframe(self):
        """detect() should return a DataFrame."""
        signal = ConcreteSignal()
        result = signal.detect("000001.SZ")
        assert isinstance(result, pd.DataFrame)


# ─── SignalBase: Class attributes ────────────────────────────────────────────


class TestSignalBaseAttributes:
    """Tests for SignalBase class attributes."""

    def test_default_name_is_empty_string(self):
        assert SignalBase.name == ""

    def test_default_signal_type_is_empty_string(self):
        assert SignalBase.signal_type == ""

    def test_default_description_is_empty_string(self):
        assert SignalBase.description == ""

    def test_concrete_signal_has_name(self):
        signal = ConcreteSignal()
        assert signal.name == "test_signal"

    def test_concrete_signal_has_signal_type(self):
        signal = ConcreteSignal()
        assert signal.signal_type == "test"

    def test_concrete_signal_has_description(self):
        signal = ConcreteSignal()
        assert signal.description == "A test signal"

    def test_signal_name_used_as_dict_key(self):
        """Signal name should be usable as a dictionary key."""
        detector = SignalDetector()
        signal = ConcreteSignal()
        detector.register(signal)
        assert "test_signal" in detector.list_signals()


# ─── SignalBase: data_source property ────────────────────────────────────────


class TestSignalBaseDataSource:
    """Tests for SignalBase.data_source property."""

    def setup_method(self):
        """Reset DataSourceContext before each test."""
        DataSourceContext.reset()

    def teardown_method(self):
        """Reset DataSourceContext after each test."""
        DataSourceContext.reset()

    def test_data_source_returns_injected_source(self):
        """When data_source is injected, property should return it."""
        mock = MockDataSource()
        signal = ConcreteSignal(data_source=mock)
        assert signal.data_source is mock

    def test_data_source_falls_back_to_context(self):
        """When no data_source injected, should use DataSourceContext."""
        mock = MockDataSource()
        DataSourceContext.set_data_source(mock)
        signal = ConcreteSignal(data_source=None)
        assert signal.data_source is mock

    def test_data_source_raises_when_not_set(self):
        """Should raise RuntimeError when no data source is available."""
        signal = ConcreteSignal(data_source=None)
        with pytest.raises(RuntimeError, match="数据源未初始化"):
            _ = signal.data_source

    def test_injected_source_takes_priority_over_context(self):
        """Injected data_source should take priority over global context."""
        context_source = MockDataSource()
        injected_source = MockDataSource()
        DataSourceContext.set_data_source(context_source)
        signal = ConcreteSignal(data_source=injected_source)
        assert signal.data_source is injected_source
        assert signal.data_source is not context_source

    def test_data_source_none_then_set_context(self):
        """Setting context after signal creation should work."""
        signal = ConcreteSignal(data_source=None)
        mock = MockDataSource()
        DataSourceContext.set_data_source(mock)
        assert signal.data_source is mock

    def test_data_source_context_isolation(self):
        """Different signals without injected source should share the same context source."""
        mock = MockDataSource()
        DataSourceContext.set_data_source(mock)
        s1 = ConcreteSignal(data_source=None)
        s2 = AnotherSignal(data_source=None)
        assert s1.data_source is mock
        assert s2.data_source is mock


# ─── SignalDetector: Registration ────────────────────────────────────────────


class TestSignalDetectorRegistration:
    """Tests for SignalDetector signal registration."""

    def test_register_single_signal(self):
        detector = SignalDetector()
        signal = ConcreteSignal()
        detector.register(signal)
        assert "test_signal" in detector.list_signals()

    def test_register_multiple_signals(self):
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        detector.register(AnotherSignal())
        signals = detector.list_signals()
        assert len(signals) == 2
        assert "test_signal" in signals
        assert "another_signal" in signals

    def test_register_overwrites_duplicate(self):
        """Registering a signal with the same name should overwrite the previous one."""
        detector = SignalDetector()
        old_df = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "type": ["old"]})
        new_df = pd.DataFrame({"date": pd.to_datetime(["2024-01-02"]), "type": ["new"]})
        detector.register(ConcreteSignal(return_df=old_df))
        detector.register(ConcreteSignal(return_df=new_df))
        assert len(detector.list_signals()) == 1
        result = detector.detect("test_signal", "000001.SZ")
        assert result.iloc[0]["type"] == "new"

    def test_register_empty_name_signal(self):
        """A signal with empty name should still be registerable (edge case)."""
        class EmptyNameSignal(SignalBase):
            name = ""
            signal_type = "test"
            description = "Empty name"

            def detect(self, symbol, end_date=None):
                return pd.DataFrame()

        detector = SignalDetector()
        detector.register(EmptyNameSignal())
        assert "" in detector.list_signals()

    def test_unregister_existing_signal(self):
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        detector.unregister("test_signal")
        assert "test_signal" not in detector.list_signals()

    def test_unregister_nonexistent_signal(self):
        """Unregistering a non-existent signal should not raise."""
        detector = SignalDetector()
        detector.unregister("nonexistent")
        assert len(detector.list_signals()) == 0

    def test_unregister_then_reregister(self):
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        detector.unregister("test_signal")
        detector.register(ConcreteSignal())
        assert "test_signal" in detector.list_signals()

    def test_unregister_all_signals(self):
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        detector.register(AnotherSignal())
        detector.unregister("test_signal")
        detector.unregister("another_signal")
        assert len(detector.list_signals()) == 0

    def test_list_signals_empty(self):
        detector = SignalDetector()
        assert detector.list_signals() == []

    def test_list_signals_returns_list_not_view(self):
        """list_signals should return a list, not a dict view."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        result = detector.list_signals()
        assert isinstance(result, list)


# ─── SignalDetector: detect() ────────────────────────────────────────────────


class TestSignalDetectorDetect:
    """Tests for SignalDetector.detect() method."""

    def test_detect_registered_signal(self):
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        result = detector.detect("test_signal", "000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_detect_with_end_date(self):
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        result = detector.detect("test_signal", "000001.SZ", end_date="2024-01-31")
        assert isinstance(result, pd.DataFrame)

    def test_detect_unknown_signal_raises_value_error(self):
        detector = SignalDetector()
        with pytest.raises(ValueError, match="Unknown signal"):
            detector.detect("nonexistent", "000001.SZ")

    def test_detect_unknown_signal_message_contains_name(self):
        """Error message should contain the unknown signal name."""
        detector = SignalDetector()
        with pytest.raises(ValueError) as exc_info:
            detector.detect("my_custom_signal", "000001.SZ")
        assert "my_custom_signal" in str(exc_info.value)

    def test_detect_empty_detector_raises(self):
        """Detecting on an empty detector should raise ValueError."""
        detector = SignalDetector()
        with pytest.raises(ValueError):
            detector.detect("anything", "000001.SZ")

    def test_detect_returns_correct_dataframe(self):
        """detect() should return the exact DataFrame from the signal."""
        expected_df = pd.DataFrame({
            "date": pd.to_datetime(["2024-06-01"]),
            "type": ["buy"],
            "direction": [1],
            "strength": [0.9],
            "metadata": [{"key": "value"}],
        })
        detector = SignalDetector()
        detector.register(ConcreteSignal(return_df=expected_df))
        result = detector.detect("test_signal", "000001.SZ")
        pd.testing.assert_frame_equal(result, expected_df)

    def test_detect_propagates_signal_exception(self):
        """If signal.detect() raises, detect() should propagate it."""
        detector = SignalDetector()
        detector.register(FailingSignal())
        with pytest.raises(RuntimeError, match="Signal detection failed"):
            detector.detect("failing_signal", "000001.SZ")

    def test_detect_passes_symbol_to_signal(self):
        """Symbol should be passed to the underlying signal."""
        captured_symbol = None

        class CapturingSignal(SignalBase):
            name = "capturing"
            signal_type = "test"
            description = "Captures symbol"

            def detect(self, symbol, end_date=None):
                nonlocal captured_symbol
                captured_symbol = symbol
                return pd.DataFrame()

        detector = SignalDetector()
        detector.register(CapturingSignal())
        detector.detect("capturing", "600000.SH")
        assert captured_symbol == "600000.SH"

    def test_detect_passes_end_date_to_signal(self):
        """end_date should be passed to the underlying signal."""
        captured_end_date = None

        class CapturingEndDateSignal(SignalBase):
            name = "capturing_end"
            signal_type = "test"
            description = "Captures end_date"

            def detect(self, symbol, end_date=None):
                nonlocal captured_end_date
                captured_end_date = end_date
                return pd.DataFrame()

        detector = SignalDetector()
        detector.register(CapturingEndDateSignal())
        detector.detect("capturing_end", "000001.SZ", end_date="2024-12-31")
        assert captured_end_date == "2024-12-31"

    def test_detect_end_date_default_is_none(self):
        """end_date should default to None when not provided."""
        captured_end_date = "not_none"

        class CapturingEndDateSignal2(SignalBase):
            name = "capturing_end2"
            signal_type = "test"
            description = "Captures end_date"

            def detect(self, symbol, end_date=None):
                nonlocal captured_end_date
                captured_end_date = end_date
                return pd.DataFrame()

        detector = SignalDetector()
        detector.register(CapturingEndDateSignal2())
        detector.detect("capturing_end2", "000001.SZ")
        assert captured_end_date is None


# ─── SignalDetector: detect_all() ────────────────────────────────────────────


class TestSignalDetectorDetectAll:
    """Tests for SignalDetector.detect_all() method."""

    def test_detect_all_single_signal(self):
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        result = detector.detect_all("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert "signal_name" in result.columns
        assert all(result["signal_name"] == "test_signal")

    def test_detect_all_multiple_signals(self):
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        detector.register(AnotherSignal())
        result = detector.detect_all("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3
        assert set(result["signal_name"].unique()) == {"test_signal", "another_signal"}

    def test_detect_all_empty_detector(self):
        """detect_all on empty detector should return empty DataFrame."""
        detector = SignalDetector()
        result = detector.detect_all("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_detect_all_with_end_date(self):
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        result = detector.detect_all("000001.SZ", end_date="2024-01-31")
        assert isinstance(result, pd.DataFrame)

    def test_detect_all_skips_empty_results(self):
        """Signals returning empty DataFrames should not contribute rows."""
        empty_df = pd.DataFrame()
        detector = SignalDetector()
        detector.register(ConcreteSignal(return_df=empty_df))
        detector.register(AnotherSignal())
        result = detector.detect_all("000001.SZ")
        assert len(result) == 1
        assert all(result["signal_name"] == "another_signal")

    def test_detect_all_skips_failing_signals(self):
        """Signals that raise exceptions should be silently skipped."""
        detector = SignalDetector()
        detector.register(FailingSignal())
        detector.register(ConcreteSignal())
        result = detector.detect_all("000001.SZ")
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2
        assert "failing_signal" not in result["signal_name"].values

    def test_detect_all_all_signals_fail(self):
        """If all signals fail, should return empty DataFrame."""
        detector = SignalDetector()
        detector.register(FailingSignal())

        class AlsoFailingSignal(SignalBase):
            name = "also_failing"
            signal_type = "error"
            description = "Also fails"

            def detect(self, symbol, end_date=None):
                raise ValueError("Also failed")

        detector.register(AlsoFailingSignal())
        result = detector.detect_all("000001.SZ")
        assert result.empty

    def test_detect_all_mixed_success_and_failure(self):
        """Some signals succeed, some fail - should only include successful ones."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        detector.register(FailingSignal())
        detector.register(AnotherSignal())
        result = detector.detect_all("000001.SZ")
        assert len(result) == 3
        assert set(result["signal_name"].unique()) == {"test_signal", "another_signal"}

    def test_detect_all_signal_name_column_added(self):
        """Each row should have the correct signal_name."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        detector.register(AnotherSignal())
        result = detector.detect_all("000001.SZ")
        assert "signal_name" in result.columns
        test_rows = result[result["signal_name"] == "test_signal"]
        another_rows = result[result["signal_name"] == "another_signal"]
        assert len(test_rows) == 2
        assert len(another_rows) == 1

    def test_detect_all_preserves_signal_columns(self):
        """Original signal columns should be preserved."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        result = detector.detect_all("000001.SZ")
        assert "type" in result.columns
        assert "direction" in result.columns
        assert "strength" in result.columns

    def test_detect_all_ignores_index(self):
        """Result should have a fresh integer index (ignore_index=True)."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        detector.register(AnotherSignal())
        result = detector.detect_all("000001.SZ")
        expected_index = list(range(len(result)))
        assert list(result.index) == expected_index

    def test_detect_all_with_all_empty_signals(self):
        """All signals returning empty should produce empty result."""
        empty_df = pd.DataFrame()
        detector = SignalDetector()
        detector.register(ConcreteSignal(return_df=empty_df))
        detector.register(AnotherSignal(return_df=empty_df))
        result = detector.detect_all("000001.SZ")
        assert result.empty

    def test_detect_all_exception_does_not_stop_other_signals(self):
        """A failing signal should not prevent subsequent signals from running."""
        call_order = []

        class OrderedSignal1(SignalBase):
            name = "ordered_1"
            signal_type = "test"
            description = "First"

            def detect(self, symbol, end_date=None):
                call_order.append("ordered_1")
                raise RuntimeError("fail")

        class OrderedSignal2(SignalBase):
            name = "ordered_2"
            signal_type = "test"
            description = "Second"

            def detect(self, symbol, end_date=None):
                call_order.append("ordered_2")
                return pd.DataFrame({
                    "date": pd.to_datetime(["2024-01-01"]),
                    "type": ["buy"],
                    "direction": [1],
                    "strength": [0.5],
                    "metadata": [{}],
                })

        detector = SignalDetector()
        detector.register(OrderedSignal1())
        detector.register(OrderedSignal2())
        result = detector.detect_all("000001.SZ")
        assert "ordered_1" in call_order
        assert "ordered_2" in call_order
        assert len(result) == 1

    def test_detect_all_with_dataframe_with_cols_but_no_rows(self):
        """Signal returning DataFrame with no rows but with columns."""
        df_with_cols = pd.DataFrame(columns=["date", "type", "direction", "strength"])
        detector = SignalDetector()
        detector.register(ConcreteSignal(return_df=df_with_cols))
        result = detector.detect_all("000001.SZ")
        assert result.empty


# ─── SignalDetector: Edge cases and error handling ───────────────────────────


class TestSignalDetectorEdgeCases:
    """Edge cases and error handling for SignalDetector."""

    def test_detect_with_empty_symbol(self):
        """Empty symbol string should be passed through to signal."""
        captured_symbol = "not_empty"

        class SymbolCapturer(SignalBase):
            name = "symbol_capturer"
            signal_type = "test"
            description = "Captures symbol"

            def detect(self, symbol, end_date=None):
                nonlocal captured_symbol
                captured_symbol = symbol
                return pd.DataFrame()

        detector = SignalDetector()
        detector.register(SymbolCapturer())
        detector.detect("symbol_capturer", "")
        assert captured_symbol == ""

    def test_detect_with_special_characters_in_symbol(self):
        """Symbols with special characters should be handled."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        result = detector.detect("test_signal", "000001.SZ@EXTRA")
        assert isinstance(result, pd.DataFrame)

    def test_detect_all_with_special_characters_in_symbol(self):
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        result = detector.detect_all("000001.SZ@EXTRA")
        assert isinstance(result, pd.DataFrame)

    def test_multiple_detect_calls_same_signal(self):
        """Calling detect multiple times on the same signal should work."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        r1 = detector.detect("test_signal", "000001.SZ")
        r2 = detector.detect("test_signal", "000002.SZ")
        assert len(r1) == 2
        assert len(r2) == 2

    def test_detect_all_multiple_calls(self):
        """Calling detect_all multiple times should work consistently."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        r1 = detector.detect_all("000001.SZ")
        r2 = detector.detect_all("000001.SZ")
        assert len(r1) == len(r2)

    def test_register_after_detect_all(self):
        """Registering a new signal after detect_all should include it next time."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        r1 = detector.detect_all("000001.SZ")
        assert len(r1) == 2
        detector.register(AnotherSignal())
        r2 = detector.detect_all("000001.SZ")
        assert len(r2) == 3

    def test_unregister_during_iteration_safety(self):
        """Unregistering a signal should not break subsequent detect_all calls."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        detector.register(AnotherSignal())
        detector.unregister("test_signal")
        result = detector.detect_all("000001.SZ")
        assert len(result) == 1
        assert all(result["signal_name"] == "another_signal")

    def test_detector_isolation(self):
        """Multiple detectors should be independent."""
        d1 = SignalDetector()
        d2 = SignalDetector()
        d1.register(ConcreteSignal())
        d2.register(AnotherSignal())
        assert d1.list_signals() == ["test_signal"]
        assert d2.list_signals() == ["another_signal"]

    def test_detect_with_none_end_date_explicit(self):
        """Explicitly passing None as end_date should work."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        result = detector.detect("test_signal", "000001.SZ", end_date=None)
        assert isinstance(result, pd.DataFrame)

    def test_detect_all_with_none_end_date_explicit(self):
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        result = detector.detect_all("000001.SZ", end_date=None)
        assert isinstance(result, pd.DataFrame)

    def test_signal_with_very_long_name(self):
        """Signal with a very long name should still work."""
        class LongNameSignal(SignalBase):
            name = "a" * 1000
            signal_type = "test"
            description = "Long name signal"

            def detect(self, symbol, end_date=None):
                return pd.DataFrame()

        detector = SignalDetector()
        detector.register(LongNameSignal())
        assert "a" * 1000 in detector.list_signals()
        result = detector.detect("a" * 1000, "000001.SZ")
        assert isinstance(result, pd.DataFrame)

    def test_detect_all_preserves_row_order_per_signal(self):
        """Rows from each signal should maintain their original order."""
        df_ordered = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            "type": ["buy", "hold", "sell"],
            "direction": [1, 0, -1],
            "strength": [0.9, 0.5, 0.7],
            "metadata": [{}, {}, {}],
        })
        detector = SignalDetector()
        detector.register(ConcreteSignal(return_df=df_ordered))
        result = detector.detect_all("000001.SZ")
        assert list(result["type"]) == ["buy", "hold", "sell"]


# ─── Signal output format validation ─────────────────────────────────────────


class TestSignalOutputFormat:
    """Tests to verify signal output format is correct."""

    def test_signal_output_has_expected_columns(self):
        """Default signal output should have date, type, direction, strength, metadata."""
        signal = ConcreteSignal()
        result = signal.detect("000001.SZ")
        assert "date" in result.columns
        assert "type" in result.columns
        assert "direction" in result.columns
        assert "strength" in result.columns
        assert "metadata" in result.columns

    def test_signal_direction_values(self):
        """Direction should be numeric (1=buy, -1=sell, 0=hold)."""
        signal = ConcreteSignal()
        result = signal.detect("000001.SZ")
        assert set(result["direction"].unique()).issubset({1, -1, 0})

    def test_signal_type_values(self):
        """Type column should contain string values like buy/sell/hold."""
        signal = ConcreteSignal()
        result = signal.detect("000001.SZ")
        assert set(result["type"].unique()).issubset({"buy", "sell", "hold"})

    def test_signal_strength_range(self):
        """Strength should be a numeric value between 0 and 1."""
        signal = ConcreteSignal()
        result = signal.detect("000001.SZ")
        assert (result["strength"] >= 0).all()
        assert (result["strength"] <= 1).all()

    def test_signal_date_is_datetime(self):
        """Date column should contain datetime values."""
        signal = ConcreteSignal()
        result = signal.detect("000001.SZ")
        assert pd.api.types.is_datetime64_any_dtype(result["date"])

    def test_detect_all_adds_signal_name_column(self):
        """detect_all should add signal_name column to results."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        result = detector.detect_all("000001.SZ")
        assert "signal_name" in result.columns
        assert all(result["signal_name"] == "test_signal")

    def test_detect_does_not_add_signal_name_column(self):
        """detect (single signal) should NOT add signal_name column."""
        detector = SignalDetector()
        detector.register(ConcreteSignal())
        result = detector.detect("test_signal", "000001.SZ")
        assert "signal_name" not in result.columns


# ─── Integration-style tests ─────────────────────────────────────────────────


class TestSignalDetectorIntegration:
    """Integration tests combining multiple features."""

    def test_full_workflow_register_detect_unreg(self):
        """Complete lifecycle: register, detect, unregister."""
        detector = SignalDetector()
        signal = ConcreteSignal()
        detector.register(signal)
        assert "test_signal" in detector.list_signals()
        result = detector.detect("test_signal", "000001.SZ")
        assert len(result) == 2
        detector.unregister("test_signal")
        assert "test_signal" not in detector.list_signals()
        with pytest.raises(ValueError):
            detector.detect("test_signal", "000001.SZ")

    def test_full_workflow_detect_all_with_mixed_results(self):
        """detect_all with signals returning different result sizes."""
        df_large = pd.DataFrame({
            "date": pd.to_datetime([f"2024-01-{i:02d}" for i in range(1, 11)]),
            "type": ["buy"] * 5 + ["sell"] * 5,
            "direction": [1] * 5 + [-1] * 5,
            "strength": [0.5] * 10,
            "metadata": [{}] * 10,
        })
        df_small = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-15"]),
            "type": ["hold"],
            "direction": [0],
            "strength": [0.3],
            "metadata": [{}],
        })
        df_empty = pd.DataFrame()

        class LargeSignal(SignalBase):
            name = "large_signal"
            signal_type = "test"
            description = "Large result signal"
            def detect(self, symbol, end_date=None):
                return df_large

        class EmptySignal2(SignalBase):
            name = "empty_signal2"
            signal_type = "test"
            description = "Empty result signal"
            def detect(self, symbol, end_date=None):
                return df_empty

        detector = SignalDetector()
        detector.register(LargeSignal())
        detector.register(AnotherSignal(return_df=df_small))
        detector.register(FailingSignal())
        detector.register(EmptySignal2())

        result = detector.detect_all("000001.SZ")
        assert len(result) == 11
        assert "large_signal" in result["signal_name"].values
        assert "another_signal" in result["signal_name"].values
        assert "failing_signal" not in result["signal_name"].values
        assert "empty_signal2" not in result["signal_name"].values

    def test_signal_with_data_source_and_detector(self):
        """Signal with injected data_source used within detector."""
        mock = MockDataSource()
        signal = ConcreteSignal(data_source=mock)
        assert signal.data_source is mock
        detector = SignalDetector()
        detector.register(signal)
        result = detector.detect("test_signal", "000001.SZ")
        assert isinstance(result, pd.DataFrame)

    def test_detect_all_processing_order(self):
        """detect_all should process signals in registration order."""
        order = []

        class FirstSignal(SignalBase):
            name = "first"
            signal_type = "test"
            description = "First"
            def detect(self, symbol, end_date=None):
                order.append("first")
                return pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "type": ["buy"], "direction": [1], "strength": [0.5], "metadata": [{}]})

        class SecondSignal(SignalBase):
            name = "second"
            signal_type = "test"
            description = "Second"
            def detect(self, symbol, end_date=None):
                order.append("second")
                return pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "type": ["buy"], "direction": [1], "strength": [0.5], "metadata": [{}]})

        class ThirdSignal(SignalBase):
            name = "third"
            signal_type = "test"
            description = "Third"
            def detect(self, symbol, end_date=None):
                order.append("third")
                return pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "type": ["buy"], "direction": [1], "strength": [0.5], "metadata": [{}]})

        detector = SignalDetector()
        detector.register(FirstSignal())
        detector.register(SecondSignal())
        detector.register(ThirdSignal())
        detector.detect_all("000001.SZ")
        assert order == ["first", "second", "third"]

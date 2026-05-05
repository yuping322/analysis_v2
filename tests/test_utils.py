"""Test utilities."""

import pytest
import pandas as pd
from alt_data_pipeline.utils.data import safe_divide, validate_ohlcv
from alt_data_pipeline.utils.dataframe import ensure_dataframe


class TestDataUtils:
    """Test data utilities."""

    def test_safe_divide(self):
        """Test safe division."""
        assert safe_divide(10, 2) == 5.0
        assert safe_divide(10, 0) == 0.0
        assert safe_divide(10, 0, default=999) == 999

    def test_validate_ohlcv(self, sample_ohlcv_data):
        """Test OHLCV validation."""
        assert validate_ohlcv(sample_ohlcv_data) is True

        # Test invalid data
        invalid_data = sample_ohlcv_data.drop(columns=['open'])
        assert validate_ohlcv(invalid_data) is False


class TestDataFrameUtils:
    """Test dataframe utilities."""

    def test_ensure_dataframe(self):
        """Test ensure dataframe."""
        # Series input
        series = pd.Series([1, 2, 3])
        df = ensure_dataframe(series)
        assert isinstance(df, pd.DataFrame)

        # Array input
        array = [1, 2, 3]
        df = ensure_dataframe(array, columns=['value'])
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ['value']
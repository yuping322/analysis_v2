"""
测试 ATR 原始值因子
"""

import numpy as np
import pandas as pd
from analysis_v2.factors.commercial.atr_raw import compute_ATR6_raw, compute_ATR14_raw


class TestATRRawFactors:
    def setup_method(self):
        np.random.seed(42)
        n = 200
        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        close = np.cumsum(np.random.normal(0, 1, n)) + 20
        high = close + np.abs(np.random.normal(0, 0.5, n))
        low = close - np.abs(np.random.normal(0, 0.5, n))

        self.data = pd.DataFrame(
            {"high": high, "low": low, "close": close}, index=dates
        )

    def test_atr6_raw_positive(self):
        result = compute_ATR6_raw(
            self.data["high"], self.data["low"], self.data["close"]
        )
        assert (result.dropna() > 0).all()

    def test_atr14_raw_positive(self):
        result = compute_ATR14_raw(
            self.data["high"], self.data["low"], self.data["close"]
        )
        assert (result.dropna() > 0).all()

    def test_atr6_has_correct_length(self):
        result = compute_ATR6_raw(
            self.data["high"], self.data["low"], self.data["close"]
        )
        assert len(result) == len(self.data)

    def test_atr14_has_correct_length(self):
        result = compute_ATR14_raw(
            self.data["high"], self.data["low"], self.data["close"]
        )
        assert len(result) == len(self.data)

    def test_atr6_first_nan(self):
        result = compute_ATR6_raw(
            self.data["high"], self.data["low"], self.data["close"]
        )
        assert pd.isna(result.iloc[0])

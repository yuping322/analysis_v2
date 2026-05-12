"""
测试 MAC 比值因子
"""

import numpy as np
import pandas as pd
from analysis_v2.factors.commercial.mac_ratio import (
    compute_MAC5,
    compute_MAC10,
    compute_MAC20,
    compute_MAC60,
    compute_MAC120,
)


class TestMACFactors:
    def setup_method(self):
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=250, freq="B")
        close = (
            pd.Series(
                np.cumprod(1 + np.random.normal(0.0005, 0.02, len(dates))),
                index=dates,
                name="close",
            )
            * 10
        )

        self.close = close

    def test_mac5_returns_close_to_one(self):
        result = compute_MAC5(self.close)
        assert result.mean() > 0.95
        assert result.mean() < 1.05

    def test_mac_longer_window_valid(self):
        mac5 = compute_MAC5(self.close)
        mac20 = compute_MAC20(self.close)
        assert mac5.notna().sum() > 0
        assert mac20.notna().sum() > 0

    def test_mac10_shape(self):
        result = compute_MAC10(self.close)
        assert len(result) == len(self.close)
        assert result.dtype == float

    def test_mac20_first_values_nan(self):
        result = compute_MAC20(self.close)
        assert pd.isna(result.iloc[:19]).all()
        assert not pd.isna(result.iloc[19])

    def test_mac60_first_values_nan(self):
        result = compute_MAC60(self.close)
        assert pd.isna(result.iloc[:59]).all()

    def test_mac120_first_values_nan(self):
        result = compute_MAC120(self.close)
        assert pd.isna(result.iloc[:119]).all()

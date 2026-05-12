"""
测试 Batch 扩展
"""

import numpy as np
import pandas as pd
from analysis_v2.factors.commercial.batch_extension import (
    BATCH_ALIAS_MAP,
    BATCH_EXTRA_FACTORS,
    compute_atr_raw_batch,
    compute_mac_ratios,
)


class TestBatchExtension:
    def setup_method(self):
        np.random.seed(42)
        n = 200
        symbols = ["000001.SZ", "000002.SZ"]
        dates = pd.date_range("2024-01-01", periods=n, freq="B")

        rows = []
        for sym in symbols:
            close = np.cumsum(np.random.normal(0, 1, n)) + 20
            for i, d in enumerate(dates):
                rows.append(
                    {
                        "date": d,
                        "symbol": sym,
                        "close": close[i],
                        "high": close[i] + abs(np.random.normal(0, 0.5)),
                        "low": close[i] - abs(np.random.normal(0, 0.5)),
                        "volume": np.random.randint(1e6, 1e7),
                        "amount": np.random.uniform(1e7, 1e8),
                    }
                )

        self.daily = pd.DataFrame(rows)

    def test_compute_mac_ratios_contains_all(self):
        result = compute_mac_ratios(self.daily)
        for name in ["MAC5", "MAC10", "MAC20", "MAC60", "MAC120"]:
            assert name in result, f"Missing {name}"

    def test_compute_mac_ratios_has_values(self):
        result = compute_mac_ratios(self.daily)
        for name in ["MAC5", "MAC10"]:
            assert result[name].notna().sum() > 0

    def test_compute_mac_ratio_bounds(self):
        result = compute_mac_ratios(self.daily)
        for name in ["MAC5", "MAC10", "MAC20"]:
            mean_val = result[name].mean()
            assert 0.8 < mean_val < 1.2, f"{name}: {mean_val}"

    def test_compute_atr_raw_batch(self):
        result = compute_atr_raw_batch(self.daily)
        assert "ATR6_raw" in result
        assert "ATR14_raw" in result

    def test_atr_raw_positive(self):
        result = compute_atr_raw_batch(self.daily)
        for name in ["ATR6_raw", "ATR14_raw"]:
            assert (result[name].dropna() > 0).all()

    def test_alias_map_has_expected_entries(self):
        assert "vol_5" in BATCH_ALIAS_MAP
        assert "bias_5" in BATCH_ALIAS_MAP
        assert "trix_5" in BATCH_ALIAS_MAP

    def test_batch_extra_factors(self):
        assert "MAC5" in BATCH_EXTRA_FACTORS
        assert "ATR6_raw" in BATCH_EXTRA_FACTORS
        assert "average_share_turnover_quarterly" in BATCH_EXTRA_FACTORS

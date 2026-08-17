"""protocol/v1.yaml 的 pool.filters 首次获得可执行实现——见
docs/design/eval-pipeline-coherence-design.md A5 与 pool_filters.py。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.pool_filters import (
    apply_pool_filters,
    filter_by_flag,
    filter_by_limit,
    filter_by_min_trading_days,
)


def _close_panel(n_dates=200, n_symbols=5, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"s{i}" for i in range(n_symbols)]
    prices = 10 * (1 + rng.normal(scale=0.01, size=(n_dates, n_symbols))).cumprod(
        axis=0
    )
    return pd.DataFrame(prices, index=dates, columns=symbols)


class TestMinTradingDays:
    def test_new_listing_masked_until_threshold(self):
        close = _close_panel(n_dates=200, n_symbols=2)
        # s1 只在最后 50 天有数据（模拟新股）
        close = close.copy()
        close.loc[close.index[:150], "s1"] = np.nan

        filtered = filter_by_min_trading_days(close, min_days=120)
        # s0 从第 121 个交易日起应保留数据
        assert filtered["s0"].iloc[:120].isna().all()
        assert filtered["s0"].iloc[121:].notna().all()
        # s1 全程不足 120 天历史，应全部被剔除
        assert filtered["s1"].isna().all()

    def test_empty_panel_returns_empty(self):
        empty = pd.DataFrame()
        assert filter_by_min_trading_days(empty).empty


class TestLimitFilter:
    def test_limit_up_day_is_masked(self):
        dates = pd.bdate_range("2024-01-01", periods=3)
        close = pd.DataFrame(
            {"s0": [10.0, 11.0, 11.05]},  # day2: +10% limit-up, day3: normal
            index=dates,
        )
        filtered = filter_by_limit(close, limit_pcts={"s0": 0.10})
        assert filtered.loc[dates[0], "s0"] == 10.0
        assert pd.isna(filtered.loc[dates[1], "s0"])
        assert filtered.loc[dates[2], "s0"] == pytest.approx(11.05)

    def test_no_limit_hit_preserves_values(self):
        dates = pd.bdate_range("2024-01-01", periods=3)
        close = pd.DataFrame({"s0": [10.0, 10.2, 10.1]}, index=dates)
        filtered = filter_by_limit(close, limit_pcts={"s0": 0.10})
        pd.testing.assert_series_equal(filtered["s0"], close["s0"])


class TestFlagFilter:
    def test_flagged_cells_masked(self):
        close = _close_panel(n_dates=10, n_symbols=2)
        flags = pd.DataFrame(False, index=close.index, columns=close.columns)
        flags.iloc[3, 0] = True
        filtered = filter_by_flag(close, flags)
        assert pd.isna(filtered.iloc[3, 0])
        assert filtered.iloc[3, 1] == close.iloc[3, 1]

    def test_none_flags_passthrough(self):
        close = _close_panel(n_dates=10, n_symbols=2)
        filtered = filter_by_flag(close, None)
        pd.testing.assert_frame_equal(filtered, close)


class TestApplyPoolFilters:
    def test_respects_protocol_toggles(self):
        close = _close_panel(n_dates=200, n_symbols=3)
        protocol = {
            "pool": {
                "filters": {
                    "min_trading_days": 120,
                    "exclude_limit": True,
                    "exclude_st": True,
                    "exclude_suspension": True,
                }
            }
        }
        st_flags = pd.DataFrame(False, index=close.index, columns=close.columns)
        st_flags.iloc[150, 0] = True

        filtered = apply_pool_filters(close, protocol, st_flags=st_flags)
        assert filtered.iloc[:120].isna().all().all()
        assert pd.isna(filtered.iloc[150, 0])

    def test_missing_flags_degrade_gracefully(self):
        close = _close_panel(n_dates=50, n_symbols=2)
        protocol = {
            "pool": {
                "filters": {
                    "min_trading_days": 0,
                    "exclude_limit": False,
                    "exclude_st": True,
                    "exclude_suspension": True,
                }
            }
        }
        # st_flags/suspended_flags 未提供 —— exclude_st/exclude_suspension 应静默跳过
        filtered = apply_pool_filters(close, protocol)
        pd.testing.assert_frame_equal(filtered, close)

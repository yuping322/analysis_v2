"""AShareUniverse — as-of / 缺失即失败 / 排除项测试（合成数据）。

沙箱没有真实历史成分权重数据（见任务文档"环境现实"），这里用合成
`index_weight`/`stock_info`/`daily_basic` 快照验证 Provider 的**语义**
正确性：跨调仓日成员按日期变化、越界查询抛异常且不返回值。不是端到端
回测回归。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.core.exceptions import ProviderDataMissing
from analysis_v2.data.providers.universe import AShareUniverse, UniverseExclusions


def _stock_info_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000002.SZ", "688001.SH", "300001.SZ"],
            "name": ["A", "B", "C", "D"],
            "list_date": ["2018-01-01", "2018-01-01", "2020-06-01", "2019-01-01"],
            "delist_date": [None, "2024-07-01", None, None],
            "special_name": [None, None, None, None],
            "fetch_date": ["2026-08-01"] * 4,
        }
    )


class TestCsi300AsOf:
    """跨调仓日的成分变化：2024-01-05 vs 2024-06-05。"""

    @pytest.fixture(autouse=True)
    def _seed(self, manager, write_snapshots):
        before = pd.DataFrame(
            {
                "index_code": ["000300.SH"] * 3,
                "date": ["2024-01-05"] * 3,
                "symbol": ["000001.SZ", "000002.SZ", "688001.SH"],
                "weight": [1.0, 2.0, 3.0],
            }
        )
        after = pd.DataFrame(
            {
                "index_code": ["000300.SH"] * 3,
                "date": ["2024-06-05"] * 3,
                "symbol": ["000001.SZ", "000002.SZ", "300001.SZ"],
                "weight": [1.0, 2.0, 4.0],
            }
        )
        write_snapshots(manager, "index_weight", before, "date")
        write_snapshots(manager, "index_weight", after, "date")
        self.uni = AShareUniverse(store=manager)

    def test_members_change_across_rebalance_day(self):
        before = self.uni.members(pd.Timestamp("2024-01-05"), "csi300")
        after = self.uni.members(pd.Timestamp("2024-06-05"), "csi300")
        assert before == {"000001.SZ", "000002.SZ", "688001.SH"}
        assert after == {"000001.SZ", "000002.SZ", "300001.SZ"}
        assert before != after, "调仓前后成分必须不同——回归 as-of 语义"

    def test_out_of_range_date_raises_and_returns_nothing(self):
        with pytest.raises(ProviderDataMissing):
            self.uni.members(pd.Timestamp("2024-03-01"), "csi300")

    def test_before_and_after_data_start_raise(self):
        with pytest.raises(ProviderDataMissing):
            self.uni.members(pd.Timestamp("2019-01-01"), "csi300")
        with pytest.raises(ProviderDataMissing):
            self.uni.members(pd.Timestamp("2025-01-01"), "csi300")


class TestAllUniverse:
    @pytest.fixture(autouse=True)
    def _seed(self, manager, write_snapshots):
        write_snapshots(manager, "stock_info", _stock_info_df(), "fetch_date")
        self.uni = AShareUniverse(store=manager)

    def test_pre_listing_excluded(self):
        members = self.uni.members(pd.Timestamp("2019-06-01"), "all")
        assert "688001.SH" not in members  # 上市日 2020-06-01，还没上市

    def test_delisted_excluded_after_delist_date(self):
        members = self.uni.members(pd.Timestamp("2024-08-15"), "all")
        assert "000002.SZ" not in members  # 退市日 2024-07-01

    def test_delisted_still_included_before_delist_date(self):
        members = self.uni.members(pd.Timestamp("2024-01-01"), "all")
        assert "000002.SZ" in members

    def test_star_chinext_prefix_filter(self):
        members = self.uni.members(pd.Timestamp("2024-08-15"), "star_chinext")
        assert members == {"688001.SH", "300001.SZ"}

    def test_wind_smallcap_has_no_data_source(self):
        with pytest.raises(ProviderDataMissing):
            self.uni.members(pd.Timestamp("2024-01-01"), "wind_smallcap")

    def test_no_stock_info_data_raises(self, registry, tmp_path):
        from analysis_v2.core.store.manager import StoreManager

        empty_manager = StoreManager(tmp_path / "empty", table_registry=registry)
        uni = AShareUniverse(store=empty_manager)
        with pytest.raises(ProviderDataMissing):
            uni.members(pd.Timestamp("2024-01-01"), "all")


class TestTopN:
    @pytest.fixture(autouse=True)
    def _seed(self, manager, write_snapshots):
        cap = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "000002.SZ", "688001.SH", "300001.SZ"],
                "date": ["2024-01-05"] * 4,
                "total_mv": [400.0, 100.0, 300.0, 200.0],
            }
        )
        write_snapshots(manager, "daily_basic", cap, "date")
        self.uni = AShareUniverse(store=manager)

    def test_top2_selects_largest_market_cap(self):
        members = self.uni.members(pd.Timestamp("2024-01-05"), "top2")
        assert members == {"000001.SZ", "688001.SH"}

    def test_top_n_missing_date_raises(self):
        with pytest.raises(ProviderDataMissing):
            self.uni.members(pd.Timestamp("2024-02-01"), "top2")


class TestExclusions:
    @pytest.fixture(autouse=True)
    def _seed(self, manager, write_snapshots):
        write_snapshots(manager, "stock_info", _stock_info_df(), "fetch_date")
        idx = pd.DataFrame(
            {
                "index_code": ["000300.SH"] * 4,
                "date": ["2024-01-05"] * 4,
                "symbol": ["000001.SZ", "000002.SZ", "688001.SH", "300001.SZ"],
                "weight": [1.0, 2.0, 3.0, 4.0],
            }
        )
        write_snapshots(manager, "index_weight", idx, "date")
        self.manager = manager
        self.write_snapshots = write_snapshots

    def test_exclude_st_raises_instead_of_silently_ignoring(self):
        uni = AShareUniverse(
            store=self.manager, exclusions=UniverseExclusions(exclude_st=True)
        )
        with pytest.raises(ProviderDataMissing):
            uni.members(pd.Timestamp("2024-01-05"), "csi300")

    def test_exclude_suspended_raises_instead_of_silently_ignoring(self):
        uni = AShareUniverse(
            store=self.manager, exclusions=UniverseExclusions(exclude_suspended=True)
        )
        with pytest.raises(ProviderDataMissing):
            uni.members(pd.Timestamp("2024-01-05"), "csi300")

    def test_min_days_listed_excludes_recent_ipo(self):
        # 300001.SZ 上市日 2019-01-01；查询日 2019-01-10 只上市 9 天
        uni = AShareUniverse(
            store=self.manager,
            exclusions=UniverseExclusions(min_days_listed=30, exclude_delisted=False),
        )
        idx = pd.DataFrame(
            {
                "index_code": ["000300.SH"],
                "date": ["2019-01-10"],
                "symbol": ["300001.SZ"],
                "weight": [1.0],
            }
        )
        self.write_snapshots(self.manager, "index_weight", idx, "date")
        members = uni.members(pd.Timestamp("2019-01-10"), "csi300")
        assert "300001.SZ" not in members

    def test_blacklist_removes_symbol(self):
        uni = AShareUniverse(
            store=self.manager,
            exclusions=UniverseExclusions(blacklist=frozenset({"000002.SZ"})),
        )
        members = uni.members(pd.Timestamp("2024-01-05"), "csi300")
        assert "000002.SZ" not in members
        assert "000001.SZ" in members

    def test_cap_min_max_excludes_out_of_band_symbols(self):
        cap = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "000002.SZ", "688001.SH", "300001.SZ"],
                "date": ["2024-01-05"] * 4,
                "total_mv": [50.0, 150.0, 250.0, 5000.0],
            }
        )
        self.write_snapshots(self.manager, "daily_basic", cap, "date")
        uni = AShareUniverse(
            store=self.manager,
            exclusions=UniverseExclusions(cap_min=100.0, cap_max=1000.0),
        )
        members = uni.members(pd.Timestamp("2024-01-05"), "csi300")
        assert members == {"000002.SZ", "688001.SH"}

    def test_cap_exclusion_without_daily_basic_raises(self):
        uni = AShareUniverse(
            store=self.manager, exclusions=UniverseExclusions(cap_min=100.0)
        )
        with pytest.raises(ProviderDataMissing):
            uni.members(pd.Timestamp("2024-01-05"), "csi300")

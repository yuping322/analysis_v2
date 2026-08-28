"""AShareStatus — as-of 上市/退市状态测试（合成数据）。"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.core.exceptions import ProviderDataMissing
from analysis_v2.data.providers.status import AShareStatus, SecurityStatus


@pytest.fixture(autouse=True)
def _seed(manager, write_snapshots):
    info = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000002.SZ"],
            "name": ["A", "B"],
            "list_date": ["2018-01-01", "2020-06-01"],
            "delist_date": [None, "2024-07-01"],
            "special_name": [None, None],
            "fetch_date": ["2026-08-01", "2026-08-01"],
        }
    )
    write_snapshots(manager, "stock_info", info, "fetch_date")


def test_status_changes_across_listing_and_delisting_day(manager):
    status = AShareStatus(store=manager)

    before_listing = status.at(pd.Timestamp("2020-01-01"))
    assert before_listing["000002.SZ"] == SecurityStatus.PRE_LISTING
    assert before_listing["000001.SZ"] == SecurityStatus.LISTED

    listed = status.at(pd.Timestamp("2021-01-01"))
    assert listed["000002.SZ"] == SecurityStatus.LISTED

    after_delisting = status.at(pd.Timestamp("2024-08-01"))
    assert after_delisting["000002.SZ"] == SecurityStatus.DELISTED
    # 000001.SZ 从未退市，跨越同一批日期应保持 LISTED 不受影响
    assert after_delisting["000001.SZ"] == SecurityStatus.LISTED


def test_date_before_earliest_listing_raises(manager):
    status = AShareStatus(store=manager)
    with pytest.raises(ProviderDataMissing):
        status.at(pd.Timestamp("2010-01-01"))


def test_future_date_raises(manager):
    status = AShareStatus(store=manager)
    with pytest.raises(ProviderDataMissing):
        status.at(pd.Timestamp("2099-01-01"))


def test_no_data_raises(registry, tmp_path):
    from analysis_v2.core.store.manager import StoreManager

    empty_manager = StoreManager(tmp_path / "empty", table_registry=registry)
    status = AShareStatus(store=empty_manager)
    with pytest.raises(ProviderDataMissing):
        status.at(pd.Timestamp("2024-01-01"))

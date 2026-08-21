"""只读规则测试（任务文档 §3.2 规则 3）：Provider 不写入、不使缓存失效。

用一个只转发 `read()`、其余写方法一律 `AssertionError` 的假 store 包一层
真实 `StoreManager`——只要 Provider 内部意外调用了任何写路径，测试立刻
失败，而不是依赖"读后比对"这种可能漏判的间接手段。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data.providers.benchmark import IndexWeights
from analysis_v2.data.providers.industry import MultiIndustry
from analysis_v2.data.providers.status import AShareStatus
from analysis_v2.data.providers.universe import AShareUniverse


class _WriteForbiddenStore:
    """转发 read()，任何写路径调用直接断言失败。"""

    def __init__(self, inner):
        self._inner = inner

    def read(self, *args, **kwargs):
        return self._inner.read(*args, **kwargs)

    def __getattr__(self, name):
        if name.startswith(("write", "upsert")) or name == "clear_cache":
            raise AssertionError(f"Provider 不应调用写路径: {name}")
        return getattr(self._inner, name)


@pytest.fixture
def guarded_store(manager):
    return _WriteForbiddenStore(manager)


@pytest.fixture(autouse=True)
def _seed(manager, write_snapshots):
    info = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "name": ["A"],
            "list_date": ["2018-01-01"],
            "delist_date": [None],
            "special_name": [None],
            "fetch_date": ["2026-08-01"],
        }
    )
    idx = pd.DataFrame(
        {
            "index_code": ["000300.SH"],
            "date": ["2024-01-05"],
            "symbol": ["000001.SZ"],
            "weight": [1.0],
        }
    )
    ind = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "industry_l1": ["银行"],
            "industry_l2": ["国有银行"],
            "industry_l3": [""],
            "fetch_date": ["2024-01-05"],
        }
    )
    write_snapshots(manager, "stock_info", info, "fetch_date")
    write_snapshots(manager, "index_weight", idx, "date")
    write_snapshots(manager, "industry", ind, "fetch_date")


def test_universe_members_is_read_only(guarded_store):
    AShareUniverse(store=guarded_store).members(pd.Timestamp("2024-01-05"), "all")
    AShareUniverse(store=guarded_store).members(pd.Timestamp("2024-01-05"), "csi300")


def test_status_at_is_read_only(guarded_store):
    AShareStatus(store=guarded_store).at(pd.Timestamp("2024-01-05"))


def test_industry_at_is_read_only(guarded_store):
    MultiIndustry(scheme="sw", store=guarded_store).at(pd.Timestamp("2024-01-05"), 1)


def test_benchmark_weights_and_buckets_are_read_only(guarded_store):
    iw = IndexWeights(store=guarded_store)
    iw.weights(pd.Timestamp("2024-01-05"), "csi300")
    iw.buckets(pd.Timestamp("2024-01-05"), "csi300")

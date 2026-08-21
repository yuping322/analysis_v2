"""IndexWeights（`BenchmarkProvider`）— as-of 权重 / 分桶测试（合成数据）。"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.core.exceptions import ProviderDataMissing
from analysis_v2.data.providers.benchmark import IndexWeights


def _weight_rows(index_code: str, date: str, symbols: list[str], weights: list[float]):
    return pd.DataFrame(
        {
            "index_code": [index_code] * len(symbols),
            "date": [date] * len(symbols),
            "symbol": symbols,
            "weight": weights,
        }
    )


@pytest.fixture(autouse=True)
def _seed(manager, write_snapshots):
    d1 = "2024-01-05"
    d2 = "2024-06-05"
    write_snapshots(
        manager,
        "index_weight",
        _weight_rows("000300.SH", d1, ["000001.SZ", "000002.SZ"], [10.0, 5.0]),
        "date",
    )
    write_snapshots(
        manager,
        "index_weight",
        _weight_rows("000300.SH", d2, ["000001.SZ", "300003.SZ"], [8.0, 6.0]),
        "date",
    )
    write_snapshots(
        manager,
        "index_weight",
        _weight_rows(
            "000985.SH",
            d1,
            ["000001.SZ", "000002.SZ", "000905.SZ", "000852.SZ", "600999.SH"],
            [10.0, 5.0, 4.0, 3.0, 1.0],
        ),
        "date",
    )
    write_snapshots(
        manager,
        "index_weight",
        _weight_rows("000905.SH", d1, ["000905.SZ"], [4.0]),
        "date",
    )
    write_snapshots(
        manager,
        "index_weight",
        _weight_rows("000852.SH", d1, ["000852.SZ"], [3.0]),
        "date",
    )
    info = pd.DataFrame(
        {
            "symbol": [
                "000001.SZ",
                "000002.SZ",
                "000905.SZ",
                "000852.SZ",
                "600999.SH",
            ],
            "name": ["A", "B", "C", "D", "E"],
            "list_date": ["2015-01-01"] * 5,
            "delist_date": [None] * 5,
            "special_name": [None] * 5,
            "fetch_date": ["2026-08-01"] * 5,
        }
    )
    write_snapshots(manager, "stock_info", info, "fetch_date")


def test_weights_change_across_rebalance_day(manager):
    iw = IndexWeights(store=manager)
    before = iw.weights(pd.Timestamp("2024-01-05"), "csi300")
    after = iw.weights(pd.Timestamp("2024-06-05"), "csi300")
    assert set(before.index) == {"000001.SZ", "000002.SZ"}
    assert set(after.index) == {"000001.SZ", "300003.SZ"}
    assert before["000001.SZ"] == 10.0
    assert after["000001.SZ"] == 8.0


def test_weights_missing_date_raises(manager):
    iw = IndexWeights(store=manager)
    with pytest.raises(ProviderDataMissing):
        iw.weights(pd.Timestamp("2024-03-01"), "csi300")


def test_csi_all_buckets_four_way_split(manager):
    iw = IndexWeights(store=manager)
    buckets = iw.buckets(pd.Timestamp("2024-01-05"), "csi_all")
    assert buckets["000001.SZ"] == "csi300"
    assert buckets["000002.SZ"] == "csi300"
    assert buckets["000905.SZ"] == "csi500"
    assert buckets["000852.SZ"] == "csi1000"
    assert buckets["600999.SH"] == "other"


def test_binary_buckets_in_out(manager):
    iw = IndexWeights(store=manager)
    buckets = iw.buckets(pd.Timestamp("2024-01-05"), "csi300")
    assert buckets["000001.SZ"] == "in"
    assert buckets["000002.SZ"] == "in"
    # 600999.SH 在 all 股票池里但不在 csi300 成分中
    assert buckets["600999.SH"] == "out"


def test_buckets_missing_date_raises(manager):
    iw = IndexWeights(store=manager)
    with pytest.raises(ProviderDataMissing):
        iw.buckets(pd.Timestamp("2024-03-01"), "csi_all")

"""`data_v2/domains/market.py::stock_daily_partition_complete` —
`stock_daily` 专用分区完整性判断（P6-A1，2026-08-07 新增，配合
`data_download_v2.incremental.py::should_skip` 的 `is_complete` 参数）。

见 `docs/plans/data_v2_migration_plan_20260803.md` P6-A1 执行记录：
`fetch_stock_daily` 把 none/qfq/hfq 三种复权分别写进同一个 date 分区，
默认的"该分区有任意文件即完整"判断会在只有一种复权到位时就误判。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.data_v2 import build_view
from analysis_v2.data_v2.domains.market import stock_daily_partition_complete
from analysis_v2.schemas.contracts.market_data import TABLES

STOCK_DAILY = next(t for t in TABLES if t.name == "stock_daily")


def _write_variants(manager, date: str, variants: list[str]) -> None:
    from analysis_v2.data_download_v2.writer import write_table

    for adjust in variants:
        raw = pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "date": [date],
                "open": [10.0],
                "high": [10.5],
                "low": [9.5],
                "close": [10.2],
                "pre_close": [10.0],
                "change": [0.2],
                "change_pct": [2.0],
                "amplitude": [1.0],
                "volume": [1000.0],
                "amount": [10000.0],
                "turnover_rate": [1.0],
                "adjust": [adjust],
                "_source": ["test"],
            }
        )
        write_table(manager, STOCK_DAILY, raw)


def test_no_partition_is_not_complete(tmp_path):
    view = build_view([STOCK_DAILY], base_dir=tmp_path)
    assert not stock_daily_partition_complete(view.manager, STOCK_DAILY, "2026-08-03")


def test_partial_variants_are_not_complete(tmp_path):
    view = build_view([STOCK_DAILY], base_dir=tmp_path)
    _write_variants(view.manager, "2026-08-03", ["none", "qfq"])
    assert not stock_daily_partition_complete(view.manager, STOCK_DAILY, "2026-08-03"), (
        "只写了 none/qfq 两种复权，hfq 还缺，不应该判定为完整"
    )


def test_all_three_variants_are_complete(tmp_path):
    view = build_view([STOCK_DAILY], base_dir=tmp_path)
    _write_variants(view.manager, "2026-08-03", ["none", "qfq", "hfq"])
    assert stock_daily_partition_complete(view.manager, STOCK_DAILY, "2026-08-03")


def test_other_dates_unaffected(tmp_path):
    """只写了 2026-08-03 的全部三种复权，2026-08-04 完全没写——两个日期
    互不影响，不能因为一天完整了就误判另一天也完整。"""
    view = build_view([STOCK_DAILY], base_dir=tmp_path)
    _write_variants(view.manager, "2026-08-03", ["none", "qfq", "hfq"])
    assert stock_daily_partition_complete(view.manager, STOCK_DAILY, "2026-08-03")
    assert not stock_daily_partition_complete(view.manager, STOCK_DAILY, "2026-08-04")

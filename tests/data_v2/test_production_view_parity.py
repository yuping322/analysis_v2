"""P5 验收：`View` 跟旧 `StorageDataSource` 用真实本地数据做字段级对拍。

不是原计划"一个月历史区间 + checksum 完全一致"那种全量 shadow compare
（数据覆盖不够，见 docs/plans/data_v2_migration_plan_20260803.md P5 "完成度
对照"），而是对当前 `data_cache/market_data/` 里已经有的真实数据（不是
`synthetic_fixture`）做逐字段数值对拍——`daily_basic`/`money_flow` 是目前
确认没有被 `_auto_generate_storage_readers` 的不完整保护名单坑掉（见 P5
执行记录"发现的旧栈问题"）、能拿来做真正独立双跑对比的表。

**`stock_valuation`/`index_valuation` 做不了同样的对拍**：legacy
`StorageDataSource.get_valuation`/`get_index_valuation` 都命中了那个
pre-existing bug（恒返回空），拿它们当基线只会得到"legacy 是空、view
有数据"这种因为 legacy 自身故障导致的伪·不一致，不是这两个测试要验证的
东西——这两张表改成只跟"绕开一切抽象层直接读物理文件"对拍（见
`test_view_read_matches_independent_parquet_file_read`），验证 View 自己
的读路径不引入数值改写，是当前条件下能做到的最大范围。

这些测试碰真实 `data_cache/`，本地没有对应真实数据时自动 skip（不是
失败）——跟 `test_tushare_live_smoke.py` 的 skip 约定一致，不假装离线也能
验证真实数据路径。
"""

from __future__ import annotations

import numpy as np
import pytest


def _real_data_window(table: str, max_symbols: int = 2):
    """在 `data_cache/market_data/daily/<table>/` 里找一段真实（非
    synthetic_fixture）数据的日期区间，供对拍用；没有就返回 None。"""
    from analysis_v2.data_v2 import build_production_view

    view = build_production_view()
    df = view.manager.read(table)
    if df.empty or "_source" not in df.columns:
        return None
    real = df[df["_source"] != "synthetic_fixture"]
    if real.empty:
        return None
    dates = sorted(real["date"].astype(str).unique())
    symbols = sorted(real["symbol"].unique())[:max_symbols]
    return dates[0], dates[-1], symbols


def _assert_field_level_match(ldf, vdf, symbol: str) -> None:
    assert ldf.shape == vdf.shape, f"{symbol}: legacy shape {ldf.shape} != view shape {vdf.shape}"
    if ldf.empty:
        return
    common_cols = [c for c in ldf.columns if c in vdf.columns]
    assert common_cols, f"{symbol}: legacy/view 没有共同列"
    for col in common_cols:
        l_col, v_col = ldf[col], vdf[col]
        if l_col.dtype.kind in "fc" and v_col.dtype.kind in "fc":
            diff = np.abs(np.nan_to_num(l_col.to_numpy() - v_col.to_numpy(), nan=0.0))
            assert diff.max() < 1e-9, (
                f"{symbol}.{col}: legacy 与 view 数值不一致，最大差异 {diff.max()}"
            )
        else:
            assert l_col.reset_index(drop=True).equals(v_col.reset_index(drop=True)), (
                f"{symbol}.{col}: legacy 与 view 非数值列不一致"
            )


def test_daily_basic_view_matches_legacy_storage_data_source_field_by_field():
    window = _real_data_window("daily_basic")
    if window is None:
        pytest.skip("data_cache/market_data 里没有真实（非 synthetic_fixture）daily_basic 数据")
    start, end, symbols = window

    from analysis_v2.data.storage import StorageDataSource
    from analysis_v2.data_v2 import build_production_view

    legacy = StorageDataSource()
    view = build_production_view()

    for symbol in symbols:
        ldf = legacy.get_daily_basic(symbol, start_date=start, end_date=end).sort_index()
        vdf = view.get_daily_basic(symbol=symbol, start_date=start, end_date=end).sort_index()
        _assert_field_level_match(ldf, vdf, symbol)


def test_money_flow_view_matches_legacy_storage_data_source_field_by_field():
    window = _real_data_window("money_flow")
    if window is None:
        pytest.skip("data_cache/market_data 里没有真实（非 synthetic_fixture）money_flow 数据")
    start, end, symbols = window

    from analysis_v2.data.storage import StorageDataSource
    from analysis_v2.data_v2 import build_production_view

    legacy = StorageDataSource()
    view = build_production_view()

    for symbol in symbols:
        ldf = legacy.get_money_flow(symbol, start_date=start, end_date=end).sort_index()
        vdf = view.get_money_flow(symbol=symbol, start_date=start, end_date=end).sort_index()
        _assert_field_level_match(ldf, vdf, symbol)


def test_view_read_matches_independent_parquet_file_read():
    """`View`（经 `StoreManager.read()`）读到的数值，跟绕开一切抽象层、
    直接 `pd.read_parquet()` 读物理文件的结果逐列一致——验证 View 自己的
    读路径（symbol 变体归一化、where 过滤、去重、日期索引）不引入任何
    数值改写。"""
    import glob

    import pandas as pd

    from analysis_v2.data_v2 import build_production_view

    view = build_production_view()
    checked_any = False
    for table in ("stock_valuation", "daily_basic", "index_valuation", "money_flow"):
        date_dirs = sorted(
            glob.glob(f"data_cache/market_data/daily/{table}/date=*")
        )
        for date_dir in date_dirs[-3:]:
            date = date_dir.rsplit("date=", 1)[-1]
            files = glob.glob(f"{date_dir}/*.parquet")
            if not files:
                continue
            raw = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
            if raw.empty or raw.get("_source", pd.Series(dtype=str)).eq(
                "synthetic_fixture"
            ).all():
                continue
            via_manager = view.manager.read(table, where={"date": date})
            common_cols = [c for c in raw.columns if c in via_manager.columns]
            if not common_cols:
                continue
            sort_col = common_cols[0]
            raw_sorted = raw[common_cols].sort_values(sort_col).reset_index(drop=True)
            mgr_sorted = (
                via_manager[common_cols].sort_values(sort_col).reset_index(drop=True)
            )
            assert len(raw_sorted) == len(mgr_sorted), (
                f"{table}/{date}: 原始文件 {len(raw_sorted)} 行，"
                f"manager.read() {len(mgr_sorted)} 行"
            )
            for col in common_cols:
                if raw_sorted[col].dtype.kind in "fc":
                    diff = np.abs(
                        np.nan_to_num(
                            raw_sorted[col].to_numpy() - mgr_sorted[col].to_numpy(),
                            nan=0.0,
                        )
                    )
                    assert diff.max() < 1e-9, f"{table}/{date}.{col}: 数值不一致"
            checked_any = True

    if not checked_any:
        pytest.skip("data_cache/market_data 里没有可用的真实数据分区")
